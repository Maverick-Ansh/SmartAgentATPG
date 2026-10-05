"""Raw Yosys cells -> the internal gate vocabulary.

Kept apart from graph construction on purpose: the graph builder should only
ever see single-output cells with a known meaning, and everything about how a
particular Yosys run happened to spell those cells lives here.

Three spellings of the same logic can arrive in a Yosys JSON:

  1. fine-grained gate primitives, `$_NAND_`, `$_NOT_`, ... (after `techmap`
     or `abc`). Always one output bit.
  2. coarse word-level cells, `$and`, `$not`, `$reduce_xor`, `$mux`, ... (a
     JSON written before `techmap`). These can be many bits wide.
  3. library cells, `NAND2X1`, `INVX4`, ... (after liberty mapping).

Two separate problems follow, and there is one function for each.

`normalise_cell` names the gate. It is width-aware, because the right name for
a coarse cell can depend on its width: `$logic_not` of one bit is NOT, of four
bits it is a four-input NOR.

`lower_coarse_cells` fixes the widths. A 2-bit `$and` is two independent AND
gates that happen to share a cell record. Keeping it as one node would give one
graph node two output nets and merge two unrelated fault sites, so it is split
into one single-bit cell per output bit before the graph is built. Only cells
whose per-bit meaning is exactly one gate are split; arithmetic, comparisons
and the like are left alone and the graph builder refuses them loudly.
"""

from __future__ import annotations

import re
from dataclasses import replace
from typing import Dict, List

from .yosys_parser import Bit, Cell, Netlist

# --------------------------------------------------------------------------
# The vocabulary
# --------------------------------------------------------------------------
#
# Ordered, and treated as fixed: the index into this list is the one-hot column
# and later the embedding row, so appending is safe but reordering is not.

GATE_TYPES: List[str] = [
    "PI", "PO",                       # circuit boundary
    "CONST0", "CONST1", "CONSTX",     # tied nets
    "BUF", "NOT",
    "AND", "NAND", "OR", "NOR", "XOR", "XNOR",
    "ANDNOT", "ORNOT",
    "MUX", "NMUX",
    "AOI3", "OAI3", "AOI4", "OAI4",
    "UNKNOWN",
]
GATE_TYPE_INDEX: Dict[str, int] = {t: i for i, t in enumerate(GATE_TYPES)}

# The gate set the paper's node-type set T names explicitly.
CORE_GATE_TYPES = ["AND", "OR", "NAND", "NOR", "XOR", "XNOR", "NOT", "BUF"]

# 1. Yosys single-bit gate primitives.
YOSYS_TYPE_MAP: Dict[str, str] = {
    "$_BUF_": "BUF", "$_NOT_": "NOT",
    "$_AND_": "AND", "$_NAND_": "NAND",
    "$_OR_": "OR", "$_NOR_": "NOR",
    "$_XOR_": "XOR", "$_XNOR_": "XNOR",
    "$_ANDNOT_": "ANDNOT", "$_ORNOT_": "ORNOT",
    "$_MUX_": "MUX", "$_NMUX_": "NMUX",
    "$_AOI3_": "AOI3", "$_OAI3_": "OAI3",
    "$_AOI4_": "AOI4", "$_OAI4_": "OAI4",
}

# 2. Coarse cells whose meaning, bit by bit, is exactly one gate.
BITWISE_TYPE_MAP: Dict[str, str] = {
    "$not": "NOT", "$pos": "BUF", "$buf": "BUF",
    "$and": "AND", "$or": "OR", "$xor": "XOR", "$xnor": "XNOR",
    "$mux": "MUX",
}

# Coarse cells that collapse a word to one bit. Every one of these is a single
# symmetric gate over all of its input bits, so pin order cannot matter:
#   &A = AND(A)      |A = OR(A)       ^A = XOR(A)      ~^A = XNOR(A)
#   !A = NOR(A)      A || B = OR(A bits, B bits)
REDUCE_TYPE_MAP: Dict[str, str] = {
    "$reduce_and": "AND", "$reduce_or": "OR", "$reduce_bool": "OR",
    "$reduce_xor": "XOR", "$reduce_xnor": "XNOR",
    "$logic_not": "NOR", "$logic_or": "OR",
}

# A one-input AND/OR/XOR is a wire, and a one-input NOR/XNOR is an inverter.
# Calling them that keeps the type column honest.
_SINGLE_INPUT = {"AND": "BUF", "OR": "BUF", "XOR": "BUF",
                 "NOR": "NOT", "XNOR": "NOT"}

# 3. Library cells. Deliberately strict: NAND2X1, XNOR2_A, INVX8 and BUF_2 are
#    recognised; NAND3BX1 and AND2B1 (one inverted input) are NOT, because
#    calling those plain NAND/AND would silently change the function.
_LIB_LOGIC = re.compile(r"^(XNOR|NAND|NOR|XOR|AND|OR)(\d*)(X\d+|_[A-Z0-9]+)?$")
_LIB_UNARY = re.compile(r"^(INV|NOT|BUFF|BUF)(\d*)(X\d+|_[A-Z0-9]+)?$")


def normalise_gate_type(yosys_type: str) -> str:
    """Map a raw cell type onto the vocabulary by name alone. Never raises.

    Width-dependent coarse cells get their general name here (`$logic_not` is
    NOR); `normalise_cell` refines that when it can see the widths.
    """
    if yosys_type in YOSYS_TYPE_MAP:
        return YOSYS_TYPE_MAP[yosys_type]
    if yosys_type in BITWISE_TYPE_MAP:
        return BITWISE_TYPE_MAP[yosys_type]
    if yosys_type in REDUCE_TYPE_MAP:
        return REDUCE_TYPE_MAP[yosys_type]
    if yosys_type.startswith("$"):
        # Any other internal cell ($add, $eq, $logic_and of words, ...) is not
        # one gate. Better to say so than to guess from a substring.
        return "UNKNOWN"
    name = yosys_type.upper()
    m = _LIB_LOGIC.match(name)
    if m:
        return m.group(1)
    m = _LIB_UNARY.match(name)
    if m:
        return "NOT" if m.group(1) in ("INV", "NOT") else "BUF"
    return "UNKNOWN"


def normalise_cell(cell: Cell) -> str:
    """Like `normalise_gate_type`, but looks at the cell's widths."""
    t = cell.type
    if t == "$logic_and":
        # A && B is AND only when both operands are single bits; for words it
        # is AND(OR(A), OR(B)), which is two levels of logic, not one gate.
        widths = [len(cell.connections.get(p, [])) for p in ("A", "B")]
        return "AND" if widths == [1, 1] else "UNKNOWN"
    gate = normalise_gate_type(t)
    if t in REDUCE_TYPE_MAP:
        n_in = sum(len(cell.connections.get(p, [])) for p in cell.input_ports)
        if n_in == 1:
            return _SINGLE_INPUT.get(gate, gate)
    return gate


# --------------------------------------------------------------------------
# Lowering word-level cells to single-bit cells
# --------------------------------------------------------------------------


def _param(cell: Cell, key: str, default: int = 0) -> int:
    raw = cell.parameters.get(key)
    if raw is None:
        return default
    if isinstance(raw, int):
        return raw
    s = str(raw)
    return int(s, 2) if s and set(s) <= {"0", "1"} else default


def _operand_bit(bits: List[Bit], i: int, signed: bool) -> Bit:
    """Bit i of an operand after Yosys's implicit extension to the output width:
    sign extension when the operand is signed, zero extension otherwise."""
    if i < len(bits):
        return bits[i]
    if signed and bits:
        return bits[-1]
    return "0"


def _slice_name(cell: Cell, i: int) -> str:
    return f"{cell.name}[{i}]"


def _split_bitwise(cell: Cell) -> List[Cell]:
    y = cell.connections["Y"]
    pins = [p for p in ("A", "B", "S") if p in cell.connections]
    out: List[Cell] = []
    for i, ybit in enumerate(y):
        conns: Dict[str, List[Bit]] = {}
        for p in pins:
            bits = cell.connections[p]
            if p == "S":
                conns[p] = [bits[0]]
            else:
                conns[p] = [_operand_bit(bits, i, bool(_param(cell, f"{p}_SIGNED")))]
        conns["Y"] = [ybit]
        out.append(Cell(
            name=_slice_name(cell, i), type=cell.type, connections=conns,
            port_directions={p: cell.port_directions.get(p, "input") for p in pins}
            | {"Y": "output"},
            parameters={}, source=cell.name, bit=i,
        ))
    return out


def _split_reduce(cell: Cell) -> List[Cell]:
    """Bit 0 carries the result; any wider output bits are constant 0."""
    y = cell.connections["Y"]
    head = replace(cell, connections={**cell.connections, "Y": [y[0]]},
                   source=cell.name, bit=0)
    out = [head]
    for i, ybit in enumerate(y[1:], start=1):
        out.append(Cell(
            name=_slice_name(cell, i), type="$_BUF_",
            connections={"A": ["0"], "Y": [ybit]},
            port_directions={"A": "input", "Y": "output"},
            parameters={}, source=cell.name, bit=i,
        ))
    return out


def lower_coarse_cells(netlist: Netlist) -> Netlist:
    """Split every multi-bit bitwise/reduce cell into single-bit cells.

    Returns `netlist` itself when there is nothing to split, otherwise a copy
    whose cells are all single-output where their meaning allows it. Each
    slice remembers the original cell (`source`) and its bit (`bit`), so a
    graph node can always be traced back to the exact Yosys object.
    """
    if not any(len(c.connections.get("Y", [])) > 1 and
               (c.type in BITWISE_TYPE_MAP or c.type in REDUCE_TYPE_MAP)
               for c in netlist.cells.values()):
        return netlist
    cells: Dict[str, Cell] = {}
    for name, cell in netlist.cells.items():
        width = len(cell.connections.get("Y", []))
        if width > 1 and cell.type in BITWISE_TYPE_MAP:
            parts = _split_bitwise(cell)
        elif width > 1 and cell.type in REDUCE_TYPE_MAP:
            parts = _split_reduce(cell)
        else:
            parts = [cell]
        for part in parts:
            cells[part.name] = part
    return replace(netlist, cells=cells)


def original_cell_name(cell: Cell) -> str:
    """The Yosys cell this (possibly sliced) cell came from."""
    return cell.source or cell.name
