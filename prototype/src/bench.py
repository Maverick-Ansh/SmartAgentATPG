"""ISCAS `.bench` netlists: read, convert to Verilog, evaluate.

Two jobs, and they must stay independent of each other's consumer:

  * `bench_to_verilog` feeds the real pipeline. A `.bench` file goes to Yosys
    as ordinary Verilog gate primitives, exactly like any other user design.
  * `eval_bench_words` is an ORACLE. It evaluates the `.bench` file directly,
    gate by gate, with no Yosys, no Netlist, no CircuitGraph. Comparing it to
    the graph simulator at every named net is how the sweep proves the graph
    is wired right on circuits far too large to check by hand.

Net names in ISCAS-85 are bare integers; Verilog needs identifiers, so every
net gets a prefix (`G` by default, matching circuits/c17.v).
"""

from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple, Union

BENCH_GATES = {
    "AND": "and", "NAND": "nand", "OR": "or", "NOR": "nor",
    "XOR": "xor", "XNOR": "xnor", "NOT": "not", "BUFF": "buf", "BUF": "buf",
}

_INPUT = re.compile(r"^INPUT\((.+)\)$")
_OUTPUT = re.compile(r"^OUTPUT\((.+)\)$")
_GATE = re.compile(r"^(\S+)\s*=\s*(\w+)\((.*)\)$")


@dataclass
class Bench:
    name: str
    inputs: List[str] = field(default_factory=list)
    outputs: List[str] = field(default_factory=list)
    gates: Dict[str, Tuple[str, List[str]]] = field(default_factory=dict)

    def topo_gates(self) -> List[str]:
        """Gate output nets in evaluation order (the file need not be sorted)."""
        indeg = {o: sum(1 for i in ins if i in self.gates)
                 for o, (_, ins) in self.gates.items()}
        readers: Dict[str, List[str]] = {}
        for o, (_, ins) in self.gates.items():
            for i in ins:
                readers.setdefault(i, []).append(o)
        ready = deque(sorted(o for o, d in indeg.items() if d == 0))
        order = []
        while ready:
            o = ready.popleft()
            order.append(o)
            for r in readers.get(o, []):
                indeg[r] -= 1
                if indeg[r] == 0:
                    ready.append(r)
        if len(order) != len(self.gates):
            raise ValueError(f"{self.name}: combinational loop in the .bench file")
        return order


def parse_bench(path: Union[str, Path]) -> Bench:
    path = Path(path)
    b = Bench(path.stem)
    for raw in path.read_text().splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if m := _INPUT.match(line):
            b.inputs.append(m.group(1).strip())
        elif m := _OUTPUT.match(line):
            b.outputs.append(m.group(1).strip())
        elif m := _GATE.match(line):
            out, gtype, args = m.group(1), m.group(2).upper(), m.group(3)
            if gtype not in BENCH_GATES:
                raise ValueError(f"{path.name}: unsupported gate {gtype!r} in {raw!r}")
            if out in b.gates:
                raise ValueError(f"{path.name}: net {out!r} driven twice")
            b.gates[out] = (gtype, [a.strip() for a in args.split(",")])
        else:
            raise ValueError(f"{path.name}: cannot parse {raw!r}")
    return b


def _ident(prefix: str, net: str) -> str:
    name = f"{prefix}{net}"
    return name if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_$]*", name) else f"\\{name} "


def bench_to_verilog(b: Bench, prefix: str = "G") -> Tuple[str, Dict[str, str]]:
    """Return (verilog source, {output port name: bench net}).

    A net listed as both INPUT and OUTPUT (c2670, c7552 do this) cannot be one
    Verilog port with two directions, so its output port is renamed `<net>_po`
    and assigned from the input.
    """
    po_map: Dict[str, str] = {}
    out_ports = []
    assigns = []
    ins = set(b.inputs)
    for o in b.outputs:
        port = f"{prefix}{o}_po" if o in ins else f"{prefix}{o}"
        if o in ins:
            assigns.append(f"    assign {_ident('', port)} = {_ident(prefix, o)};")
        po_map[port] = o
        out_ports.append(port)

    lines = [f"// generated from {b.name}.bench by src/bench.py -- do not edit",
             f"module {b.name} ("]
    decl = [f"    input  wire {_ident(prefix, i)}" for i in b.inputs]
    decl += [f"    output wire {_ident('', p)}" for p in out_ports]
    lines.append(",\n".join(decl))
    lines.append(");")
    internal = [o for o in b.gates if o not in set(b.outputs)]
    for o in internal:
        lines.append(f"    wire {_ident(prefix, o)};")
    lines += assigns
    for o, (gtype, args) in b.gates.items():
        pins = ", ".join([_ident(prefix, o)] + [_ident(prefix, a) for a in args])
        lines.append(f"    {BENCH_GATES[gtype]} g{o} ({pins});")
    lines.append("endmodule")
    return "\n".join(lines) + "\n", po_map


def eval_bench_words(b: Bench, pi_words: Dict[str, int], width: int) -> Dict[str, int]:
    """Bit-parallel evaluation of the .bench file itself: bit k of every value
    is the net's value under pattern k. Keys are bench net names."""
    mask = (1 << width) - 1
    v: Dict[str, int] = {i: pi_words[i] & mask for i in b.inputs}
    for o in b.topo_gates():
        gtype, args = b.gates[o]
        xs = [v[a] for a in args]
        if gtype in ("AND", "NAND"):
            r = mask
            for x in xs:
                r &= x
        elif gtype in ("OR", "NOR"):
            r = 0
            for x in xs:
                r |= x
        elif gtype in ("XOR", "XNOR"):
            r = 0
            for x in xs:
                r ^= x
        else:                                   # NOT, BUFF
            r = xs[0]
        if gtype in ("NAND", "NOR", "XNOR", "NOT"):
            r = ~r & mask
        v[o] = r
    return v
