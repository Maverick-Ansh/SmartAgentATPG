"""Stage 7: exact cell-vocabulary rewrites of a Yosys JSON netlist, and the fault map
between the two representations.

Stage 6.5 found CA losing 13.2 points when the held-out circuits are re-synthesized
by `abc -g AND,OR,NAND,NOR,XOR,XNOR` ("gates"), and noted that no training netlist
contains a NAND or NOR cell (techmap writes NAND as AND + NOT). But the gates flow
also restructures the logic, so the drop could come from either. These rewrites
change ONLY the cell vocabulary and keep every other part of the netlist:

  merge_inverters   AND -> NOT  becomes one NAND   (also OR -> NOT = NOR, XOR -> NOT = XNOR)
                    when the inner net has exactly one reader (that NOT) and is not a
                    port. Applied to a techmap netlist it gives the "native" netlist:
                    the same structure with NAND / NOR cells, as a cell library has them.
  split_inverting   NAND -> AND + NOT  (NOR -> OR + NOT, XNOR -> XOR + NOT): the
                    inverse. Applied to a gates netlist it gives "gates-dec": abc's
                    restructured logic in the AND/OR/NOT vocabulary training has seen.

Both return the new JSON document and `inner_of`: for every rewritten cell, its
output bit (which keeps its bit id, so its net name and every reader survive)
-> the bit of the inner net that exists only on the split side.

THE FAULT MAP IS EXACT, NOT APPROXIMATE
=======================================
Let M be the merged netlist (NAND cells) and S the split one (AND + NOT). Every
net of M exists in S with the same bit id; S has one extra net per rewritten
cell, the inner net i between the AND and the NOT, read only by the NOT.

  M -> S  a stem fault on net w maps to the stem fault on w. A branch fault
          u -> r maps to u -> r', where r' is the cell of S that reads u on r's
          behalf: r itself, or, if r was rewritten, its AND (the NOT reads only i).
          The faulty circuits are identical, gate for gate.
  S -> M  the same, plus the faults S has and M lacks: inner net i stuck-at v.
          i feeds only the NOT, so i stuck-at v forces the NOT's output to not-v,
          which is exactly the stem fault "w stuck-at (1 - v)" of M. That is an
          equivalent fault (identical faulty function), so it is mapped to it,
          with the polarity flipped. There is no branch fault on i (one reader).

`map_fault` implements both directions. Nothing is taken on trust: callers check
every mapped pair by simulation (`check_mapping`: the detection signature over
random vectors must be identical) and that the two netlists compute the same
function at every primary output (`check_equivalent`).
"""

from __future__ import annotations

import copy
import json
import random
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

from .fault import Fault, StuckAt
from .graph_builder import PO, CircuitGraph
from .podem import pi_order
from .simulate import simulate_words

MERGE = {"$_AND_": "$_NAND_", "$_OR_": "$_NOR_", "$_XOR_": "$_XNOR_"}
SPLIT = {v: k for k, v in MERGE.items()}
TWO_IN = {"A": "input", "B": "input", "Y": "output"}
ONE_IN = {"A": "input", "Y": "output"}


def _top(doc: dict) -> Tuple[str, dict]:
    mods = doc["modules"]
    tops = [n for n, m in mods.items() if str(m.get("attributes", {}).get("top", "0")).lstrip("0") == "1"]
    name = tops[0] if len(tops) == 1 else next(iter(mods))
    return name, mods[name]


def _port_bits(mod: dict) -> set:
    return {b for p in mod.get("ports", {}).values() for b in p["bits"] if isinstance(b, int)}


def _readers(mod: dict) -> Dict[int, int]:
    """bit -> number of cell input pins plus output-port bits that read it."""
    n: Dict[int, int] = {}
    for c in mod["cells"].values():
        dirs = c.get("port_directions") or {}
        for p, bits in c["connections"].items():
            if dirs.get(p, "input" if p != "Y" else "output") == "input":
                for b in bits:
                    if isinstance(b, int):
                        n[b] = n.get(b, 0) + 1
    for p in mod.get("ports", {}).values():
        if p["direction"] == "output":
            for b in p["bits"]:
                if isinstance(b, int):
                    n[b] = n.get(b, 0) + 1
    return n


def merge_inverters(doc: dict, kinds: Iterable[str] = ("$_AND_", "$_OR_", "$_XOR_")) -> Tuple[dict, Dict[int, int]]:
    """AND/OR/XOR whose only reader is a NOT -> one NAND/NOR/XNOR cell."""
    doc = copy.deepcopy(doc)
    _, mod = _top(doc)
    cells = mod["cells"]
    kinds = set(kinds)
    driver = {}
    for name, c in cells.items():
        if c["type"] in MERGE or c["type"] == "$_NOT_":
            (y,) = c["connections"]["Y"]
            driver[y] = name
    readers, ports = _readers(mod), _port_bits(mod)
    inner_of: Dict[int, int] = {}
    for name in sorted(n for n, c in cells.items() if c["type"] == "$_NOT_"):
        c = cells.get(name)
        if c is None:
            continue
        (a,) = c["connections"]["A"]
        if not isinstance(a, int) or a in ports or readers.get(a) != 1:
            continue
        d = driver.get(a)
        if d is None or d not in cells or cells[d]["type"] not in kinds:
            continue
        inner = cells.pop(d)
        cells.pop(name)
        (y,) = c["connections"]["Y"]
        cells[f"{name}$merged"] = dict(
            hide_name=1, type=MERGE[inner["type"]], parameters={}, attributes={},
            port_directions=dict(TWO_IN),
            connections=dict(A=list(inner["connections"]["A"]), B=list(inner["connections"]["B"]),
                             Y=[y]))
        inner_of[y] = a
    gone = set(inner_of.values())
    mod["netnames"] = {k: v for k, v in mod.get("netnames", {}).items()
                       if not (v["bits"] and all(b in gone for b in v["bits"]))}
    return doc, inner_of


def split_inverting(doc: dict, kinds: Iterable[str] = ("$_NAND_", "$_NOR_", "$_XNOR_")) -> Tuple[dict, Dict[int, int]]:
    """NAND/NOR/XNOR -> AND/OR/XOR + NOT, with a fresh inner net."""
    doc = copy.deepcopy(doc)
    _, mod = _top(doc)
    cells = mod["cells"]
    kinds = set(kinds)
    used = [b for c in cells.values() for bits in c["connections"].values() for b in bits
            if isinstance(b, int)]
    used += list(_port_bits(mod))
    used += [b for v in mod.get("netnames", {}).values() for b in v["bits"] if isinstance(b, int)]
    nxt = max(used, default=1) + 1
    inner_of: Dict[int, int] = {}
    for name in sorted(n for n, c in cells.items() if c["type"] in kinds):
        c = cells.pop(name)
        (y,) = c["connections"]["Y"]
        i = nxt
        nxt += 1
        cells[f"{name}$core"] = dict(hide_name=1, type=SPLIT[c["type"]], parameters={}, attributes={},
                                     port_directions=dict(TWO_IN),
                                     connections=dict(A=list(c["connections"]["A"]),
                                                      B=list(c["connections"]["B"]), Y=[i]))
        cells[f"{name}$inv"] = dict(hide_name=1, type="$_NOT_", parameters={}, attributes={},
                                    port_directions=dict(ONE_IN), connections=dict(A=[i], Y=[y]))
        inner_of[y] = i
    return doc, inner_of


def rewrite_file(src: Union[str, Path], dst: Union[str, Path], how: str) -> Dict[int, int]:
    """how = 'merge' | 'split'. Writes dst (JSON) and returns inner_of."""
    doc = json.loads(Path(src).read_text(encoding="utf-8"))
    new, inner = (merge_inverters if how == "merge" else split_inverting)(doc)
    Path(dst).write_text(json.dumps(new), encoding="utf-8")
    return inner


# --------------------------------------------------------------------------
# the fault map
# --------------------------------------------------------------------------


class FaultMap:
    """Faults of the merged graph M <-> faults of the split graph S (see module doc)."""

    def __init__(self, merged: CircuitGraph, split: CircuitGraph, inner_of: Dict[int, int]):
        self.m, self.s, self.inner_of = merged, split, dict(inner_of)
        self.outer_of = {i: w for w, i in self.inner_of.items()}
        self.by_bit = {}
        for g in (merged, split):
            d = {}
            for n in g.nodes:
                if n.kind != PO and n.out_bit is not None:
                    d[n.out_bit] = n.id
            self.by_bit[id(g)] = d
        self.po = {id(g): {g.nodes[o].name: o for o in g.pos} for g in (merged, split)}
        for g in (merged, split):
            if len(self.po[id(g)]) != len(g.pos):
                raise AssertionError(f"{g.name}: duplicate PO names")

    def _node(self, src: CircuitGraph, dst: CircuitGraph, nid: int, reader: bool) -> Optional[int]:
        n = src.nodes[nid]
        if n.kind == PO:
            return self.po[id(dst)].get(n.name)
        b = n.out_bit
        if reader and dst is self.s and b in self.inner_of:
            b = self.inner_of[b]                 # S reads u through the rewritten cell's core
        return self.by_bit[id(dst)].get(b)

    def to_split(self, f: Fault) -> Fault:
        u = self._node(self.m, self.s, f.node, reader=False)
        r = None if f.branch_to is None else self._node(self.m, self.s, f.branch_to, reader=True)
        if u is None or (f.branch_to is not None and r is None):
            raise KeyError(f"{f} has no counterpart in {self.s.name}")
        return Fault(u, f.stuck_at, r)

    def to_merged(self, f: Fault) -> Fault:
        n = self.s.nodes[f.node]
        if n.kind != PO and n.out_bit in self.outer_of:      # the inner net: equivalent stem fault
            if f.branch_to is not None:
                raise KeyError("the inner net has one reader and no branch faults")
            w = self.by_bit[id(self.m)][self.outer_of[n.out_bit]]
            return Fault(w, StuckAt(1 - int(f.stuck_at)), None)
        u = self.by_bit[id(self.m)].get(n.out_bit) if n.kind != PO else None
        r = None
        if f.branch_to is not None:
            rn = self.s.nodes[f.branch_to]
            if rn.kind == PO:
                r = self.po[id(self.m)].get(rn.name)
            elif rn.out_bit in self.outer_of:                 # S's core cell reads u for M's rewritten cell
                r = self.by_bit[id(self.m)].get(self.outer_of[rn.out_bit])
            else:
                r = self.by_bit[id(self.m)].get(rn.out_bit)
        if u is None or (f.branch_to is not None and r is None):
            raise KeyError(f"{f} has no counterpart in {self.m.name}")
        return Fault(u, f.stuck_at, r)


def _signatures(g: CircuitGraph, faults: Sequence[Fault], words: Dict[str, int], width: int) -> List[int]:
    order = g.topo_order()
    good = simulate_words(g, words, width, order=order)
    out = []
    for f in faults:
        bad = simulate_words(g, words, width, fault=f, order=order)
        d = 0
        for o in g.pos:
            d |= good[o] ^ bad[o]
        out.append(d)
    return out


def check_equivalent(a: CircuitGraph, b: CircuitGraph, width: int = 4096, seed: int = 0) -> int:
    """Number of primary outputs (matched by name) whose value differs on `width`
    random patterns; PI order must name the same inputs. 0 means equivalent on them."""
    pa = [a.nodes[p].name for p in pi_order(a)]
    pb = [b.nodes[p].name for p in pi_order(b)]
    if pa != pb:
        raise AssertionError(f"{a.name}: PI order differs between representations")
    rng = random.Random(seed)
    words = {n: rng.getrandbits(width) for n in pa}
    va, vb = simulate_words(a, words, width), simulate_words(b, words, width)
    names_b = {b.nodes[o].name: o for o in b.pos}
    if sorted(names_b) != sorted(a.nodes[o].name for o in a.pos):
        raise AssertionError(f"{a.name}: primary outputs differ by name")
    return sum(va[o] != vb[names_b[a.nodes[o].name]] for o in a.pos)


def check_mapping(ga: CircuitGraph, fa: Sequence[Fault], gb: CircuitGraph, fb: Sequence[Fault],
                  width: int = 2048, seed: int = 0) -> int:
    """Mismatching detection signatures between index-aligned fault lists."""
    rng = random.Random(seed)
    words = {ga.nodes[p].name: rng.getrandbits(width) for p in pi_order(ga)}
    sa, sb = _signatures(ga, fa, words, width), _signatures(gb, fb, words, width)
    return sum(x != y for x, y in zip(sa, sb))
