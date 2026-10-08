"""PODEM, the classical test generator. In Stage 4 it is the TEACHER.

It never runs inside the neural policy. It runs once, offline, to produce a
detecting vector for each (circuit, fault) training example, and every vector
it produces is re-checked by the Stage 2 simulator (`simulate.detects`) before
anyone trains on it.

VALUES
======
Every node carries a pair (good, faulty), each 0, 1 or X. That pair is the
five-valued D-calculus without naming it: (1, 0) is D, (0, 1) is D', equal
binary values are plain 0 / 1, anything with an X is still open. The fault is
injected exactly as `simulate.simulate` injects it: on the poisoned EDGES
(`fault.faulted_edges`), whose destination pin reads the stuck value in the
faulty circuit. The site node's own value is untouched, so the fault is
excited when the site's good value is the opposite of the stuck value.

THE SEARCH
==========
Decisions are made only on primary inputs (that is what makes it PODEM rather
than the D-algorithm). One iteration:

  1. some PO has good != faulty, both binary         -> detected, stop
  2. site's good value == stuck value                -> conflict, backtrack
  3. site's good value is X                          -> objective: excite it
  4. otherwise the D-frontier (gates with an X output and an error on an
     input) filtered by an X-path to some PO; empty   -> conflict, backtrack
     else take the frontier gate closest to a PO and ask for an input value
     that does not block the error
  5. backtrace the objective to an unassigned PI, assign, imply

Backtracking flips the last unflipped decision. The search is exhaustive over
PI assignments with two sound pruning rules (2 and 4), so it answers
"redundant" only when no vector detects the fault, and "aborted" only when it
ran out of backtracks. The heuristics (which frontier gate, which input,
easiest / hardest by logic level) change how fast it finds a vector, never
whether its answer is right.

THE CUBE
========
When PODEM stops, PIs it never assigned are still X, and the three-valued
simulation proved detection with them at X. So EVERY completion of the
assigned bits detects the fault: the result is a test cube, not one vector.
`to_vector` fills the don't-cares with a fixed value, and the dataset checks
both the 0-fill and the 1-fill against the two-valued simulator.
"""

from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .fault import Fault, faulted_edges
from .graph_builder import PI, CircuitGraph
from .simulate import _eval

X = 2
INVERTING = {"NAND", "NOR", "NOT", "XNOR", "NMUX"}


def _inv(v: int) -> int:
    return v if v == X else 1 - v


def eval3(gate_type: str, vals: Sequence[int], ports: Sequence[str]) -> int:
    """Three-valued evaluation. `vals` are the input values in sorted-port
    order (`ports`), the order `simulate._eval` reads them in."""
    t = gate_type
    if t == "CONST0":
        return 0
    if t == "CONST1":
        return 1
    if t == "CONSTX":
        return X
    if t in ("BUF", "PO"):
        return vals[0]
    if t == "NOT":
        return _inv(vals[0])
    if t in ("AND", "NAND"):
        r = 0 if 0 in vals else (X if X in vals else 1)
        return r if t == "AND" else _inv(r)
    if t in ("OR", "NOR"):
        r = 1 if 1 in vals else (X if X in vals else 0)
        return r if t == "OR" else _inv(r)
    if t in ("XOR", "XNOR"):
        if X in vals:
            return X
        p = 0
        for v in vals:
            p ^= v
        return p if t == "XOR" else 1 - p
    # Any other cell: run the two-valued rule over every completion of the
    # unknown pins. Exact (no X pessimism), and cells have at most four pins.
    pins = dict(zip(ports, vals))
    unknown = [k for k, v in pins.items() if v == X]
    if not unknown:
        return _eval(t, pins)
    seen = set()
    for bits in itertools.product((0, 1), repeat=len(unknown)):
        p = dict(pins)
        p.update(zip(unknown, bits))
        seen.add(_eval(t, p))
        if len(seen) > 1:
            return X
    return seen.pop()


@dataclass
class PodemResult:
    status: str                                   # detected | redundant | aborted
    cube: Dict[str, int] = field(default_factory=dict)   # assigned PIs only
    decisions: int = 0
    backtracks: int = 0

    @property
    def detected(self) -> bool:
        return self.status == "detected"


class Podem:
    """PODEM over one CircuitGraph. Build once per circuit, call `run` per fault."""

    def __init__(self, g: CircuitGraph):
        self.g = g
        n = g.num_nodes
        self.order = g.topo_order()
        self.rank = [0] * n
        for i, nid in enumerate(self.order):
            self.rank[nid] = i
        self.types = [nd.gate_type for nd in g.nodes]
        self.is_pi = [nd.kind == PI for nd in g.nodes]
        # fan-in as (edge id, source, port), sorted by port like _eval does
        self.fanin: List[List[Tuple[int, int, str]]] = []
        for nid in range(n):
            pins = sorted(((g.edges[e].dst_port, e, g.edges[e].src) for e in g.fanin[nid]))
            self.fanin.append([(e, s, p) for p, e, s in pins])
        self.ports = [[p for _, _, p in f] for f in self.fanin]
        self.readers = [sorted(set(g.successors(nid))) for nid in range(n)]
        self.pos = list(g.pos)
        self.po_set = set(g.pos)
        # logic level from the inputs (controllability proxy) and to the outputs
        self.level = [0] * n
        for nid in self.order:
            for _, s, _ in self.fanin[nid]:
                self.level[nid] = max(self.level[nid], self.level[s] + 1)
        big = 10 ** 9
        self.olevel = [0 if nid in self.po_set else big for nid in range(n)]
        for nid in reversed(self.order):
            for r in self.readers[nid]:
                self.olevel[nid] = min(self.olevel[nid], self.olevel[r] + 1)

    # -- simulation --------------------------------------------------------
    def _eval_node(self, nid: int) -> Tuple[int, int]:
        good, bad, bad_edges, stuck = self._good, self._bad, self._bad_edges, self._stuck
        gv, bv = [], []
        for e, s, _ in self.fanin[nid]:
            gv.append(good[s])
            bv.append(stuck if e in bad_edges else bad[s])
        t, ports = self.types[nid], self.ports[nid]
        return eval3(t, gv, ports), eval3(t, bv, ports)

    def _pin(self, e: int, s: int) -> Tuple[int, int]:
        return self._good[s], (self._stuck if e in self._bad_edges else self._bad[s])

    def _assign(self, pi: int, v: int) -> None:
        good, bad, trail, rank = self._good, self._bad, self._trail, self.rank
        trail.append((pi, good[pi], bad[pi]))
        good[pi] = bad[pi] = v
        heap = [(rank[r], r) for r in self.readers[pi]]
        heapq.heapify(heap)
        queued = {r for _, r in heap}
        while heap:
            _, nid = heapq.heappop(heap)
            queued.discard(nid)
            gv, bv = self._eval_node(nid)
            if gv != good[nid] or bv != bad[nid]:
                trail.append((nid, good[nid], bad[nid]))
                good[nid], bad[nid] = gv, bv
                for r in self.readers[nid]:
                    if r not in queued:
                        queued.add(r)
                        heapq.heappush(heap, (rank[r], r))

    def _undo(self, mark: int) -> None:
        good, bad, trail = self._good, self._bad, self._trail
        while len(trail) > mark:
            nid, gv, bv = trail.pop()
            good[nid], bad[nid] = gv, bv

    def _detected(self) -> bool:
        good, bad = self._good, self._bad
        return any(good[o] != X and bad[o] != X and good[o] != bad[o] for o in self.pos)

    # -- objectives ----------------------------------------------------------
    def _d_frontier(self) -> List[int]:
        good, bad = self._good, self._bad
        out = []
        for nid in self._region:
            if good[nid] != X and bad[nid] != X:
                continue
            for e, s, _ in self.fanin[nid]:
                gv, bv = self._pin(e, s)
                if gv != X and bv != X and gv != bv:
                    out.append(nid)
                    break
        return out

    def _x_path(self, start: int, memo: Dict[int, bool]) -> bool:
        """Is there a path start -> PO through nodes still X in either circuit?"""
        good, bad = self._good, self._bad
        stack, seen = [start], {start}
        while stack:
            nid = stack.pop()
            if nid in memo and memo[nid]:
                return True
            if nid in self.po_set:
                memo[start] = True
                return True
            for r in self.readers[nid]:
                if r not in seen and (good[r] == X or bad[r] == X):
                    seen.add(r)
                    stack.append(r)
        memo[start] = False
        return False

    def _objective(self) -> Optional[Tuple[int, int]]:
        site, stuck, good = self._site, self._stuck, self._good
        if good[site] == stuck:
            return None
        if good[site] == X:
            return site, 1 - stuck
        memo: Dict[int, bool] = {}
        frontier = [n for n in self._d_frontier() if self._x_path(n, memo)]
        if not frontier:
            return None
        gate = min(frontier, key=lambda n: (self.olevel[n], self.rank[n]))
        return self._sensitise(gate)

    def _sensitise(self, gate: int) -> Tuple[int, int]:
        """An (input node, value) that keeps the error alive through `gate`."""
        t, ports = self.types[gate], self.ports[gate]
        pins = [self._pin(e, s) for e, s, _ in self.fanin[gate]]
        cands = [k for k, (gv, _) in enumerate(pins) if gv == X] or \
                [k for k, (_, bv) in enumerate(pins) if bv == X]
        fallback = None
        for k in sorted(cands, key=lambda k: self.level[self.fanin[gate][k][1]]):
            for v in (1, 0) if t in ("AND", "NAND") else (0, 1):
                gv = [p[0] for p in pins]
                bv = [p[1] for p in pins]
                gv[k] = v
                if bv[k] == X:
                    bv[k] = v
                og, ob = eval3(t, gv, ports), eval3(t, bv, ports)
                if og != X and ob != X and og != ob:
                    return self.fanin[gate][k][1], v       # error passes now
                if not (og != X and og == ob) and fallback is None:
                    fallback = (self.fanin[gate][k][1], v)  # does not block
        if fallback is not None:
            return fallback
        k = cands[0]
        return self.fanin[gate][k][1], 0

    def _backtrace(self, nid: int, v: int) -> Tuple[int, int]:
        good, bad = self._good, self._bad
        while not self.is_pi[nid]:
            t = self.types[nid]
            fan = self.fanin[nid]
            xs = [(s, k) for k, (e, s, _) in enumerate(fan) if good[s] == X]
            if not xs:
                xs = [(s, k) for k, (e, s, _) in enumerate(fan)
                      if e not in self._bad_edges and bad[s] == X]
            if not xs:
                raise RuntimeError(f"backtrace stuck at {self.g.nodes[nid].name}: no X input")
            easiest = min(xs, key=lambda sk: self.level[sk[0]])
            hardest = max(xs, key=lambda sk: self.level[sk[0]])
            w = v ^ 1 if t in INVERTING else v
            if t in ("BUF", "PO", "NOT"):
                nid, v = xs[0][0], w
            elif t in ("AND", "NAND"):
                nid, v = (hardest[0], 1) if w == 1 else (easiest[0], 0)
            elif t in ("OR", "NOR"):
                nid, v = (hardest[0], 0) if w == 0 else (easiest[0], 1)
            elif t in ("XOR", "XNOR"):
                p = 0
                for e, s, _ in fan:
                    if good[s] != X:
                        p ^= good[s]
                nid, v = easiest[0], w ^ p
            else:
                nid, v = self._generic_step(nid, v, xs)
        return nid, v

    def _generic_step(self, nid: int, v: int, xs) -> Tuple[int, int]:
        t, ports = self.types[nid], self.ports[nid]
        base = [self._good[s] for _, s, _ in self.fanin[nid]]
        best = None
        for s, k in sorted(xs, key=lambda sk: self.level[sk[0]]):
            for val in (v, 1 - v):
                trial = list(base)
                trial[k] = val
                r = eval3(t, trial, ports)
                if r == v:
                    return s, val
                if r == X and best is None:
                    best = (s, val)
        return best if best is not None else (xs[0][0], v)

    # -- the search ----------------------------------------------------------
    def run(self, fault: Fault, backtrack_limit: int = 1000) -> PodemResult:
        g = self.g
        fault.validate(g)
        n = g.num_nodes
        self._good = [X] * n
        self._bad = [X] * n
        self._bad_edges = faulted_edges(g, fault)
        self._stuck = int(fault.stuck_at)
        self._site = fault.node
        self._trail: List[Tuple[int, int, int]] = []
        heads = sorted({g.edges[e].dst for e in self._bad_edges})
        region = g.fanout_cone(heads, inclusive=True) if heads else set()
        self._region = sorted(region, key=lambda r: self.rank[r])
        for nid in self.order:                       # constants and their cones
            if not self.is_pi[nid]:
                self._good[nid], self._bad[nid] = self._eval_node(nid)

        stack: List[List[int]] = []                  # [pi, value, flipped, trail mark]
        decisions = backtracks = 0
        while True:
            if self._detected():
                cube = {g.nodes[p].name: v for p, v, _, _ in stack}
                return PodemResult("detected", cube, decisions, backtracks)
            obj = self._objective()
            if obj is not None:
                pi, val = self._backtrace(*obj)
                stack.append([pi, val, 0, len(self._trail)])
                self._assign(pi, val)
                decisions += 1
                continue
            while stack:
                pi, val, flipped, mark = stack[-1]
                self._undo(mark)
                if not flipped:
                    backtracks += 1
                    if backtracks > backtrack_limit:
                        return PodemResult("aborted", {}, decisions, backtracks)
                    stack[-1] = [pi, 1 - val, 1, mark]
                    self._assign(pi, 1 - val)
                    break
                stack.pop()
            else:
                return PodemResult("redundant", {}, decisions, backtracks)


def pi_order(g: CircuitGraph) -> List[int]:
    """THE primary-input order of Stage 4: ascending node id, which is the row
    order of the PI nodes in the Stage 2 HeteroData (`data['node'].is_pi`)."""
    return sorted(g.pis)


def to_vector(g: CircuitGraph, cube: Dict[str, int], fill: int = 0) -> List[int]:
    """Cube -> one bit per PI in `pi_order`, don't-cares set to `fill`."""
    return [int(cube.get(g.nodes[p].name, fill)) for p in pi_order(g)]


def to_pattern(g: CircuitGraph, vector: Sequence[int]) -> Dict[str, int]:
    """PI-ordered bits -> the {pi name: bit} pattern the simulator takes."""
    order = pi_order(g)
    if len(vector) != len(order):
        raise ValueError(f"{g.name} has {len(order)} PIs, vector has {len(vector)} bits")
    return {g.nodes[p].name: int(b) for p, b in zip(order, vector)}
