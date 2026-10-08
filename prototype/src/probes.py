"""Exact per-node labels for probing what the HGAT embeddings can carry.

These are LABEL ORACLES, like `simulate.py`: they exist so a trained probe can
be scored against ground truth. None of them is an input feature, and none of
them is ever fed to the encoder.

    levels(g)              longest path from an input, longest path to an output
    scoap(g)               SCOAP CC0, CC1, CO (Goldstein 1979), exact
    side_inputs(g, fault)  for each node, what propagation of THIS fault needs
                           it to hold: the off-path requirement

Each one needs messages in a known direction, which is the point:

    forward level, CC0/CC1    computed PI -> PO, so they need DRIVE
    reverse level, CO         computed PO -> PI, so they need JUSTIFY
    side inputs               a node is a side input because one of its
                              READERS is on the fault's propagation path, so it
                              needs JUSTIFY (one hop is enough)

GENERIC GATES
=============
SCOAP and the side-input rule are both computed from each cell's truth table,
evaluated with `simulate._eval`, not from per-gate formulas. So they cover every
cell type the graph can hold, and tests/test_probes.py checks them against the
closed-form AND/OR/NAND/NOR/NOT/XOR rules and against hand-computed c17 values.
"""

from __future__ import annotations

import itertools
import math
from functools import lru_cache
from typing import Dict, List, Optional, Tuple

import numpy as np

from .fault import Fault, fault_cone, faulted_edges
from .graph_builder import CONST, GATE, PI, PO, CircuitGraph
from .simulate import _eval

INF = math.inf

# side-input classes
NOT_SIDE, NEEDS_1, NEEDS_0, NO_BLOCKING_VALUE, CONFLICT = 0, 1, 2, 3, 4
SIDE_CLASSES = ("not a side input", "must be 1", "must be 0",
                "no blocking value (XOR-like)", "conflict: 0 and 1")


@lru_cache(maxsize=None)
def _table(gate_type: str, pins: Tuple[str, ...]) -> Dict[Tuple[int, ...], int]:
    """Truth table of one cell, keyed by pin values in `pins` order."""
    return {a: _eval(gate_type, dict(zip(pins, a)))
            for a in itertools.product((0, 1), repeat=len(pins))}


@lru_cache(maxsize=None)
def _prime_cubes(gate_type: str, pins: Tuple[str, ...]) -> Tuple[Tuple[tuple, int], ...]:
    """Prime implicant cubes of one cell, as (cube, output value) pairs.

    A cube fixes some pins (0/1) and leaves the rest free (None). It implies
    value v if every completion of it evaluates to v. Setting a NAND to 1 only
    needs ONE input at 0, so CC1 must be charged for the pins a cube fixes,
    not for every pin: summing over full assignments charges don't-care pins.

    Built bottom-up over the 3^k cubes in order of free pins, so each cube is
    decided from its two children (the free pin set to 0 and to 1).
    """
    k = len(pins)
    table = _table(gate_type, pins)
    val: Dict[tuple, Optional[int]] = {}
    for cube in sorted(itertools.product((0, 1, None), repeat=k), key=lambda c: c.count(None)):
        if None not in cube:
            val[cube] = table[cube]
            continue
        q = cube.index(None)
        lo = val[cube[:q] + (0,) + cube[q + 1:]]
        hi = val[cube[:q] + (1,) + cube[q + 1:]]
        val[cube] = lo if lo is not None and lo == hi else None
    primes = []
    for cube, v in val.items():
        if v is None:
            continue
        if all(val[cube[:q] + (None,) + cube[q + 1:]] is None
               for q in range(k) if cube[q] is not None):
            primes.append((cube, v))
    return tuple(primes)


def _pins(g: CircuitGraph, nid: int) -> Tuple[Tuple[str, ...], Tuple[int, ...]]:
    """(pin names, driver ids) of one cell, in sorted pin order."""
    pairs = sorted((g.edges[e].dst_port, g.edges[e].src) for e in g.fanin[nid])
    return tuple(p for p, _ in pairs), tuple(s for _, s in pairs)


# --------------------------------------------------------------------------
# Levels
# --------------------------------------------------------------------------


def levels(g: CircuitGraph) -> Tuple[np.ndarray, np.ndarray]:
    """(forward, reverse) level per node.

    forward: longest path from a node with no drivers (0 for a PI).
    reverse: longest path to a node with no readers (0 for a PO).
    max(forward) is the depth column of results/iscas85_sweep.md.
    """
    order = g.topo_order()
    fwd = np.zeros(g.num_nodes, dtype=np.int64)
    for n in order:
        for m in g.successors(n):
            fwd[m] = max(fwd[m], fwd[n] + 1)
    rev = np.zeros(g.num_nodes, dtype=np.int64)
    for n in reversed(order):
        for m in g.successors(n):
            rev[n] = max(rev[n], rev[m] + 1)
    return fwd, rev


# --------------------------------------------------------------------------
# SCOAP
# --------------------------------------------------------------------------


def scoap(g: CircuitGraph) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(CC0, CC1, CO) per node. `inf` where a value cannot be set or seen.

    Conventions: a PI costs 1 to set either way. A tied constant costs 0 for
    its own value and inf for the other. A PO node is an observation point,
    not a gate: CC copies its driver, CO(PO) = 0, and observing a net through
    a PO adds nothing. A gate costs

        CC_v(out) = 1 + min over prime implicant cubes c of value v
                        of sum over the pins c fixes of CC_{c_p}(driver of p)

        CO through pin p = CO(out) + 1 + min over FULL assignments of the
                           other pins that make f sensitive to p, of their
                           CC sum

    and a net's CO is the minimum over the pins it drives (per-branch SCOAP:
    a net that feeds two pins of one gate is treated as two branches).

    The asymmetry is the textbook one. Controlling a gate only charges the
    pins that matter (NAND to 1: one input at 0). Observing through a gate
    charges every other input, because each must hold a definite value: for
    XOR that is min(CC0, CC1) of the other pin, not zero. For AND, OR, NAND,
    NOR, NOT, XOR and XNOR this reproduces the closed-form rules exactly.
    """
    n = g.num_nodes
    cc = np.full((n, 2), INF)
    order = g.topo_order()
    for nid in order:
        node = g.nodes[nid]
        if node.kind == PI or node.gate_type == "CONSTX":
            cc[nid] = (1, 1)
        elif node.kind == CONST:
            cc[nid] = (0, INF) if node.gate_type == "CONST0" else (INF, 0)
        elif node.kind == PO:
            cc[nid] = cc[g.predecessors(nid)[0]]
        else:
            pins, src = _pins(g, nid)
            for cube, v in _prime_cubes(node.gate_type, pins):
                cost = 1 + sum(cc[s, b] for s, b in zip(src, cube) if b is not None)
                cc[nid, v] = min(cc[nid, v], cost)

    co = np.full(n, INF)
    for nid in reversed(order):
        node = g.nodes[nid]
        if node.kind == PO:
            co[nid] = 0
            continue
        best = INF
        for e in g.fanout[nid]:
            k = g.edges[e].dst
            reader = g.nodes[k]
            if reader.kind == PO:
                best = min(best, co[k])
                continue
            pins, src = _pins(g, k)
            p = pins.index(g.edges[e].dst_port)
            table = _table(reader.gate_type, pins)
            side = INF
            for a, v in table.items():
                if a[p] != 0:
                    continue
                flipped = a[:p] + (1,) + a[p + 1:]
                if table[flipped] == v:
                    continue                  # f not sensitive to pin p here
                side = min(side, sum(cc[s, b] for q, (s, b) in enumerate(zip(src, a))
                                     if q != p))
            best = min(best, co[k] + 1 + side)
        co[nid] = best
    return cc[:, 0], cc[:, 1], co


# --------------------------------------------------------------------------
# Side inputs of a fault's propagation path
# --------------------------------------------------------------------------


@lru_cache(maxsize=None)
def _blocking_value(gate_type: str, pins: Tuple[str, ...], q: int) -> Optional[int]:
    """The value of pin q that fixes the output alone (its controlling value),
    or None when neither value does (XOR, a MUX data pin)."""
    table = _table(gate_type, pins)
    for v in (0, 1):
        outs = {out for a, out in table.items() if a[q] == v}
        if len(outs) == 1:
            return v
    return None


def side_inputs(g: CircuitGraph, fault: Fault) -> np.ndarray:
    """Per node, what propagating `fault` requires of it, as a SIDE_CLASSES index.

    A node u is a side input of gate k when k is on the propagation path
    (k in FO(s)) but u is not, and the wire u -> k is not itself faulty. To
    let the fault effect through k, u must hold k's NON-controlling value on
    that pin: 1 for AND/NAND, 0 for OR/NOR. XOR has no controlling value, so
    any fixed value passes the effect. Two readers on the path that need
    opposite values make a conflict.

    The faulty gate itself is excluded for a stem fault: there the fault sits
    on k's output, and k's inputs matter for excitation, not propagation.
    """
    cone = fault_cone(g, fault)
    fo = cone.fanout
    bad = faulted_edges(g, fault)
    need: Dict[int, set] = {}
    for k in fo:
        node = g.nodes[k]
        if node.kind != GATE or (k == fault.node and fault.branch_to is None):
            continue
        pins, src = _pins(g, k)
        for e in g.fanin[k]:
            u = g.edges[e].src
            if u in fo or e in bad:
                continue
            v = _blocking_value(node.gate_type, pins, pins.index(g.edges[e].dst_port))
            need.setdefault(u, set()).add(None if v is None else 1 - v)
    out = np.full(g.num_nodes, NOT_SIDE, dtype=np.int64)
    for u, vals in need.items():
        fixed = vals - {None}
        if fixed == {0, 1}:
            out[u] = CONFLICT
        elif fixed == {1}:
            out[u] = NEEDS_1
        elif fixed == {0}:
            out[u] = NEEDS_0
        else:
            out[u] = NO_BLOCKING_VALUE
    return out


def side_input_counts(labels: np.ndarray) -> List[int]:
    return [int((labels == c).sum()) for c in range(len(SIDE_CLASSES))]


# --------------------------------------------------------------------------
# Where a node sits relative to the fault, and how far away (Stage 3.5)
# --------------------------------------------------------------------------
#
# These are the labels for the no-cone-flags ablation. With the cone columns
# removed from x, the only fault-dependent input is the site's own three bits,
# so cone membership has to be recovered by message passing. `hops` below is
# the least number of propagation steps after which that is even possible.

OUTSIDE, IN_FI, IN_FO, SITE = 0, 1, 2, 3
CONE_CLASSES = ("outside both cones", "fan-in cone FI(s)", "fan-out cone FO(s)",
                "fault site")


def _bfs(start: int, step) -> Dict[int, int]:
    dist, frontier = {start: 0}, [start]
    while frontier:
        nxt = []
        for n in frontier:
            for m in step(n):
                if m not in dist:
                    dist[m] = dist[n] + 1
                    nxt.append(m)
        frontier = nxt
    return dist


def fo_hops(g: CircuitGraph, fault: Fault) -> Dict[int, int]:
    """Least number of DRIVE edges from the faulty wire's driver to each node
    of FO(s). A branch fault starts one edge further on, at `branch_to`."""
    if fault.branch_to is None:
        return _bfs(fault.node, g.successors)
    return {n: d + 1 for n, d in _bfs(fault.branch_to, g.successors).items()}


def cone_labels(g: CircuitGraph, fault: Fault) -> Tuple[np.ndarray, np.ndarray]:
    """(class, hops) per node. class is a CONE_CLASSES index.

    hops is the least number of edges between the site and the node in the
    direction that defines its class: along DRIVE (site -> node) for FO(s),
    along JUSTIFY (node -> site, i.e. site -> node backwards) for FI(s), 0 for
    the site and inf outside. FI(s) and FO(s) share only the site of a stem
    fault (anything else in both would close a cycle), so the classes are
    disjoint. For a branch fault the driver is in FI(s) only, and is the site.
    """
    cone = fault_cone(g, fault)
    cls = np.full(g.num_nodes, OUTSIDE, dtype=np.int64)
    hops = np.full(g.num_nodes, INF)
    back = _bfs(fault.node, g.predecessors)
    for n in cone.fanin:
        cls[n], hops[n] = IN_FI, back[n]
    for n, d in fo_hops(g, fault).items():
        cls[n], hops[n] = IN_FO, d
    cls[fault.node], hops[fault.node] = SITE, 0
    return cls, hops


def side_input_hops(g: CircuitGraph, fault: Fault) -> np.ndarray:
    """Per node, the least number of steps before it can learn it is a side
    input: (DRIVE hops from the site to a reader k on the path) + 1 JUSTIFY
    hop from k back to it. inf for nodes `side_inputs` marks NOT_SIDE.

    Uses the same rule as `side_inputs`, so the two always agree on which
    nodes are side inputs (tested).
    """
    fo = fault_cone(g, fault).fanout
    bad = faulted_edges(g, fault)
    d_fo = fo_hops(g, fault)
    out = np.full(g.num_nodes, INF)
    for k in fo:
        node = g.nodes[k]
        if node.kind != GATE or (k == fault.node and fault.branch_to is None):
            continue
        for e in g.fanin[k]:
            u = g.edges[e].src
            if u in fo or e in bad:
                continue
            out[u] = min(out[u], d_fo[k] + 1)
    return out
