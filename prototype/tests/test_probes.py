"""The probe label oracles: levels, SCOAP, side inputs.

A probe scored against wrong labels measures nothing, so each oracle is held
against hand-computed c17 values and against an independent closed-form
implementation on real ISCAS-85 netlists.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from src.bench import bench_to_verilog, parse_bench
from src.fault import Fault, enumerate_faults, fault_cone, faulted_edges
from src.graph_builder import build_graph
from src.probes import (
    NEEDS_0,
    NEEDS_1,
    NO_BLOCKING_VALUE,
    NOT_SIDE,
    levels,
    scoap,
    side_inputs,
)
from src.yosys_parser import load_netlist, synthesize

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def iscas(tmp_path_factory):
    out = tmp_path_factory.mktemp("probe_iscas")
    cache = {}

    def _get(circuit, flow):
        if (circuit, flow) not in cache:
            src, _ = bench_to_verilog(parse_bench(ROOT / "circuits" / "iscas85" / f"{circuit}.bench"))
            v = out / f"{circuit}.v"
            v.write_text(src)
            path = synthesize(v, out / f"{circuit}_{flow}.json", flow=flow)
            cache[(circuit, flow)] = build_graph(load_netlist(path), flow)
        return cache[(circuit, flow)]

    return _get


def _by_name(g, arr):
    return {g.nodes[i].name: arr[i] for i in range(g.num_nodes)}


# --------------------------------------------------------------------------
# Levels
# --------------------------------------------------------------------------


def test_c17_levels_by_hand(c17_gates):
    fwd, rev = levels(c17_gates)
    f, r = _by_name(c17_gates, fwd), _by_name(c17_gates, rev)
    assert {k: f[k] for k in ("G1", "G10", "G11", "G16", "G19", "G22", "G23")} == \
        {"G1": 0, "G10": 1, "G11": 1, "G16": 2, "G19": 2, "G22": 3, "G23": 3}
    assert {k: r[k] for k in ("G1", "G2", "G3", "G6", "G7", "G11", "G22")} == \
        {"G1": 3, "G2": 3, "G3": 4, "G6": 4, "G7": 3, "G11": 3, "G22": 1}
    assert fwd.max() == 4 and rev.max() == 4


@pytest.mark.parametrize("circuit,flow,depth", [
    ("c432", "techmap", 51), ("c432", "nand", 41), ("c432", "gates", 27),
    ("c880", "techmap", 41),
])
def test_depth_matches_the_iscas85_sweep(iscas, circuit, flow, depth):
    """Same number results/iscas85_sweep.md reports, by a different route."""
    fwd, rev = levels(iscas(circuit, flow))
    assert fwd.max() == rev.max() == depth


# --------------------------------------------------------------------------
# SCOAP
# --------------------------------------------------------------------------


def test_c17_scoap_by_hand(c17_gates):
    """Every value worked out on paper from the six NAND equations."""
    cc0, cc1, co = scoap(c17_gates)
    g = c17_gates
    want = {   # name: (CC0, CC1, CO)
        "G1": (1, 1, 5), "G2": (1, 1, 6), "G3": (1, 1, 5), "G6": (1, 1, 7),
        "G7": (1, 1, 6),
        "G10": (3, 2, 3), "G11": (3, 2, 5), "G16": (4, 2, 3), "G19": (4, 2, 3),
        "G22": (5, 4, 0), "G23": (5, 5, 0),
    }
    for name, (c0, c1, o) in want.items():
        i = g.id_of(name)
        assert (cc0[i], cc1[i], co[i]) == (c0, c1, o), name


def _closed_form_scoap(g):
    """Textbook SCOAP, one rule per gate type. Independent of probes.scoap."""
    n = g.num_nodes
    cc0, cc1 = [math.inf] * n, [math.inf] * n
    order = g.topo_order()
    for i in order:
        node = g.nodes[i]
        preds = g.predecessors(i)
        a0 = [cc0[p] for p in preds]
        a1 = [cc1[p] for p in preds]
        t = node.gate_type
        if node.kind == "PI":
            cc0[i] = cc1[i] = 1
        elif t == "PO":
            cc0[i], cc1[i] = a0[0], a1[0]
        elif t in ("AND", "NAND"):
            z0, z1 = min(a0) + 1, sum(a1) + 1
            cc0[i], cc1[i] = (z0, z1) if t == "AND" else (z1, z0)
        elif t in ("OR", "NOR"):
            z0, z1 = sum(a0) + 1, min(a1) + 1
            cc0[i], cc1[i] = (z0, z1) if t == "OR" else (z1, z0)
        elif t == "NOT":
            cc0[i], cc1[i] = a1[0] + 1, a0[0] + 1
        elif t in ("XOR", "XNOR"):
            assert len(preds) == 2
            even = min(a0[0] + a0[1], a1[0] + a1[1]) + 1
            odd = min(a0[0] + a1[1], a1[0] + a0[1]) + 1
            cc0[i], cc1[i] = (even, odd) if t == "XOR" else (odd, even)
        else:
            raise AssertionError(f"no closed form for {t}")
    co = [math.inf] * n
    for i in reversed(order):
        if g.nodes[i].kind == "PO":
            co[i] = 0
            continue
        for e in g.fanout[i]:
            k = g.edges[e].dst
            t = g.nodes[k].gate_type
            if t == "PO":
                co[i] = min(co[i], co[k])
                continue
            others = [g.edges[f].src for f in g.fanin[k] if f != e]
            if t in ("AND", "NAND"):
                side = sum(cc1[o] for o in others)
            elif t in ("OR", "NOR"):
                side = sum(cc0[o] for o in others)
            elif t == "NOT":
                side = 0
            else:                                   # XOR, XNOR: other pin, any value
                side = min(cc0[others[0]], cc1[others[0]])
            co[i] = min(co[i], co[k] + 1 + side)
    return np.array(cc0), np.array(cc1), np.array(co)


@pytest.mark.parametrize("circuit,flow", [
    ("c432", "techmap"), ("c432", "nand"), ("c432", "gates"), ("c880", "techmap"),
    ("c1908", "aig"), ("c499", "techmap"),
])
def test_scoap_matches_the_closed_form(iscas, circuit, flow):
    g = iscas(circuit, flow)
    got = scoap(g)
    want = _closed_form_scoap(g)
    for a, b, what in zip(got, want, ("CC0", "CC1", "CO")):
        assert np.array_equal(a, b), what
    assert np.isfinite(np.stack(got)).all()


# --------------------------------------------------------------------------
# Side inputs
# --------------------------------------------------------------------------


def test_c17_side_inputs_stem_fault_by_hand(c17_gates):
    """G16 stuck-at-0 on its stem. The effect leaves through G22 and G23, so
    their other inputs G10 and G19 must be at NAND's non-controlling 1. G2 and
    G11 drive the faulty gate itself: excitation, not propagation."""
    g = c17_gates
    lab = _by_name(g, side_inputs(g, Fault.on(g, "G16", "SA0")))
    assert {k for k, v in lab.items() if v != NOT_SIDE} == {"G10", "G19"}
    assert lab["G10"] == lab["G19"] == NEEDS_1


def test_c17_side_inputs_branch_fault_by_hand(c17_gates):
    """G11 -> G16 stuck-at-1, one branch. Now G16 is on the path, so its other
    input G2 is a side input, and G11's faulty branch itself is not."""
    g = c17_gates
    lab = _by_name(g, side_inputs(g, Fault.on(g, "G11", "SA1", "G16")))
    assert {k for k, v in lab.items() if v != NOT_SIDE} == {"G2", "G10", "G19"}
    assert lab["G11"] == NOT_SIDE


def test_side_input_values_follow_the_reader_type(iscas):
    """techmap c432 has AND, OR and XOR readers: all three outcomes appear."""
    g = iscas("c432", "techmap")
    seen = set()
    for f in enumerate_faults(g)[::5]:
        lab = side_inputs(g, f)
        fo = fault_cone(g, f).fanout
        for u in np.nonzero(lab)[0]:
            assert u not in fo
            # readers on the path, minus the faulty stem gate (excitation)
            # and the faulty wire itself
            readers = {g.nodes[g.edges[e].dst].gate_type for e in g.fanout[int(u)]
                       if g.edges[e].dst in fo and e not in faulted_edges(g, f)
                       and not (g.edges[e].dst == f.node and f.branch_to is None)}
            if lab[u] == NEEDS_1:
                assert readers & {"AND", "NAND"}
            if lab[u] == NEEDS_0:
                assert readers & {"OR", "NOR"}
            if lab[u] == NO_BLOCKING_VALUE:
                assert readers <= {"XOR", "XNOR"}
        seen |= set(lab.tolist())
    assert {NEEDS_1, NEEDS_0, NO_BLOCKING_VALUE} <= seen


def test_every_side_input_reads_into_the_path(iscas):
    g = iscas("c880", "techmap")
    for f in enumerate_faults(g)[::17]:
        lab = side_inputs(g, f)
        fo = fault_cone(g, f).fanout
        for u in range(g.num_nodes):
            feeds_path = any(k in fo and not (k == f.node and f.branch_to is None)
                             and g.nodes[k].kind == "GATE"
                             for k in g.successors(u))
            if lab[u] != NOT_SIDE:
                assert feeds_path and u not in fo


# --------------------------------------------------------------------------
# Cone class and hop distance from the site (Stage 3.5 labels)
# --------------------------------------------------------------------------

from src.probes import (  # noqa: E402
    IN_FI,
    IN_FO,
    OUTSIDE,
    SITE,
    cone_labels,
    side_input_hops,
)


def test_c17_cone_labels_stem_fault_by_hand(c17_gates):
    """G11 stem fault. FO: G16, G19 (1 hop), G22, G23 (2), their POs (3).
    FI: G3, G6 (1 hop). Outside: G1, G2, G7, G10."""
    g = c17_gates
    cls, hops = cone_labels(g, Fault.on(g, "G11", "SA0"))
    c, h = _by_name(g, cls), _by_name(g, hops)
    assert c["G11"] == SITE and h["G11"] == 0
    assert {n: (c[n], h[n]) for n in ("G16", "G19", "G22", "G23", "G22.PO", "G23.PO")} == {
        "G16": (IN_FO, 1), "G19": (IN_FO, 1), "G22": (IN_FO, 2), "G23": (IN_FO, 2),
        "G22.PO": (IN_FO, 3), "G23.PO": (IN_FO, 3)}
    assert {n: (c[n], h[n]) for n in ("G3", "G6")} == {"G3": (IN_FI, 1), "G6": (IN_FI, 1)}
    for n in ("G1", "G2", "G7", "G10"):
        assert c[n] == OUTSIDE and h[n] == math.inf


def test_c17_cone_labels_branch_fault_by_hand(c17_gates):
    """G11 -> G16 branch: the error starts at G16, one edge past the driver,
    so G16 is 1 hop and G19 (the other branch) is outside FO."""
    g = c17_gates
    cls, hops = cone_labels(g, Fault.on(g, "G11", "SA1", "G16"))
    c, h = _by_name(g, cls), _by_name(g, hops)
    assert c["G11"] == SITE
    assert (c["G16"], h["G16"]) == (IN_FO, 1) and (c["G22"], h["G22"]) == (IN_FO, 2)
    assert c["G19"] == OUTSIDE
    assert (c["G3"], h["G3"]) == (IN_FI, 1)


def test_c17_side_input_hops_by_hand(c17_gates):
    """G11 stem fault. G2 feeds G16 (1 hop from the site) and G7 feeds G19
    (1 hop): each is 1 + 1 = 2 steps away. G10 feeds G22 (2 hops): 3 steps.
    G23's inputs G16, G19 are both on the path, so they are not side inputs."""
    g = c17_gates
    f = Fault.on(g, "G11", "SA0")
    h = _by_name(g, side_input_hops(g, f))
    assert {n: h[n] for n in ("G2", "G7", "G10")} == {"G2": 2, "G7": 2, "G10": 3}
    assert all(v == math.inf for n, v in h.items() if n not in ("G2", "G7", "G10"))


def _nx(g):
    import networkx as nx
    G = nx.DiGraph()
    G.add_nodes_from(range(g.num_nodes))
    G.add_edges_from((e.src, e.dst) for e in g.edges)
    return G


def _faults(g, n=40, seed=0):
    import random
    fs = enumerate_faults(g)
    return random.Random(seed).sample(fs, min(n, len(fs)))


@pytest.mark.parametrize("circuit", ["c17", "c432", "c880"])
def test_cone_labels_agree_with_fault_cone_and_networkx(iscas, circuit):
    """Class = the FaultCone sets; hops = networkx shortest path lengths,
    site -> node for FO (one edge more for a branch fault), node -> site for FI."""
    import networkx as nx
    g = iscas(circuit, "techmap")
    G = _nx(g)
    for f in _faults(g):
        cone = fault_cone(g, f)
        cls, hops = cone_labels(g, f)
        start = f.node if f.branch_to is None else f.branch_to
        extra = 0 if f.branch_to is None else 1
        down = nx.single_source_shortest_path_length(G, start)
        up = nx.single_source_shortest_path_length(G.reverse(copy=False), f.node)
        for n in range(g.num_nodes):
            if n == f.node:
                assert cls[n] == SITE and hops[n] == 0
            elif n in cone.fanout:
                assert cls[n] == IN_FO and hops[n] == down[n] + extra
            elif n in cone.fanin:
                assert cls[n] == IN_FI and hops[n] == up[n]
            else:
                assert cls[n] == OUTSIDE and hops[n] == math.inf
        assert not (set(cone.fanin) & set(cone.fanout)) - {f.node}


@pytest.mark.parametrize("circuit", ["c17", "c432", "c880"])
def test_side_input_hops_mark_exactly_the_side_inputs(iscas, circuit):
    """Finite exactly where side_inputs() says side input, and equal to
    1 + the least FO hop count over the node's readers on the path (via networkx)."""
    import networkx as nx
    g = iscas(circuit, "techmap")
    G = _nx(g)
    n_side = 0
    for f in _faults(g):
        lab = side_inputs(g, f)
        hop = side_input_hops(g, f)
        assert np.array_equal(lab != NOT_SIDE, np.isfinite(hop))
        cone = fault_cone(g, f)
        start = f.node if f.branch_to is None else f.branch_to
        extra = 0 if f.branch_to is None else 1
        down = nx.single_source_shortest_path_length(G, start)
        bad = faulted_edges(g, f)
        for u in np.flatnonzero(np.isfinite(hop)):
            # a stem fault's own gate is excluded: its inputs excite, not propagate
            readers = [g.edges[e].dst for e in g.fanout[u]
                       if g.edges[e].dst in cone.fanout and e not in bad
                       and g.nodes[g.edges[e].dst].kind == "GATE"
                       and not (g.edges[e].dst == f.node and f.branch_to is None)]
            assert hop[u] == 1 + min(down[k] + extra for k in readers)
            n_side += 1
    assert n_side > 0
