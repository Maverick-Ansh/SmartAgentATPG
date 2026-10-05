"""Graph construction on tiny netlists written by hand, where every edge is known.

The other tests run whatever Yosys produced. These build Yosys-format JSON
directly, so the expected graph is not a matter of opinion: each test states the
exact node set and the exact DRIVE / JUSTIFY edge sets and compares for
equality. They cover the Stage 02 checklist:

    1 simple chain          5 DRIVE correctness       9  fan-in cone
    2 fan-out               6 JUSTIFY correctness     10 fan-out cone
    3 multiple inputs       7 SA0 representation      11 fault cone
    4 PI / PO detection     8 SA1 representation

(12, the complete c17 graph, is in test_c17_complete.py.) Plus the two Yosys
behaviours the checklist warns about: a net shared by several consumers, and
word-level cells that must be split per bit.
"""

from __future__ import annotations

import itertools
import json

import numpy as np
import pytest
import torch

from src.dataset import DRIVE, JUSTIFY, NODE, check_heterodata, to_heterodata
from src.fault import Fault, StuckAt, fault_cone
from src.graph_builder import (
    CONST,
    GATE,
    PI,
    PO,
    build_graph,
    get_fanin_cone,
    get_fanout_cone,
)
from src.normalize import lower_coarse_cells, normalise_cell, normalise_gate_type
from src.pipeline import fault_conditioned_graph
from src.simulate import all_patterns, outputs
from src.yosys_parser import BUILTIN_PORT_DIRECTIONS, Cell, load_netlist

# --------------------------------------------------------------------------
# A tiny Yosys-JSON writer
# --------------------------------------------------------------------------


def yosys_json(inputs, outputs, cells, name="toy"):
    """Write what `write_json` would for a flat combinational module.

    inputs   ["A", "B"]                         one 1-bit input port per name
    outputs  {"Y": "G2"}                         output port -> the net it shows
    cells    [("G1", "$_NOT_", {"A": "A", "Y": "G1"}), ...]
             pins map to net names, or to the constants "0" / "1"; a pin may
             map to a list of nets for a word-level cell

    Nets are named after the gate that drives them, as ISCAS does, so a gate's
    display name is its own name. Bit ids are handed out in first-seen order.
    """
    bits = {}

    def bit(net):
        if net in ("0", "1", "x"):
            return net
        if net not in bits:
            bits[net] = len(bits) + 2
        return bits[net]

    ports = {i: {"direction": "input", "bits": [bit(i)]} for i in inputs}
    jcells = {}
    for inst, ctype, pins, *rest in cells:
        conns = {p: [bit(n) for n in (v if isinstance(v, list) else [v])]
                 for p, v in pins.items()}
        dirs = BUILTIN_PORT_DIRECTIONS.get(ctype) or \
            {p: ("output" if p == "Y" else "input") for p in pins}
        jcells[inst] = {"type": ctype, "port_directions": dirs,
                        "connections": conns,
                        "parameters": rest[0] if rest else {}}
    for port, net in outputs.items():
        ports[port] = {"direction": "output", "bits": [bit(net)]}
    netnames = {n: {"bits": [b], "hide_name": 0} for n, b in bits.items()}
    for port, net in outputs.items():
        netnames.setdefault(port, {"bits": [bit(net)], "hide_name": 0})
    return {"modules": {name: {
        "attributes": {"top": "00000000000000000000000000000001"},
        "ports": ports, "cells": jcells, "netnames": netnames}}}


@pytest.fixture
def make(tmp_path):
    """make(inputs, outputs, cells) -> (CircuitGraph, json_path)."""
    counter = itertools.count()

    def _make(inputs, outputs, cells, name="toy"):
        path = tmp_path / f"{name}_{next(counter)}.json"
        path.write_text(json.dumps(yosys_json(inputs, outputs, cells, name)))
        return build_graph(load_netlist(path)), path

    return _make


def node_names(g):
    return {n.name for n in g.nodes}


def drive_set(g):
    return {(g.nodes[e.src].name, g.nodes[e.dst].name) for e in g.edges}


def hetero_pairs(data, rel):
    names = data[NODE].name
    ei = data[NODE, rel, NODE].edge_index
    return {(names[int(a)], names[int(b)]) for a, b in ei.t()}


def by_name(g, ids):
    return {g.nodes[i].name for i in ids}


# The circuits. Each gate drives a net of its own name.

CHAIN = (["A"], {"Y": "G2"}, [
    ("G1", "$_NOT_", {"A": "A", "Y": "G1"}),
    ("G2", "$_NOT_", {"A": "G1", "Y": "G2"}),
])

FANOUT = (["A"], {"Y2": "G2", "Y3": "G3"}, [
    ("G1", "$_NOT_", {"A": "A", "Y": "G1"}),
    ("G2", "$_NOT_", {"A": "G1", "Y": "G2"}),
    ("G3", "$_BUF_", {"A": "G1", "Y": "G3"}),
])

TWO_INPUT = (["A", "B"], {"Y": "G1"}, [
    ("G1", "$_NAND_", {"A": "A", "B": "B", "Y": "G1"}),
])

# A diamond: G1 fans out to G2 and G3, which reconverge at G4. Plus a sibling
# consumer of the primary input A, so A's net has two readers as well.
DIAMOND = (["A", "B"], {"Y": "G4", "Z": "G5"}, [
    ("G1", "$_NOT_", {"A": "A", "Y": "G1"}),
    ("G2", "$_AND_", {"A": "G1", "B": "B", "Y": "G2"}),
    ("G3", "$_OR_", {"A": "G1", "B": "B", "Y": "G3"}),
    ("G4", "$_XOR_", {"A": "G2", "B": "G3", "Y": "G4"}),
    ("G5", "$_BUF_", {"A": "A", "Y": "G5"}),
])


# --------------------------------------------------------------------------
# 1-3. The three basic shapes
# --------------------------------------------------------------------------


def test_1_simple_chain(make):
    """A -> G1 -> G2 -> Y"""
    g, _ = make(*CHAIN)
    assert node_names(g) == {"A", "G1", "G2", "Y.PO"}
    assert drive_set(g) == {("A", "G1"), ("G1", "G2"), ("G2", "Y.PO")}
    assert [g.nodes[i].name for i in g.topo_order()] == ["A", "G1", "G2", "Y.PO"]


def test_2_fanout_keeps_one_driver_and_two_edges(make):
    """G1 -> G2 and G1 -> G3, with G1 present exactly once."""
    g, _ = make(*FANOUT)
    assert [n.name for n in g.nodes].count("G1") == 1
    assert len([n for n in g.nodes if n.yosys_name == "G1"]) == 1
    g1 = g.node("G1")
    assert g1.fanout_count == 2
    assert by_name(g, g.successors(g1.id)) == {"G2", "G3"}
    assert drive_set(g) == {("A", "G1"), ("G1", "G2"), ("G1", "G3"),
                            ("G2", "Y2.PO"), ("G3", "Y3.PO")}

    data = to_heterodata(g)
    assert {("G1", "G2"), ("G1", "G3")} <= hetero_pairs(data, DRIVE)
    assert {("G2", "G1"), ("G3", "G1")} <= hetero_pairs(data, JUSTIFY)


def test_2b_two_readers_of_one_net_are_never_connected(make):
    """Sharing a wire makes G2 and G3 siblings, not neighbours."""
    g, _ = make(*FANOUT)
    pairs = drive_set(g)
    assert ("G2", "G3") not in pairs and ("G3", "G2") not in pairs
    g, _ = make(*DIAMOND)
    pairs = drive_set(g)
    for a, b in [("G2", "G3"), ("G1", "G5"), ("G2", "G5")]:
        assert (a, b) not in pairs and (b, a) not in pairs


def test_3_multiple_inputs(make):
    """A, B -> G1, on distinct pins."""
    g, _ = make(*TWO_INPUT)
    g1 = g.node("G1")
    assert g1.gate_type == "NAND" and g1.fanin_count == 2
    assert drive_set(g) == {("A", "G1"), ("B", "G1"), ("G1", "Y.PO")}
    assert {p: g.nodes[s].name for p, s in g.input_pins(g1.id).items()} == \
        {"A": "A", "B": "B"}


# --------------------------------------------------------------------------
# 4. Primary input / output detection
# --------------------------------------------------------------------------


def test_4_primary_inputs_and_outputs(make):
    """Every boundary case at once: an unused input, an input wired straight to
    an output, a gate output that is both observed and consumed, two outputs
    on one net, and an output tied to a constant."""
    g, _ = make(
        ["A", "B", "UNUSED"],
        {"Y": "G1", "Y_again": "G1", "THRU": "A", "TIED": "0", "Z": "G2"},
        [("G1", "$_AND_", {"A": "A", "B": "B", "Y": "G1"}),
         ("G2", "$_NOT_", {"A": "G1", "Y": "G2"})],
    )
    pis = {g.nodes[i].name for i in g.pis}
    pos = {g.nodes[i].name for i in g.pos}
    assert pis == {"A", "B", "UNUSED"}
    assert pos == {"Y.PO", "Y_again.PO", "THRU.PO", "TIED.PO", "Z.PO"}
    for n in g.nodes:
        assert n.is_primary_input == (n.name in pis) == (n.kind == PI)
        assert n.is_primary_output == (n.name in pos) == (n.kind == PO)
    for nid in g.pis:
        assert g.nodes[nid].fanin_count == 0
    for nid in g.pos:
        assert g.nodes[nid].fanout_count == 0 and g.nodes[nid].fanin_count == 1

    assert g.node("UNUSED").fanout_count == 0, "an unused input is still a node"
    assert g.predecessors(g.node("THRU.PO").id) == [g.id_of("A")]
    tied = g.nodes[g.predecessors(g.node("TIED.PO").id)[0]]
    assert tied.kind == CONST and tied.gate_type == "CONST0"
    # G1 is observed twice AND consumed by G2: one node, three out-edges
    assert by_name(g, g.successors(g.id_of("G1"))) == {"Y.PO", "Y_again.PO", "G2"}
    assert g.node("G1").fanout_count == 3
    assert g.node("G1").kind == GATE, "driving an output does not make a gate a PO"

    store = to_heterodata(g)[NODE]
    assert {store.name[i] for i in torch.nonzero(store.is_pi).flatten()} == pis
    assert {store.name[i] for i in torch.nonzero(store.is_po).flatten()} == pos


def test_aliased_net_names_do_not_duplicate_nodes(make):
    """Yosys keeps every name a net has had. Two names are still one net."""
    g, path = make(*CHAIN)
    doc = json.loads(path.read_text())
    mod = doc["modules"]["toy"]
    mod["netnames"]["G1_alias"] = dict(mod["netnames"]["G1"])
    path.write_text(json.dumps(doc))
    g2 = build_graph(load_netlist(path))
    assert g2.num_nodes == g.num_nodes and drive_set(g2) == drive_set(g)


# --------------------------------------------------------------------------
# 5-6. DRIVE and JUSTIFY, exactly
# --------------------------------------------------------------------------


DIAMOND_DRIVE = {
    ("A", "G1"), ("A", "G5"), ("B", "G2"), ("B", "G3"),
    ("G1", "G2"), ("G1", "G3"), ("G2", "G4"), ("G3", "G4"),
    ("G4", "Y.PO"), ("G5", "Z.PO"),
}


def test_5_drive_is_exactly_the_signal_flow(make):
    g, _ = make(*DIAMOND)
    assert drive_set(g) == DIAMOND_DRIVE
    data = to_heterodata(g)
    assert hetero_pairs(data, DRIVE) == DIAMOND_DRIVE
    assert data[NODE, DRIVE, NODE].edge_index.shape == (2, len(DIAMOND_DRIVE))


def test_6_justify_is_exactly_the_reverse(make):
    g, _ = make(*DIAMOND)
    data = to_heterodata(g)
    assert hetero_pairs(data, JUSTIFY) == {(b, a) for a, b in DIAMOND_DRIVE}
    # a separate relation, not a merged undirected one
    assert data.edge_types == [(NODE, DRIVE, NODE), (NODE, JUSTIFY, NODE)]
    assert hetero_pairs(data, DRIVE).isdisjoint(hetero_pairs(data, JUSTIFY))
    check_heterodata(data)


# --------------------------------------------------------------------------
# 7-8. Stuck-at-0 and stuck-at-1
# --------------------------------------------------------------------------


SITE_COLS = ("fault_present", "fault_sa0", "fault_sa1")


def site_block(data):
    col = {n: i for i, n in enumerate(data.feature_names)}
    return data[NODE].x[:, [col[c] for c in SITE_COLS]]


@pytest.mark.parametrize("spelling", ["SA0", "sa0", 0, "0", StuckAt.SA0])
def test_7_stuck_at_0(make, spelling):
    g, _ = make(*DIAMOND)
    f = Fault.on(g, target_node="G2", fault_type=spelling)
    assert f.target_node == g.id_of("G2") and f.fault_type == StuckAt.SA0
    data = to_heterodata(g, f)
    block = site_block(data)
    target = g.id_of("G2")
    assert block[target].tolist() == [1.0, 1.0, 0.0]
    others = [i for i in range(g.num_nodes) if i != target]
    assert not block[others].any(), "the fault marks exactly one node"
    assert int(data.fault_node) == target and int(data.fault_type) == 0


@pytest.mark.parametrize("spelling", ["SA1", "sa1", 1, "1", StuckAt.SA1])
def test_8_stuck_at_1(make, spelling):
    g, _ = make(*DIAMOND)
    f = Fault.on(g, "G2", spelling)
    data = to_heterodata(g, f)
    block = site_block(data)
    target = g.id_of("G2")
    assert block[target].tolist() == [1.0, 0.0, 1.0]
    assert block.sum() == 2
    assert int(data.fault_type) == 1


def test_sa0_sa1_and_no_fault_are_three_different_graphs(make):
    g, _ = make(*DIAMOND)
    none = site_block(to_heterodata(g))
    sa0 = site_block(to_heterodata(g, Fault.on(g, "G2", "SA0")))
    sa1 = site_block(to_heterodata(g, Fault.on(g, "G2", "SA1")))
    assert not none.any(), "no fault is the all-zero default"
    assert not torch.equal(sa0, sa1)
    assert not torch.equal(sa0, none) and not torch.equal(sa1, none)


@pytest.mark.parametrize("bad", ["SA2", "stuck", 2, -1, None])
def test_invalid_fault_types_are_refused(make, bad):
    g, _ = make(*DIAMOND)
    with pytest.raises(ValueError, match="SA0 or SA1"):
        Fault.on(g, "G2", bad)


def test_fault_on_unknown_node_is_refused(make):
    g, _ = make(*DIAMOND)
    with pytest.raises(KeyError):
        Fault.on(g, "G99", "SA0")


# --------------------------------------------------------------------------
# 9-11. Cones
# --------------------------------------------------------------------------


def test_9_fanin_cone(make):
    g, _ = make(*DIAMOND)
    assert by_name(g, get_fanin_cone(g, "G4")) == {"G4", "G2", "G3", "G1", "A", "B"}
    assert by_name(g, get_fanin_cone(g, "G2")) == {"G2", "G1", "A", "B"}
    assert by_name(g, get_fanin_cone(g, "G5")) == {"G5", "A"}
    assert by_name(g, get_fanin_cone(g, "A")) == {"A"}
    assert by_name(g, get_fanin_cone(g, "G4", inclusive=False)) == \
        {"G2", "G3", "G1", "A", "B"}
    assert get_fanin_cone(g, g.id_of("G4")) == get_fanin_cone(g, "G4")


def test_10_fanout_cone(make):
    g, _ = make(*DIAMOND)
    assert by_name(g, get_fanout_cone(g, "G1")) == {"G1", "G2", "G3", "G4", "Y.PO"}
    assert by_name(g, get_fanout_cone(g, "A")) == \
        {"A", "G1", "G2", "G3", "G4", "Y.PO", "G5", "Z.PO"}
    assert by_name(g, get_fanout_cone(g, "B")) == {"B", "G2", "G3", "G4", "Y.PO"}
    assert by_name(g, get_fanout_cone(g, "G4")) == {"G4", "Y.PO"}


def test_11_fault_cone_is_fanin_union_fanout(make):
    g, _ = make(*DIAMOND)
    f = Fault.on(g, "G2", "SA0")
    cone = fault_cone(g, f)
    assert by_name(g, cone.fanin) == {"G2", "G1", "A", "B"}
    assert by_name(g, cone.fanout) == {"G2", "G4", "Y.PO"}
    assert cone.union == cone.fanin | cone.fanout
    assert by_name(g, cone.union) == {"A", "B", "G1", "G2", "G4", "Y.PO"}
    assert by_name(g, set(range(g.num_nodes)) - cone.union) == {"G3", "G5", "Z.PO"}
    assert by_name(g, cone.observable_outputs(g)) == {"Y.PO"}

    # and the HeteroData cone columns say the same thing
    data = to_heterodata(g, f)
    col = {n: i for i, n in enumerate(data.feature_names)}
    x = data[NODE].x
    assert set(torch.nonzero(x[:, col["in_fanin_cone"]]).flatten().tolist()) == \
        set(cone.fanin)
    assert set(torch.nonzero(x[:, col["in_fanout_cone"]]).flatten().tolist()) == \
        set(cone.fanout)


def test_branch_fault_cone_starts_one_gate_later(make):
    g, _ = make(*DIAMOND)
    f = Fault.on(g, "G1", "SA1", branch_to="G3")
    cone = fault_cone(g, f)
    assert by_name(g, cone.fanin) == {"G1", "A"}
    assert by_name(g, cone.fanout) == {"G3", "G4", "Y.PO"}, \
        "the G1 -> G2 branch is healthy, so G2 is not in the fan-out cone"


# --------------------------------------------------------------------------
# Node records
# --------------------------------------------------------------------------


def test_every_node_carries_the_fields_the_spec_lists(make):
    g, _ = make(*DIAMOND)
    for n in g.nodes:
        assert isinstance(n.id, int) and g.nodes[n.id] is n
        assert n.kind in (PI, PO, GATE, CONST)
        assert n.yosys_name
        assert n.fanin_count == g.fanin_count(n.id)
        assert n.fanout_count == g.fanout_count(n.id)
        if n.kind == GATE:
            assert n.yosys_type and n.gate_type in ("NOT", "AND", "OR", "XOR", "BUF")
    assert g.node("G4").yosys_type == "$_XOR_"


def test_gate_can_be_named_by_net_or_by_yosys_instance(make):
    g, _ = make(
        ["A"], {"Y": "w"}, [("u_inv", "$_NOT_", {"A": "A", "Y": "w"})])
    assert g.id_of("w") == g.id_of("u_inv")


# --------------------------------------------------------------------------
# Normalisation: $and, $or, $not ... and word-level cells
# --------------------------------------------------------------------------


@pytest.mark.parametrize("raw,expected", [
    ("$and", "AND"), ("$or", "OR"), ("$not", "NOT"), ("$xor", "XOR"),
    ("$xnor", "XNOR"), ("$pos", "BUF"), ("$mux", "MUX"),
    ("$reduce_and", "AND"), ("$reduce_or", "OR"), ("$reduce_bool", "OR"),
    ("$reduce_xor", "XOR"), ("$logic_not", "NOR"), ("$logic_or", "OR"),
    ("$add", "UNKNOWN"), ("$eq", "UNKNOWN"),
    ("NAND2X1", "NAND"), ("NAND3BX1", "UNKNOWN"), ("AND2B1", "UNKNOWN"),
    ("INV_2", "NOT"), ("BUFX4", "BUF"),
])
def test_type_names_normalise(raw, expected):
    assert normalise_gate_type(raw) == expected


def _cell(ctype, **widths):
    conns = {p: list(range(w)) for p, w in widths.items()}
    return Cell("c", ctype, conns,
                {p: ("output" if p == "Y" else "input") for p in widths})


@pytest.mark.parametrize("ctype,widths,expected", [
    ("$logic_not", {"A": 1, "Y": 1}, "NOT"),
    ("$logic_not", {"A": 4, "Y": 1}, "NOR"),
    ("$reduce_and", {"A": 1, "Y": 1}, "BUF"),
    ("$reduce_xnor", {"A": 1, "Y": 1}, "NOT"),
    ("$reduce_xnor", {"A": 3, "Y": 1}, "XNOR"),
    ("$logic_and", {"A": 1, "B": 1, "Y": 1}, "AND"),
    ("$logic_and", {"A": 2, "B": 1, "Y": 1}, "UNKNOWN"),
])
def test_width_dependent_types(ctype, widths, expected):
    assert normalise_cell(_cell(ctype, **widths)) == expected


WORD = (["a0", "a1", "b0", "b1", "s"],
        {"y0": "y0", "y1": "y1", "p": "p", "z": "z", "nz": "nz"},
        [("and2", "$and", {"A": ["a0", "a1"], "B": ["b0", "b1"], "Y": ["t0", "t1"]},
          {"A_WIDTH": "10", "B_WIDTH": "10", "Y_WIDTH": "10"}),
         ("mux2", "$mux", {"A": ["t0", "t1"], "B": ["b0", "b1"], "S": "s",
                           "Y": ["y0", "y1"]}, {"WIDTH": "10"}),
         ("par", "$reduce_xor", {"A": ["a0", "a1", "b0", "b1"], "Y": "p"}),
         ("ext", "$and", {"A": ["a0"], "B": ["b0", "b1"], "Y": ["z", "zz"]}),
         ("lnot", "$logic_not", {"A": ["a0", "a1"], "Y": "nz"})])


def word_golden(p):
    t0, t1 = p["a0"] & p["b0"], p["a1"] & p["b1"]
    return {"y0": p["b0"] if p["s"] else t0, "y1": p["b1"] if p["s"] else t1,
            "p": p["a0"] ^ p["a1"] ^ p["b0"] ^ p["b1"],
            "z": p["a0"] & p["b0"], "nz": 1 - (p["a0"] | p["a1"])}


def test_word_level_cells_are_split_per_bit(make):
    g, _ = make(*WORD)
    and_bits = [n for n in g.nodes if n.yosys_name == "and2"]
    assert [(n.gate_type, n.yosys_bit, n.fanin_count) for n in and_bits] == \
        [("AND", 0, 2), ("AND", 1, 2)]
    mux_bits = [n for n in g.nodes if n.yosys_name == "mux2"]
    assert len(mux_bits) == 2
    for n in mux_bits:
        assert set(g.input_pins(n.id)) == {"A", "B", "S"}
        assert g.nodes[g.input_pins(n.id)["S"]].name == "s", "S is shared"
    assert g.node("p").gate_type == "XOR" and g.node("p").fanin_count == 4
    assert g.node("nz").gate_type == "NOR"
    with pytest.raises(KeyError, match="split per bit"):
        g.id_of("and2")


def test_unsigned_extension_pads_with_constant_zero(make):
    g, _ = make(*WORD)
    hi = [n for n in g.nodes if n.yosys_name == "ext" and n.yosys_bit == 1][0]
    pins = {p: g.nodes[s] for p, s in g.input_pins(hi.id).items()}
    assert pins["A"].gate_type == "CONST0", "bit 1 of a 1-bit unsigned A is 0"
    assert pins["B"].name == "b1"


def test_signed_extension_repeats_the_sign_bit():
    cell = Cell("x", "$and", {"A": [2], "B": [3, 4], "Y": [5, 6]},
                {"A": "input", "B": "input", "Y": "output"},
                parameters={"A_SIGNED": "1", "B_SIGNED": "1"})
    from src.yosys_parser import Netlist
    lowered = lower_coarse_cells(Netlist("m", cells={"x": cell}))
    assert lowered.cells["x[1]"].connections["A"] == [2]


def test_word_level_graph_computes_the_right_function(make):
    """The split is checked by meaning, not just by shape."""
    g, _ = make(*WORD)
    for pattern in all_patterns(g):
        got = {k[:-3]: v for k, v in outputs(g, pattern).items()}
        assert got == word_golden(pattern), pattern


# --------------------------------------------------------------------------
# Determinism and the one-call API
# --------------------------------------------------------------------------


def test_construction_is_deterministic(make):
    a, path = make(*DIAMOND)
    b = build_graph(load_netlist(path))
    da = to_heterodata(a, Fault.on(a, "G2", "SA1"))
    db = to_heterodata(b, Fault.on(b, "G2", "SA1"))
    assert da[NODE].name == db[NODE].name
    assert torch.equal(da[NODE].x, db[NODE].x)
    for rel in (DRIVE, JUSTIFY):
        assert torch.equal(da[NODE, rel, NODE].edge_index, db[NODE, rel, NODE].edge_index)
        assert torch.equal(da[NODE, rel, NODE].edge_attr, db[NODE, rel, NODE].edge_attr)


def test_degree_features_are_log_scaled_and_raw_counts_are_kept(make):
    g, _ = make(*DIAMOND)
    data = to_heterodata(g)
    col = {n: i for i, n in enumerate(data.feature_names)}
    store = data[NODE]
    assert store.fanin.tolist() == [n.fanin_count for n in g.nodes]
    assert store.fanout.tolist() == [n.fanout_count for n in g.nodes]
    assert torch.allclose(store.x[:, col["fanout_log1p"]],
                          torch.log1p(store.fanout.float()))
    assert torch.allclose(store.x[:, col["fanin_log1p"]],
                          torch.log1p(store.fanin.float()))


def test_one_call_from_a_json_path(make):
    _, path = make(*DIAMOND)
    data = fault_conditioned_graph(path, "G3", "SA1")
    assert data[NODE].name[int(data.fault_node)] == "G3"
    assert int(data.fault_type) == 1
    assert data.flow == "", "a JSON made elsewhere has no flow we can vouch for"
