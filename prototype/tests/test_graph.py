"""Every circuit object is recovered, and the wiring is the wiring Yosys wrote."""

from __future__ import annotations

import json

import numpy as np
import pytest

from src.graph_builder import (
    CONST,
    GATE,
    PI,
    PO,
    NetlistStructureError,
    build_graph,
    node_features,
    normalise_gate_type,
)
from src.yosys_parser import load_netlist


def independent_edges(json_path, top=None):
    """Re-derive the wiring straight from the JSON, without using our builder.

    A tuple is (driver net bit, consuming cell or port name, pin name). It
    depends on nothing in graph_builder.py, so agreeing with it is evidence and
    not a tautology. The pin is compared without its bit index: a word-level
    cell is split per bit, so bit i of port A lands on slice i as plain "A",
    and the net bit already says which one it is.
    """
    doc = json.loads(json_path.read_text())
    mod = doc["modules"][top or next(iter(doc["modules"]))]
    edges = set()
    for cname, cell in mod["cells"].items():
        for port, bits in cell["connections"].items():
            if cell["port_directions"][port] != "input":
                continue
            for bit in bits:
                edges.add((str(bit), cname, port))
    for pname, port in mod["ports"].items():
        if port["direction"] != "output":
            continue
        for bit in port["bits"]:
            edges.add((str(bit), pname, "PO"))
    return edges


# --------------------------------------------------------------------------
# Node recovery
# --------------------------------------------------------------------------


def test_every_cell_output_bit_becomes_exactly_one_gate_node(synth, circuit, flow):
    """One node per driven bit: a 2-bit $and is two AND gates, not one."""
    g, netlist, _ = synth(circuit, flow)
    gates = [g.nodes[i] for i in g.gates()]
    assert len(gates) == sum(len(c.output_bits()) for c in netlist.cells.values())
    assert {n.yosys_name for n in gates} == set(netlist.cells)
    assert len({n.out_bit for n in gates}) == len(gates)


def test_every_port_bit_becomes_a_boundary_node(synth, circuit, flow):
    g, netlist, _ = synth(circuit, flow)
    assert len(g.pis) == sum(len(p.bits) for p in netlist.input_ports())
    assert len(g.pos) == sum(len(p.bits) for p in netlist.output_ports())


def test_node_count_is_the_sum_of_its_parts(synth, circuit, flow):
    g, _, _ = synth(circuit, flow)
    kinds = [n.kind for n in g.nodes]
    assert len(g.nodes) == len(g.pis) + len(g.pos) + \
        kinds.count(GATE) + kinds.count(CONST)


def test_c17_recovers_the_iscas_names(c17):
    names = {n.name for n in c17.nodes}
    for expected in ["G1", "G2", "G3", "G6", "G7", "G10", "G11", "G16", "G19"]:
        assert expected in names, f"lost signal {expected}"


def test_node_names_are_unique(synth, circuit, flow):
    g, _, _ = synth(circuit, flow)
    names = [n.name for n in g.nodes]
    assert len(names) == len(set(names))


def test_node_ids_are_dense_and_self_consistent(synth, circuit, flow):
    g, _, _ = synth(circuit, flow)
    assert [n.id for n in g.nodes] == list(range(g.num_nodes))
    for n in g.nodes:
        assert g.node(n.id) is n
        assert g.node(n.name) is n


# --------------------------------------------------------------------------
# Connectivity
# --------------------------------------------------------------------------


def test_connectivity_matches_the_netlist(synth, circuit, flow):
    g, _, path = synth(circuit, flow)
    ours = {
        (str(g.nodes[e.src].out_bit), g.nodes[e.dst].yosys_name,
         e.dst_port.split("[")[0])
        for e in g.edges
    }
    assert ours == independent_edges(path)


def test_fanin_and_fanout_agree_with_the_edge_list(synth, circuit, flow):
    g, _, _ = synth(circuit, flow)
    assert sum(g.fanin_count(n.id) for n in g.nodes) == g.num_edges
    assert sum(g.fanout_count(n.id) for n in g.nodes) == g.num_edges
    for i, e in enumerate(g.edges):
        assert i in g.fanout[e.src]
        assert i in g.fanin[e.dst]


def test_pin_labels_are_real_pins_of_the_destination_cell(synth, circuit, flow):
    g, netlist, _ = synth(circuit, flow)
    for e in g.edges:
        dst = g.nodes[e.dst]
        if dst.kind == PO:
            assert e.dst_port == "PO"
            continue
        cell = netlist.cells[dst.yosys_name]
        assert e.dst_port.split("[")[0] in cell.input_ports


def test_boundary_roles_are_right(synth, circuit, flow):
    g, _, _ = synth(circuit, flow)
    for nid in g.pis:
        assert g.nodes[nid].kind == PI
        assert g.fanin_count(nid) == 0, "a primary input has no driver"
    for nid in g.pos:
        assert g.nodes[nid].kind == PO
        assert g.fanout_count(nid) == 0, "a primary output drives nothing"
        assert g.fanin_count(nid) == 1, "a primary output has exactly one driver"


def test_c17_fanout_stems(c17):
    """G3, G11 and G16 each feed two gates. Stems are where branch faults live."""
    stems = {n.name for n in c17.nodes if c17.fanout_count(n.id) > 1}
    assert {"G3", "G11", "G16"} <= stems


def test_graph_is_a_dag_in_topological_order(synth, circuit, flow):
    g, _, _ = synth(circuit, flow)
    order = g.topo_order()
    assert sorted(order) == list(range(g.num_nodes))
    rank = {nid: i for i, nid in enumerate(order)}
    for e in g.edges:
        assert rank[e.src] < rank[e.dst], "an edge runs backwards in topo order"


def test_combinational_loop_is_detected():
    from src.graph_builder import CircuitGraph, Edge, Node

    g = CircuitGraph("loop")
    for i, name in enumerate(["a", "b"]):
        g.nodes.append(Node(i, name, "BUF", GATE))
        g.fanin[i], g.fanout[i] = [], []
    for s, d in [(0, 1), (1, 0)]:
        eid = len(g.edges)
        g.edges.append(Edge(s, d, "A", 0))
        g.fanout[s].append(eid)
        g.fanin[d].append(eid)
    with pytest.raises(ValueError, match="combinational loop"):
        g.topo_order()


# --------------------------------------------------------------------------
# The awkward circuit
# --------------------------------------------------------------------------


def test_constant_tied_output_gets_a_const_node(synth, flow):
    g, _, _ = synth("mux_xor", flow)
    consts = [n for n in g.nodes if n.kind == CONST]
    assert len(consts) == 1
    assert consts[0].gate_type == "CONST0"
    tied = g.node("tied.PO")
    assert g.predecessors(tied.id) == [consts[0].id]


def test_primary_input_can_drive_a_primary_output_directly(synth, flow):
    g, _, _ = synth("mux_xor", flow)
    driver = g.predecessors(g.node("passthru.PO").id)[0]
    assert g.nodes[driver].name == "sel"
    assert g.nodes[driver].kind == PI


def test_multi_bit_ports_are_split(synth, flow):
    g, _, _ = synth("mux_xor", flow)
    names = {g.nodes[i].name for i in g.pis} | {g.nodes[i].name for i in g.pos}
    assert {"a[0]", "a[1]", "b[0]", "b[1]", "y[0].PO", "y[1].PO"} <= names


def test_mux_pins_are_distinguished(synth):
    """The three pins of a MUX are not interchangeable, so they stay labelled."""
    g, _, _ = synth("mux_xor", "techmap")
    muxes = [n for n in g.nodes if n.gate_type == "MUX"]
    assert muxes, "techmap flow should leave MUX cells on mux_xor"
    for m in muxes:
        assert set(g.input_pins(m.id)) == {"A", "B", "S"}


# --------------------------------------------------------------------------
# Malformed netlists
# --------------------------------------------------------------------------


def _module(cells, ports=None, netnames=None):
    return {"modules": {"m": {
        "attributes": {"top": "00000000000000000000000000000001"},
        "ports": ports or {}, "cells": cells, "netnames": netnames or {}}}}


def test_multi_output_cell_is_refused(tmp_path):
    doc = _module({"u": {"type": "$_AND_",
                         "port_directions": {"A": "input", "Y": "output",
                                             "Z": "output"},
                         "connections": {"A": [2], "Y": [3], "Z": [4]}}})
    p = tmp_path / "m.json"
    p.write_text(json.dumps(doc))
    with pytest.raises(NetlistStructureError, match="output bits"):
        build_graph(load_netlist(p))


def test_floating_net_is_refused(tmp_path):
    doc = _module({"u": {"type": "$_NOT_",
                         "port_directions": {"A": "input", "Y": "output"},
                         "connections": {"A": [99], "Y": [3]}}})
    p = tmp_path / "m.json"
    p.write_text(json.dumps(doc))
    with pytest.raises(NetlistStructureError, match="floating"):
        build_graph(load_netlist(p))


def test_doubly_driven_net_is_refused(tmp_path):
    doc = _module(
        {"u1": {"type": "$_NOT_", "port_directions": {"A": "input", "Y": "output"},
                "connections": {"A": [2], "Y": [3]}},
         "u2": {"type": "$_NOT_", "port_directions": {"A": "input", "Y": "output"},
                "connections": {"A": [2], "Y": [3]}}},
        ports={"i": {"direction": "input", "bits": [2]}})
    p = tmp_path / "m.json"
    p.write_text(json.dumps(doc))
    with pytest.raises(NetlistStructureError, match="driven by both"):
        build_graph(load_netlist(p))


# --------------------------------------------------------------------------
# Typing and features
# --------------------------------------------------------------------------


@pytest.mark.parametrize("raw,expected", [
    ("$_NAND_", "NAND"), ("$_XNOR_", "XNOR"), ("$_NOT_", "NOT"),
    ("$_BUF_", "BUF"), ("$_MUX_", "MUX"), ("$_AOI3_", "AOI3"),
    ("NAND2X1", "NAND"), ("INVX8", "NOT"), ("XNOR2_A", "XNOR"),
    ("sky130_fd_sc_hd__nor2_1", "UNKNOWN"),
])
def test_gate_type_normalisation(raw, expected):
    assert normalise_gate_type(raw) == expected


def test_core_gate_types_are_all_supported():
    for t in ["AND", "OR", "NAND", "NOR", "XOR", "XNOR", "NOT", "BUF"]:
        assert normalise_gate_type(f"$_{t}_") == t


def test_features_have_the_shape_their_names_promise(synth, circuit, flow):
    g, _, _ = synth(circuit, flow)
    x, names = node_features(g)
    assert x.shape == (g.num_nodes, len(names))
    assert x.dtype.name == "float32"


def test_features_say_what_they_mean(c17):
    x, names = node_features(c17)
    col = {n: i for i, n in enumerate(names)}
    for n in c17.nodes:
        assert x[n.id, col[f"type={n.gate_type}"]] == 1.0
        assert x[n.id, col["is_primary_input"]] == float(n.id in c17.pis)
        assert x[n.id, col["is_primary_output"]] == float(n.id in c17.pos)
        assert x[n.id, col["fanin_log1p"]] == pytest.approx(np.log1p(n.fanin_count))
        assert x[n.id, col["fanout_log1p"]] == pytest.approx(np.log1p(n.fanout_count))
    # exactly one type is hot per node
    type_cols = [i for n, i in col.items() if n.startswith("type=")]
    assert (x[:, type_cols].sum(axis=1) == 1).all()
