"""DRIVE and JUSTIFY: exact reversals, and never collapsed into one relation."""

from __future__ import annotations

import torch

from src.dataset import DRIVE, JUSTIFY, NODE, to_heterodata
from src.fault import Fault, StuckAt


def test_drive_edges_run_from_driver_to_consumer(synth, circuit, flow):
    """A DRIVE edge always points the way the signal actually flows."""
    g, _, _ = synth(circuit, flow)
    for e in g.edges:
        src, dst = g.nodes[e.src], g.nodes[e.dst]
        assert src.out_bit is not None, "a DRIVE edge starts at something that drives"
        assert dst.kind != "PI", "nothing drives a primary input"
        assert e.dst in g.successors(e.src)
        assert e.src in g.predecessors(e.dst)


def test_justify_is_the_exact_reversal_of_drive(synth, circuit, flow):
    g, _, _ = synth(circuit, flow)
    data = to_heterodata(g, schema="unified")
    drive = data[NODE, DRIVE, NODE].edge_index
    justify = data[NODE, JUSTIFY, NODE].edge_index
    assert drive.shape == justify.shape == (2, g.num_edges)
    assert torch.equal(justify, drive.flip(0))
    # edge for edge, in the same order: column k of one is column k of the other
    for k in range(g.num_edges):
        assert justify[0, k] == drive[1, k]
        assert justify[1, k] == drive[0, k]


def test_justify_is_the_exact_reversal_under_the_typed_schema(synth, circuit, flow):
    g, _, _ = synth(circuit, flow)
    data = to_heterodata(g, schema="typed")
    drives = [r for r in data.edge_types if r[1] == DRIVE]
    assert drives
    for ts, _, td in drives:
        fwd = data[ts, DRIVE, td].edge_index
        rev = data[td, JUSTIFY, ts].edge_index
        assert torch.equal(rev, fwd.flip(0))


def test_the_two_relations_are_kept_apart(synth, circuit, flow):
    """If DRIVE and JUSTIFY were one undirected relation, these would be equal."""
    g, _, _ = synth(circuit, flow)
    data = to_heterodata(g, schema="unified")
    drive = data[NODE, DRIVE, NODE].edge_index
    justify = data[NODE, JUSTIFY, NODE].edge_index
    assert not torch.equal(drive, justify)
    fwd = {(int(a), int(b)) for a, b in drive.t()}
    rev = {(int(a), int(b)) for a, b in justify.t()}
    assert fwd & rev == set(), "no edge is its own reverse: the circuit is a DAG"
    assert len(data.edge_types) >= 2


def test_relation_names_are_the_ones_the_architecture_expects(synth, circuit, flow):
    g, _, _ = synth(circuit, flow)
    for schema in ("unified", "typed"):
        rels = {r[1] for r in to_heterodata(g, schema=schema).edge_types}
        assert rels == {DRIVE, JUSTIFY}


def test_edge_features_carry_the_pin_index(synth, circuit, flow):
    g, _, _ = synth(circuit, flow)
    data = to_heterodata(g, schema="unified")
    attr = data[NODE, DRIVE, NODE].edge_attr
    assert attr.shape == (g.num_edges, 2)
    for k, e in enumerate(g.edges):
        assert attr[k, 0] == float(e.pin)


def test_justify_shares_the_edge_features_of_its_drive(synth, circuit, flow):
    g, _, _ = synth(circuit, flow)
    data = to_heterodata(g, schema="unified")
    assert torch.equal(data[NODE, DRIVE, NODE].edge_attr,
                       data[NODE, JUSTIFY, NODE].edge_attr)


def test_a_fault_marks_the_same_wires_in_both_relations(c17):
    stem = c17.id_of("G11")
    data = to_heterodata(c17, Fault(stem, StuckAt.SA1), schema="unified")
    d = data[NODE, DRIVE, NODE].edge_attr[:, 1]
    j = data[NODE, JUSTIFY, NODE].edge_attr[:, 1]
    assert torch.equal(d, j)
    assert d.sum() == c17.fanout_count(stem) == 2
