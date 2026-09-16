"""HeteroData(G, fault) is valid, complete, and means what its column names say."""

from __future__ import annotations

import pytest
import torch

from src.dataset import (
    DRIVE,
    EDGE_FEATURE_NAMES,
    JUSTIFY,
    NODE,
    CircuitFaultDataset,
    check_heterodata,
    to_heterodata,
)
from src.fault import Fault, IndicatorFaultEncoder, StuckAt, enumerate_faults, fault_cone
from src.graph_builder import GATE_TYPES


def test_heterodata_passes_pyg_validation(synth, circuit, flow):
    g, _, _ = synth(circuit, flow)
    for schema in ("unified", "typed"):
        check_heterodata(to_heterodata(g, schema=schema))


def test_unified_shapes(synth, circuit, flow):
    g, _, _ = synth(circuit, flow)
    data = to_heterodata(g, schema="unified")
    store = data[NODE]
    assert store.x.shape[0] == g.num_nodes
    assert store.x.shape[1] == len(data.feature_names)
    assert store.x.dtype == torch.float32
    assert store.node_type.shape == (g.num_nodes,)
    assert store.global_id.tolist() == list(range(g.num_nodes))
    assert len(store.name) == g.num_nodes
    for rel in ((NODE, DRIVE, NODE), (NODE, JUSTIFY, NODE)):
        assert data[rel].edge_index.shape == (2, g.num_edges)
        assert data[rel].edge_attr.shape == (g.num_edges, len(EDGE_FEATURE_NAMES))


def test_node_type_column_matches_the_vocabulary(synth, circuit, flow):
    g, _, _ = synth(circuit, flow)
    data = to_heterodata(g, schema="unified")
    assert data.gate_types == GATE_TYPES
    for n in g.nodes:
        assert GATE_TYPES[int(data[NODE].node_type[n.id])] == n.gate_type


def test_boundary_masks(synth, circuit, flow):
    g, _, _ = synth(circuit, flow)
    store = to_heterodata(g, schema="unified")[NODE]
    assert store.is_pi.sum().item() == len(g.pis)
    assert store.is_po.sum().item() == len(g.pos)
    assert set(torch.nonzero(store.is_pi).flatten().tolist()) == set(g.pis)
    assert set(torch.nonzero(store.is_po).flatten().tolist()) == set(g.pos)


def test_feature_block_split_is_reported_honestly(c17):
    data = to_heterodata(c17, Fault(c17.id_of("G11"), StuckAt.SA1))
    ns = data.num_structural_features
    names = data.feature_names
    assert names[ns:] == list(IndicatorFaultEncoder().feature_names)
    assert all(not n.startswith("fault") for n in names[:ns])
    assert data[NODE].x.shape[1] == len(names)


def test_fault_columns_are_set_correctly(c17):
    nid = c17.id_of("G11")
    f = Fault(nid, StuckAt.SA1)
    data = to_heterodata(c17, f)
    col = {n: i for i, n in enumerate(data.feature_names)}
    x = data[NODE].x
    cone = fault_cone(c17, f)
    assert x[nid, col["fault_present"]] == 1
    assert x[nid, col["fault_sa1"]] == 1
    assert x[nid, col["fault_sa0"]] == 0
    assert x[:, col["fault_present"]].sum() == 1
    assert set(torch.nonzero(x[:, col["in_fanin_cone"]]).flatten().tolist()) == \
        set(cone.fanin)
    assert set(torch.nonzero(x[:, col["in_fanout_cone"]]).flatten().tolist()) == \
        set(cone.fanout)


def test_graph_level_fault_fields(c17):
    nid = c17.id_of("G11")
    succ = c17.successors(nid)[0]
    data = to_heterodata(c17, Fault(nid, StuckAt.SA0, succ))
    assert int(data.fault_node) == nid
    assert int(data.fault_type) == 0
    assert int(data.fault_branch_to) == succ
    assert "branch" in data.fault_site


def test_no_fault_leaves_the_fault_block_empty(c17):
    data = to_heterodata(c17, None)
    ns = data.num_structural_features
    assert not data[NODE].x[:, ns:].any()
    assert int(data.fault_node) == -1
    assert int(data.fault_type) == -1
    assert data.fault_site == ""
    assert data[NODE, DRIVE, NODE].edge_attr[:, 1].sum() == 0


def test_edge_attr_marks_the_faulty_wire(c17):
    stem = c17.id_of("G11")
    succ = c17.successors(stem)[0]

    whole = to_heterodata(c17, Fault(stem, StuckAt.SA0))
    assert whole[NODE, DRIVE, NODE].edge_attr[:, 1].sum() == 2

    part = to_heterodata(c17, Fault(stem, StuckAt.SA0, succ))
    marked = torch.nonzero(part[NODE, DRIVE, NODE].edge_attr[:, 1]).flatten()
    assert marked.numel() == 1
    assert c17.edges[int(marked[0])].dst == succ


def test_stem_and_branch_are_distinguishable_everywhere_it_matters(c17):
    """Same site, same polarity, but a branch fault is a different fault.

    The site columns agree, because it is the same driver stuck at the same
    value. What separates them is the fan-out cone (a branch fault starts one
    gate downstream) and, exactly, the set of faulty wires.
    """
    stem = c17.id_of("G11")
    succ = c17.successors(stem)[0]
    a = to_heterodata(c17, Fault(stem, StuckAt.SA0))
    b = to_heterodata(c17, Fault(stem, StuckAt.SA0, succ))
    col = {n: i for i, n in enumerate(a.feature_names)}

    site = [col["fault_present"], col["fault_sa0"], col["fault_sa1"]]
    assert torch.equal(a[NODE].x[:, site], b[NODE].x[:, site])
    assert torch.equal(a[NODE].x[:, [col["in_fanin_cone"]]],
                       b[NODE].x[:, [col["in_fanin_cone"]]])
    assert not torch.equal(a[NODE].x[:, [col["in_fanout_cone"]]],
                           b[NODE].x[:, [col["in_fanout_cone"]]])
    assert not torch.equal(a[NODE, DRIVE, NODE].edge_attr,
                           b[NODE, DRIVE, NODE].edge_attr)


def test_without_cone_columns_only_the_edges_tell_them_apart(c17):
    """The documented behaviour of the cone-free encoder, pinned down."""
    enc = IndicatorFaultEncoder(include_cones=False)
    stem = c17.id_of("G11")
    succ = c17.successors(stem)[0]
    a = to_heterodata(c17, Fault(stem, StuckAt.SA0), fault_encoder=enc)
    b = to_heterodata(c17, Fault(stem, StuckAt.SA0, succ), fault_encoder=enc)
    assert torch.equal(a[NODE].x, b[NODE].x)
    assert not torch.equal(a[NODE, DRIVE, NODE].edge_attr,
                           b[NODE, DRIVE, NODE].edge_attr)


# --------------------------------------------------------------------------
# The typed schema, kept alive so the choice can be ablated
# --------------------------------------------------------------------------


def test_typed_schema_partitions_the_nodes(synth, circuit, flow):
    g, _, _ = synth(circuit, flow)
    data = to_heterodata(g, schema="typed")
    seen = torch.cat([data[t].global_id for t in data.node_types])
    assert sorted(seen.tolist()) == list(range(g.num_nodes))
    assert set(data.node_types) == {n.gate_type for n in g.nodes}


def test_typed_and_unified_carry_the_same_rows(c17):
    f = Fault(c17.id_of("G11"), StuckAt.SA1)
    uni = to_heterodata(c17, f, schema="unified")
    typ = to_heterodata(c17, f, schema="typed")
    assert uni.feature_names == typ.feature_names
    for t in typ.node_types:
        gid = typ[t].global_id
        assert torch.equal(typ[t].x, uni[NODE].x[gid])


def test_typed_schema_keeps_every_edge(synth, circuit, flow):
    g, _, _ = synth(circuit, flow)
    data = to_heterodata(g, schema="typed")
    total = sum(data[r].edge_index.shape[1] for r in data.edge_types if r[1] == DRIVE)
    assert total == g.num_edges


def test_typed_schema_costs_more_relations(c17_nand):
    """The concrete tradeoff, measured on the smallest circuit there is."""
    uni = to_heterodata(c17_nand, schema="unified")
    typ = to_heterodata(c17_nand, schema="typed")
    assert len(uni.edge_types) == 2
    assert len(typ.edge_types) > len(uni.edge_types)
    assert len(typ.node_types) > len(uni.node_types) == 1


def test_unknown_schema_is_refused(c17):
    with pytest.raises(ValueError, match="unknown schema"):
        to_heterodata(c17, schema="bipartite")


def test_justify_mirror_is_enforced(c17):
    data = to_heterodata(c17, schema="unified")
    data[NODE, JUSTIFY, NODE].edge_index = data[NODE, DRIVE, NODE].edge_index.clone()
    with pytest.raises(ValueError, match="not the reversal"):
        check_heterodata(data)


# --------------------------------------------------------------------------
# Dataset wrapper
# --------------------------------------------------------------------------


def test_dataset_yields_one_valid_graph_per_fault(c17_nand):
    ds = CircuitFaultDataset(c17_nand, enumerate_faults(c17_nand))
    assert len(ds) == 34
    for i in (0, 1, len(ds) - 1):
        check_heterodata(ds[i])
    sites = {d.fault_site for d in ds}
    assert len(sites) == 34, "every fault must be distinguishable in the graph"


def test_dataset_honours_a_custom_encoder(c17):
    ds = CircuitFaultDataset(c17, enumerate_faults(c17)[:3],
                             fault_encoder=IndicatorFaultEncoder(include_cones=False))
    data = ds[0]
    assert data.feature_names[data.num_structural_features:] == \
        ["fault_present", "fault_sa0", "fault_sa1"]


def test_dataset_from_verilog(tmp_path):
    ds = CircuitFaultDataset.from_verilog(
        "circuits/c17.v", tmp_path / "c17.json", top="c17", flow="nand")
    assert len(ds) == 34
    check_heterodata(ds[0])
    assert ds.graph.flow == "nand"
