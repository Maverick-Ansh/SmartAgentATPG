"""12. The complete c17 graph, checked against the published netlist.

ISCAS-85 c17 (Brglez & Fujiwara, 1985) is

    INPUT(1) INPUT(2) INPUT(3) INPUT(6) INPUT(7)   OUTPUT(22) OUTPUT(23)
    10 = NAND(1, 3)     16 = NAND(2, 11)    22 = NAND(10, 16)
    11 = NAND(3, 6)     19 = NAND(11, 7)    23 = NAND(16, 19)

and every expected value below is read off those six lines by hand. Three
routes into the graph are checked against it:

  * circuits/c17_gates.v, the netlist instantiated gate by gate: must BE the
    published graph, names included;
  * circuits/c17.v through `abc -g NAND`: must be the same graph up to the
    names abc throws away (an isomorphism that pins PIs and POs);
  * circuits/c17.v through techmap: must be the same graph with each NAND
    spelled AND -> NOT.
"""

from __future__ import annotations

import networkx as nx
import pytest
import torch

from src.dataset import DRIVE, JUSTIFY, NODE, check_heterodata, to_heterodata
from src.fault import Fault, enumerate_faults, fault_cone
from src.graph_builder import GATE, PI, PO, get_fanin_cone, get_fanout_cone
from src.pipeline import fault_conditioned_graph
from src.simulate import is_testable

BENCH = {                       # output net: (gate, inputs) from c17.bench
    "G10": ("NAND", ("G1", "G3")),
    "G11": ("NAND", ("G3", "G6")),
    "G16": ("NAND", ("G2", "G11")),
    "G19": ("NAND", ("G11", "G7")),
    "G22": ("NAND", ("G10", "G16")),
    "G23": ("NAND", ("G16", "G19")),
}
PIS = ["G1", "G2", "G3", "G6", "G7"]
POS = ["G22", "G23"]

EXPECTED_DRIVE = {(a, out) for out, (_, ins) in BENCH.items() for a in ins} | \
    {(o, f"{o}.PO") for o in POS}


def names(g, ids):
    return {g.nodes[i].name for i in ids}


def drive_pairs(g):
    return {(g.nodes[e.src].name, g.nodes[e.dst].name) for e in g.edges}


# --------------------------------------------------------------------------
# The canonical graph, exactly
# --------------------------------------------------------------------------


def test_c17_node_set(c17_gates):
    g = c17_gates
    assert g.num_nodes == 13
    assert [g.nodes[i].name for i in g.pis] == PIS, "port declaration order"
    assert [g.nodes[i].name for i in g.pos] == ["G22.PO", "G23.PO"]
    gates = {n.name: n for n in g.nodes if n.kind == GATE}
    assert set(gates) == set(BENCH)
    for name, n in gates.items():
        assert n.gate_type == "NAND" and n.yosys_type == "$_NAND_"
        assert n.yosys_name == "g" + name[1:], "instance gNN drives net GNN"
    assert {n.kind for n in g.nodes} == {PI, GATE, PO}, "no constants in c17"


def test_c17_drive_edges_are_the_bench_file(c17_gates):
    assert c17_gates.num_edges == 14
    assert drive_pairs(c17_gates) == EXPECTED_DRIVE


def test_c17_justify_edges_are_the_bench_file_reversed(c17_gates):
    data = to_heterodata(c17_gates)
    nm = data[NODE].name
    justify = {(nm[int(a)], nm[int(b)])
               for a, b in data[NODE, JUSTIFY, NODE].edge_index.t()}
    assert justify == {(b, a) for a, b in EXPECTED_DRIVE}
    assert len(justify) == 14


def test_c17_pins_follow_the_bench_operand_order(c17_gates):
    g = c17_gates
    for out, (_, (a, b)) in BENCH.items():
        pins = {p: g.nodes[s].name for p, s in g.input_pins(g.id_of(out)).items()}
        assert pins == {"A": a, "B": b}


def test_c17_fanin_and_fanout(c17_gates):
    g = c17_gates
    fanout = {n.name: n.fanout_count for n in g.nodes}
    fanin = {n.name: n.fanin_count for n in g.nodes}
    assert {k for k, v in fanout.items() if v == 2} == {"G3", "G11", "G16"}
    assert {k for k, v in fanout.items() if v == 0} == {"G22.PO", "G23.PO"}
    assert all(fanin[k] == 0 for k in PIS)
    assert all(fanin[k] == 2 for k in BENCH)
    assert fanin["G22.PO"] == fanin["G23.PO"] == 1


def test_c17_heterodata_summary(c17_gates):
    data = check_heterodata(to_heterodata(c17_gates, Fault.on(c17_gates, "G16", "SA0")))
    assert data.node_types == [NODE]
    assert data.edge_types == [(NODE, DRIVE, NODE), (NODE, JUSTIFY, NODE)]
    assert tuple(data[NODE].x.shape) == (13, len(data.feature_names))
    assert tuple(data[NODE, DRIVE, NODE].edge_index.shape) == (2, 14)
    assert tuple(data[NODE, JUSTIFY, NODE].edge_index.shape) == (2, 14)


# --------------------------------------------------------------------------
# The same graph through Yosys's other routes
# --------------------------------------------------------------------------


def labelled(g):
    """networkx view; PIs/POs keep their names, gates only their type."""
    d = nx.DiGraph()
    for n in g.nodes:
        label = n.name if n.kind in (PI, PO) else n.gate_type
        d.add_node(n.id, label=label)
    d.add_edges_from((e.src, e.dst) for e in g.edges)
    return d


def same_label(a, b):
    return a["label"] == b["label"]


def test_abc_nand_flow_is_isomorphic_to_the_published_netlist(synth, c17_gates):
    g, _, _ = synth("c17", "nand")
    assert nx.is_isomorphic(labelled(g), labelled(c17_gates), node_match=same_label)


def test_techmap_flow_is_the_published_netlist_with_nand_as_and_not(c17):
    """Contract every AND -> NOT pair whose AND feeds only that NOT."""
    d = labelled(c17)
    for n in c17.nodes:
        if n.gate_type != "NOT":
            continue
        (pred,) = c17.predecessors(n.id)
        if c17.nodes[pred].gate_type == "AND" and c17.fanout_count(pred) == 1:
            d = nx.contracted_nodes(d, n.id, pred, self_loops=False)
            d.nodes[n.id]["label"] = "NAND"
            d.nodes[n.id].pop("contraction", None)
    canon = nx.DiGraph()
    for name in PIS:
        canon.add_node(name, label=name)
    for out in BENCH:
        canon.add_node(out, label="NAND")
    for o in POS:
        canon.add_node(f"{o}.PO", label=f"{o}.PO")
    canon.add_edges_from(EXPECTED_DRIVE)
    assert nx.is_isomorphic(d, canon, node_match=same_label)


# --------------------------------------------------------------------------
# Cones, computed by hand from the six equations
# --------------------------------------------------------------------------


HAND_CONES = {
    # fault site:  (FI(s), FO(s))
    "G16": ({"G16", "G2", "G11", "G3", "G6"},
            {"G16", "G22", "G23", "G22.PO", "G23.PO"}),
    "G11": ({"G11", "G3", "G6"},
            {"G11", "G16", "G19", "G22", "G23", "G22.PO", "G23.PO"}),
    "G19": ({"G19", "G11", "G7", "G3", "G6"},
            {"G19", "G23", "G23.PO"}),
    "G10": ({"G10", "G1", "G3"},
            {"G10", "G22", "G22.PO"}),
    "G1": ({"G1"},
           {"G1", "G10", "G22", "G22.PO"}),
    "G3": ({"G3"},
           {"G3", "G10", "G11", "G16", "G19", "G22", "G23", "G22.PO", "G23.PO"}),
}


@pytest.mark.parametrize("site", sorted(HAND_CONES))
@pytest.mark.parametrize("sa", ["SA0", "SA1"])
def test_c17_cones_match_the_hand_computation(c17_gates, site, sa):
    g = c17_gates
    fi, fo = HAND_CONES[site]
    cone = fault_cone(g, Fault.on(g, site, sa))
    assert names(g, cone.fanin) == fi
    assert names(g, cone.fanout) == fo
    assert names(g, cone.union) == fi | fo
    assert names(g, get_fanin_cone(g, site)) == fi
    assert names(g, get_fanout_cone(g, site)) == fo


def test_c17_g16_cone_leaves_four_nodes_out(c17_gates):
    g = c17_gates
    cone = fault_cone(g, Fault.on(g, "G16", "SA0"))
    assert len(cone.union) == 9
    assert names(g, set(range(13)) - cone.union) == {"G1", "G7", "G10", "G19"}


def test_c17_branch_fault_cone(c17_gates):
    g = c17_gates
    cone = fault_cone(g, Fault.on(g, "G11", "SA1", branch_to="G16"))
    assert names(g, cone.fanin) == {"G11", "G3", "G6"}
    assert names(g, cone.fanout) == {"G16", "G22", "G23", "G22.PO", "G23.PO"}
    assert "G19" not in names(g, cone.fanout), "the G11 -> G19 branch is healthy"


# --------------------------------------------------------------------------
# Fault list and the one-call API on c17
# --------------------------------------------------------------------------


def test_c17_has_34_faults_on_17_sites_all_testable(c17_gates):
    faults = enumerate_faults(c17_gates)
    assert len(faults) == 34
    assert len({(f.node, f.branch_to) for f in faults}) == 17
    assert all(is_testable(c17_gates, f) for f in faults)


def test_c17_fault_conditioned_graph_by_net_and_by_instance_name(synth):
    _, _, path = synth("c17_gates", "techmap")
    by_net = fault_conditioned_graph(path, "G16", "SA0")
    by_inst = fault_conditioned_graph(path, "g16", "SA0")
    assert int(by_net.fault_node) == int(by_inst.fault_node)
    assert torch.equal(by_net[NODE].x, by_inst[NODE].x)
    assert by_net[NODE].name[int(by_net.fault_node)] == "G16"
