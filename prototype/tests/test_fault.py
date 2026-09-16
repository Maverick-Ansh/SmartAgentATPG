"""Stuck-at faults, and fan-in / fan-out cones checked against two oracles.

The cone tests deliberately do not re-use our own traversal. They check it
twice: against networkx ancestors/descendants, and against exhaustive fault
simulation, which is ground truth rather than another implementation.
"""

from __future__ import annotations

import networkx as nx
import numpy as np
import pytest

from src.fault import (
    Fault,
    IndicatorFaultEncoder,
    StuckAt,
    enumerate_faults,
    fault_cone,
    faulted_edges,
)
from src.graph_builder import PO
from src.simulate import all_patterns, detects, is_testable, outputs


def as_networkx(g) -> nx.DiGraph:
    d = nx.DiGraph()
    d.add_nodes_from(range(g.num_nodes))
    d.add_edges_from((e.src, e.dst) for e in g.edges)
    return d


# --------------------------------------------------------------------------
# Representation
# --------------------------------------------------------------------------


def test_sa0_and_sa1_are_both_representable(c17):
    nid = c17.id_of("G11")
    f0, f1 = Fault(nid, StuckAt.SA0), Fault(nid, StuckAt.SA1)
    assert int(f0.stuck_at) == 0 and f0.stuck_at.name == "SA0"
    assert int(f1.stuck_at) == 1 and f1.stuck_at.name == "SA1"
    assert f0 != f1
    assert "G11 SA0 (stem)" == f0.describe(c17)
    assert "G11 SA1 (stem)" == f1.describe(c17)


def test_a_branch_fault_is_distinct_from_its_stem(c17):
    stem = c17.id_of("G11")
    branch = c17.successors(stem)[0]
    a, b = Fault(stem, StuckAt.SA1), Fault(stem, StuckAt.SA1, branch)
    assert a != b
    assert not a.is_branch and b.is_branch
    assert "->" in b.site_name(c17)


def test_faults_are_hashable_and_usable_as_keys(c17):
    fs = enumerate_faults(c17)
    assert len(set(fs)) == len(fs)


def test_fault_on_a_primary_output_node_is_refused(c17):
    with pytest.raises(ValueError, match="primary output"):
        Fault(c17.pos[0], StuckAt.SA0).validate(c17)


def test_fault_on_a_branch_that_does_not_exist_is_refused(c17):
    a, b = c17.id_of("G1"), c17.id_of("G7")
    with pytest.raises(ValueError, match="does not drive"):
        Fault(a, StuckAt.SA0, b).validate(c17)


def test_out_of_range_node_is_refused(c17):
    with pytest.raises(ValueError, match="out of range"):
        Fault(c17.num_nodes + 5, StuckAt.SA0).validate(c17)


# --------------------------------------------------------------------------
# Fault lists
# --------------------------------------------------------------------------


def test_canonical_c17_has_34_stuck_at_faults(c17_nand):
    """11 driven nets, three of them with fanout 2, so 17 sites and 34 faults.

    This is the uncollapsed total the ISCAS-85 literature reports for c17.
    """
    faults = enumerate_faults(c17_nand)
    assert len(faults) == 34
    assert len({(f.node, f.branch_to) for f in faults}) == 17


def test_fault_list_matches_the_site_count(synth, circuit, flow):
    g, _, _ = synth(circuit, flow)
    expected_sites = 0
    for n in g.nodes:
        if n.kind == PO:
            continue
        fo = len(set(g.successors(n.id)))
        expected_sites += 1 + (fo if fo > 1 else 0)
    faults = enumerate_faults(g)
    assert len(faults) == 2 * expected_sites
    assert {f.stuck_at for f in faults} == {StuckAt.SA0, StuckAt.SA1}


def test_branches_can_be_switched_off(c17_nand):
    stems = enumerate_faults(c17_nand, include_branches=False)
    assert len(stems) == 2 * 11        # one site per driven net
    assert all(not f.is_branch for f in stems)


def test_no_fault_targets_a_primary_output_node(synth, circuit, flow):
    g, _, _ = synth(circuit, flow)
    for f in enumerate_faults(g):
        assert g.nodes[f.node].kind != PO
        f.validate(g)


# --------------------------------------------------------------------------
# Cones, checked against networkx
# --------------------------------------------------------------------------


def test_cones_agree_with_networkx(synth, circuit, flow):
    g, _, _ = synth(circuit, flow)
    d = as_networkx(g)
    for f in enumerate_faults(g):
        cone = fault_cone(g, f)
        assert cone.fanin == frozenset(nx.ancestors(d, f.node) | {f.node})
        seed = f.node if f.branch_to is None else f.branch_to
        assert cone.fanout == frozenset(nx.descendants(d, seed) | {seed})


def test_stem_cone_covers_every_branch_cone(c17):
    stem = c17.id_of("G11")
    whole = fault_cone(c17, Fault(stem, StuckAt.SA0))
    for succ in c17.successors(stem):
        part = fault_cone(c17, Fault(stem, StuckAt.SA0, succ))
        assert part.fanin == whole.fanin, "excitation needs the same fan-in cone"
        assert part.fanout < whole.fanout, "one branch propagates less than all"
        assert stem not in part.fanout, "the driver is upstream of a branch fault"


def test_cone_contains_the_site_and_reaches_the_boundary(synth, circuit, flow):
    g, _, _ = synth(circuit, flow)
    for f in enumerate_faults(g):
        cone = fault_cone(g, f)
        assert f.node in cone.fanin
        assert f.node in cone.union
        # a fan-in cone bottoms out at primary inputs or constants
        roots = {n for n in cone.fanin if g.fanin_count(n) == 0}
        assert roots, "fan-in cone with no source"
        assert cone.sizes["union"] == len(cone.union)


def test_cone_mask_marks_exactly_the_union(c17):
    f = Fault(c17.id_of("G11"), StuckAt.SA1)
    cone = fault_cone(c17, f)
    mask = cone.mask(c17)
    assert mask.shape == (c17.num_nodes,)
    assert set(np.flatnonzero(mask)) == set(cone.union)


def test_c17_stem_cone_is_the_hand_computed_one(c17):
    """G11 is driven by G3 and G6 and feeds both outputs. Checked by hand."""
    cone = fault_cone(c17, Fault(c17.id_of("G11"), StuckAt.SA1))
    fanin = {c17.nodes[i].name for i in cone.fanin}
    assert fanin == {"G11", "n10", "G3", "G6"}
    assert {c17.nodes[i].name for i in cone.observable_outputs(c17)} == \
        {"G22.PO", "G23.PO"}
    assert {"G1", "G2", "G7"}.isdisjoint(fanin)


# --------------------------------------------------------------------------
# Cones, checked against exhaustive fault simulation
# --------------------------------------------------------------------------


def test_only_the_fanout_cone_can_ever_change(c17):
    """Ground truth: simulate every fault under every pattern.

    Nothing outside FO(fault) may differ, and any output that does differ must
    be in FO. This is the property the cone truncation relies on.
    """
    from src.simulate import simulate

    for f in enumerate_faults(c17):
        cone = fault_cone(c17, f)
        for pattern in all_patterns(c17):
            good = simulate(c17, pattern)
            bad = simulate(c17, pattern, f)
            changed = {n for n in good if good[n] != bad[n]}
            assert changed <= set(cone.fanout), (
                f"{f.describe(c17)} changed a node outside its fan-out cone")


def test_a_fault_with_no_observable_output_is_untestable(synth, circuit, flow):
    g, _, _ = synth(circuit, flow)
    for f in enumerate_faults(g):
        if not fault_cone(g, f).observable_outputs(g):
            assert not is_testable(g, f)


def test_detection_only_happens_at_outputs_inside_the_cone(c17):
    for f in enumerate_faults(c17):
        cone = fault_cone(c17, f)
        allowed = {c17.nodes[i].name for i in cone.observable_outputs(c17)}
        for pattern in all_patterns(c17):
            good, bad = outputs(c17, pattern), outputs(c17, pattern, f)
            differing = {k for k in good if good[k] != bad[k]}
            assert differing <= allowed


def test_c17_is_fully_testable(c17_nand):
    """Every stuck-at fault on c17 has a test. No redundancy to discover."""
    assert all(is_testable(c17_nand, f) for f in enumerate_faults(c17_nand))


def test_a_stem_fault_poisons_every_branch(c17):
    stem = c17.id_of("G11")
    assert faulted_edges(c17, Fault(stem, StuckAt.SA0)) == set(c17.fanout[stem])
    for succ in c17.successors(stem):
        bad = faulted_edges(c17, Fault(stem, StuckAt.SA0, succ))
        assert len(bad) == 1
        assert c17.edges[next(iter(bad))].dst == succ
    assert faulted_edges(c17, None) == set()


def test_stem_and_branch_faults_can_differ_in_simulation(c17):
    """The distinction is not cosmetic: it changes what the circuit computes."""
    stem = c17.id_of("G11")
    succ = c17.successors(stem)[0]
    whole = Fault(stem, StuckAt.SA1)
    part = Fault(stem, StuckAt.SA1, succ)
    assert any(outputs(c17, p, whole) != outputs(c17, p, part)
               for p in all_patterns(c17))


# --------------------------------------------------------------------------
# Fault conditioning of the features
# --------------------------------------------------------------------------


def test_indicator_encoder_marks_site_polarity_and_cones(c17):
    enc = IndicatorFaultEncoder()
    assert enc.feature_names == ("fault_present", "fault_sa0", "fault_sa1",
                                 "in_fanin_cone", "in_fanout_cone")
    nid = c17.id_of("G11")
    f = Fault(nid, StuckAt.SA1)
    x = enc(c17, f)
    cone = fault_cone(c17, f)
    assert x.shape == (c17.num_nodes, 5)
    assert x[:, 0].sum() == 1 and x[nid, 0] == 1
    assert x[:, 1].sum() == 0, "SA1 must not light the SA0 column"
    assert x[nid, 2] == 1
    assert set(np.flatnonzero(x[:, 3])) == set(cone.fanin)
    assert set(np.flatnonzero(x[:, 4])) == set(cone.fanout)


def test_sa0_and_sa1_encode_to_different_columns(c17):
    enc = IndicatorFaultEncoder()
    nid = c17.id_of("G11")
    a = enc(c17, Fault(nid, StuckAt.SA0))
    b = enc(c17, Fault(nid, StuckAt.SA1))
    assert a[nid, 1] == 1 and a[nid, 2] == 0
    assert b[nid, 1] == 0 and b[nid, 2] == 1


def test_no_fault_encodes_to_all_zeros(c17):
    x = IndicatorFaultEncoder()(c17, None)
    assert x.shape == (c17.num_nodes, 5)
    assert not x.any()


def test_encoder_is_swappable(c17):
    """The seam exists: a different encoder changes width and column names."""
    enc = IndicatorFaultEncoder(include_cones=False)
    assert enc.feature_names == ("fault_present", "fault_sa0", "fault_sa1")
    assert enc(c17, Fault(c17.id_of("G11"), StuckAt.SA1)).shape == \
        (c17.num_nodes, 3)
