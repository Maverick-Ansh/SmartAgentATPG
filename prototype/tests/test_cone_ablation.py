"""The no-cone-flags ablation removes exactly the cone columns, and nothing else.

Stage 2 node features carry `in_fanin_cone` and `in_fanout_cone`, so a probe
asking "is this node in the fault's cone?" could be answered by reading x. The
ablation drops those two columns (Stage 2's own `include_cones=False`), and
these tests pin down what the model is still given:

  * the structural features, unchanged (type one-hot, PI/PO, log degrees)
  * the site's own three fault bits: fault_present, fault_sa0, fault_sa1
  * the graph, unchanged: the same DRIVE and JUSTIFY edges

and that NOTHING else in x depends on the fault. The probe script's item
builder is tested too, since that is the code path the experiment runs.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

import pytest
import torch

from src.dataset import DRIVE, JUSTIFY, NODE, to_heterodata
from src.fault import IndicatorFaultEncoder, enumerate_faults

ROOT = Path(__file__).resolve().parent.parent
CONE_COLS = ("in_fanin_cone", "in_fanout_cone")
FAULT_COLS = ("fault_present", "fault_sa0", "fault_sa1")


def _no_cones(g, f=None):
    return to_heterodata(g, f, fault_encoder=IndicatorFaultEncoder(include_cones=False))


def test_exactly_the_two_cone_columns_are_removed(c17_gates):
    g = c17_gates
    for f in enumerate_faults(g):
        on, off = to_heterodata(g, f), _no_cones(g, f)
        assert set(on.feature_names) - set(off.feature_names) == set(CONE_COLS)
        assert set(off.feature_names) <= set(on.feature_names)
        keep = [on.feature_names.index(n) for n in off.feature_names]
        assert torch.equal(off[NODE].x, on[NODE].x[:, keep])
        for r in (DRIVE, JUSTIFY):
            assert torch.equal(off[NODE, r, NODE].edge_index, on[NODE, r, NODE].edge_index)


def test_without_cones_the_only_fault_information_is_the_site(c17_gates, synth):
    """x(fault) - x(no fault) is non-zero only in the site's row and only in
    the three fault columns: no column anywhere else depends on the fault.
    With the cones on, the same difference reaches the whole cone (so the test
    is not vacuous)."""
    for g in (c17_gates, synth("mux_xor")[0]):
        clean = _no_cones(g)[NODE].x
        cols = [clean.size(1) - 3 + i for i in range(3)]
        assert _no_cones(g).feature_names[-3:] == list(FAULT_COLS)
        for f in enumerate_faults(g):
            diff = (_no_cones(g, f)[NODE].x - clean) != 0
            rows, c = torch.nonzero(diff, as_tuple=True)
            assert set(rows.tolist()) == {f.node}
            assert set(c.tolist()) <= set(cols)
            on = to_heterodata(g, f)[NODE].x - to_heterodata(g)[NODE].x
            assert (on != 0).any(-1).sum() > 1


def test_stem_and_branch_faults_collide_without_cones(c17_gates):
    """Why the ablation uses stem faults: G11 stem SA1 and G11 -> G16 SA1 have
    the same x once the cones are gone (they differ only in FO(s), and in the
    edge features, which are off)."""
    g = c17_gates
    stem = next(f for f in enumerate_faults(g)
                if g.nodes[f.node].name == "G11" and f.branch_to is None and f.stuck_at == 1)
    branch = next(f for f in enumerate_faults(g)
                  if g.nodes[f.node].name == "G11" and f.branch_to is not None
                  and f.stuck_at == 1)
    assert torch.equal(_no_cones(g, stem)[NODE].x, _no_cones(g, branch)[NODE].x)
    assert not torch.equal(to_heterodata(g, stem)[NODE].x, to_heterodata(g, branch)[NODE].x)


@pytest.fixture(scope="module")
def probe():
    sys.path.insert(0, str(ROOT / "scripts"))
    import hgat_depth_probe
    return hgat_depth_probe


def test_the_probe_items_use_the_mask(probe, tmp_path):
    items = probe.build_items(["c17"], 6, "techmap", random.Random(0), tmp_path, True)
    assert len(items) == 6
    for it in items:
        on, off = it["x"][True], it["x"][False]
        assert on.size(1) == 31 and off.size(1) == 29
        # the no-cone x is the cone x minus columns 29, 30 (the cone flags)
        assert torch.equal(off, on[:, :29])
        names = to_heterodata(probe.load("c17", "techmap", tmp_path)).feature_names
        assert tuple(names[29:]) == CONE_COLS
        # stem faults only, as the cones experiment requires
        assert "(stem)" in it["fault"]


def test_probe_level_bins_and_bands(probe):
    import numpy as np
    lv = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 11, 12, 15, 16, 23, 24, 31, 32, 47, 48, 240])
    assert probe.level_bin(lv).tolist() == \
        [0, 1, 2, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11]
    assert len(probe.LEVEL_BINS) == 12 and probe.LEVEL_BINS[-1] == "48+"
    hops = np.array([0, 3, 4, 7, 8, 15, 16, 31, 32, 47, 48, 500, np.inf])
    assert probe.band_of(hops).tolist() == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, -1]
