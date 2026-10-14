"""Stage 6.5: flip refinement, sampling streams, simulator-call accounting,
flow switching, cross-flow fault mapping, learning-curve snapshots."""

from __future__ import annotations

import itertools
import random
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from src.fault import enumerate_faults  # noqa: E402
from src.podem import pi_order, to_pattern  # noqa: E402
from src.ppo_atpg import ExactReward  # noqa: E402
from src.refine import (first_of_m_accounting, first_success, flip, flip_order,  # noqa: E402
                        flip_outcomes, random_stream, refine, refine_accounting, relevant_pis,
                        sample_stream, single_flip_candidates)
from src.simulate import detects  # noqa: E402
from src.vector_data import build_examples, circuit_tensors  # noqa: E402

CA0 = ROOT / "results/stage6/ckpt/independent_care_sur0.1_1c_5000_s0_enc-topo_data-syn.pt"


@pytest.fixture(scope="module")
def c17(synth):
    g = synth("c17", "techmap")[0]
    ct = circuit_tensors(g)
    exs = build_examples(ct, enumerate_faults(g))
    return g, ct, [e for e in exs if e.status == "detected"]


def all_vectors(n):
    return [list(v) for v in itertools.product((0, 1), repeat=n)]


# ---------------------------------------------------------------- candidates

def test_flip_and_candidates_do_not_touch_the_input():
    v = [0, 1, 1, 0]
    c = single_flip_candidates(v, [2, 0])
    assert v == [0, 1, 1, 0]
    assert c == [[0, 1, 0, 0], [1, 1, 1, 0]]
    assert flip(v, 3) == [0, 1, 1, 1]


def test_flip_orders():
    p = [0.875, 0.625, 0.5, 0.125, 0.375]                       # exact in binary
    assert flip_order("confidence", p) == [2, 1, 4, 0, 3]       # |p-.5| .375 .125 0 .375 .125, ties by index
    assert flip_order("relevant", p, relevant=[0, 3, 4]) == [4, 0, 3]
    r0, r1 = flip_order("random", p, seed=1), flip_order("random", p, seed=1)
    assert r0 == r1 and sorted(r0) == list(range(5))
    assert flip_order("random", list(range(30)), seed=2) != flip_order("random", list(range(30)), seed=3)
    with pytest.raises(ValueError):
        flip_order("relevant", p)


def test_first_success():
    assert first_success([0, 0, 1, 1]) == 2
    assert first_success([0, 0, 1, 1], budget=2) == -1
    assert first_success([]) == -1


# ---------------------------------------------------------------- exact reward

def test_flip_outcomes_are_exact_single_fault_simulation(c17):
    """flip_outcomes (bit-parallel ExactReward) == simulate.detects on every
    flipped vector, for every detected fault of c17 and every input vector."""
    g, ct, exs = c17
    reward = ExactReward({ct.name: ct})
    for ex in exs:
        for v in all_vectors(len(g.pis)):
            out = flip_outcomes(reward, ex, v)
            ref = [int(detects(g, ex.fault, to_pattern(g, flip(v, i)))) for i in range(len(v))]
            assert out == ref


def test_reward_of_the_policy_vector_is_detects(c17):
    g, ct, exs = c17
    reward = ExactReward({ct.name: ct})
    for ex in exs:
        vs = all_vectors(len(g.pis))
        r = reward([ex], [vs])[0]
        assert r == [int(detects(g, ex.fault, to_pattern(g, v))) for v in vs]


def test_flipping_a_pi_outside_the_support_never_changes_detection(c17):
    """For every fault and every vector: a PI outside relevant_pis() flips the
    outcome of NO vector, so for a failing vector every detecting flip is a
    relevant PI (the pruning loses nothing)."""
    g, ct, exs = c17
    reward = ExactReward({ct.name: ct})
    for ex in exs:
        rel = set(relevant_pis(g, ex.fault))
        assert rel and rel < set(range(len(g.pis))) or len(rel) == len(g.pis)
        for v in all_vectors(len(g.pis)):
            det = reward([ex], [[v]])[0][0]
            out = flip_outcomes(reward, ex, v)
            assert all(out[i] == det for i in range(len(v)) if i not in rel)
            if not det:
                assert {i for i, o in enumerate(out) if o} <= rel


# ---------------------------------------------------------------- accounting

@pytest.mark.parametrize("budget", [0, 1, 2, 3, None])
def test_refine_accounting_equals_the_procedure(c17, budget):
    g, ct, exs = c17
    reward = ExactReward({ct.name: ct})
    rng = random.Random(0)
    for ex in exs:
        for v in rng.sample(all_vectors(len(g.pis)), 8):
            p = [rng.random() for _ in v]
            order = flip_order("confidence", p)
            det = bool(reward([ex], [[v]])[0][0])
            got = refine_accounting(det, flip_outcomes(reward, ex, v), order, budget)
            r = refine(reward, ex, v, order, budget)
            assert got == (r["detected"], r["calls"])
            assert r["calls"] <= 1 + (len(order) if budget is None else budget)
            if r["detected"]:
                assert reward([ex], [[r["vector"]]])[0][0] == 1
            if det:
                assert r["vector"] == v and r["calls"] == 1      # never touches a detecting vector
            elif r["flipped"] is not None:
                assert sum(a != b for a, b in zip(r["vector"], v)) == 1


def test_best_of_m_accounting_is_bounded():
    assert first_of_m_accounting(0, 8) == (True, 1)
    assert first_of_m_accounting(7, 8) == (True, 8)
    assert first_of_m_accounting(8, 8) == (False, 8)
    assert first_of_m_accounting(-1, 32) == (False, 32)


def test_ca_only_and_refined_are_counted_separately():
    """The refined detection may only add faults on top of the policy's own:
    a fault the policy detects costs 1 call and is detected either way; a fault
    found only by a flip is credited to refinement, never to det."""
    det = [True, False, False]
    outcomes = [[0, 0], [0, 1], [0, 0]]
    order = [0, 1]
    ref = [refine_accounting(d, o, order, None) for d, o in zip(det, outcomes)]
    assert [r[0] for r in ref] == [True, True, False]
    assert [r[1] for r in ref] == [1, 3, 3]
    assert sum(det) == 1                                           # CA-only unchanged


# ---------------------------------------------------------------- streams

def test_sample_stream_is_reproducible():
    z = torch.randn(40)
    a = sample_stream(z, 16, torch.Generator().manual_seed(777))
    b = sample_stream(z, 16, torch.Generator().manual_seed(777))
    c = sample_stream(z, 16, torch.Generator().manual_seed(778))
    assert torch.equal(a, b) and not torch.equal(a, c)
    assert a.shape == (16, 40) and set(a.unique().tolist()) <= {0.0, 1.0}
    p = torch.sigmoid(z)
    big = sample_stream(z, 4000, torch.Generator().manual_seed(1)).mean(0)
    assert (big - p).abs().max() < 0.05                            # Bernoulli(sigmoid z)


def test_random_stream_is_reproducible():
    assert random_stream(10, 5, 3) == random_stream(10, 5, 3)
    assert random_stream(10, 5, 3) != random_stream(10, 5, 4)
    assert all(len(v) == 10 for v in random_stream(10, 5, 3))


def test_analyse_flips_matches_flip_outcomes(c17):
    from stage65_eval import analyse_flips
    g, ct, exs = c17
    reward = ExactReward({ct.name: ct})
    names = {p: g.nodes[p].name for p in g.pis}
    for ex in exs:
        for v in all_vectors(len(g.pis)):
            if reward([ex], [[v]])[0][0]:
                continue
            a = analyse_flips(g, pi_order(g), names, ex, v)
            out = flip_outcomes(reward, ex, v)
            assert a["fix"] == [i for i, o in enumerate(out) if o]
            assert a["activated"] == (g_value(g, v, ex.fault.node) != int(ex.fault.stuck_at))


def g_value(g, v, node):
    from src.simulate import simulate
    return simulate(g, to_pattern(g, v))[node]


# ---------------------------------------------------------------- PI order, flows

def test_pi_order_is_port_order_and_the_same_in_every_flow(synth):
    names = None
    for flow in ("techmap", "gates", "nand", "aig"):
        g = synth("c17", flow)[0]
        order = pi_order(g)
        assert order == sorted(g.pis) == list(range(len(g.pis)))   # PIs are created first
        n = [g.nodes[p].name for p in order]
        names = names or n
        assert n == names


@pytest.mark.parametrize("flow", ["gates", "nand", "aig"])
def test_flows_are_equivalent_exhaustively(synth, flow):
    from src.simulate import simulate
    t, g = synth("c17", "techmap")[0], synth("c17", flow)[0]
    for v in all_vectors(len(t.pis)):
        a, b = simulate(t, to_pattern(t, v)), simulate(g, to_pattern(g, v))
        assert [a[o] for o in t.pos] == [b[o] for o in g.pos]
        assert [t.nodes[o].name for o in t.pos] == [g.nodes[o].name for o in g.pos]


def test_use_flow_repoints_and_restores_the_loaders():
    import hgat_sweep
    import stage4_train
    import stage45_train
    import stage6_build
    import stage6_train
    from stage65_data import FLOW_ROOT, use_flow
    orig = stage6_build.load_any
    use_flow("aig")
    try:
        assert stage4_train.DATA == FLOW_ROOT / "aig" / "stage4" == stage45_train.DATA
        assert stage6_train.SYN_DATA == FLOW_ROOT / "aig" / "synth"
        assert stage4_train.load is not hgat_sweep.load
    finally:
        use_flow("techmap")
    assert stage4_train.DATA == ROOT / "build" / "stage4" == stage45_train.DATA
    assert stage6_train.SYN_DATA == ROOT / "build" / "stage6" / "synth"
    assert stage4_train.load is hgat_sweep.load
    assert stage6_build.load_any is orig
    with pytest.raises(ValueError):
        use_flow("no-such-flow")


def test_run_tag_names_the_flow():
    from stage65_train import run_tag
    assert run_tag("topo", "syn", "techmap") == "_enc-topo_data-syn"        # = Stage 6's tag
    assert run_tag("hgat", "orig", "aig") == "_enc-hgat_data-orig_flow-aig"
    import stage6_train
    assert stage6_train.encoder_of(dict(tag=run_tag("topo", "syn", "aig"))) == "topo"


# ---------------------------------------------------------------- fault mapping

@pytest.mark.parametrize("flow", ["gates", "nand", "aig"])
def test_boundary_faults_map_and_detect_identically(synth, flow):
    """PI-stem and PO-line faults are the same logical fault in every flow:
    identical detecting sets over ALL input vectors of c17."""
    from stage65_flow_map import boundary_faults
    t, g = synth("c17", "techmap")[0], synth("c17", flow)[0]
    bt, _ = boundary_faults(t)
    bg, _ = boundary_faults(g)
    assert set(bt) == set(bg)
    assert len(bt) == 2 * (len(t.pis) + len(t.pos))
    for k in bt:
        for v in all_vectors(len(t.pis)):
            assert detects(t, bt[k], to_pattern(t, v)) == detects(g, bg[k], to_pattern(g, v)), k


def test_po_line_of_a_shared_net_is_a_branch_fault(synth):
    from stage65_flow_map import boundary_faults
    g = synth("c17", "techmap")[0]
    b, _ = boundary_faults(g)
    for k, f in b.items():
        if k[0] == "PO":
            po = g.id_of(k[1])
            d = f.node
            assert po in g.successors(d)
            assert (f.branch_to == po) == (len(g.successors(d)) > 1)
        else:
            assert f.branch_to is None and g.nodes[f.node].kind == "PI"


def test_internal_faults_are_not_matched_by_node_id(synth):
    """The same node id is a different net after abc: matching internal faults
    by id would compare different faults. At least one id-matched internal
    fault of c17 detects differently under aig (so the protocol must not)."""
    t, g = synth("c17", "techmap")[0], synth("c17", "aig")[0]
    from src.fault import Fault
    diff = 0
    for f in enumerate_faults(t):
        if t.nodes[f.node].kind == "PI" or f.node >= g.num_nodes or f.branch_to is not None:
            continue
        h = Fault(f.node, f.stuck_at, None)
        if g.nodes[h.node].kind == "PO":
            continue
        for v in all_vectors(len(t.pis)):
            if detects(t, f, to_pattern(t, v)) != detects(g, h, to_pattern(g, v)):
                diff += 1
                break
    assert diff > 0


# ---------------------------------------------------------------- trainer + checkpoints

def test_snapshots_must_be_on_evaluation_steps(monkeypatch):
    import stage45_train as s45
    monkeypatch.setattr(sys, "argv", ["x", "--steps", "1000", "--snapshots", "300"])
    with pytest.raises(ValueError):
        s45.main()
    monkeypatch.setattr(sys, "argv", ["x", "--steps", "1000", "--snapshots", "1250"])
    with pytest.raises(ValueError):
        s45.main()


@pytest.mark.skipif(not CA0.exists(), reason="Stage 6 CA checkpoint not present")
def test_snapshot_format_loads_and_reproduces_deterministically(c17, tmp_path):
    """A Stage 6.5 snapshot (state + current + args) loads strictly through the
    same loader as every earlier checkpoint, and two loads give bit-identical
    outputs (CPU)."""
    import stage45_train as s45
    from stage6_train import load_policy
    g, ct, exs = c17
    ck = torch.load(CA0, map_location="cpu", weights_only=False)
    snap = dict(state=ck["state"], current=ck["state"], args=ck["args"], best_step=ck["best_step"],
                step=2500, minutes=1.0)
    path = tmp_path / "snap_at2500.pt"
    torch.save(snap, path)
    in_dim = ct.x_struct.size(1) + exs[0].fault_x.size(1)
    cdev = {ct.name: ct}
    outs = []
    for p in (CA0, path, path):
        pol = load_policy(p, in_dim, "cpu")
        probs, _, _ = s45.predict(pol, exs, cdev, torch.device("cpu"))
        outs.append(torch.cat(probs))
    assert torch.equal(outs[0], outs[1]) and torch.equal(outs[1], outs[2])


def test_heldout_sets_never_share_faults_with_training():
    pytest.importorskip("torch_geometric")
    if not (ROOT / "build" / "stage4" / "c6288.pt").exists():
        pytest.skip("Stage 4 datasets not built")
    from stage65_data import load_eval_sets
    circuits, train, sets = load_eval_sets("techmap")
    tk = {e.key for e in train}
    tc = {e.circuit for e in train}
    for name, items in sets.items():
        assert not (tk & {e.key for e in items}), name
        if name.startswith(("test-circuit:", "synval:")):
            assert not (tc & {e.circuit for e in items}), name
