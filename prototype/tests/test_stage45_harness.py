"""Stage 4.5: the shared training / evaluation harness (scripts/stage45_train.py)
and the simulation-verified failure analysis (scripts/stage45_failures.py).

Every Stage 4.5 model is trained and scored by these functions, so they are
tested directly: the scoring must come from exact simulation, be deterministic,
put hard faults in the right bucket, and refuse a multi-target file that does
not match the data it is used with. The failure classes must agree with brute
force simulation.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

import pytest
import torch

from src.dataset import DRIVE, JUSTIFY
from src.fault import enumerate_faults
from src.pi_interaction import InteractionVectorPolicy
from src.simulate import simulate
from src.podem import pi_order
from src.vector_data import build_examples, circuit_tensors, collate, detected_by
from src.vector_policy import VectorPolicy, stage35_encoder

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import stage45_failures as fl  # noqa: E402
import stage45_train as h  # noqa: E402

REL = (DRIVE, JUSTIFY)
CPU = torch.device("cpu")


@pytest.fixture(scope="module")
def c17(request):
    synth = request.getfixturevalue("synth")
    g = synth("c17", "techmap")[0]
    ct = circuit_tensors(g)
    exs = build_examples(ct, enumerate_faults(g))
    assert all(e.status == "detected" for e in exs)
    return g, ct, exs


def in_dim(ct, exs):
    return ct.x_struct.size(1) + exs[0].fault_x.size(1)


# ---------------------------------------------------------------- the models


def test_independent_head_is_the_stage4_policy(c17):
    _, ct, exs = c17
    a = h.make_policy("independent", in_dim(ct, exs), seed=0)
    b = VectorPolicy(stage35_encoder(in_dim(ct, exs), REL))
    assert type(a) is VectorPolicy
    assert {k: v.shape for k, v in a.state_dict().items()} == \
        {k: v.shape for k, v in b.state_dict().items()}
    enc = a.encoder
    assert (enc.num_steps, enc.shared_weights, enc.input_injection) == (32, True, True)


def test_seed_fixes_the_initialisation(c17):
    _, ct, exs = c17
    for head in ("independent", "interaction"):
        a = h.make_policy(head, in_dim(ct, exs), seed=3).state_dict()
        b = h.make_policy(head, in_dim(ct, exs), seed=3).state_dict()
        assert all(torch.equal(a[k], b[k]) for k in a)


def test_fwd_dispatches_pi_graph_only_to_the_interaction_head(c17):
    _, ct, exs = c17
    ind = h.make_policy("independent", in_dim(ct, exs), 0).eval()
    inter = h.make_policy("interaction", in_dim(ct, exs), 0).eval()
    assert isinstance(inter, InteractionVectorPolicy)
    assert not h.takes_pi_graph(ind) and h.takes_pi_graph(inter)
    for m in (ind, inter):
        b = collate(exs[:7], {ct.name: ct}, m.relations)
        assert h.fwd(m, b).shape == (7 * len(pi_order(ct.graph)),)


# ---------------------------------------------------------------- scoring


def test_predict_splits_probabilities_per_example_in_pi_order(c17):
    _, ct, exs = c17
    m = h.make_policy("independent", in_dim(ct, exs), 0)
    probs, full, care = h.predict(m, exs[:9], {ct.name: ct}, CPU, bs=4)
    assert len(probs) == 9 and all(p.shape == (5,) for p in probs)
    assert all(torch.isfinite(p).all() and ((p >= 0) & (p <= 1)).all() for p in probs)
    assert full > 0 and care > 0
    one, _, _ = h.predict(m, exs[3:4], {ct.name: ct}, CPU)
    assert torch.allclose(one[0], probs[3], atol=1e-6)


def test_score_rows_detection_is_exact_simulation(c17):
    _, ct, exs = c17
    rng = random.Random(0)
    probs = [torch.tensor([rng.random() for _ in range(5)]) for _ in exs]
    rows = h.score_rows(exs, probs, {ct.name: ct})
    for ex, p, r in zip(exs, probs, rows):
        v = (p >= 0.5).long().tolist()
        assert r["det"] == detected_by(ct, ex.fault, v)
        assert r["exact"] == (v == ex.target.tolist())
        wrong = [i for i in range(5) if ex.care[i] and v[i] != ex.target[i]]
        assert r["n_wrong"] == len(wrong)
        assert r["cube"] == (not wrong)
    s = h.summarise(rows)
    assert s["n"] == len(exs)
    assert s["detection"] == pytest.approx(sum(r["det"] for r in rows) / len(rows))


def test_the_teacher_vector_scores_perfectly(c17):
    _, ct, exs = c17
    probs = [e.target.float() for e in exs]
    s = h.summarise(h.score_rows(exs, probs, {ct.name: ct}))
    assert s["detection"] == s["exact"] == s["cube"] == s["care_acc"] == 1.0
    assert s["wrong_bits"] == 0 and s["wrong_conf_mean"] is None


def test_a_cube_match_that_does_not_detect_is_an_error(c17):
    """If the scorer ever says 'matches PODEM's cube' but the simulator says
    'not detected', the target or the simulator is broken: it must raise."""
    _, ct, exs = c17
    a, b = exs[0], next(e for e in exs if not detected_by(ct, e.fault, exs[0].target.tolist()))
    import dataclasses
    forged = dataclasses.replace(b, target=a.target.clone(), care=torch.ones(5, dtype=torch.bool))
    with pytest.raises(AssertionError, match="does not detect"):
        h.score_rows([forged], [a.target.float()], {ct.name: ct})


def test_hard_bucket_uses_the_random_detection_probability(c17):
    _, ct, exs = c17
    probs = [e.target.float() for e in exs[:6]]
    prand = {e.key: (0.001 if i < 2 else 0.5) for i, e in enumerate(exs[:6])}
    s = h.summarise(h.score_rows(exs[:6], probs, {ct.name: ct}, prand))
    assert s["hard_n"] == 2 and s["hard_detection"] == 1.0
    assert s["random"] == pytest.approx((2 * 0.001 + 4 * 0.5) / 6)


def test_evaluate_is_deterministic(c17):
    _, ct, exs = c17
    m = h.make_policy("interaction", in_dim(ct, exs), 1)
    sets = {"test-fault": exs[:20], f"test-circuit:{ct.name}": exs[20:]}
    prand = {e.key: 0.3 for e in exs}
    _, r1 = h.evaluate(m, sets, {ct.name: ct}, CPU, {ct.name: ct}, prand, None)
    _, r2 = h.evaluate(m, sets, {ct.name: ct}, CPU, {ct.name: ct}, prand, None)
    assert r1 == r2
    assert r1["held-out (all)"]["n"] == len(exs) - 20
    assert r1["test-fault"]["n"] == 20


# ---------------------------------------------------------------- multi-target file


def test_load_multi_refuses_a_row0_that_is_not_the_stage4_target(c17, tmp_path, monkeypatch):
    _, ct, exs = c17
    monkeypatch.setattr(h, "BUILD", tmp_path)
    (tmp_path / "multi").mkdir()
    ex = exs[0]
    good = {ex.key: (torch.stack([ex.target, 1 - ex.target]), torch.stack([ex.care, ex.care]))}
    torch.save(dict(targets=good, stats={}), tmp_path / "multi" / "c17.pt")
    m = h.load_multi(["c17"], exs)
    assert m[ex.key].num == 2
    bad = {ex.key: (torch.stack([1 - ex.target]), torch.stack([ex.care]))}
    torch.save(dict(targets=bad, stats={}), tmp_path / "multi" / "c17.pt")
    with pytest.raises(AssertionError, match="row 0"):
        h.load_multi(["c17"], exs)


# ---------------------------------------------------------------- surrogate in the loss


def test_surrogate_loss_reaches_every_weight_and_is_finite(c17):
    _, ct, exs = c17
    m = h.make_policy("independent", in_dim(ct, exs), 0).train()
    sur = h.Surrogate({ct.name: ct}, CPU)
    items = exs[:16]
    b = collate(items, {ct.name: ct}, m.relations)
    loss, s = sur(h.fwd(m, b), b, items)
    assert torch.isfinite(loss) and ((s >= 0) & (s <= 1)).all()
    assert not s.requires_grad
    loss.backward()
    for n, p in m.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), n
    assert sum(float(p.grad.abs().sum()) for p in m.parameters()) > 0


def test_surrogate_at_saturated_outputs_equals_exact_detection(c17):
    """At (near-)binary outputs the soft simulator must agree with the exact
    simulator; scoring never uses it, only the loss does."""
    _, ct, exs = c17
    sur = h.Surrogate({ct.name: ct}, CPU)
    rng = random.Random(1)
    vecs = [[rng.randint(0, 1) for _ in range(5)] for _ in exs]
    logits = torch.tensor([40.0 if bit else -40.0 for v in vecs for bit in v])
    b = collate(exs, {ct.name: ct}, REL)
    _, s = sur(logits, b, exs)
    exact = torch.tensor([float(detected_by(ct, e.fault, v)) for e, v in zip(exs, vecs)])
    assert torch.allclose(s, exact, atol=1e-5)


# ---------------------------------------------------------------- failure analysis


def failing_vectors(ct, exs):
    """(example, vector) pairs: the PODEM vector with one care bit flipped,
    kept only when the flip makes it miss the fault."""
    out = []
    for ex in exs:
        for i in range(5):
            if ex.care[i]:
                v = ex.target.tolist()
                v[i] ^= 1
                if not detected_by(ct, ex.fault, v):
                    out.append((ex, v, i))
    return out


def test_single_flip_table_matches_brute_force(c17):
    _, ct, exs = c17
    fails = failing_vectors(ct, exs)
    assert len(fails) > 10
    for ex, v, _ in fails:
        brute = []
        for j in range(5):
            w = list(v)
            w[j] ^= 1
            brute.append(detected_by(ct, ex.fault, w))
        assert fl.single_flip_detects(ct.graph, ex.fault, v) == brute


def test_classify_is_decided_by_simulation(c17):
    g, ct, exs = c17
    for ex, v, i in failing_vectors(ct, exs):
        row = fl.classify(ct, ex, v)
        good = simulate(g, {g.nodes[p].name: b for p, b in zip(pi_order(g), v)})
        excited = good[ex.fault.node] != int(ex.fault.stuck_at)
        assert row["symptom"] == ("excited, not propagated" if excited else "not excited")
        # flipping bit i back restores PODEM's vector, which detects
        assert row["repair"] == "one relevant-PI flip"
        assert row["wrong_care_bits"] == 1 and row["care_flips_that_detect"] >= 1


def test_single_flip_refuses_a_vector_that_detects(c17):
    _, ct, exs = c17
    with pytest.raises(AssertionError, match="column 0 detects"):
        fl.single_flip_detects(ct.graph, exs[0].fault, exs[0].target.tolist())
