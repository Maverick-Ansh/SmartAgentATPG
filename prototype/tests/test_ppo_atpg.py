"""Stage 5: exact-reward PPO (src/ppo_atpg.py, scripts/stage5_ppo.py).

What must hold for the PPO numbers to mean anything:
  * the action is one whole vector, sampled bit by bit from Bernoulli(sigmoid z),
    and its log-probability is the sum over THAT example's PIs only
  * the reward is the exact simulator's verdict, vector by vector
  * untestable faults are never scored as policy failures
  * the clipped objective, the advantage and the critic do what the equations say,
    and the critic cannot move the policy
  * checkpoints round-trip, the run is reproducible from its seed, collapse is
    detected, selection sees validation numbers only, and model F's
    deterministic behaviour is untouched by the wrapper
"""

from __future__ import annotations

import copy
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from src.dataset import DRIVE, JUSTIFY
from src.fault import Fault, enumerate_faults
from src.graph_builder import build_graph
from src.podem import pi_order, to_pattern
from src.ppo_atpg import (LOGIT_CLAMP, CollapseRule, ExactReward, PPOPolicy, action_logprob,
                          advantages, collate_ppo, per_example, per_pi_entropy, per_pi_kl,
                          per_pi_logprob, ppo_clip_loss, sample_actions, select_best, split_vectors,
                          value_loss)
from src.simulate import all_patterns, detects
from src.vector_data import build_examples, circuit_tensors, collate, detected_by
from src.vector_policy import decode
from src.yosys_parser import load_netlist, synthesize

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import stage45_train as h  # noqa: E402
import stage5_ppo as s5  # noqa: E402

REL = (DRIVE, JUSTIFY)
CPU = torch.device("cpu")

# y = a | (a & b): the AND gate's output stuck-at-0 can never be observed
# (whenever a & b = 1, a = 1 already forces y = 1); c is a pass-through so the
# circuit has 3 PIs, a different count from c17's 5.
REDUNDANT_V = """
module red (input wire a, input wire b, input wire c, output wire y, output wire w);
    wire t;
    assign t = a & b;
    assign y = a | t;
    assign w = c;
endmodule
"""


@pytest.fixture(scope="module")
def c17(request):
    synth = request.getfixturevalue("synth")
    g = synth("c17", "techmap")[0]
    ct = circuit_tensors(g)
    exs = build_examples(ct, enumerate_faults(g))
    return g, ct, exs


@pytest.fixture(scope="module")
def red(tmp_path_factory):
    d = tmp_path_factory.mktemp("red")
    (d / "red.v").write_text(REDUNDANT_V)
    path = synthesize(d / "red.v", d / "red.json", flow="techmap")
    g = build_graph(load_netlist(path), flow="techmap")
    ct = circuit_tensors(g)
    exs = build_examples(ct, enumerate_faults(g))
    return g, ct, exs


def in_dim(ct, exs):
    return ct.x_struct.size(1) + exs[0].fault_x.size(1)


def policy(ct, exs, seed=0):
    return h.make_policy("independent", in_dim(ct, exs), seed)


def ppo(ct, exs, seed=0):
    return PPOPolicy(policy(ct, exs, seed), site_col=ct.x_struct.size(1))


# ------------------------------------------------------------ the distribution


def test_bernoulli_sampling_matches_the_probabilities():
    z = torch.tensor([-2.0, 0.0, 1.5, 30.0, -30.0])
    g = torch.Generator().manual_seed(0)
    a = sample_actions(z, 20000, g)
    assert a.shape == (20000, 5) and set(a.unique().tolist()) <= {0.0, 1.0}
    freq = a.mean(0)
    assert torch.allclose(freq, torch.sigmoid(z), atol=0.015)
    assert freq[3] == 1.0 and freq[4] == 0.0
    b = sample_actions(z, 20000, torch.Generator().manual_seed(0))
    assert torch.equal(a, b)                       # the generator fixes the draw


def test_summed_logprob_is_per_example_and_exact():
    z = torch.tensor([0.3, -1.2, 2.0, 0.0, -0.7, 1.1], dtype=torch.float64)
    pi_graph = torch.tensor([0, 0, 0, 1, 1, 2])            # PI counts 3, 2, 1
    a = torch.tensor([[1, 0, 1, 1, 0, 0], [0, 0, 0, 0, 1, 1]], dtype=torch.float64)
    lp = action_logprob(z, a, pi_graph, 3)
    assert lp.shape == (2, 3)
    p = torch.sigmoid(z)
    manual = torch.where(a == 1, p.log(), (1 - p).log())
    exp = torch.stack([manual[:, :3].sum(1), manual[:, 3:5].sum(1), manual[:, 5]], 1)
    assert torch.allclose(lp, exp, atol=1e-12)
    dist = torch.distributions.Bernoulli(logits=z)
    assert torch.allclose(lp[0].sum(), dist.log_prob(a[0]).sum(), atol=1e-12)


def test_changing_one_examples_bits_never_moves_anothers_logprob(c17, red):
    """Variable PI counts in one batch: c17 (5 PIs) next to red (3 PIs)."""
    _, ct, exs = c17
    _, rt, rexs = red
    items = [exs[0], rexs[0], exs[1], rexs[1]]
    circuits = {ct.name: ct, rt.name: rt}
    b = collate_ppo(items, circuits, REL)
    assert torch.bincount(b["pi_graph"]).tolist() == [5, 3, 5, 3]
    m = ppo(ct, exs)
    z, v = m(b)
    assert z.shape == (16,) and v.shape == (4,)
    a = sample_actions(z, 4, torch.Generator().manual_seed(1))
    lp = action_logprob(z, a, b["pi_graph"], 4)
    a2 = a.clone()
    a2[:, 5:8] = 1 - a2[:, 5:8]                    # flip example 1's three PIs
    lp2 = action_logprob(z, a2, b["pi_graph"], 4)
    assert torch.equal(lp[:, [0, 2, 3]], lp2[:, [0, 2, 3]])
    assert not torch.equal(lp[:, 1], lp2[:, 1])
    # split_vectors hands each example exactly its own PIs, in PI order
    vecs = split_vectors(a, b["pi_graph"], 4)
    assert [len(v[0]) for v in vecs] == [5, 3, 5, 3]
    assert vecs[1][2] == a[2, 5:8].long().tolist()
    # node_graph pools each example's own nodes
    assert torch.bincount(b["node_graph"]).tolist() == [ct.num_nodes, rt.num_nodes] * 2


def test_logprob_entropy_kl_stay_finite_when_saturated():
    z = torch.tensor([-1e4, -100.0, -20.0, 0.0, 20.0, 100.0, 1e4], requires_grad=True)
    a = torch.tensor([[1.0, 1, 1, 1, 0, 0, 0]])      # every bit the unlikely value
    lp = per_pi_logprob(z, a)
    assert torch.isfinite(lp).all()
    assert float(lp[0, 0]) == pytest.approx(-LOGIT_CLAMP, abs=1e-3)   # clamped, not -inf
    lp.sum().backward()
    assert torch.isfinite(z.grad).all()
    H = per_pi_entropy(z.detach())
    assert torch.isfinite(H).all() and (H >= 0).all()
    assert torch.isfinite(per_pi_kl(z.detach(), -z.detach())).all()


def test_entropy_is_the_bernoulli_entropy():
    z = torch.linspace(-8, 8, 33, dtype=torch.float64)
    p = torch.sigmoid(z)
    exp = -(p * p.log() + (1 - p) * (1 - p).log())
    assert torch.allclose(per_pi_entropy(z), exp, atol=1e-12)
    assert float(per_pi_entropy(torch.zeros(1, dtype=torch.float64))) == pytest.approx(0.6931471805599453)
    pg = torch.tensor([0, 0, 1])
    assert torch.allclose(per_example(per_pi_entropy(z[:3]), pg, 2),
                          torch.stack([exp[:2].sum(), exp[2]]))


def test_kl_matches_torch_and_is_zero_against_itself():
    z = torch.randn(50, dtype=torch.float64)
    zr = torch.randn(50, dtype=torch.float64)
    exp = torch.distributions.kl_divergence(torch.distributions.Bernoulli(logits=z),
                                            torch.distributions.Bernoulli(logits=zr))
    assert torch.allclose(per_pi_kl(z, zr), exp, atol=1e-10)
    assert torch.allclose(per_pi_kl(z, z), torch.zeros(50, dtype=torch.float64), atol=1e-12)


# ------------------------------------------------------------ the exact reward


def test_reward_equals_the_simulator_vector_by_vector(c17):
    g, ct, exs = c17
    rw = ExactReward({ct.name: ct})
    rng = random.Random(0)
    vecs = [[[rng.randint(0, 1) for _ in range(5)] for _ in range(rng.randint(1, 9))] for _ in exs]
    r = rw(exs, vecs)
    for ex, vs, rs in zip(exs, vecs, r):
        assert rs == [int(detected_by(ct, ex.fault, v)) for v in vs]
    assert rw.vectors == sum(len(v) for v in vecs)


def test_reward_with_two_circuits_in_one_call(c17, red):
    _, ct, exs = c17
    _, rt, rexs = red
    rw = ExactReward({ct.name: ct, rt.name: rt})
    items = [exs[3], rexs[0], exs[7], rexs[2], exs[11]]
    rng = random.Random(4)
    vecs = [[[rng.randint(0, 1) for _ in range(len(pi_order((ct if it.circuit == ct.name else rt).graph)))]
             for _ in range(6)] for it in items]
    r = rw(items, vecs)
    for it, vs, rs in zip(items, vecs, r):
        c = ct if it.circuit == ct.name else rt
        assert rs == [int(detected_by(c, it.fault, v)) for v in vs]


def test_hand_checkable_c17_fault(synth):
    """Published c17 (6 NANDs, ISCAS names). Fault G1 stuck-at-0.
    G1 = 1 excites it; G3 = 1 lets it through G10 = NAND(G1, G3) (good 0, faulty 1);
    G6 = 1 makes G11 = NAND(G3, G6) = 0, so G16 = NAND(G2, G11) = 1 and
    G22 = NAND(G10, G16) shows good 1 / faulty 0. With G1 = 0 the fault is not
    excited and nothing can differ."""
    g = synth("c17_gates", "techmap")[0]
    ct = circuit_tensors(g)
    f = Fault.on(g, "G1", "SA0")
    names = ct.pi_names
    assert sorted(names) == ["G1", "G2", "G3", "G6", "G7"]

    def vec(**bits):
        return [bits.get(n, 0) for n in names]

    ex = SimpleNamespace(circuit=ct.name, fault=f)
    rw = ExactReward({ct.name: ct})
    r = rw([ex], [[vec(G1=1, G3=1, G6=1), vec(G1=1, G2=1, G3=1, G6=1, G7=1),
                   vec(), vec(G2=1, G3=1, G6=1, G7=1), vec(G1=1, G3=0, G6=1)]])
    assert r == [[1, 1, 0, 0, 0]]
    # and the authoritative scalar simulator agrees
    assert detects(g, f, to_pattern(g, vec(G1=1, G3=1, G6=1)))


def test_untestable_faults_are_never_scored_as_policy_failures(red):
    g, rt, exs = red
    st = {e.status for e in exs}
    redundant = [e for e in exs if e.status == "redundant"]
    assert redundant, f"expected a redundant fault in a | (a & b); statuses {st}"
    rw = ExactReward({rt.name: rt})
    every = [[p[n] for n in rt.pi_names] for p in all_patterns(g)]
    for e in redundant:
        assert e.target is None                                   # PODEM gave no cube
        assert rw([e], [every]) == [[0] * len(every)]             # truly untestable
    # the data path used by Stage 4.5 and Stage 5 only keeps detected faults,
    # so an untestable fault is in no denominator
    from src.vector_data import split_by_site
    pool = [e for e in exs if e.status == "detected"]
    tr, va, te = split_by_site(pool, seed=0)
    assert not {e.key for e in redundant} & {e.key for e in tr + va + te}
    assert s5.partition_status(exs)["redundant"] == len(redundant)


# ------------------------------------------------------------ PPO pieces


def test_advantage_is_reward_minus_baseline():
    r = torch.tensor([[1.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
    v = torch.tensor([0.5, 0.25, 0.9])
    a = advantages(r, v, normalize=False)
    assert torch.allclose(a, torch.tensor([[0.5, -0.25, 0.1], [-0.5, -0.25, 0.1]]))
    an = advantages(r, v, normalize=True)
    assert abs(float(an.mean())) < 1e-6 and float(an.std()) == pytest.approx(1.0, abs=1e-5)
    flat = advantages(torch.ones(2, 3), torch.ones(3), normalize=True)
    assert torch.isfinite(flat).all() and float(flat.abs().max()) == 0.0


def test_ppo_clipping_by_hand():
    lp_old = torch.zeros(4)
    lp_new = torch.log(torch.tensor([1.5, 0.5, 0.5, 1.5])).requires_grad_(True)
    adv = torch.tensor([1.0, 1.0, -1.0, -1.0])
    loss, st = ppo_clip_loss(lp_new, lp_old, adv, clip=0.2)
    # min(r A, clip(r) A): 1.2 (clipped), 0.5 (unclipped), -0.8 (clipped), -1.5 (unclipped)
    assert float(loss) == pytest.approx(-(1.2 + 0.5 - 0.8 - 1.5) / 4, abs=1e-6)
    loss.backward()
    g = lp_new.grad
    assert float(g[0]) == 0.0 and float(g[2]) == 0.0              # clipped: no gradient
    assert float(g[1]) == pytest.approx(-0.5 / 4) and float(g[3]) == pytest.approx(1.5 / 4)
    assert st["clip_frac"] == 1.0
    z = torch.zeros(3)
    l0, s0 = ppo_clip_loss(z, z, torch.tensor([1.0, -2.0, 0.5]))
    assert float(l0) == pytest.approx(-(1 - 2 + 0.5) / 3) and s0["approx_kl"] == 0.0


def test_critic_gradients_never_reach_the_policy(c17):
    _, ct, exs = c17
    m = ppo(ct, exs)
    b = collate_ppo(exs[:12], {ct.name: ct}, REL)
    _, v = m(b)
    value_loss(v, torch.rand(12)).backward()
    for n, p in m.policy.named_parameters():
        assert p.grad is None or float(p.grad.abs().sum()) == 0.0, n
    grads = [p.grad for p in m.critic.parameters()]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)
    assert sum(float(g.abs().sum()) for g in grads) > 0


def test_policy_gradient_reaches_every_policy_weight_and_not_the_critic(c17):
    _, ct, exs = c17
    m = ppo(ct, exs)
    b = collate_ppo(exs[:12], {ct.name: ct}, REL)
    z, _ = m(b)
    a = sample_actions(z, 6, torch.Generator().manual_seed(0))
    lp = action_logprob(z, a, b["pi_graph"], 12)
    adv = torch.randn(6, 12, generator=torch.Generator().manual_seed(1))
    loss, _ = ppo_clip_loss(lp, lp.detach(), adv)
    ent = per_example(per_pi_entropy(z), b["pi_graph"], 12).mean()
    (loss - 0.01 * ent).backward()
    for n, p in m.policy.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), n
        assert float(p.grad.abs().sum()) > 0, n
    assert all(p.grad is None for p in m.critic.parameters())


# ------------------------------------------------------------ model F untouched


def test_wrapper_logits_equal_the_stage45_policy(c17):
    _, ct, exs = c17
    pol = policy(ct, exs, seed=2).eval()
    m = PPOPolicy(pol, site_col=ct.x_struct.size(1)).eval()
    b = collate_ppo(exs, {ct.name: ct}, REL)
    z, _ = m(b)
    assert torch.equal(z, h.fwd(pol, b))
    assert torch.equal(m.act_deterministic(b), decode(h.fwd(pol, b)))
    # the Stage 4.5 evaluator gives the same answer on the wrapped policy
    sets = {"test-fault": exs}
    prand = {e.key: 0.3 for e in exs}
    _, r1 = h.evaluate(pol, sets, {ct.name: ct}, CPU, {ct.name: ct}, prand, None)
    _, r2 = h.evaluate(m.policy, sets, {ct.name: ct}, CPU, {ct.name: ct}, prand, None)
    assert r1 == r2


def test_decode_threshold_is_unchanged():
    z = torch.tensor([-1e-4, 0.0, 1e-4, 3.0, -3.0])
    assert decode(z).tolist() == [0, 1, 1, 1, 0]


# ------------------------------------------------------------ checkpoints


def write_f(path, ct, exs, seed=0, **over):
    pol = policy(ct, exs, seed)
    args = dict(head="independent", loss="care", surrogate=0.1, steps=5000, seed=seed)
    args.update(over)
    torch.save(dict(state=pol.state_dict(), args=args, best_step=4250), path)
    return pol


def test_load_f_restores_model_f_exactly_and_refuses_anything_else(c17, tmp_path):
    _, ct, exs = c17
    pol = write_f(tmp_path / "f.pt", ct, exs, seed=1)
    loaded, ck = s5.load_f(tmp_path / "f.pt", in_dim(ct, exs), CPU)
    assert all(torch.equal(a, b) for a, b in zip(pol.state_dict().values(),
                                                 loaded.state_dict().values()))
    with pytest.raises(FileNotFoundError):
        s5.load_f(tmp_path / "missing.pt", in_dim(ct, exs), CPU)
    write_f(tmp_path / "c5.pt", ct, exs, surrogate=0.0)
    with pytest.raises(ValueError, match="not model F"):
        s5.load_f(tmp_path / "c5.pt", in_dim(ct, exs), CPU)
    ck = torch.load(tmp_path / "f.pt", weights_only=False)
    ck["state"].pop("head.mlp.2.bias")
    torch.save(ck, tmp_path / "broken.pt")
    with pytest.raises(RuntimeError, match="Missing key"):
        s5.load_f(tmp_path / "broken.pt", in_dim(ct, exs), CPU)


def test_ppo_checkpoint_round_trips_into_the_stage45_loader(c17, tmp_path):
    _, ct, exs = c17
    m = ppo(ct, exs, seed=0)
    with torch.no_grad():
        for p in m.policy.head.parameters():
            p.add_(0.1)
    a = SimpleNamespace(seed=0, lr=1e-4)
    s5.save_ckpt(tmp_path / "ppo.pt", m, a, 7, tmp_path / "f.pt", "abc")
    ck = torch.load(tmp_path / "ppo.pt", weights_only=False)
    assert ck["iter"] == 7 and ck["args"]["head"] == "independent" and ck["init_md5"] == "abc"
    # exactly how stage45_failures.py / stage5 scripts rebuild a model
    pol = h.make_policy(ck["args"]["head"], in_dim(ct, exs), ck["args"]["seed"])
    pol.load_state_dict(ck["state"], strict=True)
    b = collate(exs, {ct.name: ct}, REL)
    assert torch.equal(h.fwd(pol.eval(), b), h.fwd(m.policy.eval(), b))
    m2 = ppo(ct, exs, seed=5)
    m2.critic.load_state_dict(ck["critic"])
    bp = collate_ppo(exs, {ct.name: ct}, REL)
    assert torch.equal(m2.critic(h=m.policy.encoder.encode(bp["x"], bp["node_type"], bp["edge_index"]),
                                 is_pi=bp["is_pi"], site=bp["x"][:, ct.x_struct.size(1)] > 0.5,
                                 node_graph=bp["node_graph"], pi_graph=bp["pi_graph"],
                                 num_graphs=len(exs)),
                       m(bp)[1])


# ------------------------------------------------------------ the training loop


def args(**over):
    a = dict(faults=8, samples=4, epochs=2, minibatch=4, critic_warmup=0, clip=0.2, ent=0.01,
             kl_ref=0.0, target_kl=0.0, max_grad_norm=1.0, baseline="critic", no_adv_norm=False)
    a.update(over)
    return SimpleNamespace(**a)


def run_iters(ct, exs, seed, n=3, **over):
    torch.manual_seed(seed)
    m = ppo(ct, exs, seed=0)
    ref = copy.deepcopy(m.policy).eval()
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    rw = ExactReward({ct.name: ct})
    rng = random.Random(2000 + seed)
    gen = torch.Generator().manual_seed(3000 + seed)
    logs = [s5.ppo_iteration(m, ref, opt, list(m.policy.parameters()), exs, {ct.name: ct}, CPU,
                             rw, args(**over), rng, gen, it) for it in range(1, n + 1)]
    return m, logs


def test_training_is_reproducible_from_the_seed(c17):
    _, ct, exs = c17
    m1, l1 = run_iters(ct, exs, seed=0)
    m2, l2 = run_iters(ct, exs, seed=0)
    m3, _ = run_iters(ct, exs, seed=1)
    s1, s2, s3 = m1.state_dict(), m2.state_dict(), m3.state_dict()
    assert all(torch.equal(s1[k], s2[k]) for k in s1)
    assert not all(torch.equal(s1[k], s3[k]) for k in s1)
    strip = lambda ls: [{k: v for k, v in d.items() if not k.startswith("s_")} for d in ls]  # noqa: E731
    assert strip(l1) == strip(l2)


def test_iteration_logs_rewards_and_updates_the_policy(c17):
    _, ct, exs = c17
    m0 = ppo(ct, exs, seed=0)
    m, logs = run_iters(ct, exs, seed=0, n=2)
    assert all(0 <= l["reward"] <= 1 and 0 <= l["det_reward"] <= 1 for l in logs)
    assert all(l["policy_update"] and l["grad_norm"] is not None for l in logs)
    assert not all(torch.equal(a, b) for a, b in zip(m0.policy.state_dict().values(),
                                                     m.policy.state_dict().values()))


def test_critic_warmup_leaves_the_policy_alone(c17):
    _, ct, exs = c17
    m0 = ppo(ct, exs, seed=0)
    m, logs = run_iters(ct, exs, seed=0, n=2, critic_warmup=5)
    assert not any(l["policy_update"] for l in logs)
    assert all(torch.equal(a, b) for a, b in zip(m0.policy.state_dict().values(),
                                                 m.policy.state_dict().values()))
    assert not all(torch.equal(a, b) for a, b in zip(m0.critic.state_dict().values(),
                                                     m.critic.state_dict().values()))


# ------------------------------------------------------------ collapse and selection


def test_collapse_rule():
    rule = CollapseRule()
    start = dict(det=0.6)
    ok = dict(entropy_per_pi=0.3, saturated=0.2, det=0.58)
    assert rule.check(ok, start) == []
    assert any("entropy" in w for w in rule.check(dict(ok, entropy_per_pi=0.001), start))
    assert any("saturated" in w for w in rule.check(dict(ok, saturated=0.999), start))
    assert any("val det" in w for w in rule.check(dict(ok, det=0.45), start))


def test_a_saturated_policy_is_flagged_by_the_validation_stats(c17):
    _, ct, exs = c17
    m = ppo(ct, exs)
    with torch.no_grad():
        m.policy.head.mlp[2].weight.mul_(1e4)
        m.policy.head.mlp[2].bias.fill_(50.0)
    rw = ExactReward({ct.name: ct})
    s = s5.stochastic_eval(m, None, exs, {ct.name: ct}, CPU, rw, 4)
    assert s["saturated"] > 0.98 and s["entropy_per_pi"] < 0.02
    assert CollapseRule().check(s, dict(det=s["det"]))


def test_selection_uses_validation_only():
    hist = [dict(iter=0, val_det=0.60, val_sample_det=0.40),
            dict(iter=25, val_det=0.63, val_sample_det=0.41),
            dict(iter=50, val_det=0.63, val_sample_det=0.45),
            dict(iter=75, val_det=0.61, val_sample_det=0.50)]
    assert select_best(hist)["iter"] == 50
    assert select_best(hist, "val_sample_det", "val_det")["iter"] == 75
    assert select_best(hist[:2] + [dict(iter=30, val_det=0.63, val_sample_det=0.41)])["iter"] == 25
    with pytest.raises(ValueError, match="non-validation"):
        select_best(hist + [dict(iter=99, val_det=0.9, val_sample_det=0.9, test_det=0.9)])
    with pytest.raises(ValueError, match="non-validation"):
        select_best([dict(iter=1, val_det=0.9, **{"held-out det": 0.3})])
    # the rows the trainer writes carry validation numbers only
    row = s5.val_row(5, dict(det=0.5, sample_det=0.4, best_of_m=0.7, entropy_per_pi=0.3,
                             saturated=0.1, value_mean=0.4, kl_ref=0.01, bits_changed=0.02,
                             hard_n=3, hard_det=0.3, hard_sample_det=0.2))
    assert all(k == "iter" or k.startswith("val_") for k in row)
    select_best([row])


# ------------------------------------------------------------ the real model F


F_CKPT = ROOT / "results" / "stage45" / "ckpt" / "independent_care_sur0.1_1c_5000_s0.pt"
F_JSON = ROOT / "results" / "stage45" / "independent_care_sur0.1_1c_5000_s0.json"
HAVE_DATA = (ROOT / "build" / "stage4" / "c1355.pt").exists() and F_CKPT.exists()


@pytest.mark.skipif(not HAVE_DATA, reason="needs the rebuilt Stage 4 dataset (build/stage4)")
def test_model_f_reproduces_its_stage45_detection_bits():
    """Load the saved model-F checkpoint and re-score it with the unchanged
    Stage 4.5 evaluator: the per-fault detection bits must equal the stored
    ones (CPU float32 vs the T4 that produced them: allow a handful of
    borderline flips, and report them)."""
    import json
    from stage4_train import eval_sets, load_data
    from stage4_build import HELDOUT_CIRCUITS
    before = s5.md5(F_CKPT)
    circuits, train, val, test, held, _ = load_data(HELDOUT_CIRCUITS)
    sets = eval_sets(test, held)
    in_d = circuits["c17"].x_struct.size(1) + train[0].fault_x.size(1)
    model, _ = s5.load_f(F_CKPT, in_d, CPU)
    prand = {e.key: 0.5 for s in sets.values() for e in s}
    _, res = h.evaluate(model, {"test-fault": sets["test-fault"]}, circuits, CPU, circuits, prand, None)
    stored = json.loads(F_JSON.read_text())["results"]["test-fault"]["det_bits"]
    mine = res["test-fault"]["det_bits"]
    assert len(mine) == len(stored) == 984
    assert sum(x != y for x, y in zip(mine, stored)) <= 3
    assert s5.md5(F_CKPT) == before


# ------------------------------------------------------------ near-miss distance


def test_flip_distance_equals_brute_force(c17):
    """stage5_failures.flip_distance: the fewest PI flips that make a failing
    vector detect (1, 2, or 3 meaning >= 3), against exhaustive search."""
    import itertools
    import stage5_failures as sf
    g, ct, exs = c17
    rng = random.Random(0)
    seen = 0
    for ex in exs:
        for _ in range(4):
            v = [rng.randint(0, 1) for _ in range(5)]
            if detected_by(ct, ex.fault, v):
                continue
            best = 3
            for k in (1, 2):
                for flips in itertools.combinations(range(5), k):
                    w = list(v)
                    for i in flips:
                        w[i] ^= 1
                    if detected_by(ct, ex.fault, w):
                        best = min(best, k)
                if best <= k:
                    break
            assert sf.flip_distance(g, ex.fault, v) == best
            assert sf.flip_distance(g, ex.fault, v, pairs=False) == (1 if best == 1 else "2+")
            seen += 1
    assert seen > 30
