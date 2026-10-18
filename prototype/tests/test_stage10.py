"""Stage 10: PPO vs supervised continuation from gatesmix seed 2 (scripts/stage10_ppo.py).

Covered: the exact reward against known detecting / activated-but-blocked / non-activating
vectors (c17, exhaustive) and an untestable fault; strict loading of the start checkpoint and
the committed file's hash; snapshots that round-trip into the Stage 7 evaluator; the KL anchor
(zero at the start, finite after updates, tighter with a larger weight); both arms seeing the
same faults in the same minibatches; bit-reproducible training from the seed on the CPU (both
arms, parameters AND optimizer state); evaluation that changes neither weights nor optimizer
state; the warm-up making no policy update in either arm.
"""

from __future__ import annotations

import copy
import itertools
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from src.dataset import DRIVE, JUSTIFY
from src.determinism import max_abs_diff, optimizer_sha256, state_sha256
from src.fault import enumerate_faults
from src.graph_builder import build_graph
from src.podem import pi_order
from src.ppo_atpg import ExactReward, PPOPolicy, advantages, collate_ppo, per_example, per_pi_kl
from src.simulate import simulate_words
from src.vector_data import build_examples, circuit_tensors, detected_by
from src.yosys_parser import load_netlist, synthesize

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import stage6_train as s6  # noqa: E402
import stage7_eval as e7  # noqa: E402
import stage10_ppo as t10  # noqa: E402
from stage45_train import Surrogate  # noqa: E402

REL = (DRIVE, JUSTIFY)
CPU = torch.device("cpu")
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
    exs = [e for e in build_examples(ct, enumerate_faults(g)) if e.status == "detected"]
    return g, ct, exs


def in_dim(ct, exs):
    return ct.x_struct.size(1) + exs[0].fault_x.size(1)


def topo_policy(ct, exs, seed=0):
    return s6.make_policy("topo", "independent", in_dim(ct, exs), seed)


def model_of(ct, exs, seed=0):
    return PPOPolicy(topo_policy(ct, exs, seed), site_col=ct.x_struct.size(1))


def args(**over):
    a = dict(arm="ppo", seed=0, faults=8, samples=4, epochs=2, minibatch=4, critic_warmup=0, clip=0.2,
             ent=0.01, kl_ref=0.1, target_kl=0.0, surrogate=0.1, max_grad_norm=1.0)
    a.update(over)
    return SimpleNamespace(**a)


def run(ct, exs, n=3, lr=1e-3, **over):
    a = args(**over)
    torch.manual_seed(123)
    m = model_of(ct, exs)
    ref = copy.deepcopy(m.policy).eval().requires_grad_(False)
    pol = list(m.policy.parameters())
    groups = [dict(params=pol, lr=lr)] + ([dict(params=list(m.critic.parameters()), lr=1e-3)]
                                          if a.arm == "ppo" else [])
    opt = torch.optim.Adam(groups)
    cd = {ct.name: ct}
    rw = ExactReward(cd)
    sur = Surrogate(cd, CPU, "cpu", one_circuit=True) if a.arm == "sl" else None
    gen = torch.Generator().manual_seed(3000 + a.seed)
    logs = [t10.iteration(m, ref, opt, pol, exs, cd, CPU, rw, sur, a, gen, it) for it in range(1, n + 1)]
    return m, ref, opt, logs


# ------------------------------------------------------------ the exact reward


def test_reward_is_detection_exhaustively_on_c17(c17):
    """Every fault x every one of the 32 vectors: reward == simulate.detects, and reward 1
    needs activation (good value on the faulted net != stuck value)."""
    g, ct, exs = c17
    rw = ExactReward({ct.name: ct})
    names = [g.nodes[p].name for p in pi_order(g)]
    pats = [list(p) for p in itertools.product((0, 1), repeat=len(names))]
    seen = dict(detect=0, blocked=0, inactive=0)
    for e in exs:
        r = rw([e], [pats])[0]
        for v, rv in zip(pats, r):
            assert rv == int(detected_by(ct, e.fault, v))
        words = {n: sum(v[i] << k for k, v in enumerate(pats)) for i, n in enumerate(names)}
        good = simulate_words(g, words, len(pats))
        for k, rv in enumerate(r):
            act = ((good[e.fault.node] >> k) & 1) != int(e.fault.stuck_at)
            if rv:
                assert act, "a detection without activation"
                seen["detect"] += 1
            else:
                seen["blocked" if act else "inactive"] += 1
    assert all(v > 0 for v in seen.values()), seen      # all three cases really occur on c17


def test_untestable_fault_never_gets_reward(tmp_path):
    (tmp_path / "red.v").write_text(REDUNDANT_V)
    g = build_graph(load_netlist(synthesize(tmp_path / "red.v", tmp_path / "red.json", flow="techmap")),
                    flow="techmap")
    ct = circuit_tensors(g)
    exs = build_examples(ct, enumerate_faults(g))
    red = [e for e in exs if e.status == "redundant"]
    assert red, "PODEM must prove the AND output stuck-at-0 redundant"
    pats = [list(p) for p in itertools.product((0, 1), repeat=len(g.pis))]
    rw = ExactReward({ct.name: ct})
    for e in red:
        assert rw([e], [pats])[0] == [0] * len(pats)


def test_advantage_is_finite_when_every_reward_is_equal():
    for r in (torch.zeros(8, 4), torch.ones(8, 4)):
        a = advantages(r, torch.full((4,), 0.3))
        assert torch.isfinite(a).all() and float(a.abs().max()) < 1e-6


# ------------------------------------------------------------ start checkpoint and snapshots


def _write_start(path, pol, **over):
    a = dict(head="independent", loss="care", surrogate=0.1, steps=5000, seed=2,
             tag="_enc-topo_data-gatesmix")
    a.update(over)
    torch.save(dict(state=pol.state_dict(), args=a, best_step=4000), path)


def test_load_start_is_strict_and_refuses_anything_else(c17, tmp_path):
    _, ct, exs = c17
    pol = topo_policy(ct, exs, seed=7)
    p = tmp_path / "start.pt"
    _write_start(p, pol)
    got, _ = t10.load_start(p, in_dim(ct, exs), CPU, expect_md5=t10.md5(p))
    assert state_sha256(got.state_dict()) == state_sha256(pol.state_dict())
    with pytest.raises(FileNotFoundError):
        t10.load_start(tmp_path / "nope.pt", in_dim(ct, exs), CPU, expect_md5=None)
    with pytest.raises(ValueError):
        t10.load_start(p, in_dim(ct, exs), CPU, expect_md5="0" * 32)
    for bad in (dict(loss="full"), dict(steps=2500), dict(tag="_enc-hgat_data-gatesmix")):
        q = tmp_path / "bad.pt"
        _write_start(q, pol, **bad)
        with pytest.raises(ValueError):
            t10.load_start(q, in_dim(ct, exs), CPU, expect_md5=None)
    sd = dict(pol.state_dict())
    sd["extra.weight"] = torch.zeros(1)
    torch.save(dict(state=sd, args=dict(head="independent", loss="care", surrogate=0.1, steps=5000,
                                        seed=2, tag="_enc-topo_data-gatesmix")), tmp_path / "x.pt")
    with pytest.raises(RuntimeError):
        t10.load_start(tmp_path / "x.pt", in_dim(ct, exs), CPU, expect_md5=None)


def test_the_committed_start_checkpoint_is_the_recorded_one(c17):
    _, ct, exs = c17
    assert t10.md5(t10.START) == t10.START_MD5
    pol, ck = t10.load_start(t10.START, in_dim(ct, exs), CPU)
    assert ck["args"]["seed"] == 2 and ck["best_step"] == 4000
    assert sum(p.numel() for p in pol.parameters()) == 22673


def test_snapshot_round_trips_into_the_stage7_evaluator(c17, tmp_path, monkeypatch):
    _, ct, exs = c17
    m, _, _, _ = run(ct, exs, n=2)
    monkeypatch.setattr(t10, "ROOT", tmp_path)
    monkeypatch.setattr(e7, "ROOT", tmp_path)
    monkeypatch.setattr(t10, "START", tmp_path / "start.pt")
    p = tmp_path / "ckpt" / "ppo_det_2_s0_at2.pt"
    h = t10.save_snapshot(p, m, dict(head="independent", loss="care", surrogate=0.1, steps=5000, seed=2,
                                     tag="_enc-topo_data-gatesmix"), args(), "ppo_det_2_s0", 2)
    spec = e7.describe("s10", p, "best")
    assert (spec["encoder"], spec["data"], spec["point"]) == ("topo", "gatesmix", 2)
    pol = e7.load_any_policy(spec, in_dim(ct, exs), CPU)
    assert state_sha256(pol.state_dict()) == h == state_sha256(m.policy.state_dict())
    b = collate_ppo(exs, {ct.name: ct}, REL)
    with torch.no_grad():
        assert torch.equal(pol(b["x"], b["node_type"], b["edge_index"], b["is_pi"]), m(b)[0])


# ------------------------------------------------------------ the KL anchor


def test_kl_to_the_start_is_zero_with_zero_gradient_at_the_start(c17):
    _, ct, exs = c17
    m = model_of(ct, exs)
    ref = copy.deepcopy(m.policy).eval()
    b = collate_ppo(exs, {ct.name: ct}, REL)
    z, _ = m(b)
    zr = ref(b["x"], b["node_type"], b["edge_index"], b["is_pi"])
    kl = per_example(per_pi_kl(z, zr.detach()), b["pi_graph"], len(exs)).mean()
    kl.backward()
    assert float(kl) == pytest.approx(0.0, abs=1e-7)
    assert max(float(p.grad.abs().max()) for p in m.policy.parameters() if p.grad is not None) < 1e-6


def test_kl_anchor_holds_the_policy_closer(c17):
    _, ct, exs = c17

    def kl_after(w):
        m, ref, _, logs = run(ct, exs, n=6, lr=3e-3, kl_ref=w)
        assert all(l["kl_ref"] is not None and l["kl_ref"] >= 0 for l in logs)
        b = collate_ppo(exs, {ct.name: ct}, REL)
        with torch.no_grad():
            z, _ = m(b)
            zr = ref(b["x"], b["node_type"], b["edge_index"], b["is_pi"])
        return float(per_example(per_pi_kl(z, zr), b["pi_graph"], len(exs)).mean())
    free, held = kl_after(0.0), kl_after(50.0)
    assert free > 0 and held < free


# ------------------------------------------------------------ pairing and reproducibility


def test_both_arms_see_the_same_faults_in_the_same_minibatches(c17, monkeypatch):
    _, ct, exs = c17
    import src.ppo_atpg as pa
    real = pa.collate_ppo
    seen = []

    def spy(items, *a, **k):
        seen.append(tuple(e.key for e in items))
        return real(items, *a, **k)
    monkeypatch.setattr(pa, "collate_ppo", spy)
    out = {}
    for arm in ("ppo", "sl"):
        seen.clear()
        run(ct, exs, n=2, arm=arm, target_kl=0.0)
        out[arm] = list(seen)
    assert out["ppo"] == out["sl"] and len(out["ppo"]) == 2 * (1 + 2 * 2)
    assert t10.pair_rng(0, 1).random() == t10.pair_rng(0, 1).random()
    assert t10.pair_rng(0, 1).random() != t10.pair_rng(0, 2).random() != t10.pair_rng(1, 1).random()


@pytest.mark.parametrize("arm", ["ppo", "sl"])
def test_training_is_bit_reproducible_from_the_seed_on_cpu(c17, arm):
    _, ct, exs = c17
    m1, _, o1, l1 = run(ct, exs, arm=arm)
    m2, _, o2, l2 = run(ct, exs, arm=arm)
    m3, _, _, _ = run(ct, exs, arm=arm, seed=1)
    assert state_sha256(m1.state_dict()) == state_sha256(m2.state_dict())
    assert optimizer_sha256(o1) == optimizer_sha256(o2)
    assert max_abs_diff(m1.state_dict(), m3.state_dict()) > 0
    strip = lambda ls: [{k: v for k, v in d.items() if not k.startswith("s_")} for d in ls]  # noqa: E731
    assert strip(l1) == strip(l2)


@pytest.mark.parametrize("arm", ["ppo", "sl"])
def test_warmup_makes_no_policy_update_in_either_arm(c17, arm):
    _, ct, exs = c17
    m, _, _, logs = run(ct, exs, n=2, arm=arm, critic_warmup=5)
    m0 = model_of(ct, exs)
    assert state_sha256(m.policy.state_dict()) == state_sha256(m0.policy.state_dict())
    assert all(l["updates"] == 0 and not l["policy_update"] for l in logs)


def test_evaluation_changes_neither_weights_nor_optimizer_state(c17):
    _, ct, exs = c17
    m, ref, opt, _ = run(ct, exs, n=2)
    before = (state_sha256(m.state_dict()), optimizer_sha256(opt), state_sha256(ref.state_dict()))
    rw = ExactReward({ct.name: ct})
    t10.monitor(m, ref, {"val": exs[:12]}, {ct.name: ct}, CPU, rw, 4)
    e7.score(m.policy, {"val": exs[:12]}, {ct.name: ct}, {ct.name: ct}, CPU, activation=True)
    assert (state_sha256(m.state_dict()), optimizer_sha256(opt), state_sha256(ref.state_dict())) == before
