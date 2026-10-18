"""Stage 12: adversarial circuit selection (src/circuit_adversary.py, scripts/stage12_marl.py).

Covered: family / flow labels and the circuit pool's members (valid training faults only, forbidden
circuits refused); the safeguards (floor, cap, difficulty window and its fallback) as properties of the
sampling distribution; the untrained adversary equals arm A's uniform sampler draw for draw; the
heuristic prefers high recent miss; every selected fault is a pool member of its chosen circuit and the
uniform half and the within-circuit draws are shared by all arms; the exact generator reward and the
adversary's window reward from the same rollouts; parameter isolation between generator and adversary;
validation / R8 monitoring never touches the selector; bit-identical replay of every arm; snapshots
round-trip into the Stage 7 evaluator; evaluation leaves the weights unchanged. One box-only test checks
the real x7gm pool against every validation and test set.
"""

from __future__ import annotations

import copy
import math
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from src.adversary import FaultPool
from src.circuit_adversary import (CircuitPool, CircuitSelector, cap_probs, entropy, family_of, flow_of, shape,
                                   window_reward)
from src.dataset import DRIVE, JUSTIFY
from src.determinism import max_abs_diff, optimizer_sha256, state_sha256
from src.fault import enumerate_faults
from src.ppo_atpg import ExactReward, PPOPolicy, collate_ppo
from src.vector_data import build_examples, circuit_tensors, detected_by

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import stage6_train as s6  # noqa: E402
import stage7_eval as e7  # noqa: E402
import stage10_ppo as t10  # noqa: E402
import stage11_marl as m11  # noqa: E402
import stage12_marl as m12  # noqa: E402

REL = (DRIVE, JUSTIFY)
CPU = torch.device("cpu")
# toy pool: 5 circuits, 4 families, both flows (graphs renamed so the family labels are exercised)
TOY = [("c17", "techmap", "c17"), ("c17", "gates", "c17@gates"), ("mux_xor", "techmap", "syn_mux3"),
       ("c17", "nand", "x7_cla8"), ("mux_xor", "gates", "syn_rca8@gates")]


@pytest.fixture(scope="module")
def toy(request):
    synth = request.getfixturevalue("synth")
    cts, exs = {}, []
    for src, flow, name in TOY:
        g = copy.copy(synth(src, flow)[0])
        g.name = name
        ct = circuit_tensors(g)
        cts[name] = ct
        exs += [e for e in build_examples(ct, enumerate_faults(g)) if e.status == "detected"]
    return cts, exs


def in_dim(cts, exs):
    return next(iter(cts.values())).x_struct.size(1) + exs[0].fault_x.size(1)


def model_of(cts, exs, seed=0):
    ct = next(iter(cts.values()))
    return PPOPolicy(s6.make_policy("topo", "independent", in_dim(cts, exs), seed), site_col=ct.x_struct.size(1))


def args(**over):
    a = dict(arm="adv", seed=0, faults=8, adv_slots=4, samples=4, epochs=2, minibatch=4, critic_warmup=0,
             clip=0.2, ent=0.01, kl_ref=0.1, target_kl=0.0, surrogate=0.0, max_grad_norm=1.0, safeguards=1,
             eps=0.25, qmax=0.5, w_lo=0.05, tau=0.1, alpha=0.1, beta=0.1, adv_lr=1e-2, adv_ent=0.01, adv_hidden=8)
    a.update(over)
    return SimpleNamespace(**a)


def pools(cts, exs):
    fp = FaultPool(exs, cts)
    return fp, CircuitPool(fp, cts)


def init_miss(cp):
    return torch.tensor([0.1 + 0.15 * i for i in range(len(cp))])


def run(cts, exs, arm="adv", n=3, seed=0, lr=1e-3, **over):
    a = args(arm=arm, seed=seed, **over)
    torch.manual_seed(123)
    m = model_of(cts, exs)
    ref = copy.deepcopy(m.policy).eval().requires_grad_(False)
    pol = list(m.policy.parameters())
    opt = torch.optim.Adam([dict(params=pol, lr=lr), dict(params=list(m.critic.parameters()), lr=1e-3)])
    rw = ExactReward(cts)
    _, cp = pools(cts, exs)
    sel = m12.make_selector(arm, cp, init_miss(cp), a)
    gen = torch.Generator().manual_seed(3000 + seed)
    ga = SimpleNamespace(**{**vars(a), "arm": "ppo"})
    logs = [m12.iteration(m, ref, opt, pol, cp, sel, cts, CPU, rw, a, ga, gen, it) for it in range(1, n + 1)]
    return m, opt, sel, cp, logs


# ------------------------------------------------------------ the circuit pool


def test_family_and_flow_labels():
    assert family_of("syn_mult6@gates") == "syn_mult" and family_of("syn_parity48_12") == "syn_parity"
    assert family_of("syn_rand32_40x16_s13") == "syn_rand"
    assert family_of("x7_randg24_250_s41") == "x7_randg" and family_of("x7_ham57") == "x7_ham"
    assert family_of("c432") == "iscas85" and family_of("c1355") == "iscas85"
    with pytest.raises(ValueError):
        family_of("c2670")                            # a held-out ISCAS circuit has no training family
    assert flow_of("syn_alu8@gates") == "gates" and flow_of("x7_cla8") == "techmap"


def test_circuit_pool_partitions_valid_training_faults_and_refuses_forbidden_circuits(toy):
    cts, exs = toy
    fp, cp = pools(cts, exs)
    assert sorted(i for m in cp.members for i in m) == list(range(len(fp)))
    for c, m in enumerate(cp.members):
        assert all(fp.items[i].circuit == cp.names[c] and fp.items[i].status == "detected" for i in m)
    assert cp.family == [family_of(n) for n in cp.names]
    assert sorted(set(cp.size)) <= ["large", "medium", "small"] and cp.static.size(0) == len(cp)
    assert torch.isfinite(cp.static).all()
    with pytest.raises(AssertionError, match="held-out"):
        FaultPool(exs, cts, forbid_circuits={"c17"})
    with pytest.raises(AssertionError, match="validation / test"):
        FaultPool(exs, cts, forbid_keys={exs[0].key})


# ------------------------------------------------------------ the sampler and its safeguards


def test_shape_floor_cap_and_window_properties():
    g = torch.Generator().manual_seed(0)
    for trial in range(50):
        n = 20
        logits = torch.randn(n, generator=g) * (10 if trial % 2 else 1)
        el = torch.rand(n, generator=g) > 0.3
        if int(el.sum()) < 8:
            continue
        q = shape(logits, el, eps=0.25, qmax=0.125)
        assert float(q.sum()) == pytest.approx(1.0, abs=1e-5)
        assert float(q.max()) <= 0.125 + 1e-6                               # cap
        assert float(q[el].min()) >= 0.25 / int(el.sum()) - 1e-6            # floor
        assert float(q[~el].abs().max() if (~el).any() else 0.0) == 0.0     # window
    big = torch.tensor([50.0] + [0.0] * 9)
    q = shape(big, torch.ones(10, dtype=torch.bool), eps=0.0, qmax=0.2)
    assert float(q[0]) == pytest.approx(0.2) and float(q[1:].sum()) == pytest.approx(0.8)
    with pytest.raises(ValueError):
        cap_probs(torch.full((4,), 0.25), 0.2, torch.ones(4, dtype=torch.bool))   # 4 x 0.2 < 1: infeasible


def test_window_masks_near_zero_circuits_and_falls_back_when_too_few_remain(toy):
    cts, exs = toy
    _, cp = pools(cts, exs)
    m = torch.tensor([0.2, 0.99, 0.3, 0.5, 0.4])               # circuit 1: recent detection 1% < 5%
    for mode in ("heuristic", "learned"):
        s = CircuitSelector(cp, mode, 0, m, qmax=0.25)
        q, el = s.distribution()
        assert el.tolist() == [True, False, True, True, True] and float(q[1]) == 0.0
        assert float(q[el].min()) >= 0.25 / 4 - 1e-6
    s = CircuitSelector(cp, "heuristic", 0, torch.tensor([0.99, 0.99, 0.3, 0.5, 0.4]), qmax=0.25)
    assert s.eligible().all()                                  # 3 eligible < 1 / qmax: all circuits eligible
    u = CircuitSelector(cp, "uniform", 0, m, qmax=0.25)        # arm A: no safeguard, plain uniform
    q, el = u.distribution()
    assert el.all() and torch.allclose(q, torch.full((5,), 0.2))


def test_untrained_adversary_draws_exactly_like_arm_A_and_heuristic_prefers_high_miss(toy):
    cts, exs = toy
    _, cp = pools(cts, exs)
    m = init_miss(cp)
    adv = CircuitSelector(cp, "learned", 3, m, qmax=0.5, hidden=8)
    uni = CircuitSelector(cp, "uniform", 3, m)
    qa, _ = adv.distribution()
    assert torch.allclose(qa.detach(), torch.full((5,), 0.2), atol=1e-7)
    assert adv.select(32)[0] == uni.select(32)[0]
    h = CircuitSelector(cp, "heuristic", 0, m, qmax=0.5, eps=0.0)
    q, _ = h.distribution()
    assert torch.all(q[1:] >= q[:-1])                          # m increases with the index
    _, info = h.select(8)
    assert info["q_entropy"] == pytest.approx(float(entropy(q)), abs=1e-6) and info["n_eligible"] == 5


# ------------------------------------------------------------ valid faults, shared draws


def test_selected_faults_are_members_of_the_chosen_circuits_and_draws_are_shared(toy):
    cts, exs = toy
    logs = {arm: run(cts, exs, arm=arm, n=3)[4] for arm in ("uni", "heur", "adv")}
    fp, cp = pools(cts, exs)
    for arm, ls in logs.items():
        for log in ls:
            sel = log["chosen"][4:]
            assert len(sel) == len(log["circuits"]) == 4
            for i, c in zip(sel, log["circuits"]):
                assert i in cp.members[c] and fp.items[i].status == "detected"
    for it in range(3):
        u = [logs[arm][it]["chosen"][:4] for arm in logs]
        assert u[0] == u[1] == u[2]                                     # the uniform half
    assert logs["uni"][0]["circuits"] == logs["adv"][0]["circuits"]     # untrained adversary == arm A
    rng = m12.pair_rng(0, 2)
    uni, u = m12.draw(rng, len(fp), 4, 4)
    want = cp.pick(logs["heur"][1]["circuits"], u)
    assert logs["heur"][1]["chosen"] == uni + want                      # the shared within-circuit draws


# ------------------------------------------------------------ rewards


def test_rewards_are_exact_and_the_adversary_gets_the_window_reward(toy, monkeypatch):
    cts, exs = toy
    seen, got = [], []
    real_call = ExactReward.__call__

    def spy_reward(self, items, vectors):
        r = real_call(self, items, vectors)
        seen.append((items, vectors, r))
        return r
    real_update = CircuitSelector.update

    def spy_update(self, rewards):
        got.append(list(rewards))
        return real_update(self, rewards)
    monkeypatch.setattr(ExactReward, "__call__", spy_reward)
    monkeypatch.setattr(CircuitSelector, "update", spy_update)
    _, _, _, cp, logs = run(cts, exs, arm="adv", n=2)
    rollouts = [s for s in seen if len(s[0]) == 8]
    assert len(rollouts) == 2 and len(got) == 2
    for (items, vectors, r), adv_r, log in zip(rollouts, got, logs):
        for e, vs, rs in zip(items, vectors, r):
            assert rs == [int(detected_by(cts[e.circuit], e.fault, v)) for v in vs]      # generator reward
        rates = [sum(rs[1:]) / (len(rs) - 1) for rs in r[4:]]
        assert adv_r == pytest.approx([window_reward(p) for p in rates])               # adversary reward
        assert log["window_reward"] == pytest.approx(sum(adv_r) / 4)
        assert log["miss_selected"] == pytest.approx(sum(1 - p for p in rates) / 4)
    assert window_reward(0.0) == 0.0 and window_reward(0.25) == 0.75 and window_reward(1.0) == 0.0


# ------------------------------------------------------------ isolation


def test_updates_touch_only_their_own_parameters(toy):
    cts, exs = toy
    a = args()
    m = model_of(cts, exs)
    ref = copy.deepcopy(m.policy).eval().requires_grad_(False)
    pol = list(m.policy.parameters())
    opt = torch.optim.Adam([dict(params=pol, lr=1e-3), dict(params=list(m.critic.parameters()), lr=1e-3)])
    _, cp = pools(cts, exs)
    adv = CircuitSelector(cp, "learned", 0, init_miss(cp), qmax=0.5, hidden=8)
    g0, o0 = state_sha256(m.state_dict()), optimizer_sha256(opt)
    a0 = state_sha256(adv.net.state_dict())
    adv.select(4)
    adv.update([1.0, 0.0, 0.5, 0.25])
    assert state_sha256(adv.net.state_dict()) != a0
    assert (state_sha256(m.state_dict()), optimizer_sha256(opt)) == (g0, o0)
    a1, ao1 = state_sha256(adv.net.state_dict()), optimizer_sha256(adv.opt)
    for p in adv.net.parameters():
        p.grad = None
    ga = SimpleNamespace(**{**vars(a), "arm": "ppo"})
    t10.update(m, ref, opt, pol, exs[:8], random.Random(0), cts, CPU, ExactReward(cts), None, ga,
               torch.Generator().manual_seed(1), 1)
    assert state_sha256(m.policy.state_dict()) != g0
    assert (state_sha256(adv.net.state_dict()), optimizer_sha256(adv.opt)) == (a1, ao1)
    assert all(p.grad is None for p in adv.net.parameters())
    assert not set(map(id, adv.net.parameters())) & {id(p) for grp in opt.param_groups for p in grp["params"]}


def test_validation_monitoring_never_reaches_the_selector(toy):
    cts, exs = toy
    m, _, sel, _, _ = run(cts, exs, arm="adv", n=1)
    h, ho = sel.sha256(), optimizer_sha256(sel.opt)
    mon = m11.monitor(m, copy.deepcopy(m.policy).eval(), {"val": exs[:6]}, cts, CPU, ExactReward(cts), 4)
    assert mon["val"]["n"] == 6
    assert (sel.sha256(), optimizer_sha256(sel.opt)) == (h, ho)
    feats = sel.features()
    assert feats.size(0) == len(sel.cpool) and feats.size(1) == sel.cpool.static.size(1) + 2


# ------------------------------------------------------------ replay, checkpoints, evaluation


@pytest.mark.parametrize("arm", ["uni", "heur", "adv"])
def test_short_episode_sequence_replays_bit_for_bit(toy, arm):
    cts, exs = toy
    m1, o1, s1, _, l1 = run(cts, exs, arm=arm)
    m2, o2, s2, _, l2 = run(cts, exs, arm=arm)
    m3, _, _, _, l3 = run(cts, exs, arm=arm, seed=1)
    assert state_sha256(m1.state_dict()) == state_sha256(m2.state_dict())
    assert optimizer_sha256(o1) == optimizer_sha256(o2)
    strip = lambda ls: [{k: v for k, v in d.items() if not k.startswith("s_")} for d in ls]  # noqa: E731
    assert strip(l1) == strip(l2)
    assert s1.sha256() == s2.sha256()
    if arm == "adv":
        assert optimizer_sha256(s1.opt) == optimizer_sha256(s2.opt)
    assert max_abs_diff(m1.state_dict(), m3.state_dict()) > 0 and l1[0]["chosen"] != l3[0]["chosen"]


@pytest.mark.parametrize("arm", ["heur", "adv"])
def test_snapshot_round_trips_into_the_stage7_evaluator_and_eval_leaves_weights_unchanged(toy, tmp_path,
                                                                                       monkeypatch, arm):
    cts, exs = toy
    m, _, sel, _, _ = run(cts, exs, arm=arm, n=2)
    for mod in (m12, e7):
        monkeypatch.setattr(mod, "ROOT", tmp_path)
    monkeypatch.setattr(m12, "GEN_START", tmp_path / "gen.pt")
    monkeypatch.setattr(t10, "START", tmp_path / "ref.pt")
    p = tmp_path / "ckpt" / f"{arm}_det_2_s0_at2.pt"
    ck_args = dict(head="independent", loss="care", surrogate=0.1, steps=5000, seed=2, tag=t10.START_TAG)
    h = m12.save_snapshot(p, m, ck_args, args(arm=arm), f"{arm}_det_2_s0", 2, sel)
    spec = e7.describe("s12", p, "best")
    assert (spec["encoder"], spec["data"], spec["point"]) == ("topo", "gatesmix", 2)
    pol = e7.load_any_policy(spec, in_dim(cts, exs), CPU)
    assert state_sha256(pol.state_dict()) == h == state_sha256(m.policy.state_dict())
    b = collate_ppo(exs, cts, REL)
    with torch.no_grad():
        assert torch.equal(pol(b["x"], b["node_type"], b["edge_index"], b["is_pi"]), m(b)[0])
    ck = torch.load(p, weights_only=False)
    assert ck["selector_sha256"] == sel.sha256()
    md5 = t10.md5(p)
    res = e7.score(pol, {"toy": exs}, cts, cts, CPU, activation=True)           # evaluation
    assert len(res["toy"]["det_bits"]) == len(exs)
    assert state_sha256(pol.state_dict()) == h and t10.md5(p) == md5


# ------------------------------------------------------------ the real pool (box only)


@pytest.mark.skipif(not (ROOT / "build" / "real8").exists() or not (ROOT / "build" / "stage7").exists(),
                    reason="needs the built Stage 7 / 8 data (box)")
def test_real_x7gm_pool_holds_no_validation_or_test_fault():
    import stage7_data as d7
    from src.adversary import base_circuit
    from src.synth7 import v7_catalogue
    from src.synth_circuits import VALIDATION
    circuits, train, val, r8, forbid_keys, forbid_c, _ = m12.load_data("pytest")
    pool = FaultPool(train, circuits, forbid_keys=forbid_keys, forbid_circuits=forbid_c)
    cp = CircuitPool(pool, circuits)
    keys = set(pool.keys)
    pool_c = {base_circuit(c) for c in pool.circuit_names}
    _, _, tsets = e7.test_sets()
    _, _, fsets = e7.flow_sets()
    for sets in (tsets, fsets, r8, {"val": val}):
        for name, items in sets.items():
            assert not keys & {e.key for e in items}, name
            if "test-circuit" in name or name.startswith("r8:"):
                assert not pool_c & {base_circuit(e.circuit) for e in items}, name
    assert (len(pool), len(cp)) == (m12.N_POOL, m12.N_CIRCUITS) and len(cp.families) == 17
    assert not pool_c & (set(d7.HELDOUT) | set(v7_catalogue()) | set(VALIDATION))
    assert sum(1 for f in cp.family if f.startswith("x7_")) == 24
