"""Stage 11: adversarial fault selection (src/adversary.py, scripts/stage11_marl.py).

Covered: the pool holds only valid (PODEM-detected, exactly re-simulated) training faults and
refuses anything else, including validation / test faults and held-out circuits; every
selector picks inside its group and the uniform half is shared by all arms; the untrained
adversary is uniform; the heuristic picks the lowest recent rate; the exact reward and the
adversary's reward (1 - sample detection rate of its pick, from the same rollouts); update
separation (the generator update never touches the adversary and vice versa); strict loading
of the Stage 10 generator start and snapshots that round-trip into the Stage 7 evaluator;
bit-identical replay of a short episode sequence from the seed, for every arm. One box-only
test checks the real pool against every validation and test set.
"""

from __future__ import annotations

import copy
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from src.adversary import (FaultPool, LearnedAdversary, RecentMissSelector, base_circuit,
                           draw_groups)
from src.dataset import DRIVE, JUSTIFY
from src.determinism import max_abs_diff, optimizer_sha256, state_sha256
from src.fault import enumerate_faults
from src.graph_builder import build_graph
from src.ppo_atpg import ExactReward, PPOPolicy, collate_ppo
from src.vector_data import build_examples, circuit_tensors, detected_by
from src.yosys_parser import load_netlist, synthesize

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import stage6_train as s6  # noqa: E402
import stage7_eval as e7  # noqa: E402
import stage10_ppo as t10  # noqa: E402
import stage11_marl as m11  # noqa: E402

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


def model_of(ct, exs, seed=0):
    return PPOPolicy(s6.make_policy("topo", "independent", in_dim(ct, exs), seed), site_col=ct.x_struct.size(1))


def args(**over):
    a = dict(arm="adv", seed=0, faults=8, adv_slots=4, group=4, samples=4, epochs=2, minibatch=4,
             critic_warmup=0, clip=0.2, ent=0.01, kl_ref=0.1, target_kl=0.0, surrogate=0.0,
             max_grad_norm=1.0, adv_lr=1e-2, adv_ent=0.01, adv_hidden=8)
    a.update(over)
    return SimpleNamespace(**a)


def selector_of(arm, pool, a):
    if arm == "adv":
        return LearnedAdversary(pool, a.seed, lr=a.adv_lr, ent=a.adv_ent, hidden=a.adv_hidden)
    if arm == "heur":
        return RecentMissSelector([((7 * i) % 5) / 4 for i in range(len(pool))])
    return None


def run(ct, exs, arm="adv", n=3, seed=0, lr=1e-3, **over):
    a = args(arm=arm, seed=seed, **over)
    torch.manual_seed(123)
    m = model_of(ct, exs)
    ref = copy.deepcopy(m.policy).eval().requires_grad_(False)
    pol = list(m.policy.parameters())
    opt = torch.optim.Adam([dict(params=pol, lr=lr), dict(params=list(m.critic.parameters()), lr=1e-3)])
    cd = {ct.name: ct}
    rw = ExactReward(cd)
    pool = FaultPool(exs, cd)
    sel = selector_of(arm, pool, a)
    gen = torch.Generator().manual_seed(3000 + seed)
    ga = SimpleNamespace(**{**vars(a), "arm": "ppo"})
    logs = [m11.iteration(m, ref, opt, pol, pool, sel, cd, CPU, rw, a, ga, gen, it) for it in range(1, n + 1)]
    return m, opt, sel, pool, logs


# ------------------------------------------------------------ the pool: valid faults only


def test_pool_refuses_untestable_duplicate_and_forbidden_faults(c17, tmp_path):
    g, ct, exs = c17
    (tmp_path / "red.v").write_text(REDUNDANT_V)
    gr = build_graph(load_netlist(synthesize(tmp_path / "red.v", tmp_path / "red.json", flow="techmap")),
                     flow="techmap")
    ctr = circuit_tensors(gr)
    red = [e for e in build_examples(ctr, enumerate_faults(gr)) if e.status == "redundant"]
    assert red
    cd = {ct.name: ct, ctr.name: ctr}
    FaultPool(exs, cd)                                         # the valid pool builds
    with pytest.raises(AssertionError, match="not PODEM-detected"):
        FaultPool(exs + red[:1], cd)
    with pytest.raises(AssertionError, match="duplicate"):
        FaultPool(exs + exs[:1], cd)
    with pytest.raises(AssertionError, match="validation / test"):
        FaultPool(exs, cd, forbid_keys={exs[3].key})
    with pytest.raises(AssertionError, match="held-out"):
        FaultPool(exs, cd, forbid_circuits={ct.name + "@gates"})
    assert base_circuit("c432@gates") == "c432"


def test_every_pool_target_is_verified_by_exact_simulation(c17):
    _, ct, exs = c17
    cd = {ct.name: ct}
    pool = FaultPool(exs, cd)
    assert pool.verify_targets(ExactReward(cd)) == len(exs)
    bad = copy.copy(exs[0])
    names = ct.pi_names
    for v in range(2 ** len(names)):              # a vector that does NOT detect exs[0]
        vec = [(v >> i) & 1 for i in range(len(names))]
        if not detected_by(ct, bad.fault, vec):
            break
    bad.target = torch.tensor(vec)
    with pytest.raises(AssertionError, match="do not detect"):
        FaultPool([bad] + exs[1:], cd).verify_targets(ExactReward(cd))


def test_selectors_pick_inside_their_group_and_share_the_uniform_half(c17):
    _, ct, exs = c17
    pool = FaultPool(exs, {ct.name: ct})
    import random
    groups = draw_groups(random.Random(5), len(pool), 8, 4)
    assert all(len(set(g)) == 4 and all(0 <= i < len(pool) for i in g) for g in groups)
    a = args()
    for arm in ("ppo", "adv", "heur"):
        chosen, info = m11.choose(arm, selector_of(arm, pool, a), groups, 4)
        assert chosen[:4] == [g[0] for g in groups[:4]]                       # the uniform half
        assert all(c in g for c, g in zip(chosen, groups))
        if arm == "ppo":
            assert chosen == [g[0] for g in groups]
    logs = {arm: run(ct, exs, arm=arm, n=2)[4] for arm in ("ppo", "adv", "heur")}
    for it in range(2):
        u = [logs[arm][it]["chosen"][:4] for arm in logs]
        assert u[0] == u[1] == u[2]


def test_untrained_adversary_is_uniform_and_heuristic_takes_the_lowest_rate(c17):
    _, ct, exs = c17
    pool = FaultPool(exs, {ct.name: ct})
    adv = LearnedAdversary(pool, seed=0)
    assert float(adv.pool_scores().abs().max()) == 0.0
    _, info = adv.select([[0, 1, 2, 3], [4, 5, 6, 7]])
    assert info["entropy"] == pytest.approx(math.log(4), abs=1e-6)
    h = RecentMissSelector([1.0, 0.5, 0.5, 0.0, 1.0, 1.0])
    picked, _ = h.select([[0, 1, 2], [2, 1, 0], [0, 4, 5], [3, 0, 1]])
    assert picked == [1, 2, 0, 3]                  # lowest rate; ties to the earlier member
    h.observe([3], [1.0])
    assert h.select([[3, 1]])[0] == [1]


# ------------------------------------------------------------ rewards


def test_rewards_are_exact_and_the_adversary_gets_one_minus_sample_detection(c17, monkeypatch):
    _, ct, exs = c17
    seen, got = [], []
    real_call = ExactReward.__call__

    def spy_reward(self, items, vectors):
        r = real_call(self, items, vectors)
        seen.append((items, vectors, r))
        return r
    real_update = LearnedAdversary.update

    def spy_update(self, rewards):
        got.append(list(rewards))
        return real_update(self, rewards)
    monkeypatch.setattr(ExactReward, "__call__", spy_reward)
    monkeypatch.setattr(LearnedAdversary, "update", spy_update)
    _, _, _, _, logs = run(ct, exs, arm="adv", n=2)
    rollouts = [s for s in seen if len(s[0]) == 8]               # the two training rollouts
    assert len(rollouts) == 2 and len(got) == 2
    for (items, vectors, r), adv_r, log in zip(rollouts, got, logs):
        for e, vs, rs in zip(items, vectors, r):
            assert rs == [int(detected_by(ct, e.fault, v)) for v in vs]          # generator reward
        want = [1 - sum(rs[1:]) / (len(rs) - 1) for rs in r[4:]]
        assert adv_r == pytest.approx(want)                                     # adversary reward
        assert log["miss_selected"] == pytest.approx(sum(want) / 4)
        assert [e.key for e in items] == [exs[i].key for i in log["chosen"]]


# ------------------------------------------------------------ update separation


def test_updates_touch_only_their_own_parameters(c17):
    _, ct, exs = c17
    cd = {ct.name: ct}
    a = args()
    m = model_of(ct, exs)
    ref = copy.deepcopy(m.policy).eval().requires_grad_(False)
    pol = list(m.policy.parameters())
    opt = torch.optim.Adam([dict(params=pol, lr=1e-3), dict(params=list(m.critic.parameters()), lr=1e-3)])
    pool = FaultPool(exs, cd)
    adv = LearnedAdversary(pool, 0, hidden=8)
    ga = SimpleNamespace(**{**vars(a), "arm": "ppo"})
    gen = torch.Generator().manual_seed(1)
    # adversary step alone: generator weights and optimizer untouched
    g0, o0 = state_sha256(m.state_dict()), optimizer_sha256(opt)
    a0 = state_sha256(adv.state())
    adv.select([[0, 1, 2, 3], [4, 5, 6, 7]])
    adv.update([1.0, 0.0])
    assert state_sha256(adv.state()) != a0
    assert (state_sha256(m.state_dict()), optimizer_sha256(opt)) == (g0, o0)
    # generator step alone: adversary weights, gradients and optimizer untouched
    a1, ao1 = state_sha256(adv.state()), optimizer_sha256(adv.opt)
    for p in adv.net.parameters():
        p.grad = None
    import random
    t10.update(m, ref, opt, pol, exs[:8], random.Random(0), cd, CPU, ExactReward(cd), None, ga, gen, 1)
    assert state_sha256(m.policy.state_dict()) != g0
    assert (state_sha256(adv.state()), optimizer_sha256(adv.opt)) == (a1, ao1)
    assert all(p.grad is None for p in adv.net.parameters())
    assert not set(map(id, adv.net.parameters())) & {id(p) for grp in opt.param_groups for p in grp["params"]}


# ------------------------------------------------------------ checkpoints


def _fake_start(path, m, **over):
    a = dict(head="independent", loss="care", surrogate=0.1, steps=5000, seed=2,
             tag=f"{t10.START_TAG}_s10-{m11.GEN_START_RUN}", stage10=dict(arm="ppo"))
    a.update(over)
    torch.save(dict(state=m.policy.state_dict(), critic=m.critic.state_dict(), args=a,
                    iter=m11.GEN_START_ITER, init_md5=t10.START_MD5), path)


def test_load_gen_start_is_strict(c17, tmp_path):
    _, ct, exs = c17
    m = model_of(ct, exs, seed=5)
    p = tmp_path / "gen.pt"
    _fake_start(p, m)
    sc = ct.x_struct.size(1)
    got, _ = m11.load_gen_start(p, in_dim(ct, exs), sc, CPU, expect_md5=t10.md5(p))
    assert state_sha256(got.state_dict()) == state_sha256(m.state_dict())         # policy AND critic
    with pytest.raises(FileNotFoundError):
        m11.load_gen_start(tmp_path / "nope.pt", in_dim(ct, exs), sc, CPU, expect_md5=None)
    with pytest.raises(ValueError):
        m11.load_gen_start(p, in_dim(ct, exs), sc, CPU, expect_md5="0" * 32)
    for bad in (dict(tag=f"{t10.START_TAG}_s10-sl_det_240_s0"), dict(stage10=dict(arm="sl"))):
        q = tmp_path / "bad.pt"
        _fake_start(q, m, **bad)
        with pytest.raises(ValueError):
            m11.load_gen_start(q, in_dim(ct, exs), sc, CPU, expect_md5=None)
    sd = dict(m.critic.state_dict())
    sd.pop(next(iter(sd)))
    torch.save(dict(state=m.policy.state_dict(), critic=sd, iter=m11.GEN_START_ITER, init_md5=t10.START_MD5,
                    args=dict(head="independent", seed=2, tag=f"{t10.START_TAG}_s10-{m11.GEN_START_RUN}",
                              stage10=dict(arm="ppo"))), tmp_path / "x.pt")
    with pytest.raises(RuntimeError):
        m11.load_gen_start(tmp_path / "x.pt", in_dim(ct, exs), sc, CPU, expect_md5=None)


def test_the_committed_generator_start_is_stage10s_snapshot(c17):
    import json
    _, ct, exs = c17
    assert t10.md5(m11.GEN_START) == m11.GEN_START_MD5
    m, ck = m11.load_gen_start(m11.GEN_START, in_dim(ct, exs), ct.x_struct.size(1), CPU)
    rec = json.loads((ROOT / "results" / "stage10" / "runs" / "ppo_det_240_s0.json").read_text())
    assert state_sha256(m.policy.state_dict()) == rec["snapshots"]["160"]["policy"]
    assert ck["init_md5"] == t10.START_MD5 and t10.md5(t10.START) == t10.START_MD5


@pytest.mark.parametrize("arm", ["adv", "heur"])
def test_snapshot_round_trips_into_the_stage7_evaluator(c17, tmp_path, monkeypatch, arm):
    _, ct, exs = c17
    m, _, sel, _, _ = run(ct, exs, arm=arm, n=2)
    for mod in (m11, e7):
        monkeypatch.setattr(mod, "ROOT", tmp_path)
    monkeypatch.setattr(m11, "GEN_START", tmp_path / "gen.pt")
    monkeypatch.setattr(t10, "START", tmp_path / "ref.pt")
    p = tmp_path / "ckpt" / f"{arm}_det_2_s0_at2.pt"
    ck_args = dict(head="independent", loss="care", surrogate=0.1, steps=5000, seed=2, tag=t10.START_TAG)
    h = m11.save_snapshot(p, m, ck_args, args(arm=arm), f"{arm}_det_2_s0", 2, sel)
    spec = e7.describe("s11", p, "best")
    assert (spec["encoder"], spec["data"], spec["point"]) == ("topo", "gatesmix", 2)
    pol = e7.load_any_policy(spec, in_dim(ct, exs), CPU)
    assert state_sha256(pol.state_dict()) == h == state_sha256(m.policy.state_dict())
    b = collate_ppo(exs, {ct.name: ct}, REL)
    with torch.no_grad():
        assert torch.equal(pol(b["x"], b["node_type"], b["edge_index"], b["is_pi"]), m(b)[0])
    ck = torch.load(p, weights_only=False)
    if arm == "adv":
        assert state_sha256(ck["adversary"]) == state_sha256(sel.state())
    else:
        assert ck["heuristic_sha256"] == sel.sha256()


# ------------------------------------------------------------ deterministic replay


@pytest.mark.parametrize("arm", ["ppo", "adv", "heur"])
def test_short_episode_sequence_replays_bit_for_bit(c17, arm):
    _, ct, exs = c17
    m1, o1, s1, _, l1 = run(ct, exs, arm=arm)
    m2, o2, s2, _, l2 = run(ct, exs, arm=arm)
    m3, _, _, _, l3 = run(ct, exs, arm=arm, seed=1)
    assert state_sha256(m1.state_dict()) == state_sha256(m2.state_dict())
    assert optimizer_sha256(o1) == optimizer_sha256(o2)
    strip = lambda ls: [{k: v for k, v in d.items() if not k.startswith("s_")} for d in ls]  # noqa: E731
    assert strip(l1) == strip(l2)
    assert max_abs_diff(m1.state_dict(), m3.state_dict()) > 0 and l1[0]["chosen"] != l3[0]["chosen"]
    if arm == "adv":
        assert state_sha256(s1.state()) == state_sha256(s2.state())
        assert optimizer_sha256(s1.opt) == optimizer_sha256(s2.opt)
    if arm == "heur":
        assert s1.sha256() == s2.sha256()


# ------------------------------------------------------------ the real pool (box only)


@pytest.mark.skipif(not (ROOT / "build" / "real8").exists() or not (ROOT / "build" / "stage7").exists(),
                    reason="needs the built Stage 7 / 8 data (box)")
def test_real_pool_holds_no_validation_or_test_fault():
    import stage7_data as d7
    import stage8_data as d8
    circuits, train, val, r8, forbid_keys, forbid_c, _ = m11.load_data("pytest")
    pool = FaultPool(train, circuits, forbid_keys=forbid_keys, forbid_circuits=forbid_c)
    keys = set(pool.keys)
    pool_c = {base_circuit(c) for c in pool.circuit_names}
    _, _, tsets = e7.test_sets()
    _, _, fsets = e7.flow_sets()
    for sets in (tsets, fsets, r8, {"val": val}):
        for name, items in sets.items():
            assert not keys & {e.key for e in items}, name                  # no evaluation fault
            if "test-circuit" in name or name.startswith("r8:"):          # unseen-circuit sets
                assert not pool_c & {base_circuit(e.circuit) for e in items}, name
    assert len(pool) == 15656 and len(pool.circuit_names) == 58
    assert not pool_c & set(d7.HELDOUT) and len(d8.R8_REPS) == 2
