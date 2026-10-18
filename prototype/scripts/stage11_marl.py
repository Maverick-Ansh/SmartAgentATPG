"""Stage 11: adversarial fault selection (MARL) vs PPO continuation, from the Stage 10 PPO checkpoint.

    python scripts/stage11_marl.py --arm ppo  --seed 0 --iters N --snapshots ... --det on   # B: continuation
    python scripts/stage11_marl.py --arm adv  --seed 0 --iters N --snapshots ... --det on   # C: learned adversary
    python scripts/stage11_marl.py --arm heur --seed 0 --iters N --snapshots ... --det on   # D: heuristic selector

Generator start: results/stage10/ckpt/ppo_det_240_s0_at160.pt (Stage 10's validation-best PPO
snapshot), policy AND critic, loaded strictly, md5 checked before and after. The KL anchor is
Stage 10's own reference, the supervised gatesmix seed-2 start (`stage10_ppo.load_start`), so
arm B is the Stage 10 PPO objective continued unchanged.

Pool: Stage 8's gatesmix training list (15,656 PODEM-detected faults, 58 circuits), checked
against Stage 8's record, every target re-simulated exactly, and asserted disjoint from the
validation faults, the familiar test faults, the held-out ISCAS circuits and R8.

One iteration (all arms; src/adversary.py has the game and why it is stable):
  1. rng = Random(30000 + 1000 seed + it) draws `--faults` groups of `--group` pool faults.
  2. slots 0 .. n_uni - 1 take member 0 of their group (uniform). The other `--adv-slots`
     slots: arm B takes member 0 too (so B is uniform sampling), arm C's learned adversary
     samples one member, arm D takes the member with the lowest recent detection rate.
  3. the generator update is stage10_ppo.update, unchanged: K sampled vectors + the
     deterministic one per fault, exact reward, PPO-clip, entropy, KL to the gatesmix start.
  4. arm C: REINFORCE on R = 1 - (sample detection rate) of each selected fault, with its own
     optimiser. Arm D: the rolled-out faults' rates replace their table entries.
The same rng then shuffles the minibatches, so for a seed all three arms share the groups, the
uniform half of every batch and the shuffles; they differ only in the selected half.

Monitoring every `--eval-every` iterations: Stage 10's monitor (familiar validation sample +
R8 sample, exact) plus each set's deterministic detection bits (retention). Snapshots go to
build/stage11/ckpt/<run>_at<it>.pt in the Stage 7 evaluator's format. Selection is NOT done
here (stage11_select.py, R8 only). No test set is ever scored here.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src.determinism import MODES, configure, optimizer_sha256, state_sha256  # noqa: E402
import stage10_ppo as t10  # noqa: E402

OUT = ROOT / "results" / "stage11"
BUILD = ROOT / "build" / "stage11"
GEN_START = ROOT / "results" / "stage10" / "ckpt" / "ppo_det_240_s0_at160.pt"
GEN_START_MD5 = "b1112bfbb4c1b37239a855167303277d"
GEN_START_RUN = "ppo_det_240_s0"
GEN_START_ITER = 160
CENSUS = OUT / "census.json"
PAIR_BASE = 30_000
ARMS = ("ppo", "adv", "heur")


def load_gen_start(path, in_dim, site_col, dev, expect_md5=GEN_START_MD5):
    """Stage 10's ppo_det_240_s0_at160: policy (strict) + critic (strict). Raises on any mismatch."""
    import stage6_train as s6
    import torch
    from src.ppo_atpg import PPOPolicy
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"generator start missing: {path}")
    if expect_md5 and t10.md5(path) != expect_md5:
        raise ValueError(f"{path.name}: md5 {t10.md5(path)} != recorded {expect_md5}")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    a, s10 = ck["args"], ck["args"].get("stage10", {})
    if (a.get("tag") != f"{t10.START_TAG}_s10-{GEN_START_RUN}" or s10.get("arm") != "ppo"
            or ck.get("iter") != GEN_START_ITER or ck.get("init_md5") != t10.START_MD5):
        raise ValueError(f"{path.name} is not Stage 10's {GEN_START_RUN} at {GEN_START_ITER}")
    pol = s6.load_policy(path, in_dim, dev)
    model = PPOPolicy(pol, site_col=site_col)
    model.critic.load_state_dict(ck["critic"], strict=True)
    return model.to(dev), ck


def load_data(run):
    """Stage 10's data (gatesmix training list, familiar validation, R8) plus the keys of the
    familiar test faults and the held-out circuits, used ONLY to assert the pool excludes them."""
    import stage8_data as d8
    import stage8_train as t8
    from stage4_build import HELDOUT_CIRCUITS
    from stage4_train import DATA
    out = OUT / "data" / run                    # one data record per run: no two runs write one file
    t8.OUT = out
    heldout = [c for c in HELDOUT_CIRCUITS if (DATA / f"{c}.pt").exists()]
    circuits, train, val, test, held, _stats = t8.patched_load_data("gatesmix")(heldout)
    mine = json.loads((out / "runs" / "data_gatesmix.json").read_text())
    ref = json.loads(t10.STAGE8_DATA.read_text())
    for k in ("n_train", "n_ca", "circuits", "per_circuit"):
        if mine[k] != ref[k]:
            raise AssertionError(f"gatesmix data differs from Stage 8's record in {k!r}")
    if not all(e.status == "detected" and e.target is not None for e in train + val):
        raise AssertionError("an untestable or aborted fault is in the training / validation data")
    c8, r8 = d8.r8_sets(reps=("techmap", "gates"))
    forbid_keys = ({e.key for e in val} | {e.key for e in test}
                   | {e.key for exs in held.values() for e in exs})      # held: circuit -> examples
    forbid_circuits = set(HELDOUT_CIRCUITS) | set(held) | {e.circuit for s in r8.values() for e in s}
    circuits = dict(circuits)
    circuits.update(c8)
    del test, held
    return circuits, train, val, r8, forbid_keys, forbid_circuits, dict(n_train=mine["n_train"],
                                                                         circuits=len(mine["circuits"]))


def load_census(pool):
    """The start generator's sample-detection rate on every pool fault (stage11_census.py)."""
    c = json.loads(CENSUS.read_text())
    if c["pool_sha256"] != pool.sha256() or c["gen_md5"] != GEN_START_MD5:
        raise AssertionError("census.json was made for another pool or another generator")
    return c["sample_rate"]


def pair_rng(seed: int, it: int) -> random.Random:
    return random.Random(PAIR_BASE + 1000 * seed + it)


def make_selector(arm, pool, a):
    from src.adversary import LearnedAdversary, RecentMissSelector
    if arm == "adv":
        return LearnedAdversary(pool, a.seed, lr=a.adv_lr, ent=a.adv_ent, hidden=a.adv_hidden)
    if arm == "heur":
        return RecentMissSelector(load_census(pool))
    return None


def choose(arm, selector, groups, n_uni):
    """-> chosen pool indices (one per slot), selection info for the selected slots."""
    head = [g[0] for g in groups[:n_uni]]
    tail = groups[n_uni:]
    if arm == "ppo" or not tail:
        return head + [g[0] for g in tail], dict(pos=[0] * len(tail), entropy=None, score_sd=None)
    picked, info = selector.select(tail)
    return head + picked, info


def iteration(model, ref, opt, pol_params, pool, selector, cdev, dev, reward, a, ga, gen, it):
    """One Stage 11 iteration. Returns its log (training statistics only)."""
    from src.adversary import draw_groups
    rng = pair_rng(a.seed, it)
    groups = draw_groups(rng, len(pool), a.faults, a.group)
    n_uni = a.faults - a.adv_slots
    chosen, info = choose(a.arm, selector, groups, n_uni)
    items = [pool.items[i] for i in chosen]
    log, r_all = t10.update(model, ref, opt, pol_params, items, rng, cdev, dev, reward, None, ga, gen, it)
    rate = [sum(rj[1:]) / (len(rj) - 1) for rj in r_all]           # sample detection rate per slot
    miss = [1.0 - r for r in rate]
    log.update(miss_uniform=sum(miss[:n_uni]) / max(1, n_uni),
               miss_selected=sum(miss[n_uni:]) / max(1, len(miss) - n_uni),
               sel_entropy=info["entropy"], sel_score_sd=info["score_sd"],
               sel_pos=[info["pos"].count(p) for p in range(a.group)], chosen=chosen)
    if a.arm == "adv":
        log.update(selector.update(miss[n_uni:]))
    elif a.arm == "heur":
        selector.observe(chosen, rate)
    return log


def monitor(model, ref, sets, cdev, dev, reward, m):
    """Stage 10's monitor rows + each set's deterministic detection bits."""
    from stage5_ppo import stochastic_eval
    row = {}
    for name, items in sets.items():
        s = stochastic_eval(model, ref, items, cdev, dev, reward, m, seed=t10.EVAL_SEED)
        row[name] = {k: s.get(k) for k in ("n", "det", "sample_det", "best_of_m", "entropy_per_pi",
                                           "saturated", "kl_ref", "bits_changed", "value_mean", "det_bits")}
    return row


def save_snapshot(path, model, ck_args, a, run, it, selector=None):
    import torch
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu().clone() for k, v in model.policy.state_dict().items()}
    args = dict(ck_args)
    args["tag"] = f"{t10.START_TAG}_s11-{run}"
    args["stage11"] = vars(a)
    extra = {}
    if a.arm == "adv":
        extra["adversary"] = selector.state()
    if a.arm == "heur":
        extra["heuristic_sha256"] = selector.sha256()
    torch.save(dict(state=state, critic={k: v.detach().cpu().clone() for k, v in model.critic.state_dict().items()},
                    args=args, best_step=it, step=it, iter=it, init_ckpt=str(GEN_START.relative_to(ROOT)),
                    init_md5=GEN_START_MD5, ref_ckpt=str(t10.START.relative_to(ROOT)), ref_md5=t10.START_MD5,
                    **extra), path)
    return state_sha256(state)


def selector_stats(arm, selector, pool):
    """Where the selector's preference sits: per-circuit mean score (adv) / rate (heur)."""
    if arm == "adv":
        s = selector.pool_scores()
        per_c = {c: float(s[pool.circuit_id == i].mean()) for i, c in enumerate(pool.circuit_names)}
        return dict(score_mean=float(s.mean()), score_sd=float(s.std()), per_circuit=per_c)
    if arm == "heur":
        r = selector.rate
        return dict(rate_mean=sum(r) / len(r), observed=sum(1 for o in selector.observed if o))
    return {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=ARMS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--snapshots", default="")
    ap.add_argument("--faults", type=int, default=64, help="slots per iteration")
    ap.add_argument("--adv-slots", type=int, default=32, help="slots the selector fills (arm B: uniform)")
    ap.add_argument("--group", type=int, default=4, help="candidates per slot")
    ap.add_argument("--adv-lr", type=float, default=1e-2)
    ap.add_argument("--adv-ent", type=float, default=0.01)
    ap.add_argument("--adv-hidden", type=int, default=32)
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--critic-lr", type=float, default=1e-3)
    ap.add_argument("--critic-warmup", type=int, default=0, help="the critic is loaded with the policy")
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--ent", type=float, default=0.01)
    ap.add_argument("--kl-ref", type=float, default=0.1)
    ap.add_argument("--target-kl", type=float, default=0.05)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=40)
    ap.add_argument("--eval-samples", type=int, default=8)
    ap.add_argument("--r8-per-set", type=int, default=15)
    ap.add_argument("--val-n", type=int, default=300)
    ap.add_argument("--verify-pool", type=int, default=1)
    ap.add_argument("--det", default="off", choices=MODES)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    det = configure(a.det)
    import numpy as np
    import torch
    from src.adversary import FaultPool
    from src.ppo_atpg import ExactReward, set_seed
    if not torch.cuda.is_available():
        a.device = "cpu"
    if not 0 <= a.adv_slots <= a.faults:
        raise SystemExit("--adv-slots must be within [0, --faults]")
    torch.set_num_threads(a.threads)
    set_seed(a.seed)
    snaps = sorted({int(s) for s in a.snapshots.split(",") if s.strip()} | {a.iters})
    run = f"{a.arm}{'_det' if a.det == 'on' else ''}_{a.iters}_s{a.seed}{a.tag}"
    (OUT / "runs").mkdir(parents=True, exist_ok=True)
    t_load = time.time()
    circuits, train, val, r8, forbid_keys, forbid_c, data_rec = load_data(run)
    dev = torch.device(a.device)
    cdev = {c: ct.to(dev) for c, ct in circuits.items()}
    in_dim = circuits["c17"].x_struct.size(1) + train[0].fault_x.size(1)
    s_cols = circuits["c17"].x_struct.size(1)
    gen_md5, ref_md5 = t10.md5(GEN_START), t10.md5(t10.START)
    model, ck = load_gen_start(GEN_START, in_dim, s_cols, dev)
    ref_pol, _ = t10.load_start(t10.START, in_dim, dev)
    ref = ref_pol.eval().requires_grad_(False)
    pol_params = list(model.policy.parameters())
    opt = torch.optim.Adam([dict(params=pol_params, lr=a.lr),
                            dict(params=list(model.critic.parameters()), lr=a.critic_lr)])
    reward = ExactReward(circuits)
    pool = FaultPool(train, circuits, forbid_keys=forbid_keys, forbid_circuits=forbid_c)
    verified = pool.verify_targets(reward) if a.verify_pool else 0
    selector = make_selector(a.arm, pool, a)
    gen = torch.Generator(device=dev).manual_seed(3000 + a.seed)
    ga = SimpleNamespace(**{**vars(a), "arm": "ppo", "surrogate": 0.0})   # the generator is PPO in every arm
    mon_sets = dict(val=random.Random(0).sample(val, min(a.val_n, len(val))))
    mon_sets.update({f"r8_{k}": v for k, v in t10.r8_sample(r8, a.r8_per_set).items()})
    load_s = time.time() - t_load
    gen_h0 = state_sha256(model.policy.state_dict())
    print(f"{run}: generator {GEN_START.name} md5 {gen_md5} policy {gen_h0[:16]} | ref md5 {ref_md5} | pool "
          f"{len(pool)} faults, {len(pool.circuit_names)} circuits, sha {pool.sha256()[:16]}, {verified} targets "
          f"verified | data {json.dumps(data_rec)} | det {json.dumps(det)} | load {load_s:.0f}s", flush=True)

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    t0 = time.time()
    hist = [dict(iter=0, minutes=0.0, selector=selector_stats(a.arm, selector, pool),
                 **monitor(model, ref, mon_sets, cdev, dev, reward, a.eval_samples))]
    print("MON", json.dumps({k: v for k, v in hist[-1].items() if k != "selector"}, default=str)[:600], flush=True)
    t_mon0 = t_mon = time.time() - t0
    logs, hashes = [], {}
    t_train = time.time()
    for it in range(1, a.iters + 1):
        log = iteration(model, ref, opt, pol_params, pool, selector, cdev, dev, reward, a, ga, gen, it)
        logs.append(log)
        if it % 5 == 0 or it <= 2:
            print("IT", json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in log.items()
                                    if k != "chosen"}), flush=True)
        if it in snaps:
            h = save_snapshot(BUILD / "ckpt" / f"{run}_at{it}.pt", model, ck["args"], a, run, it, selector)
            hashes[it] = dict(policy=h, optimizer=optimizer_sha256(opt))
            if a.arm == "adv":
                hashes[it].update(adversary=state_sha256(selector.state()),
                                  adversary_optimizer=optimizer_sha256(selector.opt))
            if a.arm == "heur":
                hashes[it]["heuristic"] = selector.sha256()
            print("SNAP", it, h[:16], flush=True)
        if it % a.eval_every == 0 or it == a.iters:
            tm = time.time()
            row = dict(iter=it, minutes=round((time.time() - t_train) / 60, 2),
                       selector=selector_stats(a.arm, selector, pool),
                       **monitor(model, ref, mon_sets, cdev, dev, reward, a.eval_samples))
            t_mon += time.time() - tm
            hist.append(row)
            print("MON", json.dumps({k: v for k, v in row.items() if k != "selector"}, default=str)[:600], flush=True)
    wall = (time.time() - t_train) / 60
    assert t10.md5(GEN_START) == gen_md5 == GEN_START_MD5, "generator start changed during the run"
    assert t10.md5(t10.START) == ref_md5 == t10.START_MD5, "reference checkpoint changed during the run"
    res = dict(run=run, arm=a.arm, seed=a.seed, args=vars(a), determinism=det,
               gen_start=str(GEN_START.relative_to(ROOT)), gen_start_md5=gen_md5, gen_start_policy=gen_h0,
               ref=str(t10.START.relative_to(ROOT)), ref_md5=ref_md5, data=data_rec,
               pool=dict(n=len(pool), circuits=pool.circuit_names, sha256=pool.sha256(), verified=verified,
                         forbid_keys=len(forbid_keys), forbid_circuits=sorted(forbid_c)),
               monitor_sizes={k: len(v) for k, v in mon_sets.items()},
               history=hist, iters=logs, snapshots=hashes,
               policy_updates=int(sum(l["updates"] for l in logs)),
               wall_minutes=wall, monitor_minutes=t_mon / 60, train_minutes=wall - (t_mon - t_mon0) / 60,
               load_seconds=load_s, s_per_iter=float(np.mean([l["s_fwd"] + l["s_sim"] + l["s_upd"] for l in logs])),
               reward_calls=reward.calls, reward_vectors=reward.vectors,
               peak_mem_mb=(torch.cuda.max_memory_allocated(dev) / 2**20) if dev.type == "cuda" else None,
               device=str(dev), gpu=torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
               torch=torch.__version__, python=sys.version.split()[0])
    (OUT / "runs" / f"{run}.json").write_text(json.dumps(res))
    print("RUN11_DONE", run, f"{wall:.1f} min", flush=True)


if __name__ == "__main__":
    main()
