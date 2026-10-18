"""Stage 12: adversarial CIRCUIT selection vs uniform and heuristic circuit sampling, from the Stage 10 PPO checkpoint.

    python scripts/stage12_marl.py --arm uni  --seed 0 --iters N --snapshots ... --det on   # A: uniform circuits
    python scripts/stage12_marl.py --arm heur --seed 0 --iters N --snapshots ... --det on   # B: hardest circuits (heuristic)
    python scripts/stage12_marl.py --arm adv  --seed 0 --iters N --snapshots ... --det on   # C: learned circuit adversary

Generator start: results/stage10/ckpt/ppo_det_240_s0_at160.pt, policy AND critic, loaded strictly by
Stage 11's `load_gen_start` (md5 checked before and after). KL anchor: Stage 10's reference, the
supervised gatesmix seed-2 start. So the generator objective is Stage 10's PPO objective, unchanged.

Pool: Stage 8's x7gm training list (gatesmix + every detected example of the 24 X7 circuits: 23,898
PODEM-detected faults, 82 circuits, 17 families), checked against Stage 8's record, every target
re-simulated exactly, and asserted disjoint from the validation faults, the familiar test faults, the
held-out ISCAS circuits, R8, Stage 6's validation circuits and Stage 7's V7 circuits.

One iteration (all arms; src/circuit_adversary.py has the game, the safeguards and why):
  1. rng = Random(50000 + 1000 seed + it) draws n_uni uniform pool faults (slots 0 .. n_uni - 1)
     and one uniform number u_k per selected slot.
  2. the selector draws a circuit c_k for each of the `--adv-slots` selected slots from its own
     distribution q (own generator, seeded 4000 + seed); slot k takes members[c_k][floor(u_k n_c)].
     Arm A: q uniform over circuits. Arm B: softmax(recent miss / tau) with the safeguards. Arm C:
     the learned adversary's softmax with the same safeguards.
  3. the generator update is stage10_ppo.update, unchanged.
  4. arm C: REINFORCE on R_k = (1 - p_k) if p_k > 0 else 0. Every arm then updates its per-circuit
     recent miss rate from all slots (arm B selects with it, arm C sees it, arm A only logs it).
The same rng then shuffles the minibatches, so for a seed all arms share the uniform half, the u's
and the shuffles; they differ only in which circuits the selected half comes from.

Monitoring every `--eval-every` iterations: Stage 10's monitor (familiar validation sample + R8 sample).
Snapshots: build/stage12/ckpt/<run>_at<it>.pt in the Stage 7 evaluator's format. No test set is
scored here; selection is stage12_select.py, R8 only.
"""

from __future__ import annotations

import argparse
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
import stage11_marl as m11  # noqa: E402

OUT = ROOT / "results" / "stage12"
BUILD = ROOT / "build" / "stage12"
GEN_START, GEN_START_MD5 = m11.GEN_START, m11.GEN_START_MD5
STAGE8_X7GM = ROOT / "results" / "stage8" / "runs" / "data_x7gm.json"
CENSUS = OUT / "census.json"
PAIR_BASE = 50_000
ARMS = {"uni": "uniform", "heur": "heuristic", "adv": "learned"}
N_POOL, N_CIRCUITS = 23898, 82


def load_data(run):
    """The x7gm training list, familiar validation and R8, plus every key / circuit the pool must exclude."""
    import stage8_data as d8
    import stage8_train as t8
    from stage4_build import HELDOUT_CIRCUITS
    from stage4_train import DATA
    from src.synth7 import v7_catalogue
    from src.synth_circuits import VALIDATION
    out = OUT / "data" / run
    t8.OUT = out
    heldout = [c for c in HELDOUT_CIRCUITS if (DATA / f"{c}.pt").exists()]
    circuits, train, val, test, held, _stats = t8.patched_load_data("x7gm")(heldout)
    mine = json.loads((out / "runs" / "data_x7gm.json").read_text())
    ref = json.loads(STAGE8_X7GM.read_text())
    for k in ("n_train", "n_ca", "circuits", "per_circuit"):
        if mine[k] != ref[k]:
            raise AssertionError(f"x7gm data differs from Stage 8's record in {k!r}")
    if not all(e.status == "detected" and e.target is not None for e in train + val):
        raise AssertionError("an untestable or aborted fault is in the training / validation data")
    c8, r8 = d8.r8_sets(reps=("techmap", "gates"))
    forbid_keys = ({e.key for e in val} | {e.key for e in test}
                   | {e.key for exs in held.values() for e in exs})
    forbid_circuits = (set(HELDOUT_CIRCUITS) | set(held) | {e.circuit for s in r8.values() for e in s}
                       | set(v7_catalogue()) | set(VALIDATION))
    circuits = dict(circuits)
    circuits.update(c8)
    del test, held
    return circuits, train, val, r8, forbid_keys, forbid_circuits, dict(n_train=mine["n_train"],
                                                                         circuits=len(mine["circuits"]))


def load_census(pool):
    c = json.loads(CENSUS.read_text())
    if c["pool_sha256"] != pool.sha256() or c["gen_md5"] != GEN_START_MD5:
        raise AssertionError("census.json was made for another pool or another generator")
    return c["sample_rate"]


def pair_rng(seed: int, it: int) -> random.Random:
    return random.Random(PAIR_BASE + 1000 * seed + it)


def make_selector(arm, cpool, init_miss, a):
    from src.circuit_adversary import CircuitSelector
    return CircuitSelector(cpool, ARMS[arm], a.seed, init_miss, eps=a.eps, qmax=a.qmax, w_lo=a.w_lo,
                           tau=a.tau, alpha=a.alpha, beta=a.beta, lr=a.adv_lr, ent=a.adv_ent,
                           hidden=a.adv_hidden, safeguards=bool(a.safeguards))


def draw(rng, n_pool, n_uni, n_sel):
    """The draws every arm shares: n_uni uniform pool indices, then n_sel uniform numbers."""
    uni = [rng.randrange(n_pool) for _ in range(n_uni)]
    u = [rng.random() for _ in range(n_sel)]
    return uni, u


def iteration(model, ref, opt, pol_params, cpool, selector, cdev, dev, reward, a, ga, gen, it):
    """One Stage 12 iteration. Returns its log (training statistics only)."""
    from src.circuit_adversary import window_reward
    pool = cpool.pool
    rng = pair_rng(a.seed, it)
    n_sel = a.adv_slots
    n_uni = a.faults - n_sel
    uni, u = draw(rng, len(pool), n_uni, n_sel)
    circ, info = selector.select(n_sel) if n_sel else ([], {})
    chosen = uni + cpool.pick(circ, u)
    items = [pool.items[i] for i in chosen]
    log, r_all = t10.update(model, ref, opt, pol_params, items, rng, cdev, dev, reward, None, ga, gen, it)
    rate = [sum(rj[1:]) / (len(rj) - 1) for rj in r_all]           # sample detection rate per slot
    miss = [1.0 - r for r in rate]
    R = [window_reward(r) for r in rate[n_uni:]]
    log.update(miss_uniform=sum(miss[:n_uni]) / max(1, n_uni),
               miss_selected=sum(miss[n_uni:]) / max(1, n_sel),
               window_reward=sum(R) / max(1, n_sel),
               zero_selected=sum(1 for r in rate[n_uni:] if r == 0) / max(1, n_sel),
               chosen=chosen, circuits=circ, **info)
    if a.arm == "adv":
        log.update(selector.update(R))
    cid = pool.circuit_id
    selector.observe([int(cid[i]) for i in chosen], miss, circ)
    return log


def save_snapshot(path, model, ck_args, a, run, it, selector):
    import torch
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu().clone() for k, v in model.policy.state_dict().items()}
    args = dict(ck_args)
    args["tag"] = f"{t10.START_TAG}_s12-{run}"
    args["stage12"] = vars(a)
    torch.save(dict(state=state, critic={k: v.detach().cpu().clone() for k, v in model.critic.state_dict().items()},
                    args=args, best_step=it, step=it, iter=it, init_ckpt=str(GEN_START.relative_to(ROOT)),
                    init_md5=GEN_START_MD5, ref_ckpt=str(t10.START.relative_to(ROOT)), ref_md5=t10.START_MD5,
                    selector=selector.state(), selector_sha256=selector.sha256()), path)
    return state_sha256(state)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=tuple(ARMS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--snapshots", default="")
    ap.add_argument("--faults", type=int, default=64, help="slots per iteration")
    ap.add_argument("--adv-slots", type=int, default=32, help="slots whose circuit the selector picks")
    ap.add_argument("--safeguards", type=int, default=1, help="window + floor + cap (arms B, C)")
    ap.add_argument("--eps", type=float, default=0.25, help="uniform floor over eligible circuits")
    ap.add_argument("--qmax", type=float, default=0.125, help="cap on one circuit's probability")
    ap.add_argument("--w-lo", type=float, default=0.05, help="difficulty window: min recent detection")
    ap.add_argument("--tau", type=float, default=0.1, help="arm B temperature on recent miss")
    ap.add_argument("--alpha", type=float, default=0.1, help="EMA rate of the recent miss, per slot")
    ap.add_argument("--beta", type=float, default=0.1, help="EMA rate of the selection share, per iteration")
    ap.add_argument("--adv-lr", type=float, default=3e-3)
    ap.add_argument("--adv-ent", type=float, default=0.01)
    ap.add_argument("--adv-hidden", type=int, default=32)
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--critic-lr", type=float, default=1e-3)
    ap.add_argument("--critic-warmup", type=int, default=0)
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
    from src.circuit_adversary import CircuitPool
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
    model, ck = m11.load_gen_start(GEN_START, in_dim, s_cols, dev)
    ref_pol, _ = t10.load_start(t10.START, in_dim, dev)
    ref = ref_pol.eval().requires_grad_(False)
    pol_params = list(model.policy.parameters())
    opt = torch.optim.Adam([dict(params=pol_params, lr=a.lr),
                            dict(params=list(model.critic.parameters()), lr=a.critic_lr)])
    reward = ExactReward(circuits)
    pool = FaultPool(train, circuits, forbid_keys=forbid_keys, forbid_circuits=forbid_c)
    if (len(pool), len(pool.circuit_names)) != (N_POOL, N_CIRCUITS):
        raise AssertionError(f"pool is {len(pool)} faults / {len(pool.circuit_names)} circuits")
    cpool = CircuitPool(pool, circuits)
    verified = pool.verify_targets(reward) if a.verify_pool else 0
    init_miss = cpool.census_miss(load_census(pool))
    selector = make_selector(a.arm, cpool, init_miss, a)
    gen = torch.Generator(device=dev).manual_seed(3000 + a.seed)
    ga = SimpleNamespace(**{**vars(a), "arm": "ppo", "surrogate": 0.0})   # the generator is PPO in every arm
    mon_sets = dict(val=random.Random(0).sample(val, min(a.val_n, len(val))))
    mon_sets.update({f"r8_{k}": v for k, v in t10.r8_sample(r8, a.r8_per_set).items()})
    load_s = time.time() - t_load
    gen_h0 = state_sha256(model.policy.state_dict())
    print(f"{run}: generator {GEN_START.name} md5 {gen_md5} policy {gen_h0[:16]} | ref md5 {ref_md5} | pool "
          f"{len(pool)} faults, {len(cpool)} circuits, {len(cpool.families)} families, sha {pool.sha256()[:16]}, "
          f"{verified} targets verified | data {json.dumps(data_rec)} | det {json.dumps(det)} | load {load_s:.0f}s",
          flush=True)

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    t0 = time.time()
    hist = [dict(iter=0, minutes=0.0, selector=selector.snapshot(),
                 **m11.monitor(model, ref, mon_sets, cdev, dev, reward, a.eval_samples))]
    print("MON", json.dumps({k: v for k, v in hist[-1].items() if k != "selector"}, default=str)[:600], flush=True)
    t_mon0 = t_mon = time.time() - t0
    logs, hashes = [], {}
    t_train = time.time()
    for it in range(1, a.iters + 1):
        log = iteration(model, ref, opt, pol_params, cpool, selector, cdev, dev, reward, a, ga, gen, it)
        logs.append(log)
        if it % 5 == 0 or it <= 2:
            print("IT", json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in log.items()
                                    if k not in ("chosen", "circuits", "families")}), flush=True)
        if it in snaps:
            h = save_snapshot(BUILD / "ckpt" / f"{run}_at{it}.pt", model, ck["args"], a, run, it, selector)
            hashes[it] = dict(policy=h, optimizer=optimizer_sha256(opt), selector=selector.sha256())
            if selector.opt is not None:
                hashes[it]["adversary_optimizer"] = optimizer_sha256(selector.opt)
            print("SNAP", it, h[:16], flush=True)
        if it % a.eval_every == 0 or it == a.iters:
            tm = time.time()
            row = dict(iter=it, minutes=round((time.time() - t_train) / 60, 2), selector=selector.snapshot(),
                       **m11.monitor(model, ref, mon_sets, cdev, dev, reward, a.eval_samples))
            t_mon += time.time() - tm
            hist.append(row)
            print("MON", json.dumps({k: v for k, v in row.items() if k != "selector"}, default=str)[:600], flush=True)
    wall = (time.time() - t_train) / 60
    assert t10.md5(GEN_START) == gen_md5 == GEN_START_MD5, "generator start changed during the run"
    assert t10.md5(t10.START) == ref_md5 == t10.START_MD5, "reference checkpoint changed during the run"
    res = dict(run=run, arm=a.arm, seed=a.seed, args=vars(a), determinism=det,
               gen_start=str(GEN_START.relative_to(ROOT)), gen_start_md5=gen_md5, gen_start_policy=gen_h0,
               ref=str(t10.START.relative_to(ROOT)), ref_md5=ref_md5, data=data_rec,
               pool=dict(n=len(pool), circuits=cpool.names, family=cpool.family, flow=cpool.flow, size=cpool.size,
                         members=[len(m) for m in cpool.members], sha256=pool.sha256(), cpool_sha256=cpool.sha256(),
                         verified=verified, forbid_keys=len(forbid_keys), forbid_circuits=sorted(forbid_c)),
               init_miss=[round(float(x), 5) for x in init_miss],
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
    print("RUN12_DONE", run, f"{wall:.1f} min", flush=True)


if __name__ == "__main__":
    main()
