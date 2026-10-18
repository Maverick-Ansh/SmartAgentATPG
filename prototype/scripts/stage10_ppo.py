"""Stage 10: exact-reward PPO (arm A) vs compute-matched supervised continuation (arm B), both
from the Stage 9 recommended checkpoint, gatesmix seed 2.

    python scripts/stage10_ppo.py --arm ppo --seed 0 --iters 240 --snapshots 80,160,240 --det on
    python scripts/stage10_ppo.py --arm sl  --seed 0 --iters 240 --snapshots 80,160,240 --det on

Start: results/stage8/ckpt/independent_care_sur0.1_1c_5000_s2_enc-topo_data-gatesmix.pt, loaded
strictly (`load_start`: missing file, wrong md5, wrong arguments or any missing / unexpected
weight raises; there is no fallback to a fresh model). Its md5 is checked before and after.

Data: Stage 8's gatesmix training list (15,656 PODEM-detected examples, 58 circuits, asserted
equal to Stage 8's record). Both arms see EXACTLY the same faults in the same minibatches:
iteration `it` of seed `s` draws its faults and shuffles its minibatches with its own stream
`random.Random(PAIR_BASE + 1000 * s + it)`, so neither arm's draws depend on what the other did.

One iteration, both arms:
  1. draw `--faults` training faults, one forward pass of the policy
  2. arm A: `--samples` whole vectors per fault, a ~ Bernoulli(sigmoid z), plus the
     deterministic vector; every one simulated EXACTLY (src/ppo_atpg.ExactReward: reward 1
     iff the faulty circuit differs from the good one at some primary output, i.e. the
     fault is activated and its effect reaches an output). Arm B skips the sampling.
  3. `--epochs` passes over minibatches of `--minibatch` faults (the same shuffles):
       arm A: PPO-clip on the whole-vector ratio, advantage r - V (critic, detached input),
              standardised over the batch, - ent x joint entropy + kl x KL(pi || start)
       arm B: care-bit BCE + 0.1 x soft detection surrogate (the gatesmix objective)
              + kl x KL(pi || start)
     Adam at --lr on the policy for both, gradient norm clipped to 1.0.
  4. the first `--critic-warmup` iterations make no policy update in EITHER arm (arm A
     trains its critic only), so both arms make the same number of policy updates.
Monitoring every `--eval-every` iterations (and at iteration 0, the start itself): exact
deterministic detection, the one-sample detection rate (8 samples), entropy, saturation,
KL to the start and the share of changed deterministic bits, on a fixed 300-fault sample of
the familiar validation faults and a fixed R8 sample (validation only, both flows). Snapshots
at `--snapshots` go to build/stage10/ckpt/<run>_at<it>.pt in the Stage 7 evaluator's format.
Selection is NOT done here: scripts/stage10_select.py picks among the snapshots by full R8
(validation) only. No test set is ever loaded for scoring here.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src.determinism import MODES, configure, optimizer_sha256, state_sha256  # noqa: E402

OUT = ROOT / "results" / "stage10"
BUILD = ROOT / "build" / "stage10"
START = ROOT / "results" / "stage8" / "ckpt" / "independent_care_sur0.1_1c_5000_s2_enc-topo_data-gatesmix.pt"
START_MD5 = "25936abf256f919da9bf1a936d207a77"
START_TAG = "_enc-topo_data-gatesmix"
STAGE8_DATA = ROOT / "results" / "stage8" / "runs" / "data_gatesmix.json"
PAIR_BASE = 20_000
EVAL_SEED = 777


def md5(path) -> str:
    import hashlib
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def load_start(path, in_dim, dev, expect_md5=START_MD5):
    """The gatesmix seed-2 checkpoint exactly as committed. Raises on any mismatch."""
    import stage6_train as s6
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"start checkpoint missing: {path}")
    if expect_md5 and md5(path) != expect_md5:
        raise ValueError(f"{path.name}: md5 {md5(path)} != recorded {expect_md5}")
    import torch
    ck = torch.load(path, map_location="cpu", weights_only=False)
    a = ck["args"]
    want = dict(head="independent", loss="care", surrogate=0.1, steps=5000)
    got = {k: a.get(k) for k in want}
    if got != want or not str(a.get("tag", "")).startswith(START_TAG) or s6.encoder_of(a) != "topo":
        raise ValueError(f"{path.name} is not the gatesmix recipe: {got} tag={a.get('tag')}")
    pol = s6.load_policy(path, in_dim, dev)          # strict load_state_dict
    return pol, ck


def load_data():
    """gatesmix training list + familiar validation + R8 (validation). Nothing from test."""
    import stage8_data as d8
    import stage8_train as t8
    from stage4_build import HELDOUT_CIRCUITS
    from stage4_train import DATA
    t8.OUT = OUT
    heldout = [c for c in HELDOUT_CIRCUITS if (DATA / f"{c}.pt").exists()]
    circuits, train, val, _test, _held, stats = t8.patched_load_data("gatesmix")(heldout)
    mine = json.loads((OUT / "runs" / "data_gatesmix.json").read_text())
    ref = json.loads(STAGE8_DATA.read_text())
    for k in ("n_train", "n_ca", "circuits", "per_circuit"):
        if mine[k] != ref[k]:
            raise AssertionError(f"gatesmix data differs from Stage 8's record in {k!r}")
    if not all(e.status == "detected" and e.target is not None for e in train + val):
        raise AssertionError("an untestable or aborted fault is in the training / validation data")
    c8, r8 = d8.r8_sets(reps=("techmap", "gates"))
    train_c = {e.circuit for e in train}
    circuits = dict(circuits)
    circuits.update(c8)
    return circuits, train, val, r8, train_c, dict(n_train=mine["n_train"], circuits=len(mine["circuits"]))


def r8_sample(r8, per_set):
    """A fixed monitoring sample of R8: `per_set` faults of every (flow, circuit) set."""
    out = {"techmap": [], "gates": []}
    for name in sorted(r8):
        rep = name.split(":")[1]
        items = r8[name]
        out[rep] += random.Random(0).sample(items, min(per_set, len(items)))
    return out


def pair_rng(seed: int, it: int) -> random.Random:
    return random.Random(PAIR_BASE + 1000 * seed + it)


def iteration(model, ref, opt, pol_params, train, cdev, dev, reward, sur, a, gen, it):
    """One iteration of either arm. Returns its log (training statistics only)."""
    rng = pair_rng(a.seed, it)
    items = [train[rng.randrange(len(train))] for _ in range(a.faults)]
    return update(model, ref, opt, pol_params, items, rng, cdev, dev, reward, sur, a, gen, it)[0]


def update(model, ref, opt, pol_params, items, rng, cdev, dev, reward, sur, a, gen, it):
    """The update of one iteration on the given faults; `rng` shuffles the minibatches.
    Returns (log, the exact rewards per fault [B][1 + K], deterministic vector first; None
    for arm B). Stage 11 calls this with the faults its selector chose."""
    import numpy as np
    import torch
    from src.ppo_atpg import (action_logprob, advantages, collate_ppo, per_example,
                              per_pi_entropy, per_pi_kl, ppo_clip_loss, sample_actions,
                              split_vectors, value_loss)
    from src.vector_policy import decode, vector_loss
    tic = time.time()
    r_all = None
    B, K = len(items), a.samples
    b = collate_ppo(items, cdev, model.relations, dev)
    model.eval()                                     # no dropout anywhere: train / eval identical
    log = dict(iter=it)
    with torch.no_grad():
        z, v = model(b)
        h_pi = per_pi_entropy(z)
        # the frozen start's logits, once per iteration (they cannot change within it)
        zr_all = ref(b["x"], b["node_type"], b["edge_index"], b["is_pi"])
    counts = torch.bincount(b["pi_graph"], minlength=B).tolist()
    zr_blocks = list(torch.split(zr_all, counts))
    if a.arm == "ppo":
        with torch.no_grad():
            acts = sample_actions(z, K, gen)                             # [K, P]
            cols = torch.cat([decode(z).float().unsqueeze(0), acts], 0)
        t_fwd = time.time()
        r_all = reward(items, split_vectors(cols, b["pi_graph"], B))    # [B][K+1], exact
        t_sim = time.time()
        r = torch.tensor([rj[1:] for rj in r_all], dtype=torch.float32, device=dev).t()  # [K, B]
        with torch.no_grad():
            logp_old = action_logprob(z, acts, b["pi_graph"], B)
            v_old = torch.sigmoid(v)
            adv = advantages(r, v_old, normalize=True)
            rbar = r.mean(0)
        a_blocks = list(torch.split(acts, counts, dim=1))
        n_pi = int(acts.size(1))
        log.update(reward=float(r.mean()), det_reward=float(np.mean([rj[0] for rj in r_all])),
                   any_pos=float((r.sum(0) > 0).float().mean()),
                   all_pos=float((r.sum(0) == K).float().mean()),
                   mixed=float(((r.sum(0) > 0) & (r.sum(0) < K)).float().mean()),
                   logp_per_pi=float(logp_old.sum() / (K * n_pi)),
                   value_mean=float(v_old.mean()), value_err=float((v_old - rbar).abs().mean()))
    else:
        t_fwd = t_sim = time.time()
    policy_update = it > a.critic_warmup
    stats = dict(pg=[], vf=[], ent=[], kl_ref=[], kl=[], clip=[], gn=[], rmax=[], sup=[], sur=[])
    epochs_run, early = 0, False
    for _e in range(a.epochs):
        perm = list(range(B))
        rng.shuffle(perm)
        for mb in [perm[s:s + a.minibatch] for s in range(0, B, a.minibatch)]:
            mb_items = [items[j] for j in mb]
            bm = collate_ppo(mb_items, cdev, model.relations, dev)
            z_new, v_new = model(bm)
            n = len(mb)
            zr = torch.cat([zr_blocks[j] for j in mb])     # same example + PI order as bm
            klr = per_example(per_pi_kl(z_new, zr), bm["pi_graph"], n).mean()
            ent = per_example(per_pi_entropy(z_new), bm["pi_graph"], n).mean()
            if a.arm == "ppo":
                idx = torch.tensor(mb, device=dev)
                a_mb = torch.cat([a_blocks[j] for j in mb], 1)
                lp_new = action_logprob(z_new, a_mb, bm["pi_graph"], n)
                vf = value_loss(v_new, rbar[idx])
                loss = vf
                stats["vf"].append(float(vf))
                if policy_update:
                    pg, st = ppo_clip_loss(lp_new, logp_old[:, idx], adv[:, idx], a.clip)
                    loss = loss + pg - a.ent * ent + a.kl_ref * klr
                    stats["pg"].append(float(pg))
                    stats["kl"].append(st["approx_kl"])
                    stats["clip"].append(st["clip_frac"])
                    stats["rmax"].append(st["ratio_max"])
            else:
                sup = vector_loss(z_new, bm["target"], bm["pi_graph"], n, care=bm["care"])
                sl, _ = sur(z_new, bm, mb_items)
                loss = sup + a.surrogate * sl + a.kl_ref * klr
                stats["sup"].append(float(sup))
                stats["sur"].append(float(sl))
            stats["kl_ref"].append(float(klr))
            stats["ent"].append(float(ent))
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at iteration {it}")
            if a.arm == "sl" and not policy_update:
                continue                             # warm-up: arm A trains only its critic here
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if policy_update:
                stats["gn"].append(float(torch.nn.utils.clip_grad_norm_(pol_params, a.max_grad_norm)))
            else:
                for p in pol_params:
                    p.grad = None
            if a.arm == "ppo":
                torch.nn.utils.clip_grad_norm_(model.critic.parameters(), a.max_grad_norm)
            opt.step()
        epochs_run += 1
        if (a.arm == "ppo" and policy_update and a.target_kl
                and np.mean(stats["kl"][-2:]) > 1.5 * a.target_kl):
            early = True
            break
    mean = lambda k: float(np.mean(stats[k])) if stats[k] else None  # noqa: E731
    log.update(entropy_per_pi=float(h_pi.mean()), policy_update=policy_update, epochs=epochs_run,
               kl_stop=early, updates=len(stats["gn"]), kl_ref=mean("kl_ref"), ent=mean("ent"),
               vf_loss=mean("vf"), pg_loss=mean("pg"), approx_kl=mean("kl"), clip_frac=mean("clip"),
               ratio_max=float(np.max(stats["rmax"])) if stats["rmax"] else None,
               sup_loss=mean("sup"), sur_loss=mean("sur"), grad_norm=mean("gn"),
               s_fwd=t_fwd - tic, s_sim=t_sim - t_fwd, s_upd=time.time() - t_sim)
    return log, r_all


def monitor(model, ref, sets, cdev, dev, reward, m):
    """stage5_ppo.stochastic_eval on each monitoring set: exact simulation, never trains."""
    from stage5_ppo import stochastic_eval
    row = {}
    for name, items in sets.items():
        s = stochastic_eval(model, ref, items, cdev, dev, reward, m, seed=EVAL_SEED)
        row[name] = {k: s.get(k) for k in ("n", "det", "sample_det", "best_of_m", "entropy_per_pi",
                                           "saturated", "kl_ref", "bits_changed", "value_mean")}
    return row


def snapshot_args(ck_args: dict, a, run: str) -> dict:
    """The start's arguments (so the Stage 7 evaluator rebuilds the same encoder / head), with
    a tag that still carries `_enc-topo_data-gatesmix` and names the Stage 10 run."""
    out = dict(ck_args)
    out["tag"] = f"{START_TAG}_s10-{run}"
    out["stage10"] = vars(a)
    return out


def save_snapshot(path, model, ck_args, a, run, it, extra=None):
    import torch
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu().clone() for k, v in model.policy.state_dict().items()}
    torch.save(dict(state=state, critic={k: v.detach().cpu().clone() for k, v in model.critic.state_dict().items()},
                    args=snapshot_args(ck_args, a, run), best_step=it, step=it, iter=it,
                    init_ckpt=str(START.relative_to(ROOT)), init_md5=START_MD5, **(extra or {})), path)
    return state_sha256(state)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=("ppo", "sl"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--iters", type=int, default=240)
    ap.add_argument("--snapshots", default="", help="comma-separated iterations to save")
    ap.add_argument("--faults", type=int, default=64)
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--critic-lr", type=float, default=1e-3)
    ap.add_argument("--critic-warmup", type=int, default=10)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--ent", type=float, default=0.01)
    ap.add_argument("--kl-ref", type=float, default=0.1)
    ap.add_argument("--target-kl", type=float, default=0.05)
    ap.add_argument("--surrogate", type=float, default=0.1, help="arm B: weight of the soft-sim surrogate")
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=40)
    ap.add_argument("--eval-samples", type=int, default=8)
    ap.add_argument("--r8-per-set", type=int, default=15)
    ap.add_argument("--val-n", type=int, default=300)
    ap.add_argument("--det", default="off", choices=MODES)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    det = configure(a.det)
    import numpy as np
    import torch
    from src.ppo_atpg import ExactReward, PPOPolicy, set_seed
    from stage45_train import Surrogate
    if not torch.cuda.is_available():
        a.device = "cpu"
    torch.set_num_threads(a.threads)
    set_seed(a.seed)
    snaps = sorted({int(s) for s in a.snapshots.split(",") if s.strip()} | {a.iters})
    run = f"{a.arm}{'_det' if a.det == 'on' else ''}_{a.iters}_s{a.seed}{a.tag}"
    (OUT / "runs").mkdir(parents=True, exist_ok=True)
    t_load = time.time()
    circuits, train, val, r8, train_c, data_rec = load_data()
    dev = torch.device(a.device)
    cdev = {c: ct.to(dev) for c, ct in circuits.items()}
    in_dim = circuits["c17"].x_struct.size(1) + train[0].fault_x.size(1)
    s_cols = circuits["c17"].x_struct.size(1)
    start_md5 = md5(START)
    policy, ck = load_start(START, in_dim, dev)
    ref = copy.deepcopy(policy).eval().requires_grad_(False)
    model = PPOPolicy(policy, site_col=s_cols).to(dev)
    torch.manual_seed(10_000 + a.seed)                       # critic init depends on the seed only
    model.critic = type(model.critic)(policy.encoder.output_dim).to(dev)
    pol_params = list(policy.parameters())
    groups = [dict(params=pol_params, lr=a.lr)]
    if a.arm == "ppo":
        groups.append(dict(params=list(model.critic.parameters()), lr=a.critic_lr))
    opt = torch.optim.Adam(groups)
    reward = ExactReward(circuits)
    sur = Surrogate({c: cdev[c] for c in train_c}, dev, "cpu", one_circuit=True) if a.arm == "sl" else None
    gen = torch.Generator(device=dev).manual_seed(3000 + a.seed)
    mon_sets = dict(val=random.Random(0).sample(val, min(a.val_n, len(val))))
    rs = r8_sample(r8, a.r8_per_set)
    mon_sets.update({f"r8_{k}": v for k, v in rs.items()})
    load_s = time.time() - t_load
    print(f"{run}: start {START.name} md5 {start_md5} | data {json.dumps(data_rec)} | monitor "
          f"{ {k: len(v) for k, v in mon_sets.items()} } | det {json.dumps(det)} | load {load_s:.0f}s",
          flush=True)

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    t0 = time.time()
    hist = [dict(iter=0, minutes=0.0, **monitor(model, ref, mon_sets, cdev, dev, reward, a.eval_samples))]
    print("MON", json.dumps(hist[-1]), flush=True)
    t_mon0 = t_mon = time.time() - t0
    logs, hashes = [], {}
    t_train = time.time()
    for it in range(1, a.iters + 1):
        log = iteration(model, ref, opt, pol_params, train, cdev, dev, reward, sur, a, gen, it)
        logs.append(log)
        if it % 5 == 0 or it <= 2:
            print("IT", json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in log.items()}),
                  flush=True)
        if it in snaps:
            h = save_snapshot(BUILD / "ckpt" / f"{run}_at{it}.pt", model, ck["args"], a, run, it)
            hashes[it] = dict(policy=h, optimizer=optimizer_sha256(opt))
            print("SNAP", it, h[:16], flush=True)
        if it % a.eval_every == 0 or it == a.iters:
            tm = time.time()
            row = dict(iter=it, minutes=round((time.time() - t_train) / 60, 2),
                       **monitor(model, ref, mon_sets, cdev, dev, reward, a.eval_samples))
            t_mon += time.time() - tm
            hist.append(row)
            print("MON", json.dumps(row), flush=True)
    wall = (time.time() - t_train) / 60
    assert md5(START) == start_md5 == START_MD5, "start checkpoint changed during the run"
    res = dict(run=run, arm=a.arm, seed=a.seed, args=vars(a), determinism=det, start=str(START.relative_to(ROOT)),
               start_md5=start_md5, data=data_rec, monitor_sizes={k: len(v) for k, v in mon_sets.items()},
               history=hist, iters=logs, snapshots=hashes,
               policy_updates=int(sum(l["updates"] for l in logs)),
               wall_minutes=wall, monitor_minutes=t_mon / 60, train_minutes=wall - (t_mon - t_mon0) / 60,
               load_seconds=load_s, s_per_iter=float(np.mean([l["s_fwd"] + l["s_sim"] + l["s_upd"] for l in logs])),
               reward_calls=reward.calls, reward_vectors=reward.vectors,
               peak_mem_mb=(torch.cuda.max_memory_allocated(dev) / 2**20) if dev.type == "cuda" else None,
               device=str(dev), gpu=torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
               torch=torch.__version__)
    (OUT / "runs" / f"{run}.json").write_text(json.dumps(res, indent=1))
    print("RUN10_DONE", run, f"{wall:.1f} min", flush=True)


if __name__ == "__main__":
    main()
