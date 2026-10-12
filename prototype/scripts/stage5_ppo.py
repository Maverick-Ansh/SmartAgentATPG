"""Stage 5: exact-reward PPO fine-tuning of model F (one-step contextual bandit).

    python scripts/stage5_ppo.py --seed 0                 # PPO from F seed 0
    python scripts/stage5_ppo.py --seed 0 --pilot         # 30 iterations, smoke test

Start: the saved Stage 4.5 model-F checkpoint
(results/stage45/ckpt/independent_care_sur0.1_1c_5000_s<seed>.pt), loaded
strictly (any missing or unexpected key raises; there is no fallback to a
fresh model). Its md5 is recorded before and after the run.

One iteration:
  1. draw `--faults` training faults (Stage 4's training split, PODEM-detected
     faults only: untestable / aborted faults are never in it)
  2. one forward pass -> PI logits z and the critic's value per fault
  3. `--samples` whole vectors per fault, a ~ Bernoulli(sigmoid z), plus the
     deterministic vector (threshold 0.5) as an extra column, all simulated
     exactly: reward 1 iff the fault is detected
  4. advantage = r - V (critic at rollout time), standardised over the batch
  5. `--epochs` passes of PPO-clip over minibatches of faults (all samples of
     a fault stay together), entropy bonus on the joint vector entropy,
     gradient clipping, optional early stop on approximate KL
Every `--eval-every` iterations (and at iteration 0, which IS model F): exact
validation detection of the deterministic vector, the single-sample detection
probability (M samples), hard-fault detection, entropy, saturation, KL to F.
A checkpoint is saved at every evaluation. The kept checkpoint is the one with
the best VALIDATION deterministic detection (`select_best`); a second one is
kept by validation sampled detection. Test sets are touched only after
training, by the same evaluator as Stage 4.5.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src.ppo_atpg import (CollapseRule, ExactReward, PPOPolicy, action_logprob,  # noqa: E402
                          advantages, collate_ppo, per_example, per_pi_entropy, per_pi_kl,
                          ppo_clip_loss, sample_actions, select_best, set_seed, split_vectors,
                          value_loss)
from src.vector_policy import decode  # noqa: E402
from stage45_train import HARD, evaluate, make_policy, prand_table  # noqa: E402
from stage4_train import DATA, eval_sets, load_data  # noqa: E402

OUT = ROOT / "results" / "stage5"
BUILD = ROOT / "build" / "stage5"
F_RUN = "independent_care_sur0.1_1c_5000"
F_DIR = ROOT / "results" / "stage45" / "ckpt"
# Stage 4.5's split sizes (Stage4_5.md section 1); a different split is refused
SIZES = dict(train=7838, val=973, test_fault=984, c2670=490, c3540=480, c5315=498,
             c7552=492, c6288=499)
EVAL_SEED = 777            # the sampling stream for every stochastic evaluation


def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def partition_status(examples):
    """PODEM's verdict per fault: detected (a verified cube exists), redundant
    (proved untestable) or aborted (unknown). Only detected faults are in any
    split or denominator; the other two are reported, never scored."""
    out = dict(detected=0, redundant=0, aborted=0)
    for e in examples:
        out[e.status] += 1
    return out


def load_f(path, in_dim, dev):
    """Model F exactly as saved. Raises on any mismatch; never re-initialises."""
    if not Path(path).exists():
        raise FileNotFoundError(f"model-F checkpoint missing: {path}")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    args = ck["args"]
    if (args.get("head"), args.get("loss"), args.get("surrogate"), args.get("steps")) != \
            ("independent", "care", 0.1, 5000):
        raise ValueError(f"{path} is not model F: {args}")
    model = make_policy("independent", in_dim, args["seed"])
    model.load_state_dict(ck["state"], strict=True)
    enc = model.encoder
    assert (enc.num_steps, enc.shared_weights, enc.input_injection) == (32, True, True)
    return model.to(dev), ck


# --------------------------------------------------------------------------
# evaluation pieces
# --------------------------------------------------------------------------


@torch.no_grad()
def stochastic_eval(model, ref, items, cdev, dev, reward, m, seed=EVAL_SEED, bs=32, prand=None):
    """Per example: does the deterministic vector detect, how many of m sampled
    vectors detect, KL to the reference policy, entropy. Exact simulation."""
    model.eval()
    gen = torch.Generator(device=dev).manual_seed(seed)
    det, cnt, kl, ent_sum, ent_n, sat, changed, vals = [], [], [], 0.0, 0, 0, 0, []
    for i in range(0, len(items), bs):
        chunk = items[i:i + bs]
        b = collate_ppo(chunk, cdev, model.relations, dev)
        z, v = model(b)
        n = len(chunk)
        a = sample_actions(z, m, gen) if m else z.new_zeros(0, z.numel())
        cols = torch.cat([decode(z).float().unsqueeze(0), a], 0)
        r = reward(chunk, split_vectors(cols, b["pi_graph"], n))
        det += [rj[0] for rj in r]
        cnt += [sum(rj[1:]) for rj in r]
        h = per_pi_entropy(z)
        ent_sum += float(h.sum())
        ent_n += h.numel()
        p = torch.sigmoid(z)
        sat += int(((p < 1e-3) | (p > 1 - 1e-3)).sum())
        vals += torch.sigmoid(v).tolist()
        if ref is not None:
            zr = ref(b["x"], b["node_type"], b["edge_index"], b["is_pi"])
            kl += per_example(per_pi_kl(z, zr), b["pi_graph"], n).tolist()
            changed += int((decode(z) != decode(zr)).sum())
    out = dict(n=len(items), det=float(np.mean(det)),
               sample_det=float(np.mean(cnt)) / m if m else None,
               best_of_m=float(np.mean([c > 0 for c in cnt])) if m else None,
               entropy_per_pi=ent_sum / max(1, ent_n), saturated=sat / max(1, ent_n),
               value_mean=float(np.mean(vals)),
               det_bits="".join(str(d) for d in det), sample_counts=cnt, m=m)
    if ref is not None:
        out.update(kl_ref=float(np.mean(kl)), bits_changed=changed / max(1, ent_n))
    if prand is not None:
        hard = [j for j, e in enumerate(items) if prand.get(e.key, 1.0) < HARD]
        if hard:
            out.update(hard_n=len(hard), hard_det=float(np.mean([det[j] for j in hard])),
                       hard_sample_det=float(np.mean([cnt[j] for j in hard])) / m if m else None)
    return out


def val_row(it, s):
    row = dict(iter=it, val_det=s["det"], val_sample_det=s["sample_det"],
               val_best_of_m=s["best_of_m"], val_entropy_per_pi=s["entropy_per_pi"],
               val_saturated=s["saturated"], val_kl_ref=s.get("kl_ref"),
               val_bits_changed=s.get("bits_changed"), val_value_mean=s["value_mean"])
    if "hard_det" in s:
        row.update(val_hard_n=s["hard_n"], val_hard_det=s["hard_det"],
                   val_hard_sample_det=s["hard_sample_det"])
    return row


def save_ckpt(path, model, a, it, init_path, init_md5, extra=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    args = dict(vars(a), head="independent")
    torch.save(dict(state={k: v.detach().cpu().clone() for k, v in model.policy.state_dict().items()},
                    critic={k: v.detach().cpu().clone() for k, v in model.critic.state_dict().items()},
                    args=args, iter=it, init_ckpt=str(init_path), init_md5=init_md5,
                    **(extra or {})), path)


# --------------------------------------------------------------------------


def ppo_iteration(model, ref, opt, pol_params, train, cdev, dev, reward, a, rng, gen, it):
    """One rollout + PPO update. Returns the iteration log (training stats only)."""
    tic = time.time()
    items = [train[rng.randrange(len(train))] for _ in range(a.faults)]
    b = collate_ppo(items, cdev, model.relations, dev)
    B, K = len(items), a.samples
    model.eval()
    with torch.no_grad():
        z, v = model(b)
        acts = sample_actions(z, K, gen)                               # [K, P]
        cols = torch.cat([decode(z).float().unsqueeze(0), acts], 0)
    t_fwd = time.time()
    r_all = reward(items, split_vectors(cols, b["pi_graph"], B))      # [B][K+1]
    t_sim = time.time()
    r = torch.tensor([rj[1:] for rj in r_all], dtype=torch.float32, device=dev).t()  # [K, B]
    r_det = [rj[0] for rj in r_all]
    with torch.no_grad():
        logp_old = action_logprob(z, acts, b["pi_graph"], B)          # [K, B]
        v_old = torch.sigmoid(v)
        if a.baseline == "critic":
            adv = advantages(r, v_old, normalize=not a.no_adv_norm)
        elif a.baseline == "loo":
            loo = (r.sum(0, keepdim=True) - r) / max(1, K - 1)
            adv = advantages(r - loo, torch.zeros_like(v_old), normalize=not a.no_adv_norm)
        else:
            adv = advantages(r, torch.zeros_like(v_old), normalize=not a.no_adv_norm)
        rbar = r.mean(0)
    # per-example action blocks so a minibatch re-collates only its own PIs
    counts = torch.bincount(b["pi_graph"], minlength=B).tolist()
    a_blocks = list(torch.split(acts, counts, dim=1))
    policy_update = it > a.critic_warmup
    stats = dict(pg=[], vf=[], ent=[], kl=[], clip=[], gn=[], rmax=[])
    epochs_run = 0
    early = False
    for e in range(a.epochs):
        perm = list(range(B))
        rng.shuffle(perm)
        for mb in [perm[s:s + a.minibatch] for s in range(0, B, a.minibatch)]:
            bm = collate_ppo([items[j] for j in mb], cdev, model.relations, dev)
            idx = torch.tensor(mb, device=dev)
            z_new, v_new = model(bm)
            a_mb = torch.cat([a_blocks[j] for j in mb], 1)
            lp_new = action_logprob(z_new, a_mb, bm["pi_graph"], len(mb))
            vf = value_loss(v_new, rbar[idx])
            ent = per_example(per_pi_entropy(z_new), bm["pi_graph"], len(mb)).mean()
            loss = vf
            if policy_update:
                pg, st = ppo_clip_loss(lp_new, logp_old[:, idx], adv[:, idx], a.clip)
                loss = loss + pg - a.ent * ent
                if a.kl_ref > 0:
                    with torch.no_grad():
                        zr = ref(bm["x"], bm["node_type"], bm["edge_index"], bm["is_pi"])
                    klr = per_example(per_pi_kl(z_new, zr), bm["pi_graph"], len(mb)).mean()
                    loss = loss + a.kl_ref * klr
                stats["pg"].append(float(pg))
                stats["kl"].append(st["approx_kl"])
                stats["clip"].append(st["clip_frac"])
                stats["rmax"].append(st["ratio_max"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if policy_update and pol_params:
                gn = torch.nn.utils.clip_grad_norm_(pol_params, a.max_grad_norm)
                stats["gn"].append(float(gn))
            torch.nn.utils.clip_grad_norm_(model.critic.parameters(), a.max_grad_norm)
            if not policy_update:
                for p in pol_params:
                    p.grad = None
            opt.step()
            stats["vf"].append(float(vf))
            stats["ent"].append(float(ent))
        epochs_run += 1
        if policy_update and a.target_kl and np.mean(stats["kl"][-2:]) > 1.5 * a.target_kl:
            early = True
            break
    n_pi = int(acts.size(1))
    with torch.no_grad():
        h_pi = per_pi_entropy(z)
    log = dict(iter=it, reward=float(r.mean()), det_reward=float(np.mean(r_det)),
               any_pos=float((r.sum(0) > 0).float().mean()),
               all_pos=float((r.sum(0) == K).float().mean()),
               mixed=float(((r.sum(0) > 0) & (r.sum(0) < K)).float().mean()),
               entropy_per_pi=float(h_pi.mean()), logp=float(logp_old.mean()),
               logp_per_pi=float(logp_old.sum() / (K * n_pi)),
               value_mean=float(v_old.mean()), value_err=float((v_old - rbar).abs().mean()),
               vf_loss=float(np.mean(stats["vf"])), pg_loss=float(np.mean(stats["pg"])) if stats["pg"] else None,
               grad_norm=float(np.mean(stats["gn"])) if stats["gn"] else None,
               approx_kl=float(np.mean(stats["kl"])) if stats["kl"] else None,
               clip_frac=float(np.mean(stats["clip"])) if stats["clip"] else None,
               ratio_max=float(np.max(stats["rmax"])) if stats["rmax"] else None,
               epochs=epochs_run, kl_stop=early, policy_update=policy_update,
               s_fwd=t_fwd - tic, s_sim=t_sim - t_fwd, s_upd=time.time() - t_sim)
    return log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init-seed", type=int, default=None, help="model-F seed (default: --seed)")
    ap.add_argument("--iters", type=int, default=400)
    ap.add_argument("--faults", type=int, default=64, help="faults per rollout")
    ap.add_argument("--samples", type=int, default=8, help="sampled vectors per fault")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatch", type=int, default=32, help="faults per PPO minibatch")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--critic-lr", type=float, default=1e-3)
    ap.add_argument("--critic-warmup", type=int, default=10,
                    help="initial iterations that train only the critic")
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--ent", type=float, default=0.01, help="bonus on the joint vector entropy")
    ap.add_argument("--kl-ref", type=float, default=0.0, help="penalty on KL(pi || F) (0 = track only)")
    ap.add_argument("--target-kl", type=float, default=0.05, help="stop epochs past 1.5x this (0 = off)")
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--baseline", default="critic", choices=("critic", "loo", "none"))
    ap.add_argument("--no-adv-norm", action="store_true")
    ap.add_argument("--freeze-encoder", action="store_true", help="diagnostic: train the head only")
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--eval-samples", type=int, default=16)
    ap.add_argument("--train-eval", type=int, default=300,
                    help="also score a fixed sample of TRAINING faults at each evaluation "
                         "(diagnostic: fitting the training faults vs generalising)")
    ap.add_argument("--final-samples", type=int, default=32)
    ap.add_argument("--stop-on-collapse", action="store_true")
    ap.add_argument("--pilot", action="store_true", help="30 iterations, eval every 10")
    ap.add_argument("--no-final", action="store_true", help="skip the test-set evaluation")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    if a.pilot:
        a.iters, a.eval_every = 30, 10
    init_seed = a.seed if a.init_seed is None else a.init_seed
    torch.set_num_threads(a.threads)
    set_seed(a.seed)
    OUT.mkdir(parents=True, exist_ok=True)

    from stage4_build import HELDOUT_CIRCUITS
    heldout = [c for c in HELDOUT_CIRCUITS if (DATA / f"{c}.pt").exists()]
    circuits, train, val, test, heldout_sets, stats = load_data(heldout)
    sizes = dict(train=len(train), val=len(val), test_fault=len(test),
                 **{k: len(v) for k, v in heldout_sets.items()})
    if sizes != SIZES:
        raise AssertionError(f"split differs from Stage 4.5: {sizes} vs {SIZES}")
    keys = [{e.key for e in s} for s in (train, val, test)]
    assert not (keys[0] & keys[1] or keys[0] & keys[2] or keys[1] & keys[2]), "split leak"
    assert all(e.status == "detected" and e.target is not None for e in train + val + test)
    untestable = {c: {k: st[k] for k in ("detected", "redundant", "aborted")} for c, st in stats.items()}

    dev = torch.device(a.device)
    cdev = {c: ct.to(dev) for c, ct in circuits.items()}
    s_cols = circuits["c17"].x_struct.size(1)
    in_dim = s_cols + train[0].fault_x.size(1)
    init_path = F_DIR / f"{F_RUN}_s{init_seed}.pt"
    init_md5 = md5(init_path)
    policy, ck = load_f(init_path, in_dim, dev)
    ref = copy.deepcopy(policy).eval().requires_grad_(False)
    model = PPOPolicy(policy, site_col=s_cols).to(dev)
    torch.manual_seed(10_000 + a.seed)                 # critic init depends on the PPO seed
    model.critic = type(model.critic)(policy.encoder.output_dim).to(dev)
    if a.freeze_encoder:
        policy.encoder.requires_grad_(False)
    pol_params = [p for p in policy.parameters() if p.requires_grad]
    opt = torch.optim.Adam([dict(params=pol_params, lr=a.lr),
                            dict(params=list(model.critic.parameters()), lr=a.critic_lr)])
    reward = ExactReward(circuits)
    rng = random.Random(2000 + a.seed)
    gen = torch.Generator(device=dev).manual_seed(3000 + a.seed)
    prand = prand_table(circuits, {"val": val})
    rule = CollapseRule()

    run = (f"ppo_{a.baseline}{'_frozen' if a.freeze_encoder else ''}"
           f"{'_pilot' if a.pilot else ''}_{a.iters}_s{a.seed}"
           f"{'' if init_seed == a.seed else f'_F{init_seed}'}{a.tag}")
    ckdir = BUILD / "ckpt" / run
    print(f"{run}: init {init_path.name} md5 {init_md5} (F best step {ck['best_step']}) | "
          f"{json.dumps(sizes)} | trainable {sum(p.numel() for p in pol_params)} + critic "
          f"{sum(p.numel() for p in model.critic.parameters())}", flush=True)

    # ---- iteration 0 = model F itself, through the same validation path ----
    t0 = time.time()
    tr_items = random.Random(0).sample(train, min(a.train_eval, len(train))) if a.train_eval else []

    def train_cols(row):
        if tr_items:
            st = stochastic_eval(model, None, tr_items, cdev, dev, reward, a.eval_samples)
            row.update(train_det=st["det"], train_sample_det=st["sample_det"])
        return row

    s0 = stochastic_eval(model, ref, val, cdev, dev, reward, a.eval_samples, prand=prand)
    hist, iters_log = [train_cols(val_row(0, s0))], []
    start = dict(det=s0["det"])
    print("VAL", json.dumps(hist[-1]), flush=True)
    save_ckpt(ckdir / "iter_0000.pt", model, a, 0, init_path, init_md5)
    collapse, stopped = [], None
    t_eval = time.time() - t0
    t_train = time.time()
    for it in range(1, a.iters + 1):
        log = ppo_iteration(model, ref, opt, pol_params, train, cdev, dev, reward, a,
                            rng, gen, it)
        iters_log.append(log)
        if it % 5 == 0 or it <= 3:
            print("IT", json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                                    for k, v in log.items()}), flush=True)
        if it % a.eval_every == 0 or it == a.iters:
            te = time.time()
            s = stochastic_eval(model, ref, val, cdev, dev, reward, a.eval_samples, prand=prand)
            t_eval += time.time() - te
            row = train_cols(val_row(it, s))
            row["minutes"] = round((time.time() - t_train) / 60, 2)
            hist.append(row)
            print("VAL", json.dumps(row), flush=True)
            save_ckpt(ckdir / f"iter_{it:04d}.pt", model, a, it, init_path, init_md5)
            why = rule.check(s, start)
            if why:
                collapse.append(dict(iter=it, why=why))
                print("COLLAPSE", it, why, flush=True)
                if a.stop_on_collapse:
                    stopped = it
                    break
    train_minutes = (time.time() - t_train) / 60

    # ---- selection on validation only ----
    best_det = select_best(hist, "val_det", "val_sample_det")
    best_smp = select_best(hist, "val_sample_det", "val_det")
    sel = {}
    for name, h in (("bestdet", best_det), ("bestsample", best_smp)):
        src = ckdir / f"iter_{h['iter']:04d}.pt"
        dst = OUT / "ckpt" / f"{run}_{name}.pt"
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(src.read_bytes())
        sel[name] = dict(h, path=str(dst.relative_to(ROOT)))
    print("SELECT", json.dumps({k: v["iter"] for k, v in sel.items()}), flush=True)
    assert md5(init_path) == init_md5, "model-F checkpoint changed during the run"

    res = dict(run=run, args=vars(a), init_ckpt=str(init_path.relative_to(ROOT)), init_md5=init_md5,
               init_best_step=ck["best_step"], sizes=sizes, untestable=untestable,
               history=hist, iters=iters_log, selected=sel, collapse=collapse, stopped=stopped,
               train_minutes=train_minutes, eval_minutes_during_training=t_eval / 60,
               reward_calls=reward.calls, reward_vectors=reward.vectors,
               device=str(dev), gpu=torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu")
    (OUT / f"{run}.json").write_text(json.dumps(res, indent=1))
    print("TRAIN_DONE", run, f"{train_minutes:.1f} min", flush=True)
    if a.no_final:
        return

    # ---- final evaluation of the selected checkpoints, Stage 4.5 protocol ----
    sets = eval_sets(test, heldout_sets)
    prand = prand_table(circuits, {**sets, "val": val})
    final = {}
    for name in ("bestdet", "bestsample"):
        if name == "bestsample" and sel["bestsample"]["iter"] == sel["bestdet"]["iter"]:
            final[name] = dict(same_as="bestdet")
            continue
        ckp = torch.load(ROOT / sel[name]["path"], map_location="cpu", weights_only=False)
        pol = make_policy("independent", in_dim, a.seed)
        pol.load_state_dict(ckp["state"], strict=True)
        pol = pol.to(dev)
        _, det_res = evaluate(pol, sets, cdev, dev, circuits, prand, None)
        pm = PPOPolicy(pol, s_cols).to(dev)
        pm.critic.load_state_dict(ckp["critic"])
        sto = {}
        for sname, its in list(sets.items()) + [("val", val)]:
            sto[sname] = stochastic_eval(pm, ref, its, cdev, dev, reward, a.final_samples, prand=prand)
        final[name] = dict(iter=sel[name]["iter"], deterministic=det_res, stochastic=sto)
        print(name, "test-fault det", round(det_res["test-fault"]["detection"], 4),
              "sampled", round(sto["test-fault"]["sample_det"], 4), flush=True)
    res["final"] = final
    (OUT / f"{run}.json").write_text(json.dumps(res, indent=1))
    print("RUN_DONE", run, flush=True)


if __name__ == "__main__":
    main()
