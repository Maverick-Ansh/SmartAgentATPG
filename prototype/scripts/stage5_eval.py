"""Stage 5: score every system with ONE protocol, after model selection.

    python scripts/stage5_eval.py --name F_s0 --ckpt results/stage45/ckpt/independent_care_sur0.1_1c_5000_s0.pt
    python scripts/stage5_eval.py --name ppo_critic_400_s0_bestdet --ckpt results/stage5/ckpt/ppo_critic_400_s0_bestdet.pt
    python scripts/stage5_eval.py --random                      # D: uniform random vectors
    python scripts/stage5_eval.py --podem                       # E: the teacher, from the dataset

For a policy, on every evaluation set (Stage 4.5's: test-fault, each held-out
circuit, and validation), per fault:
  det        the deterministic vector (threshold 0.5, Stage 4.5's `evaluate`)
             detects -> `det_bits`, identical to Stage 4.5's evaluator
  count      how many of M sampled vectors (a ~ Bernoulli(sigmoid z), fixed
             sampling seed) detect -> single-sample detection = count / M,
             best-of-M = count > 0 (a sample-and-verify search: M simulations)
Random (D): p_rand from 1,024 uniform vectors (Stage 4.5's table) for one
vector, and M fresh uniform vectors per fault for best-of-M. PODEM (E): the
evaluation sets are PODEM's detected faults by construction, so it is 100%
on them by definition; reported with its time per fault and the faults it
proved redundant or abandoned, which are in no denominator.
PODEM-aborted faults (status unknown) are scored separately as a side set.

Writes results/stage5/eval_<name>.json.
"""

from __future__ import annotations

import argparse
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

from src.ppo_atpg import ExactReward, PPOPolicy  # noqa: E402
from stage45_train import HARD, LARGER, SIMILAR, evaluate, latency, make_policy, prand_table  # noqa: E402
from stage4_train import DATA, eval_sets, load_data  # noqa: E402
from stage5_ppo import EVAL_SEED, OUT, SIZES, md5, stochastic_eval  # noqa: E402

POOLS = {"held-out similar scale": SIMILAR, "held-out larger": LARGER,
         "held-out (all)": SIMILAR + LARGER}


def pool_summary(per_set, names):
    rows = [per_set[f"test-circuit:{c}"] for c in names if f"test-circuit:{c}" in per_set]
    n = sum(r["n"] for r in rows)
    out = dict(n=n)
    for k in ("det", "sample_det", "best_of_m", "random"):
        if all(r.get(k) is not None for r in rows):
            out[k] = sum(r[k] * r["n"] for r in rows) / n
    hn = sum(r.get("hard_n", 0) for r in rows)
    if hn:
        out["hard_n"] = hn
        for k in ("hard_det", "hard_sample_det", "hard_best_of_m"):
            if all(r.get(k) is not None for r in rows if r.get("hard_n")):
                out[k] = sum(r[k] * r["hard_n"] for r in rows if r.get("hard_n")) / hn
    return out


def add_hard(s, items, prand):
    hard = [j for j, e in enumerate(items) if prand.get(e.key, 1.0) < HARD]
    if hard and s.get("sample_counts") is not None and s.get("m"):
        s["hard_best_of_m"] = float(np.mean([s["sample_counts"][j] > 0 for j in hard]))
    s["random"] = float(np.mean([prand[e.key] for e in items]))
    return s


def aborted_items(circuits_all):
    """PODEM-aborted faults of every circuit: never in a split, never scored
    in the main tables; a side set where a model could find what PODEM missed."""
    out = {}
    for c in circuits_all:
        blob = torch.load(DATA / f"{c}.pt", weights_only=False)
        ab = [e for e in blob["examples"] if e.status == "aborted"]
        if ab:
            out[c] = ab
    return out


def random_counts(reward, items, ct_by_name, m, seed):
    """best-of-M for uniform random vectors, exact, fixed seed."""
    rng = random.Random(seed)
    vecs = [[[rng.randint(0, 1) for _ in range(ct_by_name[e.circuit].num_pis)] for _ in range(m)]
            for e in items]
    return [sum(r) for r in reward(items, vecs)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name")
    ap.add_argument("--ckpt")
    ap.add_argument("--random", action="store_true")
    ap.add_argument("--podem", action="store_true")
    ap.add_argument("--m", type=int, default=32)
    ap.add_argument("--no-aborted", action="store_true")
    ap.add_argument("--latency", action="store_true", help="also time inference (idle device only)")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    torch.set_num_threads(1)
    from stage4_build import HELDOUT_CIRCUITS, TRAIN_CIRCUITS
    circuits, train, val, test, heldout_sets, stats = load_data(HELDOUT_CIRCUITS)
    sizes = dict(train=len(train), val=len(val), test_fault=len(test),
                 **{k: len(v) for k, v in heldout_sets.items()})
    assert sizes == SIZES, sizes
    sets = eval_sets(test, heldout_sets)
    sets_v = {**sets, "val": val}
    prand = prand_table(circuits, sets_v)
    dev = torch.device(a.device)
    cdev = {c: ct.to(dev) for c, ct in circuits.items()}
    reward = ExactReward(circuits)
    OUT.mkdir(parents=True, exist_ok=True)
    out = dict(m=a.m, eval_seed=EVAL_SEED, sizes=sizes)

    if a.podem:
        out.update(name="podem", per_circuit={c: stats[c] for c in TRAIN_CIRCUITS + HELDOUT_CIRCUITS})
        for c, st in out["per_circuit"].items():
            st["s_per_fault"] = st["seconds"] / max(1, st["faults_used"])
        out["note"] = ("evaluation sets = PODEM-detected faults, so PODEM detects 100% of them by "
                       "construction; redundant and aborted faults are excluded from every denominator")
        (OUT / "eval_podem.json").write_text(json.dumps(out, indent=1))
        print("EVAL_DONE podem", flush=True)
        return

    if a.random:
        per = {}
        for name, items in sets_v.items():
            t0 = time.time()
            cnt = random_counts(reward, items, circuits, a.m, seed=EVAL_SEED)
            s = dict(n=len(items), det=None, sample_det=float(np.mean([prand[e.key] for e in items])),
                     best_of_m=float(np.mean([c > 0 for c in cnt])), sample_counts=cnt, m=a.m,
                     prand=[prand[e.key] for e in items], seconds=time.time() - t0)
            hard = [j for j, e in enumerate(items) if prand[e.key] < HARD]
            if hard:
                s.update(hard_n=len(hard), hard_det=None,
                         hard_sample_det=float(np.mean([prand[items[j].key] for j in hard])),
                         hard_best_of_m=float(np.mean([cnt[j] > 0 for j in hard])))
            s["random"] = s["sample_det"]
            per[name] = s
        for pname, names in POOLS.items():
            per[pname] = pool_summary(per, names)
        out.update(name="random", sets=per)
        (OUT / "eval_random.json").write_text(json.dumps(out, indent=1))
        print("EVAL_DONE random", flush=True)
        return

    ckp = ROOT / a.ckpt
    before = md5(ckp)
    ck = torch.load(ckp, map_location="cpu", weights_only=False)
    in_dim = circuits["c17"].x_struct.size(1) + train[0].fault_x.size(1)
    pol = make_policy(ck["args"].get("head", "independent"), in_dim, ck["args"]["seed"])
    pol.load_state_dict(ck["state"], strict=True)
    pol = pol.to(dev).eval()
    t0 = time.time()
    _, det_res = evaluate(pol, sets, cdev, dev, circuits, prand, None)       # Stage 4.5's evaluator
    t_det = time.time() - t0
    model = PPOPolicy(pol, site_col=circuits["c17"].x_struct.size(1)).to(dev)
    per = {}
    for name, items in sets_v.items():
        s = stochastic_eval(model, None, items, cdev, dev, reward, a.m, prand=prand)
        per[name] = add_hard(s, items, prand)
        if name in det_res:
            # Stage 4.5's evaluator is authoritative for the deterministic vector;
            # the sampling pass recomputes it (GPU atomics may flip a borderline bit)
            mine, ref_bits = per[name]["det_bits"], det_res[name]["det_bits"]
            per[name]["det_path_mismatch"] = sum(x != y for x, y in zip(mine, ref_bits))
            per[name]["det_bits"] = ref_bits
            per[name]["det"] = det_res[name]["detection"]
            if "hard_detection" in det_res[name]:
                per[name]["hard_det"] = det_res[name]["hard_detection"]
            per[name]["per_circuit_det"] = {c: v["detection"] for c, v in det_res[name]["per_circuit"].items()}
    for pname, names in POOLS.items():
        per[pname] = pool_summary(per, names)
    side = {}
    if not a.no_aborted:
        for c, items in aborted_items(TRAIN_CIRCUITS + HELDOUT_CIRCUITS).items():
            s = stochastic_eval(model, None, items, cdev, dev, reward, a.m)
            side[c] = {k: s[k] for k in ("n", "det", "sample_det", "best_of_m")}
    out.update(name=a.name, ckpt=a.ckpt, ckpt_md5=before, ckpt_iter=ck.get("iter"),
               ckpt_best_step=ck.get("best_step"), sets=per, podem_aborted=side,
               seconds_deterministic_eval=t_det)
    if a.latency:
        by_c = {}
        for e in test + [e for s in heldout_sets.values() for e in s]:
            by_c.setdefault(e.circuit, []).append(e)
        out["latency"] = latency(pol, by_c, cdev, dev)
    assert md5(ckp) == before, "checkpoint changed during evaluation"
    (OUT / f"eval_{a.name}.json").write_text(json.dumps(out, indent=1))
    tf = per["test-fault"]
    print(a.name, json.dumps({k: tf.get(k) for k in ("det", "sample_det", "best_of_m", "hard_det",
                                                       "hard_sample_det", "hard_best_of_m")}), flush=True)
    for pname in POOLS:
        print(" ", pname, json.dumps(per[pname]), flush=True)
    print("EVAL_DONE", a.name, flush=True)


if __name__ == "__main__":
    main()
