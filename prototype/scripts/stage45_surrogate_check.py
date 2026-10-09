"""Stage 4.5: validate the soft (probabilistic good/faulty) detection surrogate.

Checks, all against the exact simulator `simulate.detects`:
  a. binary exactness: with p in {0,1} the surrogate equals exact detection;
  b. at p = 0.5, agreement with the Monte-Carlo random detection probability
     (this measures the independence error under reconvergent fanout);
  c. model-free optimisation: gradient ascent on PI logits, threshold, check
     EXACT detection (does the surrogate point at real detecting vectors?);
  d. torch gradcheck (double precision) on a small circuit;
  e. timing of forward+backward for a batch of 64 faults.

Writes results/stage45/surrogate_check.json.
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

from hgat_sweep import load  # noqa: E402
from src.fault import enumerate_faults  # noqa: E402
from src.podem import to_pattern  # noqa: E402
from src.simulate import detects  # noqa: E402
from src.soft_sim import SoftCircuit, soft_loss  # noqa: E402
from src.vector_data import random_detect_prob  # noqa: E402

TRAIN = ["c17", "c432", "c499", "c880", "c1355", "c1908"]
HELD = ["c2670", "c3540"]


def get(c):
    g = load(c, "techmap", ROOT / "build" / "iscas85")
    return g, SoftCircuit(g), enumerate_faults(g)


def batched(sc, p_row, faults, bs=256):
    """Surrogate s for each fault at one shared PI probability vector."""
    out = []
    with torch.no_grad():
        for i in range(0, len(faults), bs):
            fs = faults[i:i + bs]
            out.append(sc.detect_prob(p_row.expand(len(fs), -1).contiguous(), fs))
    return torch.cat(out)


def corr(a, b):
    if a.std() < 1e-12 or b.std() < 1e-12:
        return float("nan"), float("nan")
    pe = float(np.corrcoef(a, b)[0, 1])
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    return pe, float(np.corrcoef(ra, rb)[0, 1])


def check_binary(c, n_vec, rng):
    g, sc, fs = get(c)
    P = len(sc.pi_ids)
    bad = total = 0
    for _ in range(n_vec):
        v = [rng.randint(0, 1) for _ in range(P)]
        s = batched(sc, torch.tensor([v], dtype=torch.float32), fs)
        pat = to_pattern(g, v)
        for f, x in zip(fs, s.tolist()):
            total += 1
            ex = detects(g, f, pat)
            if abs(x - float(ex)) > 1e-5:
                bad += 1
    return {"vectors": n_vec, "faults": len(fs), "checks": total, "mismatches": bad}


def check_p_half(c):
    g, sc, fs = get(c)
    P = len(sc.pi_ids)
    s = batched(sc, torch.full((1, P), 0.5), fs).numpy()
    mc = random_detect_prob(g, fs, 1024)
    pe, sp = corr(s, mc)
    return {"faults": len(fs), "pearson": pe, "spearman": sp,
            "mae": float(np.abs(s - mc).mean()), "bias_soft_minus_mc": float((s - mc).mean())}


def check_ascent(c, n, steps, seed, init_std=0.0, init_seed=0):
    """init_std = 0 starts every PI at p = 0.5 (the original check)."""
    g, sc, fs = get(c)
    rng = random.Random(seed)
    sel = rng.sample(fs, min(n, len(fs)))
    P = len(sc.pi_ids)
    gen = torch.Generator().manual_seed(init_seed)
    logits = (torch.randn(len(sel), P, generator=gen) * init_std).requires_grad_()
    opt = torch.optim.Adam([logits], lr=0.1)
    for _ in range(steps):
        opt.zero_grad()
        s = sc.detect_prob(torch.sigmoid(logits), sel)
        soft_loss(s).sum().backward()
        opt.step()
    with torch.no_grad():
        s_soft = sc.detect_prob(torch.sigmoid(logits), sel)
        vec = (logits > 0).float()
        s_thr = sc.detect_prob(vec, sel)
    ex = [detects(g, f, to_pattern(g, v.int().tolist())) for f, v in zip(sel, vec)]
    zero = [detects(g, f, to_pattern(g, [0] * P)) for f in sel]
    one = [detects(g, f, to_pattern(g, [1] * P)) for f in sel]
    rnd = random_detect_prob(g, sel, 1024)
    exa = np.array(ex)
    expl = int(((s_soft > 0.9).numpy() & ~exa).sum())
    hard = rnd < 0.01
    return {
        "faults": len(sel), "steps": steps,
        "exact_detect_rate_ascent": float(exa.mean()),
        "exact_detect_rate_random_expected": float(rnd.mean()),
        "exact_detect_rate_all0": float(np.mean(zero)),
        "exact_detect_rate_all1": float(np.mean(one)),
        "mean_soft_s_at_optimum": float(s_soft.mean()),
        "mean_s_at_thresholded_vector": float(s_thr.mean()),
        "surrogate_exploitation_count": expl,
        "n_hard_faults_rand_lt_1pct": int(hard.sum()),
        "hard_fault_detect_rate_ascent": float(exa[hard].mean()) if hard.any() else None,
    }


def check_gradcheck():
    g, sc, fs = get("c17")
    P = len(sc.pi_ids)
    torch.manual_seed(0)
    p = (torch.rand(len(fs), P, dtype=torch.float64) * 0.8 + 0.1).requires_grad_()
    ok = torch.autograd.gradcheck(lambda x: sc.detect_prob(x, fs), (p,), eps=1e-6, atol=1e-5)
    return {"circuit": "c17", "faults": len(fs), "passed": bool(ok)}


def check_timing(c, B=64, reps=3, device="cpu"):
    g, sc, fs = get(c)
    sel = random.Random(0).sample(fs, B)
    P = len(sc.pi_ids)
    dev = torch.device(device)
    sync = (lambda: torch.cuda.synchronize(dev)) if dev.type == "cuda" else (lambda: None)
    ts = []
    for _ in range(reps + 1):
        logits = torch.zeros(B, P, device=dev, requires_grad=True)
        sync()
        t = time.time()
        soft_loss(sc.detect_prob(torch.sigmoid(logits), sel)).sum().backward()
        sync()
        ts.append(time.time() - t)
    return {"depth": sc.depth, "gates": g.num_nodes, "batch": B,
            "ms_fwd_bwd": 1000 * float(np.median(ts[1:])), "device": str(dev)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--held", action="store_true", help="include c2670 c3540")
    ap.add_argument("--n-faults", type=int, default=100)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--device", default="cpu", help="device for the timing check")
    a = ap.parse_args()
    rng = random.Random(0)
    res = {"binary": {}, "p_half": {}, "ascent": {}}
    circuits = TRAIN[:2] if a.quick else TRAIN
    if a.held:
        circuits = circuits + HELD
    nvec = {"c17": 32, "c432": 20, "c880": 10, "c1908": 4}
    for c in circuits:
        t = time.time()
        if c in nvec or not a.quick:
            res["binary"][c] = check_binary(c, nvec.get(c, 3), rng)
        res["p_half"][c] = check_p_half(c)
        res["ascent"][c] = check_ascent(c, a.n_faults, a.steps, 0)
        print(c, "binary", res["binary"].get(c), "\n  p=.5", res["p_half"][c],
              "\n  ascent", res["ascent"][c], f"\n  ({time.time()-t:.0f}s)", flush=True)
    res["gradcheck"] = check_gradcheck()
    tc = ["c432"] if a.quick else ["c432", "c1908", "c6288"]
    res["timing"] = {f"{c}@{d}": check_timing(c, device=d) for c in tc
                     for d in dict.fromkeys(["cpu", a.device])}
    print("gradcheck", res["gradcheck"]); print("timing", res["timing"])

    mism = sum(v["mismatches"] for v in res["binary"].values())
    pear = [v["pearson"] for v in res["p_half"].values()]
    rate = [(v["exact_detect_rate_ascent"], v["exact_detect_rate_random_expected"]) for v in res["ascent"].values()]
    expl = sum(v["surrogate_exploitation_count"] for v in res["ascent"].values())
    nfault = sum(v["faults"] for v in res["ascent"].values())
    beats = all(x > y for x, y in rate)
    ok = mism == 0 and res["gradcheck"]["passed"] and beats
    verdict = (f"binary mismatches={mism}; min Pearson@0.5={np.nanmin(pear):.3f}; "
               f"ascent beats random on all circuits={beats}; exploitation={expl}/{nfault}; "
               f"VERDICT: {'USABLE as a training signal (validated), with the independence caveat' if ok else 'NOT validated'}")
    res["verdict"] = verdict
    print(verdict)
    out = ROOT / "results" / "stage45"
    out.mkdir(parents=True, exist_ok=True)
    (out / "surrogate_check.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
