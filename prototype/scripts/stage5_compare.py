"""Stage 5: results tables and paired per-fault comparisons from eval_*.json.

    python scripts/stage5_compare.py --ppo ppo_critic_400 [--ppo-label "PPO"]

Systems (results/stage5/eval_<name>.json, all scored by scripts/stage5_eval.py):
  A   model F, deterministic vector                 eval_F_s<seed>
  A'  model F, one sampled vector                   eval_F_s<seed>       (count / M)
  B   PPO, deterministic vector                     eval_<ppo>_s<seed>_bestdet
  C   PPO, one sampled vector                       eval_<ppo>_s<seed>_bestsample
  C+  PPO, best of M sampled vectors (verified by simulation: a search)
  A+  model F, best of M sampled vectors (the same search on F)
  D   random: one vector (p_rand), best of M        eval_random
  E   PODEM                                          eval_podem

Every comparison pairs the two systems fault by fault on the same faults and,
for trained systems, seed by seed (PPO seed s starts from F seed s):
  diff        mean over seeds of (new - base) detection, points
  95% CI      paired bootstrap over faults (10,000 resamples) of the
              seed-averaged per-fault difference
  b / c       (binary outcomes) faults only new / only base detects, pooled
              over seeds; p = exact two-sided McNemar on b vs c
  paired t    (per-fault probabilities) t-test on the seed-averaged per-fault
              differences (the mean is the quantity reported); Wilcoxon
              signed-rank alongside

Sets: test-fault (unseen faults of the training circuits), its hard subset
(p_rand < 1%), held-out similar scale (c2670, c3540), held-out larger (c5315,
c7552, c6288). Writes results/stage5/tables.md, comparisons.md, comparisons.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from math import comb
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results" / "stage5"
HARD = 0.01
SIMILAR = ("c2670", "c3540")
LARGER = ("c5315", "c7552", "c6288")
SETS = ["test-fault", "hard", "held-out similar scale", "held-out larger"]


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def wilcoxon(d):
    d = np.asarray(d, float)
    d = d[np.abs(d) > 1e-12]
    if len(d) < 10:
        return None
    try:
        from scipy.stats import wilcoxon as w
        return float(w(d).pvalue)
    except ImportError:
        return None


def paired_t(d):
    d = np.asarray(d, float)
    try:
        from scipy.stats import ttest_1samp
        return float(ttest_1samp(d, 0.0).pvalue)
    except ImportError:
        return None


def bootstrap_ci(d, n=10000, seed=0):
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n, len(d)))
    m = d[idx].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def load(name):
    p = RES / f"eval_{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


def vectors(ev, mode, prand):
    """-> {set: per-fault array} for one system file. mode: det | sample | best."""
    out = {}

    def get(s):
        d = ev["sets"][s]
        if mode == "det":
            return np.array([int(c) for c in d["det_bits"]], float)
        cnt = np.array(d["sample_counts"], float)
        return cnt / ev["m"] if mode == "sample" else (cnt > 0).astype(float)

    def get_random(s):
        d = ev["sets"][s]
        if mode == "sample":
            return np.array(d["prand"], float)
        return (np.array(d["sample_counts"], float) > 0).astype(float)

    f = get_random if ev["name"] == "random" else get
    out["test-fault"] = f("test-fault")
    out["hard"] = out["test-fault"][prand["test-fault"] < HARD]
    out["held-out similar scale"] = np.concatenate([f(f"test-circuit:{c}") for c in SIMILAR])
    out["held-out larger"] = np.concatenate([f(f"test-circuit:{c}") for c in LARGER])
    out["val"] = f("val")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ppo", required=True, help="PPO run group, e.g. ppo_critic_400")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--extra", nargs="*", default=[],
                    help="other run groups (ablations) to tabulate, e.g. ppo_critic_frozen_400")
    a = ap.parse_args()
    rnd = load("random")
    prand = {"test-fault": np.array(rnd["sets"]["test-fault"]["prand"])}
    systems = {}           # label -> {seed: {set: array}}

    def add(label, name_fmt, mode):
        per = {}
        for s in a.seeds:
            ev = load(name_fmt.format(s=s))
            if ev is not None:
                per[s] = vectors(ev, mode, prand)
        if per:
            systems[label] = per

    add("A  F, deterministic", "F_s{s}", "det")
    add("A' F, one sampled vector", "F_s{s}", "sample")
    add("A+ F, best of M samples (search)", "F_s{s}", "best")
    add("B  PPO, deterministic", a.ppo + "_s{s}_bestdet", "det")
    add("C  PPO, one sampled vector", a.ppo + "_s{s}_bestsample", "sample")
    add("C+ PPO, best of M samples (search)", a.ppo + "_s{s}_bestsample", "best")
    for g in a.extra:
        add(f"B  {g}, deterministic", g + "_s{s}_bestdet", "det")
        add(f"C  {g}, one sampled vector", g + "_s{s}_bestsample", "sample")
    # the model-free baseline has no seed: key "R", paired with every seed of a model
    systems["D  random, one vector"] = {"R": vectors(rnd, "sample", prand)}
    systems["D+ random, best of M (search)"] = {"R": vectors(rnd, "best", prand)}

    lines = [f"# Stage 5 results (generated by scripts/stage5_compare.py)", "",
             f"M = {rnd['m']} sampled vectors per fault; sampling seed fixed. Detection %, mean +- sd "
             "over seeds (PPO seed s starts from F seed s). Hard = test faults with p_rand < 1%.", "",
             "| system | seeds | " + " | ".join(SETS + ["val"]) + " |",
             "|---|---|" + "---|" * (len(SETS) + 1)]
    table = {}
    for label, per in systems.items():
        cells = []
        for st in SETS + ["val"]:
            v = [100 * per[s][st].mean() for s in per]
            table.setdefault(label, {})[st] = v
            cells.append(f"{np.mean(v):.1f}" + (f" ± {np.std(v, ddof=1):.1f}" if len(v) > 1 else ""))
        lines.append(f"| {label} | {','.join(map(str, per)) if 'R' not in per else '-'} | " + " | ".join(cells) + " |")
    pod = load("podem")
    if pod:
        lines += ["", "E PODEM: 100% of every evaluation set by construction (the sets are PODEM's "
                  "detected faults). Per circuit: detected / redundant (proved untestable) / aborted, "
                  "seconds per fault (pure Python, one core):", "",
                  "| circuit | detected | redundant | aborted | s / fault |", "|---|---|---|---|---|"]
        for c, st in pod["per_circuit"].items():
            lines.append(f"| {c} | {st['detected']} | {st['redundant']} | {st['aborted']} | "
                         f"{st['s_per_fault']:.3f} |")
    (RES / "tables.md").write_text("\n".join(lines) + "\n")

    # ---------------- paired comparisons ----------------
    pairs = [("B vs A: PPO deterministic vs F deterministic", "B  PPO, deterministic", "A  F, deterministic", True),
             ("C vs A': PPO sampled vs F sampled (one vector)", "C  PPO, one sampled vector", "A' F, one sampled vector", False),
             ("C vs A: PPO sampled vs F deterministic", "C  PPO, one sampled vector", "A  F, deterministic", False),
             ("C+ vs A+: best of M, PPO vs F", "C+ PPO, best of M samples (search)", "A+ F, best of M samples (search)", True),
             ("A+ vs D+: best of M, F vs random", "A+ F, best of M samples (search)", "D+ random, best of M (search)", True),
             ("B vs D: PPO deterministic vs one random vector", "B  PPO, deterministic", "D  random, one vector", False)]
    for g in a.extra:
        pairs.append((f"{g} vs A (deterministic)", f"B  {g}, deterministic", "A  F, deterministic", True))
        pairs.append((f"{g} vs B (deterministic)", f"B  {g}, deterministic", "B  PPO, deterministic", True))
    comp = {}
    lines = ["# Stage 5 paired comparisons (generated by scripts/stage5_compare.py)", "",
             "diff = new - base in points, mean over paired seeds (per-seed values listed); 95% CI = "
             "paired bootstrap over faults of the seed-averaged difference; binary outcomes: b / c = "
             "faults only new / only base detects, pooled over seeds, p = exact McNemar; probabilities: "
             "paired t-test (and Wilcoxon signed-rank) on the seed-averaged per-fault differences. "
             "Random (D) has no seed and is paired with every seed of the other system.", ""]
    for title, new, base, binary in pairs:
        if new not in systems or base not in systems:
            continue
        N, Bs = systems[new], systems[base]
        seeds = [s for s in N if s in Bs] or (list(N) if "R" in Bs else [])
        if not seeds:
            continue
        lines += [f"### {title}", "", "| set | n | per-seed diff | mean diff | 95% CI | test |", "|---|---|---|---|---|---|"]
        comp[title] = {}
        for st in SETS:
            diffs, per_fault, b, c = [], [], 0, 0
            for s in seeds:
                x = N[s][st]
                y = Bs[s if s in Bs else "R"][st]
                diffs.append(100 * (x.mean() - y.mean()))
                per_fault.append(x - y)
                if binary:
                    b += int(((x == 1) & (y == 0)).sum())
                    c += int(((x == 0) & (y == 1)).sum())
            pf = np.mean(per_fault, 0)
            lo, hi = bootstrap_ci(pf)
            if binary:
                test = f"b/c {b}/{c}, McNemar p = {mcnemar(b, c):.2g}"
                p = mcnemar(b, c)
            else:
                p = paired_t(pf)
                pw = wilcoxon(pf)
                test = (f"paired t p = {p:.2g}" if p is not None else "n/a") +                        (f", Wilcoxon p = {pw:.2g}" if pw is not None else "")
            comp[title][st] = dict(n=len(pf), per_seed=diffs, mean=float(np.mean(diffs)),
                                   ci=[100 * lo, 100 * hi], b=b if binary else None,
                                   c=c if binary else None, p=p)
            lines.append(f"| {st} | {len(pf)} | {', '.join(f'{d:+.1f}' for d in diffs)} | "
                         f"{np.mean(diffs):+.1f} | [{100 * lo:+.1f}, {100 * hi:+.1f}] | {test} |")
        lines.append("")
    (RES / "comparisons.md").write_text("\n".join(lines) + "\n")
    (RES / "comparisons.json").write_text(json.dumps(dict(table=table, comparisons=comp), indent=1))
    print((RES / "tables.md").read_text())
    print((RES / "comparisons.md").read_text())


if __name__ == "__main__":
    main()
