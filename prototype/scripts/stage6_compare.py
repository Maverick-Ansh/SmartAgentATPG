"""Stage 6: every comparison table, from stored per-fault det_bits only.

    python scripts/stage6_compare.py

Groups (one entry per seed; missing seeds are skipped and reported):
  F      Stage 4.5 model F (HGAT K=32 + independent head, care + 0.1 surrogate)
  PPO    Stage 5 PPO fine-tune of F (bestdet checkpoints)
  B      HGAT + PI-interaction head, F's loss and budget (Experiment D)
  C      topological encoder + independent head, F's loss and budget (Exp. C/D)
  A      HGAT + independent head, F's loss and budget, ISCAS + generated data (Exp. A)
  Am     as A, training set size-matched to F's (diversity at a fixed example count)
  K64    HGAT run K=64 steps (larger-K control), F's loss and budget
  ...    any further group found under results/stage6 with the same naming

Per set: mean +- sd over seeds of exact detection; macro (mean over held-out
circuits) and micro (pooled faults); hard faults (p_rand < 1%). Paired vs F:
the per-fault difference of seed-averaged detection with a 95% paired
bootstrap CI (10,000 resamples over faults), and the exact McNemar test on
seed-matched pairs pooled over seeds (b = only candidate detects, c = only F).
Also: test-fault detection on faults with NO indistinguishable training twin
(stage6_audit), generated-validation-circuit detection (stage6_failures), and
held-out paired differences binned by structural features (Experiment E).
Writes results/stage6/comparisons.json and results/stage6/tables.md.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from stage5_compare import bootstrap_ci, mcnemar  # noqa: E402

R45, R5, R6 = (ROOT / "results" / s for s in ("stage45", "stage5", "stage6"))
HELD = ["c2670", "c3540", "c5315", "c7552", "c6288"]
SETS = ["test-fault"] + [f"test-circuit:{c}" for c in HELD]
FARGS = "independent_care_sur0.1_1c_5000"
GROUPS = {
    "F": [R45 / f"{FARGS}_s{s}.json" for s in range(3)],
    "PPO": [R5 / f"eval_ppo_kl0.1_s{s}_bestdet.json" for s in range(3)],
    "B": [R45 / f"interaction_care_sur0.1_1c_5000_s{s}.json" for s in range(3)],
    "C": [R6 / f"{FARGS}_s{s}_enc-topo_data-orig.json" for s in range(3)],
    "A": [R6 / f"{FARGS}_s{s}_enc-hgat_data-syn.json" for s in range(3)],
    "Am": [R6 / f"{FARGS}_s{s}_enc-hgat_data-matched.json" for s in range(3)],
    "K64": [R6 / f"{FARGS}_s{s}_enc-hgat64_data-orig.json" for s in range(3)],
    "CA": [R6 / f"{FARGS}_s{s}_enc-topo_data-syn.json" for s in range(3)],
    "D": [R6 / f"interaction_care_sur0.1_1c_5000_s{s}_enc-topo_data-orig.json" for s in range(3)],
    "A10k": [R6 / f"independent_care_sur0.1_1c_10000_s{s}_enc-hgat_data-syn.json" for s in range(3)],
}
LABEL = dict(F="F (HGAT K32 + indep., orig data)", PPO="Stage 5 PPO from F",
             B="B: HGAT + PI-interaction head", C="C: topological encoder + indep.",
             A="A: HGAT + indep., ISCAS + generated data", Am="Am: A size-matched to F",
             K64="HGAT K=64 + indep.", CA="topological + generated data",
             D="D: topological + PI-interaction", A10k="A at 10,000 steps")


def det_bits(path):
    d = json.loads(path.read_text())
    if "results" in d:                                     # a training-run JSON
        return {k: d["results"][k]["det_bits"] for k in SETS}, d
    return {k: d["sets"][k]["det_bits"] for k in SETS}, d  # a stage5_eval JSON


def load_groups():
    out, missing = {}, {}
    for g, paths in GROUPS.items():
        runs = []
        for s, p in enumerate(paths):
            if p.exists():
                b, d = det_bits(p)
                runs.append(dict(seed=s, bits={k: np.array([c == "1" for c in v]) for k, v in b.items()},
                                 meta=d, path=str(p.relative_to(ROOT))))
            else:
                missing.setdefault(g, []).append(s)
        if runs:
            out[g] = runs
    return out, missing


def hard_masks():
    import stage4_train as s4
    from stage4_build import HELDOUT_CIRCUITS
    _, _, _, test, heldout, _ = s4.load_data(list(HELDOUT_CIRCUITS))
    prand = torch.load(ROOT / "build" / "stage45" / "prand.pt", weights_only=False)
    sets = {"test-fault": test, **{f"test-circuit:{c}": v for c, v in heldout.items()}}
    return ({k: np.array([prand[e.key] < 0.01 for e in v]) for k, v in sets.items()},
            {k: np.array([prand[e.key] for e in v]) for k, v in sets.items()})


def pooled(bits, keys):
    return np.concatenate([bits[k] for k in keys])


def main():
    groups, missing = load_groups()
    hard, prand = hard_masks()
    audit = json.loads((R6 / "audit.json").read_text()) if (R6 / "audit.json").exists() else None
    twin = (np.array([c == "1" for c in audit["leakage"]["test_twin_bits"]]) if audit else None)
    held_keys = [f"test-circuit:{c}" for c in HELD]
    views = {"test-fault": (["test-fault"], None), **{k: ([k], None) for k in held_keys},
             "held-out similar (c2670, c3540)": (held_keys[:2], None),
             "held-out larger (c5315, c7552, c6288)": (held_keys[2:], None),
             "held-out micro (all faults)": (held_keys, None),
             "test-fault hard (p_rand<1%)": (["test-fault"], "hard"),
             "held-out hard (p_rand<1%)": (held_keys, "hard")}
    if twin is not None:
        views["test-fault, no training twin"] = (["test-fault"], "notwin")

    def vec(run, keys, mask):
        v = pooled(run["bits"], keys)
        if mask == "hard":
            v = v[pooled(hard, keys)]
        elif mask == "notwin":
            v = v[~twin]
        return v

    table = {}
    for g, runs in groups.items():
        row = {}
        for vname, (keys, mask) in views.items():
            per_seed = [float(vec(r, keys, mask).mean()) for r in runs]
            row[vname] = dict(mean=float(np.mean(per_seed)), sd=float(np.std(per_seed, ddof=1))
                              if len(per_seed) > 1 else None, seeds=per_seed, n=int(len(vec(runs[0], keys, mask))))
        macro = [float(np.mean([r["bits"][k].mean() for k in held_keys])) for r in runs]
        row["held-out macro (mean of 5 circuits)"] = dict(mean=float(np.mean(macro)), seeds=macro,
                                                         sd=float(np.std(macro, ddof=1)) if len(macro) > 1 else None)
        meta = runs[0]["meta"]
        row["_cost"] = dict(params=meta.get("params"),
                            train_minutes=[r["meta"].get("train_minutes") for r in runs],
                            ms_per_step=[r["meta"].get("ms_per_step") for r in runs],
                            best_step=[r["meta"].get("best_step") for r in runs],
                            latency=meta.get("latency_shared_device"))
        table[g] = row
    rnd = {vname: float(np.mean(np.concatenate([prand[k] for k in keys])[
        pooled(hard, keys) if mask == "hard" else (~twin if mask == "notwin" else slice(None))]))
        for vname, (keys, mask) in views.items()}
    rnd["held-out macro (mean of 5 circuits)"] = float(np.mean([prand[k].mean() for k in held_keys]))

    paired = {}
    if "F" in groups:
        F = groups["F"]
        for g, runs in groups.items():
            if g == "F":
                continue
            paired[g] = {}
            for vname, (keys, mask) in views.items():
                fa = np.mean([vec(r, keys, mask) for r in F], 0)
                ca = np.mean([vec(r, keys, mask) for r in runs], 0)
                d = ca - fa
                lo, hi = bootstrap_ci(d)
                b = c = 0
                for r in runs:
                    fr = next((x for x in F if x["seed"] == r["seed"]), None)
                    if fr is None:
                        continue
                    x, y = vec(r, keys, mask), vec(fr, keys, mask)
                    b += int((x & ~y).sum())
                    c += int((~x & y).sum())
                paired[g][vname] = dict(diff=float(d.mean()), ci=[lo, hi], b=b, c=c, p=mcnemar(b, c))

    # generated validation circuits (from stage6_failures outputs)
    synval = {}
    prs = json.loads((R6 / "prand_synval.json").read_text()) if (R6 / "prand_synval.json").exists() else {}
    for f in sorted(R6.glob("failures_*.json")):
        d = json.loads(f.read_text())
        sv = {k: v["agg"]["detection"] for k, v in d["sets"].items() if k.startswith("synval:")}
        if sv:
            synval[d["name"]] = dict(per=sv, macro=float(np.mean(list(sv.values()))))
    synval["random"] = dict(per={k: float(np.mean(v)) for k, v in prs.items()},
                            macro=float(np.mean([np.mean(v) for v in prs.values()])) if prs else None)

    # Experiment E: held-out paired difference by structural feature bins
    binned = {}
    ff_path = R6 / "fault_features.json"
    if ff_path.exists() and "F" in groups:
        ff = json.loads(ff_path.read_text())
        feats = {k: [ff[s][i][k] for s in held_keys for i in range(len(ff[s]))]
                 for k in ("cone_depth", "site_level", "max_care_hops", "circuit_nodes", "cone")}
        fa = np.mean([pooled(r["bits"], held_keys) for r in groups["F"]], 0)
        for g in [x for x in groups if x != "F"]:
            ca = np.mean([pooled(r["bits"], held_keys) for r in groups[g]], 0)
            binned[g] = {}
            for k, v in feats.items():
                v = np.array(v, float)
                edges = np.unique(np.percentile(v, [0, 25, 50, 75, 100]))
                idx = np.clip(np.searchsorted(edges, v, side="right") - 1, 0, len(edges) - 2)
                binned[g][k] = [dict(lo=float(edges[j]), hi=float(edges[j + 1]), n=int((idx == j).sum()),
                                     F=float(fa[idx == j].mean()), cand=float(ca[idx == j].mean()),
                                     diff=float((ca - fa)[idx == j].mean()))
                                for j in range(len(edges) - 1) if (idx == j).any()]
    res = dict(table=table, random=rnd, paired_vs_F=paired, synval=synval, binned=binned,
               missing_seeds=missing, runs={g: [r["path"] for r in v] for g, v in groups.items()})
    (R6 / "comparisons.json").write_text(json.dumps(res, indent=1))
    write_md(res, views)
    print("COMPARE_DONE", flush=True)


def fmt(x):
    if x is None:
        return "-"
    s = f"{100 * x['mean']:.1f}"
    return s + (f" ± {100 * x['sd']:.1f}" if x.get("sd") is not None else "") + f" ({len(x['seeds'])})"


def write_md(res, views):
    T, P = res["table"], res["paired_vs_F"]
    names = list(views) + ["held-out macro (mean of 5 circuits)"]
    L = ["# Stage 6 comparisons (generated by scripts/stage6_compare.py)", "",
         "Exact detection %, mean ± sd over seeds (number of seeds). Random = mean p_rand "
         "(one uniform vector). PODEM = 100% on every set by construction.", "",
         "| set | random | " + " | ".join(LABEL.get(g, g) for g in T) + " |",
         "|---|---|" + "---|" * len(T)]
    for v in names:
        L.append(f"| {v} | {100 * res['random'][v]:.1f} | " + " | ".join(fmt(T[g].get(v)) for g in T) + " |")
    L += ["", "Paired vs F: seed-averaged per-fault difference (pp) [95% bootstrap CI], "
          "McNemar b/c pooled over seed-matched pairs, p.", "",
          "| set | " + " | ".join(LABEL.get(g, g) for g in P) + " |", "|---|" + "---|" * len(P)]
    for v in views:
        cells = []
        for g in P:
            x = P[g][v]
            cells.append(f"{100 * x['diff']:+.1f} [{100 * x['ci'][0]:+.1f}, {100 * x['ci'][1]:+.1f}] "
                         f"{x['b']}/{x['c']} p={x['p']:.2g}")
        L.append(f"| {v} | " + " | ".join(cells) + " |")
    L += ["", "Cost: parameters, training minutes per seed, ms/step (shared T4s), best step.", "",
          "| model | params | train min | ms/step | best step |", "|---|---|---|---|---|"]
    for g in T:
        c = T[g]["_cost"]
        L.append(f"| {LABEL.get(g, g)} | {c['params']} | "
                 f"{', '.join(f'{x:.0f}' for x in c['train_minutes'] if x)} | "
                 f"{', '.join(f'{x:.0f}' for x in c['ms_per_step'] if x)} | {c['best_step']} |")
    if res["synval"]:
        L += ["", "Generated VALIDATION circuits (never trained on), exact detection %:", "",
              "| model | macro | per circuit |", "|---|---|---|"]
        for n, x in res["synval"].items():
            if x.get("macro") is not None:
                L.append(f"| {n} | {100 * x['macro']:.1f} | " + ", ".join(
                    f"{k.split(':')[1].replace('syn_', '')} {100 * v:.0f}" for k, v in x["per"].items()) + " |")
    if res["binned"]:
        L += ["", "Held-out paired difference vs F by feature quartile (pp; F% -> candidate%):", ""]
        for g, fs in res["binned"].items():
            for k, bins in fs.items():
                L.append(f"- {LABEL.get(g, g)}, {k}: " + "; ".join(
                    f"[{b['lo']:.0f},{b['hi']:.0f}] n={b['n']} {100 * b['F']:.1f}->{100 * b['cand']:.1f} "
                    f"({100 * b['diff']:+.1f})" for b in bins))
    if res["missing_seeds"]:
        L += ["", f"Missing seeds: {json.dumps(res['missing_seeds'])}"]
    (R6 / "tables.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
