"""Stage 6.5: every table of the report, from stored per-fault results only.

    python scripts/stage65_report.py

Reads results/stage6_5/{repro,curve_s*,search_*,random_*,flow_*,yosys_versions,
latency}.json and the training-run JSONs; loads no dataset and no model, so
it runs anywhere. Writes results/stage6_5/tables.md and summary.json.

Pre-registered rules (fixed before any test number was read):
  * refinement budget: the primary flip order is `relevant` (the confidence
    order with PIs that provably cannot change detection removed). Its budget
    B* is the smallest B in BUDGETS whose detection on the SELECTION pool
    (ISCAS validation faults + the six generated validation circuits, pooled,
    mean over CA's three seeds) is within 0.5 points of exhaustive relevant
    refinement on that pool. Test sets are read only at B*, and as a curve.
  * training budget (Experiment A): per seed, the checkpoint with the higher
    detection on the full ISCAS validation set (973 faults); ties go to the
    shorter budget.
Paired tests are per fault: 95% bootstrap CI (10,000 resamples) of the
seed-averaged difference, and exact McNemar pooled over seed-matched pairs.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from stage5_compare import bootstrap_ci, mcnemar  # noqa: E402

R = ROOT / "results" / "stage6_5"
R6 = ROOT / "results" / "stage6"
HELD = ["c2670", "c3540", "c5315", "c7552", "c6288"]
HK = [f"test-circuit:{c}" for c in HELD]
SYNVAL = ["syn_rca12", "syn_mult5", "syn_cmp12", "syn_alu6", "syn_prio12", "syn_rand24_30x14_s21"]
SEL = ["val"] + [f"synval:{c}" for c in SYNVAL]
BUDGETS = [1, 2, 4, 8, 16, 32, 64, 128, None]
HARD = 0.01
OUT = []


def emit(s=""):
    OUT.append(s)


def load(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def pct(x):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.1f}"


def msd(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return "n/a"
    if len(xs) == 1:
        return f"{100 * xs[0]:.1f}"
    return f"{100 * np.mean(xs):.1f} ± {100 * np.std(xs, ddof=1):.1f}"


def paired(a, b):
    """a, b: lists (seeds) of equal-length 0/1 arrays over the same faults.
    -> (mean diff, CI lo, CI hi, McNemar b, c, p) in fractions."""
    a = [np.asarray(x, float) for x in a]
    b = [np.asarray(x, float) for x in b]
    d = np.mean(a, 0) - np.mean(b, 0)
    lo, hi = bootstrap_ci(d)
    k = min(len(a), len(b))
    bb = int(sum(((a[i] == 1) & (b[i] == 0)).sum() for i in range(k)))
    cc = int(sum(((a[i] == 0) & (b[i] == 1)).sum() for i in range(k)))
    return float(d.mean()), lo, hi, bb, cc, mcnemar(bb, cc)


def fmt_paired(t):
    if t is None:
        return "n/a"
    m, lo, hi, b, c, p = t
    return f"{100 * m:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}], {b}/{c}, p {p:.1g}"


def table(head, rows):
    emit("| " + " | ".join(head) + " |")
    emit("|" + "---|" * len(head))
    for r in rows:
        emit("| " + " | ".join(str(x) for x in r) + " |")
    emit()


# --------------------------------------------------------------------------
# per-fault accessors on search_*.json
# --------------------------------------------------------------------------


def search_group(prefix, seeds=(0, 1, 2), tag=""):
    out = []
    for s in seeds:
        d = load(R / f"search_{prefix}_s{s}{tag}.json")
        if d:
            out.append(d)
    return out


def rows_of(d, sets):
    return [r for s in sets if s in d["sets"] for r in d["sets"][s]["rows"]]


def prand_of(rnd, sets):
    return np.array([x for s in sets for x in rnd["sets"][s]["prand"]])


def rfirst_of(rnd, sets):
    return np.array([x for s in sets for x in rnd["sets"][s]["first"]])


def det_vec(rows):
    return np.array([r["det"] for r in rows], float)


def refine_vec(rows, order, B):
    """(detected, calls) per fault for flip refinement under `order`, budget B."""
    det, calls = [], []
    for r in rows:
        if r["det"]:
            det.append(1.0)
            calls.append(1)
            continue
        n = r["n_rel"] if order == "relevant" else r["P"]
        k = r[f"rank_{order}"]
        lim = n if B is None else min(B, n)
        ok = 0 <= k < lim
        det.append(float(ok))
        calls.append(1 + (k + 1 if ok else lim))
    return np.array(det), np.array(calls, float)


def sample_vec(rows, m):
    det = np.array([0 <= r["s_first"] < m for r in rows], float)
    calls = np.array([r["s_first"] + 1 if 0 <= r["s_first"] < m else m for r in rows], float)
    return det, calls


def random_vec(rf, m):
    det = (rf >= 0) & (rf < m)
    return det.astype(float), np.where(det, rf + 1, m).astype(float)


def det_plus_random(rows, rf, B):
    d = det_vec(rows)
    extra = (rf >= 0) & (rf < B)
    out = np.maximum(d, extra.astype(float))
    calls = np.where(d == 1, 1, 1 + np.where(extra, rf + 1, B))
    return out, calls.astype(float)


# --------------------------------------------------------------------------
# sections
# --------------------------------------------------------------------------


def section_repro(summary):
    d = load(R / "repro.json")
    emit("## 1. Baselines reproduced")
    if not d:
        emit("repro.json missing")
        return
    emit(f"Versions: `{json.dumps(d['versions'])}`")
    emit()
    rows = []
    for name, m in d["models"].items():
        mism_f = sum(v["vs_stage6_failures"] or 0 for v in m["sets"].values())
        mism_r = sum(v["vs_run_json"] or 0 for v in m["sets"].values())
        rep = all(v["repeat_identical"] for v in m["sets"].values())
        s = m["summary"]
        rows.append([name, f"`{m['ckpt'].split('/')[-1]}`", m["md5"], m["best_step"], mism_f, mism_r,
                     "yes" if rep else "NO", f"{s['micro']:.1f}", f"{s['familiar']:.1f}",
                     f"{s['held_hard']:.1f}"])
    table(["model", "checkpoint", "md5", "best step", "mismatch vs Stage 6 failures", "mismatch vs run JSON",
           "2 loads identical", "held-out micro", "familiar", "held-out hard"], rows)
    emit("Reported (Stage 6) vs recomputed, mean of 3 seeds:")
    emit()
    for k, v in d.get("reported_vs_recomputed", {}).items():
        emit(f"* {k}: reported {v['reported']}, recomputed " +
             ", ".join(f"{a} {b:.1f}" for a, b in v["recomputed"].items()))
    emit()
    emit("Isolation: " + json.dumps(d["isolation"]))
    emit()
    summary["repro"] = d.get("reported_vs_recomputed")
    det = load(R / "determinism.json")
    if det:
        rows = []
        for name, m in det.items():
            for run, t in m["total"].items():
                rows.append([name, run, t["bits"], t["det"], f"{t['max_dp']:.2e}"])
        emit("Run-to-run determinism (reference = the first GPU scoring; every Stage 6 set + validation):")
        emit()
        table(["model", "scoring", "output bits changed", "detections changed", "max |dp|"], rows)


def curve_metric(pt, key, sub="detection"):
    r = pt["results"].get(key)
    return None if r is None else r.get(sub)


def section_curve(summary):
    emit("## 2. Experiment A: CA trained longer")
    curves = [load(R / f"curve_s{s}.json") for s in range(3)]
    curves = [c for c in curves if c]
    if not curves:
        emit("no curve files")
        return
    labels = ["5k", "10k@2500", "10k@5000", "10k@7500", "10k@10000"]
    keys = [("held-out micro", "held-out (all)", "detection"),
            ("held-out hard", "held-out (all)", "hard_detection")]
    keys += [(c, f"test-circuit:{c}", "detection") for c in HELD]
    keys += [("familiar (test-fault)", "test-fault", "detection"),
             ("familiar hard", "test-fault", "hard_detection"),
             ("validation (973)", "val", "detection"),
             ("train sample (1,000)", "train(sample)", "detection"),
             ("familiar cube match", "test-fault", "cube"),
             ("familiar care-bit acc.", "test-fault", "care_acc"),
             ("held-out cube match", "held-out (all)", "cube"),
             ("held-out care-bit acc.", "held-out (all)", "care_acc"),
             ("val loss (full BCE)", "val", "loss_full"),
             ("train loss (full BCE)", "train(sample)", "loss_full")]
    rows = []
    for name, k, sub in keys:
        row = [name]
        for lb in labels:
            vals = [curve_metric(c["points"][f"{lb}/best"], k, sub) for c in curves
                    if f"{lb}/best" in c["points"]]
            if sub.startswith("loss"):
                row.append(f"{np.mean(vals):.3f}" if vals else "n/a")
            else:
                row.append(msd(vals))
        rows.append(row)
    syn = []
    for lb in labels:
        vals = []
        for c in curves:
            p = c["points"].get(f"{lb}/best")
            if p:
                vals.append(float(np.mean([p["results"][f"synval:{s}"]["detection"] for s in SYNVAL])))
        syn.append(msd(vals))
    rows.insert(8, ["generated validation (macro)"] + syn)
    emit(f"Best-on-validation weights at each point; {len(curves)} seeds (mean ± sd). '5k' is "
         "Stage 6's CA (cosine schedule over 5,000 steps); '10k@N' is the 10,000-step run "
         "(cosine over 10,000) shipped as if stopped at N.")
    emit()
    table(["set (%)"] + labels, rows)
    # current (raw) weights
    rows = []
    for name, k, sub in keys[:1] + keys[7:9]:
        row = [name]
        for lb in labels[1:4]:
            vals = [curve_metric(c["points"][f"{lb}/current"], k, sub) for c in curves
                    if f"{lb}/current" in c["points"]]
            row.append(msd(vals))
        rows.append(row)
    emit("Raw weights at the step (not validation-selected):")
    emit()
    table(["set (%)"] + labels[1:4], rows)
    # paired 10k vs 5k
    def bits(c, lb, k):
        return np.array([x == "1" for x in c["points"][f"{lb}/best"]["results"][k]["det_bits"]])
    pr = []
    for name, ks in (("held-out micro", HK), ("familiar", ["test-fault"])):
        a = [np.concatenate([bits(c, "10k@10000", k) for k in ks]) for c in curves]
        b = [np.concatenate([bits(c, "5k", k) for k in ks]) for c in curves]
        pr.append([name, fmt_paired(paired(a, b))])
    emit("Paired, 10,000 steps vs 5,000 (seed-matched):")
    emit()
    table(["set", "10k - 5k (points [95% CI], b/c, McNemar p)"], pr)
    # selection by validation
    sel = []
    for c in curves:
        v5 = c["points"]["5k/best"]["results"]["val"]["detection"]
        v10 = c["points"]["10k@10000/best"]["results"]["val"]["detection"]
        pick = "10k" if v10 > v5 else "5k"
        sel.append([c["seed"], pct(v5), pct(v10), pick,
                    pct(c["points"][f"{pick}/best" if pick == '5k' else '10k@10000/best']["results"]["held-out (all)"]["detection"])])
    emit("Budget chosen per seed by full-validation detection (ties -> 5k):")
    emit()
    table(["seed", "val 5k", "val 10k", "chosen", "chosen held-out"], sel)
    summary["curve_selection"] = sel
    # training dynamics from the run JSONs
    runs = [load(R / f"independent_care_sur0.1_1c_10000_s{s}_enc-topo_data-syn.json") for s in range(3)]
    runs = [r for r in runs if r]
    base = [load(R6 / f"independent_care_sur0.1_1c_5000_s{s}_enc-topo_data-syn.json") for s in range(3)]
    if runs:
        rows = []
        for step in (250, 1000, 2500, 4000, 5000, 6000, 7500, 9000, 10000):
            hs = [h for r in runs for h in r["history"] if h["step"] == step]
            if not hs:
                continue
            rows.append([step, f"{np.mean([h['train_loss'] for h in hs]):.3f}",
                         f"{np.mean([h['val_loss'] for h in hs]):.3f}",
                         msd([h["val_detection"] for h in hs]),
                         f"{np.mean([h.get('grad_norm_mean', np.nan) for h in hs]):.2f}",
                         f"{np.max([h.get('grad_norm_max', np.nan) for h in hs]):.1f}",
                         f"{np.mean([h.get('clipped_frac', np.nan) for h in hs]):.2f}"])
        emit("Training dynamics of the 10,000-step runs (window = the 250 steps before each "
             "evaluation; validation detection on the trainer's fixed 300-fault sample):")
        emit()
        table(["step", "train loss", "val loss", "val det (300)", "grad norm mean", "grad norm max",
               "share clipped"], rows)
        rows = []
        for r in runs:
            rows.append([r["args"]["seed"], r["best_step"], f"{r['train_minutes']:.0f}", f"{r['ms_per_step']:.0f}"])
        for r in base:
            if r:
                rows.append([f"5k s{r['args']['seed']}", r["best_step"], f"{r['train_minutes']:.0f}",
                             f"{r['ms_per_step']:.0f}"])
        table(["run", "selected step", "train minutes", "ms / step (shared box)"], rows)


def selection_rows(d):
    return rows_of(d, SEL)


def section_near_miss(summary, prefix="CA", label="CA (5k, Stage 6)"):
    G = search_group(prefix)
    emit(f"## 3. Experiment C: one-bit near misses of {label}")
    if not G:
        emit("no search files")
        return
    emit(f"{len(G)} seeds pooled. A failure is a fault the deterministic vector does not detect. "
         "'fix' = a single PI flip that makes it detect (exact simulation, every PI tried).")
    emit()
    groups = [("validation (dev)", ["val"]), ("generated validation (dev)", SEL[1:]),
              ("familiar test-fault", ["test-fault"])] + [(c, [f"test-circuit:{c}"]) for c in HELD] + \
             [("held-out (all)", HK)]
    rows = []
    for name, sets in groups:
        fr = [r for d in G for r in rows_of(d, sets) if not r["det"]]
        if not fr:
            continue
        nfix = np.array([len(r["fix"]) for r in fr])
        act = np.array([r["activated"] for r in fr])
        rows.append([name, len(fr), pct((nfix >= 1).mean()), pct((nfix == 1).mean()),
                     pct(((nfix >= 2) & (nfix <= 3)).mean()), pct((nfix >= 4).mean()),
                     pct((~act).mean()), pct((nfix[~act] >= 1).mean() if (~act).any() else None),
                     pct((nfix[act] >= 1).mean() if act.any() else None)])
    table(["set", "failures", ">= 1 fix", "exactly 1", "2-3", ">= 4", "not activated",
           "fix rate (not activated)", "fix rate (activated)"], rows)
    # Stage 6 cross-check
    chk = []
    for d in G:
        s = d["name"].split("_s")[-1]
        f6 = load(R6 / f"failures_{prefix}_s{s}.json")
        if not f6:
            continue
        for k in ["test-fault"] + HK:
            mine = sum(1 for r in d["sets"][k]["rows"] if not r["det"] and r["fix"])
            theirs = f6["sets"][k]["agg"]["one_flip"]
            chk.append(mine == theirs)
    if chk:
        emit(f"Cross-check against Stage 6's `one_flip` counts (same checkpoints, same sets): "
             f"{sum(chk)}/{len(chk)} set x seed counts identical.")
        emit()
    # context of the detecting flips, held-out
    ctx = [c for d in G for r in rows_of(d, HK) if not r["det"] for c in r["ctx"]]
    fr = [r for d in G for r in rows_of(d, HK) if not r["det"] and r["fix"]]
    if ctx:
        hops = np.array([c["hops"] for c in ctx])
        rank1 = [min(c["conf_rank"] for c in r["ctx"]) for r in fr]
        emit("Where the detecting flips are (held-out, all detecting flips of all failures):")
        emit()
        table(["measure", "value"], [
            ["detecting flips", len(ctx)],
            ["PI in the fault site's fan-in cone (an activation input)", pct(np.mean([c["in_site_fanin"] for c in ctx]))],
            ["PI is a PODEM care bit", pct(np.mean([c["care"] for c in ctx]))],
            ["... and the vector disagreed with PODEM there", pct(np.mean([c["disagrees_podem"] for c in ctx]))],
            ["hop distance from the site: median [IQR]",
             f"{np.median(hops):.0f} [{np.percentile(hops, 25):.0f}, {np.percentile(hops, 75):.0f}]"],
            ["policy confidence |p - 0.5| of the flipped bit: median", f"{np.median([c['conf'] for c in ctx]):.3f}"],
            ["best confidence rank of a fix (0 = least confident bit): median",
             f"{np.median(rank1):.0f}"],
            ["... fix among the 1 / 4 / 16 least confident bits",
             " / ".join(pct(np.mean(np.array(rank1) < k)) for k in (1, 4, 16))]])
        rows = []
        for c in HELD:
            cx = [x for d in G for r in d["sets"][f"test-circuit:{c}"]["rows"] if not r["det"] for x in r["ctx"]]
            P = next((r["P"] for d in G for r in d["sets"][f"test-circuit:{c}"]["rows"]), None)
            if not cx:
                continue
            cnt = Counter(x["pos"] for x in cx)
            top = ", ".join(f"{p}:{n}" for p, n in cnt.most_common(5))
            dec = np.histogram([x["pos"] / P for x in cx], bins=10, range=(0, 1))[0]
            rows.append([c, P, len(cx), len(cnt), top, " ".join(str(int(x)) for x in dec),
                         pct(np.mean([x["in_site_fanin"] for x in cx]))])
        emit("Successful PI positions by circuit (PI index in pi_order):")
        emit()
        table(["circuit", "PIs", "detecting flips", "distinct PIs", "top-5 PI:count",
               "position deciles", "in site fan-in"], rows)
    # by fault type (held-out)
    allf = [r for d in G for r in rows_of(d, HK) if not r["det"]]
    rows = []
    for name, key in (("stuck-at", lambda r: f"SA{r['sa']}"), ("wire", lambda r: "branch" if r["branch"] else "stem"),
                      ("site gate", lambda r: r["site_type"])):
        for v, n in sorted(Counter(key(r) for r in allf).items()):
            sub = [r for r in allf if key(r) == v]
            rows.append([name, v, n, pct(np.mean([len(r["fix"]) >= 1 for r in sub])),
                         pct(np.mean([not r["activated"] for r in sub]))])
    emit("Held-out failures by fault type:")
    emit()
    table(["by", "value", "failures", ">= 1 fix", "not activated"], rows)
    nofix = [r for r in allf if not r["fix"]]
    fix = [r for r in allf if r["fix"]]
    if nofix and fix:
        emit(f"No single flip works for {len(nofix)} held-out failures ({pct(len(nofix) / len(allf))}%): "
             f"{pct(np.mean([not r['activated'] for r in nofix]))}% of them never activate the fault, "
             f"they get {np.mean([r['n_wrong_care'] for r in nofix]):.1f} of PODEM's care bits wrong on average "
             f"(near misses: {np.mean([r['n_wrong_care'] for r in fix]):.1f}), and those that activate reach "
             f"{np.mean([r['reach'] for r in nofix if r['activated']] or [np.nan]):.2f} of the way to an output "
             f"(near misses {np.mean([r['reach'] for r in fix if r['activated']] or [np.nan]):.2f}).")
        emit()
    summary.setdefault("near_miss", {})[prefix] = dict(
        heldout_failures=len(allf), any_fix=float(np.mean([bool(r["fix"]) for r in allf])),
        exactly_one=float(np.mean([len(r["fix"]) == 1 for r in allf])))


def pick_budget(G, order="relevant", tol=0.005):
    sel = [selection_rows(d) for d in G]
    full = np.mean([refine_vec(r, order, None)[0].mean() for r in sel])
    curve = {}
    for B in BUDGETS:
        curve[B] = np.mean([refine_vec(r, order, B)[0].mean() for r in sel])
    for B in BUDGETS:
        if curve[B] >= full - tol:
            return B, curve
    return None, curve


def section_refine(summary, prefix="CA", label="CA (5k)"):
    G = search_group(prefix)
    rnd = load(R / "random_techmap.json")
    emit(f"## 4. Experiment D: bounded single-flip refinement on top of {label}")
    if not G or not rnd:
        emit("search or random files missing")
        return
    Bstar, selcurve = pick_budget(G)
    emit("Selection pool (validation + generated validation circuits), relevant order: " +
         ", ".join(f"B={'all' if b is None else b}: {pct(v)}" for b, v in selcurve.items()) +
         f". Chosen B* = {'all' if Bstar is None else Bstar}.")
    emit()
    summary.setdefault("refine", {})[prefix] = dict(B_star=Bstar)
    for name, sets in (("held-out (all)", HK), ("familiar test-fault", ["test-fault"])):
        rf = rfirst_of(rnd, sets)
        rows = []
        for B in BUDGETS:
            det = [det_vec(rows_of(d, sets)) for d in G]
            rel = [refine_vec(rows_of(d, sets), "relevant", B) for d in G]
            con = [refine_vec(rows_of(d, sets), "confidence", B) for d in G]
            ran = [refine_vec(rows_of(d, sets), "random", B) for d in G]
            capped = B is not None and B < 64            # the random stream holds 64 vectors
            dpr = [det_plus_random(rows_of(d, sets), rf, B) for d in G] if capped else None
            mB = (1 + B) if B is not None else None
            ro = random_vec(rf, mB) if mB is not None and mB <= 64 else (None, None)
            sm = [sample_vec(rows_of(d, sets), mB) for d in G] if mB is not None and mB <= 32 else None
            rows.append(["all" if B is None else B, msd([x.mean() for x in det]),
                         f"{msd([x[0].mean() for x in rel])} ({np.mean([x[1].mean() for x in rel]):.1f})",
                         f"{msd([x[0].mean() for x in con])} ({np.mean([x[1].mean() for x in con]):.1f})",
                         f"{msd([x[0].mean() for x in ran])} ({np.mean([x[1].mean() for x in ran]):.1f})",
                         "n/a" if dpr is None else
                         f"{msd([x[0].mean() for x in dpr])} ({np.mean([x[1].mean() for x in dpr]):.1f})",
                         "n/a" if ro[0] is None else f"{pct(ro[0].mean())} ({ro[1].mean():.1f})",
                         "n/a" if sm is None else f"{msd([x[0].mean() for x in sm])} ({np.mean([x[1].mean() for x in sm]):.1f})"])
        emit(f"{name}: detection % (mean simulator calls per fault). Max calls per fault = 1 + B "
             "for every column; 'all' = every PI of that order.")
        emit()
        table(["B", f"{prefix} only (1 call)", f"{prefix} + flips, relevant", f"{prefix} + flips, confidence",
               f"{prefix} + flips, random order", f"{prefix} + B random vectors", "1 + B random vectors",
               "best of 1 + B samples"], rows)
    # at B*
    rows = []
    for name, sets in [(c, [f"test-circuit:{c}"]) for c in HELD] + [("held-out (all)", HK),
                                                                     ("familiar test-fault", ["test-fault"])]:
        det = [det_vec(rows_of(d, sets)) for d in G]
        rel = [refine_vec(rows_of(d, sets), "relevant", Bstar) for d in G]
        ran = [refine_vec(rows_of(d, sets), "random", Bstar) for d in G]
        rf = rfirst_of(rnd, sets)
        dpr = ([det_plus_random(rows_of(d, sets), rf, Bstar) for d in G]
               if Bstar is not None and Bstar < 64 else None)
        ph = prand_of(rnd, sets) < HARD
        rows.append([name, msd([x.mean() for x in det]), msd([x[0].mean() for x in rel]),
                     f"{np.mean([x[1].mean() for x in rel]):.2f}",
                     fmt_paired(paired([x[0] for x in rel], det)),
                     msd([x[0].mean() for x in ran]),
                     "n/a" if dpr is None else msd([x[0].mean() for x in dpr]),
                     "n/a" if dpr is None else fmt_paired(paired([x[0] for x in rel], [x[0] for x in dpr])),
                     msd([x[ph].mean() for x in det]) if ph.any() else "n/a",
                     msd([x[0][ph].mean() for x in rel]) if ph.any() else "n/a",
                     msd([x[0][ph].mean() for x in dpr]) if ph.any() and dpr is not None else "n/a"])
    emit(f"At B* = {'all' if Bstar is None else Bstar} (relevant order). {prefix}-only and refined are separate "
         "columns; the refined vector is a search result, not a policy output. "
         f"'{prefix} + random vectors' spends the same budget (at most 1 + B* calls) on uniform random vectors "
         "after the policy's vector.")
    emit()
    table(["set", f"{prefix} only", f"{prefix} + refine", "calls / fault", f"refine - {prefix} only (paired)",
           "random-order flips", f"{prefix} + random vectors", "refine - random vectors (paired)",
           f"hard: {prefix} only", f"hard: {prefix} + refine", f"hard: {prefix} + random vectors"], rows)
    walls = []
    for d in G:
        for c in HELD:
            w = d["sets"][f"test-circuit:{c}"].get("refine_wall")
            if w:
                walls.append((c, w))
    if walls:
        rows = []
        for c in HELD:
            ws = [w for cc, w in walls if cc == c]
            rows.append([c] + [f"{np.mean([w[k]['ms_mean'] for w in ws if w[k]['ms_mean'] is not None]):.1f} "
                               f"({np.mean([w[k]['calls_mean'] for w in ws if w[k]['calls_mean'] is not None]):.1f})"
                               for k in ("8", "32", "all")])
        emit("Wall time of the refine() procedure on failing faults (ms per fault, CPU, one process, "
             "bit-parallel exact simulation; mean calls in brackets), excluding the policy's forward pass:")
        emit()
        table(["circuit", "B = 8", "B = 32", "B = all"], rows)


def section_sampling(summary, prefix="CA", label="CA (5k)"):
    G = search_group(prefix)
    rnd = load(R / "random_techmap.json")
    emit(f"## 5. Experiment E: sampled vectors from {label}")
    if not G or not rnd:
        emit("search or random files missing")
        return
    ent = np.mean([r["ent"] for d in G for r in rows_of(d, HK)])
    uns = np.mean([r["unsure"] for d in G for r in rows_of(d, HK)])
    emit(f"The output distribution: independent Bernoulli(sigmoid z_i) per PI, Stage 5's sampler. "
         f"Mean per-PI entropy on held-out faults {ent:.3f} nats (max 0.693); share of PIs with "
         f"0.2 <= p <= 0.8: {pct(uns)}%.")
    emit()
    rows = []
    for name, sets in [(c, [f"test-circuit:{c}"]) for c in HELD] + [("held-out (all)", HK),
                                                                     ("held-out hard", HK),
                                                                     ("familiar test-fault", ["test-fault"])]:
        rf = rfirst_of(rnd, sets)
        mask = prand_of(rnd, sets) < HARD if name == "held-out hard" else np.ones(len(rf), bool)
        det = [det_vec(rows_of(d, sets))[mask] for d in G]
        one = [sample_vec(rows_of(d, sets), 1)[0][mask] for d in G]
        exp1 = [np.array([r["s_count"] / 32 for r in rows_of(d, sets)])[mask] for d in G]
        b8 = [sample_vec(rows_of(d, sets), 8)[0][mask] for d in G]
        b32 = [sample_vec(rows_of(d, sets), 32)[0][mask] for d in G]
        r1, r8, r32 = (random_vec(rf, m)[0][mask] for m in (1, 8, 32))
        rows.append([name, int(mask.sum()), msd([x.mean() for x in det]), msd([x.mean() for x in one]),
                     msd([x.mean() for x in exp1]), msd([x.mean() for x in b8]), pct(r8.mean()),
                     msd([x.mean() for x in b32]), pct(r32.mean()),
                     fmt_paired(paired(b32, [r32] * len(b32))), pct(r1.mean())])
    emit("Detection %. best-of-M = some sample among the first M detects (M simulator calls at "
         "most); random-M = M uniform random vectors per fault (fixed stream). 'expected 1 sample' "
         "= mean over the 32 samples.")
    emit()
    table(["set", "faults", "deterministic", "1 sample", "expected 1 sample", "best of 8", "random 8",
           "best of 32", "random 32", "best-32 - random-32 (paired)", "random 1"], rows)
    calls = {m: np.mean([sample_vec(rows_of(d, HK), m)[1].mean() for d in G]) for m in (8, 32)}
    emit(f"Mean simulator calls per held-out fault: best-of-8 {calls[8]:.2f}, best-of-32 {calls[32]:.2f} "
         f"(random: {random_vec(rfirst_of(rnd, HK), 8)[1].mean():.2f}, {random_vec(rfirst_of(rnd, HK), 32)[1].mean():.2f}).")
    emit()


def runbits(path, sets):
    d = load(path)
    if not d:
        return None
    if "results" in d:
        return np.concatenate([[c == "1" for c in d["results"][k]["det_bits"]] for k in sets]).astype(float)
    if not all(k in d["sets"] for k in sets):
        return None
    return np.concatenate([det_vec(d["sets"][k]["rows"]) for k in sets])


def flow_tables(flow):
    b = load(R / f"flow_{flow}_build.json")
    m = load(R / f"flow_{flow}_map.json")
    if b:
        rows = []
        for r in b["circuits"]:
            st = r["structure"]
            rows.append([r["circuit"], f"{st['techmap']['nodes']} / {st['nodes']}",
                         f"{st['techmap']['depth']} / {st['depth']}",
                         f"{st['techmap']['faults']} / {st['faults']}",
                         ", ".join(f"{k} {v}" for k, v in st["gate_types"].items()),
                         st["internal_names_kept"], r["equivalence"]["flow_po_mismatch"],
                         f"{r['detected']}/{r['redundant']}/{r['aborted']}"])
        emit(f"Flow `{flow}` ({b['yosys']}), techmap / {flow}. Equivalence = mismatching POs over "
             f"{b['circuits'][0]['equivalence']['patterns']} random patterns against the .bench file. "
             f"PODEM CPU time for the whole flow: {b['cpu_seconds_total']:.0f} s.")
        emit()
        table(["circuit", "nodes", "depth", "faults", f"{flow} gate types", "internal names kept",
               "PO mismatches", "PODEM det/red/abort"], rows)
    if m:
        rows = [[r["circuit"], r["pis"], r["pos"], r["logical"], r["pi_faults"], r["po_faults"],
                 r["unmatched_duplicates"], r["signature_mismatch"], r["detected_both"],
                 f"{r['po_line_as_branch'][0]} / {r['po_line_as_branch'][1]}"] for r in m["circuits"]]
        emit(f"Mapped faults techmap <-> {flow} (PI stems + PO lines, the only faults with a valid "
             "correspondence):")
        emit()
        table(["circuit", "PIs", "POs", "logical faults", "PI stem", "PO line", "unmatched (dedup differs)",
               "signature mismatches", "PODEM-detected in both", f"PO line as branch (techmap / {flow})"], rows)
    it = load(R / f"flow_{flow}_internal.json")
    if it:
        rows = [[r["circuit"], r["techmap_gates"], r["flow_gates"], r["eliminated_or_renamed"], r["name_kept"],
                 r["different_function"], r["same_function"], r["readers_changed"], r["stem_equivalent"]]
                for r in it["circuits"]]
        emit(f"Internal techmap nets in the {flow} netlist ({it['width']} random vectors; 'stem-equivalent' "
             "= same function and identical SA0 and SA1 detection signatures, evidence only, never used "
             "as a mapping):")
        emit()
        table(["circuit", "techmap gates", f"{flow} gates", "name gone", "name kept", "... different function",
               "... same function", "... readers changed", "... stem-equivalent"], rows)


def section_flows(summary):
    emit("## 6. Experiment B: synthesis-flow robustness")
    for flow in ("aig", "gates"):
        flow_tables(flow)
    F = "independent_care_sur0.1_1c_5000_s{s}"
    groups = {
        ("F", "techmap", "techmap"): [ROOT / "results/stage45" / f"{F.format(s=s)}.json" for s in range(3)],
        ("CA", "techmap", "techmap"): [R6 / f"{F.format(s=s)}_enc-topo_data-syn.json" for s in range(3)],
        ("F", "aig", "aig"): [R / f"{F.format(s=s)}_enc-hgat_data-orig_flow-aig.json" for s in range(3)],
        ("CA", "aig", "aig"): [R / f"{F.format(s=s)}_enc-topo_data-syn_flow-aig.json" for s in range(3)],
        ("F", "techmap", "aig"): [R / f"search_F_s{s}_onaig.json" for s in range(3)],
        ("CA", "techmap", "aig"): [R / f"search_CA_s{s}_onaig.json" for s in range(3)],
        ("F", "aig", "techmap"): [R / f"search_Faig_s{s}_ontm.json" for s in range(3)],
        ("CA", "aig", "techmap"): [R / f"search_CAaig_s{s}_ontm.json" for s in range(3)],
        ("F", "techmap", "gates"): [R / f"search_F_s{s}_ongates.json" for s in range(3)],
        ("CA", "techmap", "gates"): [R / f"search_CA_s{s}_ongates.json" for s in range(3)],
        ("F", "aig", "gates"): [R / f"search_Faig_s{s}_ongates.json" for s in range(3)],
        ("CA", "aig", "gates"): [R / f"search_CAaig_s{s}_ongates.json" for s in range(3)],
    }
    rows = []
    for tr, ev in (("techmap", "techmap"), ("aig", "techmap"), ("aig", "aig"), ("techmap", "aig"),
                   ("techmap", "gates"), ("aig", "gates")):
        for setname, sets in (("held-out micro", HK), ("familiar test-fault", ["test-fault"])):
            fb = [x for x in (runbits(p, sets) for p in groups[("F", tr, ev)]) if x is not None]
            cb = [x for x in (runbits(p, sets) for p in groups[("CA", tr, ev)]) if x is not None]
            rows.append([tr, ev, setname, len(fb), msd([x.mean() for x in fb]), len(cb),
                         msd([x.mean() for x in cb]),
                         fmt_paired(paired(cb, fb)) if fb and cb else "n/a"])
    emit("F vs CA by training flow and evaluation flow. The faults of a row are the evaluation flow's "
         "own fault universe (techmap rows: Stage 6's sets; aig / gates rows: that netlist's own "
         "sampled faults, same sampling rule), so compare CA with F within a row, and rows with each "
         "other only when the evaluation flow is the same.")
    emit()
    table(["trained on", "evaluated on", "set", "F seeds", "F", "CA seeds", "CA", "CA - F (paired)"], rows)
    summary["flows"] = rows
    C10 = {"techmap": [R / f"independent_care_sur0.1_1c_10000_s{s}_enc-topo_data-syn.json" for s in range(3)],
           "aig": [R / f"search_CA10k_s{s}_onaig.json" for s in range(3)],
           "gates": [R / f"search_CA10k_s{s}_ongates.json" for s in range(3)]}
    rows = []
    for ev in ("techmap", "aig", "gates"):
        for setname, sets in (("held-out micro", HK), ("familiar test-fault", ["test-fault"])):
            kb = [x for x in (runbits(p, sets) for p in C10[ev]) if x is not None]
            cb = [x for x in (runbits(p, sets) for p in groups[("CA", "techmap", ev)]) if x is not None]
            rows.append([ev, setname, len(kb), msd([x.mean() for x in kb]),
                         fmt_paired(paired(kb, cb)) if kb and cb else "n/a"])
    emit("CA trained 10,000 steps (techmap), evaluated on each flow's own faults, against CA 5k on the same faults:")
    emit()
    table(["evaluated on", "set", "seeds", "CA 10k", "CA 10k - CA 5k (paired)"], rows)
    summary["flows_ca10k"] = rows
    for flow in ("aig", "gates"):
        on = f"_on{flow}"
        pats = [("F tm on tm", f"search_F_s{{s}}_map{'tm' if flow == 'aig' else flow}.json"),
                ("CA tm on tm", f"search_CA_s{{s}}_map{'tm' if flow == 'aig' else flow}.json"),
                ("CA10k tm on tm", f"search_CA10k_s{{s}}_map{'tm' if flow == 'aig' else flow}.json"),
                (f"F tm on {flow}", f"search_F_s{{s}}{on}.json"), (f"CA tm on {flow}", f"search_CA_s{{s}}{on}.json"),
                (f"CA10k tm on {flow}", f"search_CA10k_s{{s}}{on}.json"),
                (f"F aig on {flow}", f"search_Faig_s{{s}}{on}.json"),
                (f"CA aig on {flow}", f"search_CAaig_s{{s}}{on}.json")]
        if flow == "aig":
            pats += [("F aig on tm", "search_Faig_s{s}_ontm.json"), ("CA aig on tm", "search_CAaig_s{s}_ontm.json")]
        mp = {}
        for key, pat in pats:
            vs = []
            for s in range(3):
                d = load(R / pat.format(s=s))
                if d and all(f"mapped:{c}" in d["sets"] for c in HELD) and d.get("flow") in (None, "techmap", flow):
                    vs.append(np.concatenate([det_vec(d["sets"][f"mapped:{c}"]["rows"]) for c in HELD]))
            if vs:
                mp[key] = vs
        if not mp:
            continue
        rows = [[k, len(v), len(v[0]), msd([x.mean() for x in v])] for k, v in mp.items()]
        emit(f"Mapped faults techmap <-> {flow} only (PI stems + PO lines of the five held-out circuits, "
             "detected in both netlists): the SAME logical faults in both representations, so every row "
             "of this table is comparable with every other.")
        emit()
        table(["model (train flow) on representation", "seeds", "faults", "detection %"], rows)
        pr = []
        for a_, b_ in (("CA tm on tm", "F tm on tm"), (f"CA tm on {flow}", f"F tm on {flow}"),
                       (f"CA aig on {flow}", f"F aig on {flow}"), (f"CA tm on {flow}", "CA tm on tm"),
                       (f"F tm on {flow}", "F tm on tm"), (f"CA aig on {flow}", "CA tm on tm"),
                       ("CA aig on tm", "CA tm on tm"), (f"CA10k tm on {flow}", "CA10k tm on tm"),
                       (f"CA10k tm on {flow}", f"CA tm on {flow}")):
            if a_ in mp and b_ in mp and len(mp[a_][0]) == len(mp[b_][0]):
                pr.append([f"{a_} - {b_}", fmt_paired(paired(mp[a_], mp[b_]))])
        table(["paired difference", "points [95% CI], b/c, p"], pr)


def section_misc(summary):
    emit("## 7. Yosys builds and the two depth tests")
    y = load(R / "yosys_versions.json")
    if y:
        rows = []
        for b in y["builds"]:
            if "error" in b:
                rows.append([b["exe"], "error", "", "", ""])
                continue
            d = b["depth"]
            rows.append([b["version"], d["c432/techmap"]["fwd"], d["c432/nand"]["fwd"], d["c432/gates"]["fwd"],
                         ", ".join(f"{k}: {v}" for k, v in sorted(b["pytest"].items()))])
        emit(f"Expected (Stage 3 sweep): {y['expected']}")
        emit()
        table(["Yosys", "c432 techmap depth", "c432 nand depth", "c432 gates depth", "test_depth_matches_the_iscas85_sweep"],
              rows)
    lat = load(R / "latency.json")
    if lat:
        emit("## 8. Inference latency (idle T4)")
        emit()
        emit("```")
        emit(json.dumps(lat, indent=1)[:4000])
        emit("```")


def main():
    summary = {}
    emit("# Stage 6.5 tables (generated by scripts/stage65_report.py)")
    emit()
    section_repro(summary)
    section_curve(summary)
    section_near_miss(summary, "CA", "CA (5k, Stage 6)")
    section_refine(summary, "CA", "CA (5k)")
    section_sampling(summary, "CA", "CA (5k)")
    for pre, lab in (("F", "F"), ("CA10k", "CA trained 10,000 steps")):
        if search_group(pre):
            emit(f"# The same for {lab}")
            emit()
            section_near_miss(summary, pre, lab)
            section_refine(summary, pre, lab)
            section_sampling(summary, pre, lab)
    section_flows(summary)
    section_misc(summary)
    R.mkdir(parents=True, exist_ok=True)
    (R / "tables.md").write_text("\n".join(OUT), encoding="utf-8")
    (R / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print("\n".join(OUT))


if __name__ == "__main__":
    main()
