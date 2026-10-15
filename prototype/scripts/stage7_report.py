"""Stage 7: every table of the report, from stored per-fault results only.

    python scripts/stage7_report.py

Reads results/stage7/{val,test,flows}/*.json, selection*.json, coverage.json,
repro*.json, yosys_bisect.json, prand.json, siteinfo.json, podem_reference.json,
dup.json, latency.json, runs/*.json and the earlier stages' run JSONs (training cost).
Loads no dataset and no model. Writes results/stage7/tables.md and summary.json.

Statistics. Paired tests are per fault: the 95% bootstrap interval (10,000 resamples)
of the seed-averaged per-fault difference, and the exact McNemar test pooled over
seed-matched pairs ("b/c": faults only the first / only the second detects).
Correlations across checkpoints are Spearman's rho; their intervals resample whole
RUNS (every checkpoint of a training run together), because snapshots of one run are
not independent.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from stage5_compare import bootstrap_ci, mcnemar  # noqa: E402

import stage7_data as d7  # noqa: E402
import stage7_select as sel  # noqa: E402

R = d7.OUT
HELD = d7.HELDOUT
SIMILAR, LARGER = ("c2670", "c3540"), ("c5315", "c7552", "c6288")
HARD = 0.01
OUT, SUMMARY = [], {}


def emit(s=""):
    OUT.append(s)


def load(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def pct(x):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.1f}"


def msd(xs):
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and np.isnan(x))]
    if not xs:
        return "n/a"
    if len(xs) == 1:
        return f"{100 * xs[0]:.1f}"
    return f"{100 * np.mean(xs):.1f} ± {100 * np.std(xs, ddof=1):.1f}"


def table(head, rows):
    emit("| " + " | ".join(head) + " |")
    emit("|" + "---|" * len(head))
    for r in rows:
        emit("| " + " | ".join(str(x) for x in r) + " |")
    emit()


def bits(rec, name):
    return np.frombuffer(rec["sets"][name]["det_bits"].encode(), dtype=np.uint8).astype(float) - 48


def paired(a, b):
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


# -------------------------------------------------------------------------- records

def records(mode):
    out = {}
    for p in sorted((R / mode).glob("*.json")):
        r = json.loads(p.read_text())
        out[r["id"]] = r
    return out


VAL, TEST, FLOWS = {}, {}, {}
PRAND = {}
SITE = {}


def held_vec(rec, circuits=HELD, mask=None):
    v = np.concatenate([bits(rec, f"test-circuit:{c}") for c in circuits])
    if mask is not None:
        v = v[mask]
    return v


def hard_mask(circuits=HELD, mode="test", prefix="test-circuit:"):
    ps = []
    for c in circuits:
        ps += PRAND.get(f"{mode}|{prefix}{c}", [])
    return np.array([p is not None and p < HARD for p in ps]) if ps else None


def test_summary(rec):
    if rec is None:
        return None
    h = held_vec(rec)
    hm = hard_mask()
    return dict(micro=float(h.mean()), macro=float(np.mean([bits(rec, f"test-circuit:{c}").mean() for c in HELD])),
                similar=float(held_vec(rec, SIMILAR).mean()), larger=float(held_vec(rec, LARGER).mean()),
                familiar=float(bits(rec, "test-fault").mean()),
                hard=float(h[hm].mean()) if hm is not None and hm.any() else None,
                **{c: float(bits(rec, f"test-circuit:{c}").mean()) for c in HELD})


def ids_matching(pat, pool):
    out = {}
    for cid in pool:
        m = re.match(pat, cid)
        if m:
            out[int(m.group(1))] = cid
    return [out[s] for s in sorted(out)]


# -------------------------------------------------------------------------- sections


def section_baselines():
    emit("## 1. Baselines reproduced")
    emit()
    rep = load(R / "repro.json")
    rc = load(R / "repro_curve.json")
    if rep:
        rows = []
        for name, m in rep["models"].items():
            mm = [v["vs_stage6_failures"] for v in m["sets"].values() if v["vs_stage6_failures"] is not None]
            rr = [v["vs_run_json"] for v in m["sets"].values() if v["vs_run_json"] is not None]
            rows.append([name, m["md5"], m["best_step"], f"{m['summary']['micro']:.1f}", f"{m['summary']['familiar']:.1f}",
                         f"{m['summary']['held_hard']:.1f}", sum(mm), sum(rr),
                         all(v["repeat_identical"] for v in m["sets"].values())])
        table(["model", "md5", "best step", "held-out", "familiar", "held-out hard", "bit mismatches vs Stage 6 failures",
               "vs run JSON", "repeat identical"], rows)
        emit(f"Versions: {json.dumps(rep['versions'])}")
        emit()
        emit("Reported vs recomputed (Stage 6, %): " + json.dumps(rep.get("reported_vs_recomputed")))
        emit()
        SUMMARY["repro"] = {k: m["summary"] for k, m in rep["models"].items()}
    if rc:
        rows = []
        for k, r in rc["curve"].items():
            rows.append([k, r["md5"], pct(r["held_out_micro"]), pct(r["stored_held_out_micro"]),
                         sum(v["mismatches"] or 0 for v in r["sets"].values())])
        table(["Stage 6.5 curve checkpoint", "md5", "held-out (now)", "held-out (Stage 6.5)", "bit mismatches"], rows)
        emit(f"{len(rc['manifest'])} checkpoints in the manifest (results/stage7/repro_curve.json). "
             f"Total curve mismatches: {rc['curve_mismatch_total']}.")
        emit()
    yb = load(R / "yosys_bisect.json")
    if yb:
        rows = []
        for day, p in sorted(yb["probes"].items()):
            if p.get("missing"):
                rows.append([day, "no release", "", "", "", ""])
                continue
            if "error" in p:
                rows.append([day, "error", "", "", "", p["error"][-80:]])
                continue
            rows.append([day, p["version"].split(" (")[0], (p.get("abc_version") or [""])[0][:40],
                         p["depth"]["nand"]["fwd"], p["depth"]["gates"]["fwd"], "pass" if p["passes"] else "FAIL"])
        table(["nightly", "Yosys", "ABC", "c432 nand depth (41)", "c432 gates depth (27)", "depth tests"], rows)
        emit(f"Last passing nightly {yb['last_passing']}, first failing {yb['first_failing']}.")
        emit()
        ab = {d: p.get("abc_script") for d, p in yb["probes"].items() if p.get("abc_script")}
        if ab:
            days = sorted(ab)
            emit(f"ABC script identical across probed builds: {all(ab[d] == ab[days[0]] for d in days)}.")
            emit()
    SUMMARY["yosys_bisect"] = yb and dict(last_passing=yb["last_passing"], first_failing=yb["first_failing"])


def section_coverage():
    cov = load(R / "coverage.json")
    if not cov:
        return
    emit("## 2. Coverage and the representation gap")
    emit()
    rows = []
    for p, g in cov["gap"].items():
        rows.append([p, g["circuits"], g["gates"], pct(g["unseen_type_share"]),
                     ", ".join(f"{t} {n}" for t, n in g["unseen_types"].items()) or "none",
                     pct(g["unseen_pair_share"]), f"{g['type_tv_distance']:.2f}", pct(g["fanin_over_train_max"]),
                     pct(g["fanout_over_train_max"]), g["pis_max"], g["depth_max"]])
    table(["pool", "circuits", "gates", "unseen-type gates %", "unseen types", "edges with unseen (reader, driver) pair %",
           "type TV vs train", "fan-in > train max %", "fan-out > train max %", "max PIs", "max depth"], rows)
    emit(f"Training maxima: {cov['train_max']}. V7 circuits beyond them (v7_large): {', '.join(cov['v7_large'])}.")
    emit()
    rows = []
    for n, r in cov["untrained"].items():
        c, p = r["input_proj_col_change"], r["phi_row_change"]
        rows.append([n, f"{c['NAND']:.2g}", f"{c['NOR']:.2g}", f"{c['XNOR']:.2g}", f"{c['AND']:.2g}", f"{c['OR']:.2g}",
                     f"{p['fwd:NAND']:.2g} / {p['bwd:NAND']:.2g}", f"{p['fwd:NOR']:.2g} / {p['bwd:NOR']:.2g}",
                     ", ".join(r["types_at_init"])])
    table(["checkpoint", "|ΔW| NAND column", "NOR", "XNOR", "AND", "OR", "|Δphi| NAND rows fwd / bwd", "NOR rows",
           "type columns exactly at their initial value"], rows)
    emit("Training examples by the gate type of the fault site:")
    emit()
    for data, v in cov["site_types"].items():
        emit(f"* {data}: {v['examples']} examples; " + ", ".join(f"{t} {n}" for t, n in sorted(v["site_type"].items())))
    emit()
    SUMMARY["coverage"] = dict(gap={p: {k: g[k] for k in ("unseen_type_share", "unseen_pair_share", "type_tv_distance")}
                                    for p, g in cov["gap"].items()},
                               untrained={n: r["types_at_init"] for n, r in cov["untrained"].items()})


def val_metrics(cid):
    return sel.metrics(VAL[cid], sel.large_members()) if cid in VAL else None


def section_suite():
    emit("## 3. The transfer-validation suite (V7)")
    emit()
    from src.synth7 import V7_FAMILY, V7_VARIANTS
    b = {}
    for rep in d7.BASE_FLOWS:
        x = load(R / "build_v7.json")
        if x:
            for r in x["rows"]:
                b[(r["circuit"], r["rep"])] = r
    rows = []
    for c in sorted(V7_FAMILY, key=lambda c: (V7_FAMILY[c], c)):
        cells = []
        for rep in d7.BASE_FLOWS:
            r = b.get((c, rep))
            cells.append("" if r is None else f"{r['structure']['nodes']} / {r['structure']['depth']} / {r['detected']}")
        r = b.get((c, "techmap"))
        rows.append([c, V7_FAMILY[c], "variant of " + V7_VARIANTS[c] if c in V7_VARIANTS else
                     ("composition variant" if c.startswith(("v7_randx", "v7_randw")) else ""),
                     "" if r is None else r["structure"]["pis"], *cells])
    table(["circuit", "family", "kind", "PIs", "techmap nodes / depth / faults", "aig", "gates"], rows)


def section_A():
    s1 = load(R / "selection.json")
    if not s1:
        return
    emit("## 4. Experiment A: the three CA checkpoints, selected on V7")
    emit()
    keys = ["M", "v7_aig", "v7_gates", "v7_all", "v7_large", "reflow", "old_val", "old_synval"]
    rows = []
    for cfg, t in s1["configs"].items():
        ms = [val_metrics(i) for i in t["ids"]]
        ts = [test_summary(TEST.get(i)) for i in t["ids"]]
        rows.append([cfg + (" **(selected)**" if cfg == s1["chosen"] else "")]
                    + [msd([m.get(k) for m in ms]) for k in keys]
                    + [msd([x and x[k] for x in ts]) for k in ("micro", "macro", "familiar", "hard")])
    table(["checkpoint", "M = V7 techmap", "V7 aig", "V7 gates", "V7 all", "V7 large", "reflow", "old val", "old synval",
           "held-out micro", "macro", "familiar", "held-out hard"], rows)
    emit(f"Selected: **{s1['chosen']}**. Per seed choice: {s1['per_seed_choice']}. Share of V7 bootstrap resamples "
         f"won: {json.dumps({k: round(v, 3) for k, v in s1['bootstrap_win_share'].items()})}.")
    emit()
    ids = {cfg: t["ids"] for cfg, t in s1["configs"].items()}
    if all(i in TEST for v in ids.values() for i in v):
        rows = []
        for a, b in (("CA10k@2500", "CA10k"), ("CA10k@2500", "CA5k"), ("CA10k", "CA5k")):
            A = [TEST[i] for i in ids[a]]
            B = [TEST[i] for i in ids[b]]
            Va = [VAL[i] for i in ids[a]]
            Vb = [VAL[i] for i in ids[b]]
            vk = [k for k in Va[0]["sets"] if k.startswith("v7:techmap:")]
            rows.append([f"{a} - {b}",
                         fmt_paired(paired([np.concatenate([bits(r, k) for k in vk]) for r in Va],
                                           [np.concatenate([bits(r, k) for k in vk]) for r in Vb])),
                         fmt_paired(paired([held_vec(r) for r in A], [held_vec(r) for r in B])),
                         fmt_paired(paired([bits(r, "test-fault") for r in A], [bits(r, "test-fault") for r in B])),
                         " ".join(f"{100 * (held_vec(x).mean() - held_vec(y).mean()):+.1f}" for x, y in zip(A, B)),
                         sum(np.mean([bits(x, f"test-circuit:{c}").mean() for x in A]) >
                             np.mean([bits(y, f"test-circuit:{c}").mean() for y in B]) for c in HELD)])
        table(["paired", "V7 techmap (validation)", "held-out (test)", "familiar (test)", "held-out per seed",
               "held-out circuits where the first is ahead (of 5)"], rows)
    SUMMARY["A"] = dict(chosen=s1["chosen"], per_seed_choice=s1["per_seed_choice"], wins=s1["bootstrap_win_share"])


def run_ids(stage, data, steps, which="", seeds=(0, 1, 2), point=None, encoder="topo"):
    out = []
    for s in seeds:
        stem = {"s6": f"s6/independent_care_sur0.1_1c_{steps}_s{s}_enc-{encoder}_data-{data}",
                "s65": f"s65/independent_care_sur0.1_1c_{steps}_s{s}_enc-{encoder}_data-{data}",
                "s7": f"s7/independent_care_sur0.1_1c_{steps}_s{s}_enc-{encoder}_data-{data}"}[stage]
        if point:
            stem += f"_at{point}"
        out.append(stem + which)
    return out


def group_rows(groups, val_keys=("M", "v7_aig", "v7_gates", "reflow", "old_val")):
    rows = []
    for name, ids in groups.items():
        have = [i for i in ids if i in VAL or i in TEST]
        if not have:
            continue
        ms = [val_metrics(i) for i in ids if i in VAL]
        ts = [test_summary(TEST.get(i)) for i in ids if i in TEST]
        rows.append([name, len(have)] + [msd([m.get(k) for m in ms]) for k in val_keys]
                    + [msd([x[k] for x in ts]) for k in ("micro", "macro", "familiar", "hard")])
    return rows


def train_cost(cid):
    """(steps, train minutes, ms/step) of the run behind a checkpoint id."""
    stage, stem = cid.split("/", 1)
    stem = re.sub(r"_at\d+(#cur)?$", "", stem.replace("#cur", ""))
    p = {"s6": ROOT / "results" / "stage6" / f"{stem}.json", "s65": ROOT / "results" / "stage6_5" / f"{stem}.json",
         "s7": R / "runs" / f"{stem}.json"}.get(stage)
    r = load(p) if p else None
    if not r:
        return None
    return r.get("steps_run"), r.get("train_minutes"), r.get("ms_per_step")


def section_B():
    emit("## 5. Experiment B: is it the NAND / NOR cells?")
    emit()
    G = {"CA (techmap data)": run_ids("s6", "syn", 5000), "vocab (half of generated examples native)":
         run_ids("s7", "vocab", 5000), "gatesmix (half of generated examples gates-flow)": run_ids("s7", "gatesmix", 5000)}
    rows = []
    pairs = [("techmap:test-circuit", "native:test-circuit", "held-out, techmap vs native (same faults)"),
             ("gates:test-circuit", "gatesdec:test-circuit", "held-out, gates vs gates-dec (same faults)"),
             ("mapped-techmap", "mapped-gates", "PI/PO faults, techmap vs gates"),
             ("mapped-gates", "mapped-gatesdec", "PI/PO faults, gates vs gates-dec"),
             ("mapped-techmap", "mapped-native", "PI/PO faults, techmap vs native")]
    for gname, ids in G.items():
        recs = [FLOWS[i] for i in ids if i in FLOWS]
        if not recs:
            continue
        for a, b, label in pairs:
            va = [np.concatenate([bits(r, f"{a}:{c}") for c in HELD]) for r in recs]
            vb = [np.concatenate([bits(r, f"{b}:{c}") for c in HELD]) for r in recs]
            rows.append([gname, label, msd([v.mean() for v in va]), msd([v.mean() for v in vb]),
                         fmt_paired(paired(vb, va))])
        va = [bits(r, "techmap:test-fault") for r in recs]
        vb = [bits(r, "native:test-fault") for r in recs]
        rows.append([gname, "familiar test faults, techmap vs native", msd([v.mean() for v in va]),
                     msd([v.mean() for v in vb]), fmt_paired(paired(vb, va))])
        own = [np.concatenate([bits(r, f"aig:test-circuit:{c}") for c in HELD]) for r in recs]
        rows.append([gname, "held-out, aig netlists (own faults)", "", msd([v.mean() for v in own]), ""])
    table(["model", "set", "first", "second", "second - first (paired)"], rows)
    # vocab / gatesmix against CA on the same sets
    rows = []
    base = [FLOWS[i] for i in G["CA (techmap data)"] if i in FLOWS]
    for gname in list(G)[1:]:
        recs = [FLOWS[i] for i in G[gname] if i in FLOWS]
        if not recs or not base:
            continue
        for setp, label in (("techmap:test-circuit", "held-out techmap"), ("native:test-circuit", "held-out native"),
                            ("gates:test-circuit", "held-out gates (own)"), ("gatesdec:test-circuit", "held-out gates-dec"),
                            ("mapped-gates", "PI/PO mapped, gates"), ("aig:test-circuit", "held-out aig (own)")):
            va = [np.concatenate([bits(r, f"{setp}:{c}") for c in HELD]) for r in recs]
            vb = [np.concatenate([bits(r, f"{setp}:{c}") for c in HELD]) for r in base]
            rows.append([f"{gname} - CA", label, fmt_paired(paired(va, vb))])
        va = [bits(r, "techmap:test-fault") for r in recs]
        vb = [bits(r, "techmap:test-fault") for r in base]
        rows.append([f"{gname} - CA", "familiar techmap", fmt_paired(paired(va, vb))])
    table(["paired", "set", "difference"], rows)
    # V7 by representation
    rows = []
    for gname, ids in G.items():
        vr = [VAL[i] for i in ids if i in VAL]
        fr = [FLOWS[i] for i in ids if i in FLOWS]
        if not vr:
            continue
        line = [gname]
        for rep, src in (("techmap", vr), ("native", fr), ("gates", vr), ("gatesdec", fr), ("aig", vr)):
            if not src:
                line.append("")
                continue
            line.append(msd([sel.family_metric(sel.v7_per_circuit(r, rep)) for r in src]))
        rows.append(line)
    table(["model", "V7 techmap", "V7 native (same faults)", "V7 gates", "V7 gates-dec (same faults)", "V7 aig"], rows)
    # per gate family of the fault site, gates held-out own faults
    rows = []
    for gname, ids in G.items():
        recs = [FLOWS[i] for i in ids if i in FLOWS]
        if not recs:
            continue
        sites = sum((SITE.get(f"flows|gates:test-circuit:{c}", []) for c in HELD), [])
        if not sites:
            continue
        v = np.mean([np.concatenate([bits(r, f"gates:test-circuit:{c}") for c in HELD]) for r in recs], 0)
        vd = np.mean([np.concatenate([bits(r, f"gatesdec:test-circuit:{c}") for c in HELD]) for r in recs], 0)
        for grp, f in (("site or reader is NAND/NOR/XNOR", lambda s: s["site"] in ("NAND", "NOR", "XNOR") or
                        s["reader"] in ("NAND", "NOR", "XNOR")),
                       ("neither", lambda s: not (s["site"] in ("NAND", "NOR", "XNOR") or
                                                  s["reader"] in ("NAND", "NOR", "XNOR")))):
            m = np.array([f(s) for s in sites])
            rows.append([gname, grp, int(m.sum()), pct(v[m].mean()), pct(vd[m].mean()), f"{100 * (vd[m].mean() - v[m].mean()):+.1f}"])
    table(["model", "gates held-out faults", "n", "on gates", "same faults on gates-dec", "gates-dec - gates"], rows)
    cov = load(R / "coverage.json")
    if cov:
        rows = []
        for c in HELD:
            cs = cov["circuits"]
            g = lambda r: cs.get(f"{c}@{r}", {})
            rows.append([c] + [f"{g(r).get('nodes', '')} / {g(r).get('depth', '')}" for r in
                               ("techmap", "native", "gates", "gatesdec", "aig")])
        table(["held-out circuit (nodes / depth)", "techmap", "native", "gates", "gates-dec", "aig"], rows)
    rows = []
    for gname, ids in G.items():
        c = [train_cost(i) for i in ids]
        c = [x for x in c if x]
        if c:
            rows.append([gname, c[0][0], msd([x[1] / 100 for x in c]).replace(" ± ", " ± ") + " (min/100)",
                         f"{np.mean([x[2] for x in c]):.0f}"])
    table(["model", "steps", "training minutes / 100 (mean ± sd)", "ms per step"], rows)


def section_C():
    emit("## 6. Experiment C: structural diversity against longer training")
    emit()
    longer = sorted({re.sub(r"_s\d_", "_sX_", i) for i in VAL if re.match(r"s7/.*_data-syn$", i) and "_timing" not in i})
    G = {"A: CA (techmap data, 5,000 steps)": run_ids("s6", "syn", 5000),
         "B: + X7 circuits, 5,000 steps": run_ids("s7", "x7", 5000)}
    for L in longer:
        steps = re.search(r"_1c_(\d+)_sX", L).group(1)
        G[f"C: CA data, {steps} steps (compute-matched to B)"] = [L.replace("_sX_", f"_s{s}_") for s in range(3)]
    G["D: + X7 circuits, 10,000 steps"] = run_ids("s7", "x7", 10000)
    G["CA data, 10,000 steps (Stage 6.5)"] = run_ids("s65", "syn", 10000)
    rows = group_rows(G)
    table(["condition", "checkpoints", "M = V7 techmap", "V7 aig", "V7 gates", "reflow", "old val",
           "held-out micro", "macro", "familiar", "held-out hard"], rows)
    rows = []
    for name, ids in G.items():
        c = [train_cost(i) for i in ids]
        c = [x for x in c if x]
        if c:
            rows.append([name, c[0][0], f"{np.mean([x[1] for x in c]):.0f} ± {np.std([x[1] for x in c]):.0f}",
                         f"{np.mean([x[2] for x in c]):.0f}", f"{c[0][0] * 64:,}"])
    table(["condition", "optimization steps", "training minutes", "ms per step", "examples drawn"], rows)
    rows = []
    names = list(G)
    for a, b in ((names[1], names[0]), *[(names[1], n) for n in names[2:]]):
        A = [TEST[i] for i in G[a] if i in TEST]
        B = [TEST[i] for i in G[b] if i in TEST]
        VA = [VAL[i] for i in G[a] if i in VAL]
        VB = [VAL[i] for i in G[b] if i in VAL]
        if not A or not B:
            continue
        k = min(len(A), len(B))
        vk = [x for x in VA[0]["sets"] if x.startswith("v7:techmap:")] if VA else []
        rows.append([f"{a.split(':')[0]} - {b.split(':')[0]}",
                     fmt_paired(paired([np.concatenate([bits(r, x) for x in vk]) for r in VA[:k]],
                                       [np.concatenate([bits(r, x) for x in vk]) for r in VB[:k]])) if vk and VB else "",
                     fmt_paired(paired([held_vec(r) for r in A[:k]], [held_vec(r) for r in B[:k]])),
                     fmt_paired(paired([bits(r, "test-fault") for r in A[:k]], [bits(r, "test-fault") for r in B[:k]]))])
    table(["paired", "V7 techmap", "held-out", "familiar"], rows)
    SUMMARY["C"] = {n: r for n, r in zip([r[0] for r in group_rows(G)], group_rows(G))}


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)

    def rank(a):                                  # average ranks for ties, vectorised
        o = a.argsort(kind="mergesort")
        r = np.empty(len(a))
        r[o] = np.arange(len(a))
        _, inv, cnt = np.unique(a, return_inverse=True, return_counts=True)
        return (np.bincount(inv, weights=r) / cnt)[inv]
    rx, ry = rank(x), rank(y)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def kendall(x, y):
    n, s, t = len(x), 0, 0
    for i in range(n):
        for j in range(i + 1, n):
            a, b = np.sign(x[i] - x[j]), np.sign(y[i] - y[j])
            if a and b:
                s += a * b
                t += 1
    return s / t if t else float("nan")


def section_D():
    emit("## 7. Experiment D: does validation predict held-out transfer?")
    emit()
    large = sel.large_members()
    common = [i for i in VAL if i in TEST]
    if len(common) < 5:
        emit("Not enough checkpoints with both validation and test scores yet.")
        emit()
        return
    keys = ["M", "v7_tm_micro", "v7_aig", "v7_gates", "v7_all", "v7_large", "reflow", "old_val", "old_synval"]
    met = {i: sel.metrics(VAL[i], large) for i in common}
    held = {i: test_summary(TEST[i])["micro"] for i in common}
    fam = {i: test_summary(TEST[i])["familiar"] for i in common}
    run_of = {i: VAL[i]["spec"]["stage"] + "/" + VAL[i]["spec"]["run"] for i in common}
    groups = {"all checkpoints": common,
              "CA architecture (eligible)": [i for i in common if sel.eligible(VAL[i]["spec"])],
              "earlier stages (not blind)": [i for i in common if not i.startswith("s7/")],
              "Stage 7-trained (blind)": [i for i in common if i.startswith("s7/")],
              "CA architecture, earlier stages": [i for i in common if sel.eligible(VAL[i]["spec"])
                                                  and not i.startswith("s7/")],
              "CA architecture, Stage 7-trained (blind)": [i for i in common if sel.eligible(VAL[i]["spec"])
                                                           and i.startswith("s7/")]}
    rng = np.random.default_rng(0)
    res = {}
    rows = []
    for gname, ids in groups.items():
        if len(ids) < 4:
            continue
        runs = sorted({run_of[i] for i in ids})
        by_run = {r: [i for i in ids if run_of[i] == r] for r in runs}
        line = [gname, len(ids), len(runs)]
        boots = {k: [] for k in keys}
        for _ in range(2000):
            pick = [i for r in rng.choice(runs, len(runs)) for i in by_run[r]]
            for k in keys:
                boots[k].append(spearman([met[i].get(k, np.nan) for i in pick], [held[i] for i in pick]))
        for k in keys:
            rho = spearman([met[i].get(k, np.nan) for i in ids], [held[i] for i in ids])
            b = np.array(boots[k])
            b = b[~np.isnan(b)]
            lo, hi = (np.percentile(b, 2.5), np.percentile(b, 97.5)) if len(b) else (np.nan, np.nan)
            res.setdefault(gname, {})[k] = dict(rho=rho, lo=lo, hi=hi)
            line.append(f"{rho:+.2f} [{lo:+.2f}, {hi:+.2f}]")
        for a, b in (("M", "old_val"), ("v7_all", "M"), ("v7_all", "old_val")):
            d = np.array(boots[a]) - np.array(boots[b])
            d = d[~np.isnan(d)]
            point = res[gname][a]["rho"] - res[gname][b]["rho"]
            res[gname][f"{a}_minus_{b}"] = dict(diff=point, lo=float(np.percentile(d, 2.5)),
                                                  hi=float(np.percentile(d, 97.5)))
            line.append(f"{point:+.2f} [{np.percentile(d, 2.5):+.2f}, {np.percentile(d, 97.5):+.2f}]")
        rows.append(line)
    table(["checkpoints", "n", "runs"] + [f"rho {k}" for k in keys]
          + ["rho(M) - rho(old val)", "rho(V7 all) - rho(M) (addendum)", "rho(V7 all) - rho(old val) (addendum)"], rows)
    # within-run agreement
    rows = []
    for gname in ("CA architecture (eligible)", "Stage 7-trained (blind)"):
        ids = groups[gname]
        by_run = {}
        for i in ids:
            by_run.setdefault(run_of[i], []).append(i)
        taus = {k: [] for k in ("M", "old_val", "v7_all", "reflow")}
        for r, its in by_run.items():
            if len(its) < 3:
                continue
            for k in taus:
                taus[k].append(kendall([met[i][k] for i in its], [held[i] for i in its]))
        if taus["M"]:
            rows.append([gname, len(taus["M"])] + [f"{np.nanmean(v):+.2f}" for v in taus.values()])
    table(["within-run (checkpoints of one run)", "runs", "Kendall tau M", "old val", "V7 all", "reflow"], rows)
    # selection regret within the CA architecture
    ids = groups["CA architecture (eligible)"]
    if ids:
        best = max(ids, key=lambda i: held[i])
        for k in ("M", "old_val", "v7_all"):
            pick = max(ids, key=lambda i: met[i].get(k, -1))
            emit(f"* selecting the single checkpoint with the best {k}: {pick} -> held-out {pct(held[pick])} "
                 f"(best possible {pct(held[best])}, {best})")
        emit()
    # familiar vs held-out
    emit(f"* rho(familiar test, held-out test) over all checkpoints: "
         f"{spearman([fam[i] for i in common], [held[i] for i in common]):+.2f}")
    emit()
    # per V7 family / per circuit predictiveness (exploratory)
    from src.synth7 import V7_FAMILY
    ca = groups["CA architecture (eligible)"]
    rows = []
    for f in sorted(set(V7_FAMILY.values())):
        cs = [c for c in V7_FAMILY if V7_FAMILY[c] == f]
        vals = [np.mean([bits(VAL[i], f"v7:techmap:{c}").mean() for c in cs]) for i in ca]
        rows.append([f, len(cs), f"{spearman(vals, [held[i] for i in ca]):+.2f}", msd(vals)])
    table(["V7 family (techmap)", "circuits", "rho with held-out (CA architecture, exploratory)", "detection"], rows)
    SUMMARY["D"] = res


def section_dup(best_ids):
    dup = load(R / "dup.json")
    if not dup:
        return
    emit("## 8. Fault-signature duplication")
    emit()
    tw = np.array([c == "1" for c in dup["test_twin_bits"]])
    emit(f"{dup['twins']} of {dup['n']} familiar test faults ({100 * dup['twins'] / dup['n']:.1f}%) have a training "
         f"fault of the same circuit with an identical detection signature ({dup['patterns']}). Per circuit: "
         + ", ".join(f"{c} {v['twin']}/{v['test']}" for c, v in dup["per_circuit"].items()))
    emit()
    rows = []
    for name, ids in best_ids.items():
        recs = [TEST[i] for i in ids if i in TEST]
        if not recs:
            continue
        f = [bits(r, "test-fault") for r in recs]
        rows.append([name, msd([x[tw].mean() for x in f]), msd([x[~tw].mean() for x in f]),
                     msd([x.mean() for x in f]), msd([held_vec(r).mean() for r in recs])])
    table(["model", "familiar, with a training twin", "familiar, no twin", "familiar, all", "unseen circuits (held-out)"], rows)


def section_eval(best_ids):
    emit("## 9. Evaluation protocol: the selected models on every category")
    emit()
    rows = []
    for name, ids in best_ids.items():
        tr = [TEST[i] for i in ids if i in TEST]
        vr = [VAL[i] for i in ids if i in VAL]
        fr = [FLOWS[i] for i in ids if i in FLOWS]
        if not tr:
            continue
        ts = [test_summary(r) for r in tr]
        line = [name, len(tr), msd([x["familiar"] for x in ts]),
                msd([sel.family_metric(sel.v7_per_circuit(r, "techmap")) for r in vr]),
                msd([x["similar"] for x in ts]), msd([x["larger"] for x in ts]), msd([x["micro"] for x in ts]),
                msd([x["macro"] for x in ts]), msd([x["hard"] for x in ts])]
        line += [msd([np.concatenate([bits(r, f"gates:test-circuit:{c}") for c in HELD]).mean() for r in fr]),
                 msd([np.concatenate([bits(r, f"aig:test-circuit:{c}") for c in HELD]).mean() for r in fr]),
                 msd([np.concatenate([bits(r, f"mapped-gates:{c}") for c in HELD]).mean() for r in fr])] if fr else ["", "", ""]
        rows.append(line)
    table(["model", "seeds", "familiar unseen faults", "V7 techmap (M)", "unseen similar size (c2670, c3540)",
           "unseen larger (c5315, c7552, c6288)", "held-out micro", "held-out macro", "held-out hard (p_rand < 1%)",
           "gates flow (own faults)", "aig flow (own faults)", "PI/PO mapped, gates"], rows)
    rows = []
    for name, ids in best_ids.items():
        tr = [TEST[i] for i in ids if i in TEST]
        if tr:
            rows.append([name] + [msd([bits(r, f"test-circuit:{c}").mean() for r in tr]) for c in HELD])
    table(["model"] + HELD, rows)
    # references
    rows = []
    for c in HELD:
        p = PRAND.get(f"test|test-circuit:{c}")
        rows.append([c, pct(np.mean(p)) if p else "n/a", ""])
    p = PRAND.get("test|test-fault")
    rows.append(["familiar test faults", pct(np.mean(p)) if p else "n/a", ""])
    table(["set", "one random vector (expected detection = mean p_rand)", ""], rows)
    pr = load(R / "podem_reference.json")
    if pr:
        rows = []
        for k, v in pr.items():
            if k.split("@")[0] in HELD + d7.ISCAS_TRAIN and k.endswith("@techmap"):
                att = v["detected"] + v["aborted"]
                rows.append([k, v["faults_used"], v["detected"], v["redundant"], v["aborted"],
                             pct(v["detected"] / max(1, att)), v["backtrack_limit"]])
        table(["circuit", "faults given to PODEM", "detected", "proved redundant", "aborted", "detected / (detected + aborted)",
               "backtrack limit"], rows)
        emit("Every evaluation set holds only faults PODEM detected, so PODEM's detection on them is 100% by "
             "construction. The aborted faults are outside every denominator, for every model alike.")
        emit()
    lat = load(R / "latency.json")
    if lat:
        rows = []
        for name, v in lat.items():
            if isinstance(v, dict) and "ms" in v:
                rows.append([name, v.get("params")] + [f"{v['ms'][c]['ms_one']:.1f} / {v['ms'][c]['ms_batched']:.1f}"
                                                       if c in v["ms"] else "" for c in HELD])
        table(["model (idle T4)", "params"] + [f"{c} ms one / batched" for c in HELD], rows)


def section_hard_circuits(best_ids):
    emit("## 10. What remains difficult on c7552 and c6288")
    emit()
    rows = []
    for name, ids in best_ids.items():
        tr = [TEST[i] for i in ids if i in TEST]
        if not tr:
            continue
        for c in ("c7552", "c6288"):
            info = SITE.get(f"test|test-circuit:{c}")
            pr = PRAND.get(f"test|test-circuit:{c}")
            if not info:
                continue
            v = np.mean([bits(r, f"test-circuit:{c}") for r in tr], 0)
            cd = np.array([x["cone_depth"] for x in info])
            ph = np.array([x["po_hops"] for x in info])
            p = np.array(pr)
            q = np.percentile(cd, [33, 67])
            never = []
            for r in tr:
                s = r["sets"][f"test-circuit:{c}"]
                if "act_bits" in s:
                    d = np.array([x == "1" for x in s["det_bits"]])
                    a = np.array([x == "1" for x in s["act_bits"]])
                    never.append(float((~a[~d]).mean()) if (~d).any() else float("nan"))
            rows.append([name, c, pct(v.mean()), pct(v[cd <= q[0]].mean()), pct(v[(cd > q[0]) & (cd <= q[1])].mean()),
                         pct(v[cd > q[1]].mean()), pct(v[ph <= np.median(ph)].mean()), pct(v[ph > np.median(ph)].mean()),
                         pct(v[p < HARD].mean()) if (p < HARD).any() else "n/a", pct(p.mean()), msd(never)])
    table(["model", "circuit", "detection", "cone depth: shallow third", "middle", "deep third",
           "PO hops <= median", "> median", "hard (p_rand < 1%)", "one random vector",
           "failures that never excite the fault"], rows)


def main():
    global VAL, TEST, FLOWS, PRAND, SITE
    VAL, TEST, FLOWS = records("val"), records("test"), records("flows")
    PRAND = load(R / "prand.json") or {}
    SITE = load(R / "siteinfo.json") or {}
    emit("# Stage 7 tables (generated by scripts/stage7_report.py)")
    emit()
    emit(f"Records: {len(VAL)} validation, {len(TEST)} test, {len(FLOWS)} cross-representation.")
    emit()
    section_baselines()
    section_coverage()
    section_suite()
    section_A()
    section_B()
    section_C()
    section_D()
    s2 = load(R / "selection_final.json")
    best = {"F (Stage 4.5)": [f"s45/independent_care_sur0.1_1c_5000_s{s}" for s in range(3)],
            "CA (Stage 6, 5k)": run_ids("s6", "syn", 5000), "CA 10k (Stage 6.5)": run_ids("s65", "syn", 10000),
            "CA 10k @2500": run_ids("s65", "syn", 10000, point=2500)}
    if s2:
        best[f"Stage 7 selected: {s2['chosen']}"] = s2["chosen_ids"]
        emit("## Phase 2 selection")
        emit()
        rows = sorted(s2["configs"].items(), key=lambda kv: -kv[1]["mean"]["M"])
        table(["configuration", "seeds", "M", "V7 all", "old val"],
              [[k, len(v["seeds"]), pct(v["mean"]["M"]), pct(v["mean"]["v7_all"]), pct(v["mean"]["old_val"])]
               for k, v in rows[:25]])
        emit(f"Selected: **{s2['chosen']}** ({', '.join(s2['chosen_ids'])}).")
        emit()
        SUMMARY["final"] = dict(chosen=s2["chosen"], ids=s2["chosen_ids"])
    section_dup(best)
    section_eval(best)
    section_hard_circuits(best)
    (R / "tables.md").write_text("\n".join(OUT) + "\n", encoding="utf-8")
    (R / "summary.json").write_text(json.dumps(SUMMARY, indent=1, default=float))
    print("REPORT7_DONE", len(OUT), "lines")


if __name__ == "__main__":
    main()
