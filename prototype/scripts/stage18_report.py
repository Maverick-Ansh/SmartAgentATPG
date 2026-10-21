"""Stage 18: every Stage 15-17 table from the per-fault records -> results/stage15_18/tables.md, summary.json

    python scripts/stage18_report.py

Joins, fault by fault on (flow, circuit, idx):
  techmap unseen   Stage 13 addendum A (M0), Stage 14 p1u (SC Sb Sbs SbsX) and p4x (SCX)
  gates unseen     Stage 14 g1 (SC SCX Sb Sbs), Stage 16 s16_frozen (SbsX on frozen-twin circuits)
  both             Stage 16 s16_s<k> (Sba Sbsa SbsaX with seed k's strict checkpoint; seed 0 also SC SCX)
  N17              n17_base (M0 SC SCX Sb Sbs SbsX), n17_s<k> (Sba Sbsa SbsaX)
A circuit the K_min rule does not adapt takes the frozen twin's record (Sba_strict <- Sb, Sbsa_strict <-
Sbs, SbsaX_strict <- SbsX) and 0 adaptation time.
"""

from __future__ import annotations

import glob
import gzip
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from stage15_common import OUT, esc_cap, screen_records, unseen_suite  # noqa: E402
from stage15_make_jobs import ESC, K_MIN  # noqa: E402

SOLVED = ("DETECTED", "PROVEN_UNTESTABLE")
SEEDS = (0, 1, 2)
ADA = ("Sba_strict", "Sbsa_strict", "SbsaX_strict")
TWIN = {"Sba_strict": "Sb", "Sbsa_strict": "Sbs", "SbsaX_strict": "SbsX"}
REF = {"Sba_strict": "SC", "Sbsa_strict": "SC", "SbsaX_strict": "SCX", "Sbs": "SC", "Sb": "SC", "SbsX": "SCX"}
N17 = ["n17_b15_1", "n17_b17", "n17_s35932", "n17_s38417"]
KEEP = ["circuit", "idx", "method", "status", "total_ms", "backtracks", "decisions", "implications", "memo_of"]


def mcnemar_p(a, b):
    from scipy.stats import binomtest
    return 1.0 if a + b == 0 else float(binomtest(a, a + b, 0.5).pvalue)


def read(dirpath, flow, rename=None, methods=None):
    rows = []
    files = sorted(glob.glob(str(dirpath / "*.jsonl")))
    have = {Path(f).name for f in files}
    files += [f for f in sorted(glob.glob(str(dirpath / "*.jsonl.gz"))) if Path(f).name[:-3] not in have]
    for fn in files:
        for line in (gzip.open(fn, "rt") if fn.endswith(".gz") else open(fn)):
            r = json.loads(line)
            if r.get("kind") != "fault" or r["method"] == "FAST":
                continue
            if r.get("flow", flow) != flow or (methods and r["method"] not in methods):
                continue
            d = {k: r.get(k) for k in KEEP}
            d["flow"] = flow
            d["method"] = (rename or {}).get(r["method"], r["method"])
            rows.append(d)
    df = pd.DataFrame(rows, columns=KEEP + ["flow"])
    return df.drop_duplicates(["flow", "circuit", "idx", "method"], keep="first")


def screens(circuits, flow, cap=0):
    esc, info = {}, {}
    for c in circuits:
        try:
            fr = screen_records(c, flow)
        except SystemExit:
            continue
        e = [i for i in sorted(fr) if fr[i]["status"] not in SOLVED]
        esc[c] = esc_cap(c, flow, e, cap)
        info[c] = dict(screened=len(fr), sampled_escalated=len(esc[c]), detected=sum(r["status"] == "DETECTED" for r in fr.values()),
                       untestable=sum(r["status"] == "PROVEN_UNTESTABLE" for r in fr.values()), escalated=len(e),
                       screen_s=sum(r["total_ms"] for r in fr.values()) / 1e3)
    return esc, info


def adapted_set(flow, info):
    if flow in ESC and not any(c.startswith("n17_") for c in info):
        return {c for c, n in ESC[flow].items() if n >= K_MIN}
    return {c for c, d in info.items() if d["escalated"] >= K_MIN and d["detected"] >= 500}


def matrix(df, esc, adapted):
    """status / time matrices over the escalated faults; frozen twins filled in for non-adapted circuits."""
    keys = pd.MultiIndex.from_tuples([(c, i) for c, e in esc.items() for i in e], names=["circuit", "idx"])
    st = df.pivot_table(index=["circuit", "idx"], columns="method", values="status", aggfunc="first").reindex(keys)
    tm = df.pivot_table(index=["circuit", "idx"], columns="method", values="total_ms", aggfunc="first").reindex(keys)
    circ = keys.get_level_values(0)
    for k in SEEDS:
        for m in ADA:
            col, twin = f"{m}@{k}", TWIN[m]
            if col not in st:
                st[col], tm[col] = np.nan, np.nan
            fz = ~circ.isin(list(adapted))
            if twin in st:
                st.loc[fz, col] = st.loc[fz, twin]
                tm.loc[fz, col] = tm.loc[fz, twin]
    for m in ADA:
        cols = [f"{m}@{k}" for k in SEEDS]
        if all(c in st for c in cols):
            det = sum((st[c] == "DETECTED").astype(int) for c in cols)
            st[f"{m}@maj"] = np.where(det >= 2, "DETECTED", "ABORTED")
            st.loc[st[cols].isna().any(axis=1), f"{m}@maj"] = np.nan
    return st, tm


def pair(st, a, b):
    w = st[[a, b]].dropna()
    da, db = w[a] == "DETECTED", w[b] == "DETECTED"
    g, l = int((da & ~db).sum()), int((~da & db).sum())
    return dict(a_only=g, b_only=l, p=mcnemar_p(g, l), n=len(w), a_det=int(da.sum()), b_det=int(db.sum()))


def circuit_level(st, a, b, n_boot=10000, seed=0):
    from scipy.stats import wilcoxon, binomtest
    w = st[[a, b]].dropna()
    d = ((w[a] == "DETECTED").astype(int) - (w[b] == "DETECTED").astype(int)).groupby(level=0).sum()
    nz = d[d != 0]
    pos, neg = int((nz > 0).sum()), int((nz < 0).sum())
    sign_p = float(binomtest(pos, pos + neg, 0.5).pvalue) if pos + neg else 1.0
    wil_p = float(wilcoxon(nz.values).pvalue) if len(nz) >= 2 else 1.0
    rng = random.Random(seed)
    cs = list(d.index)
    vals = d.to_dict()
    boots = [sum(vals[rng.choice(cs)] for _ in cs) for _ in range(n_boot)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return dict(circuits_pos=pos, circuits_neg=neg, circuits_zero=int((d == 0).sum()), sign_p=sign_p,
                wilcoxon_p=wil_p, boot_lo=float(lo), boot_hi=float(hi),
                boot_frac_pos=float(np.mean(np.array(boots) > 0)), per_circuit={k: int(v) for k, v in nz.items()})


def coverage_block(lines, st, info, label, summary, key):
    """whole-set coverage = screen DETECTED + escalated detected; on a capped sample (Stage 17) each
    circuit's detection rate on the sample is scaled to its full escalated count."""
    tot = sum(d["screened"] for d in info.values())
    base = sum(d["detected"] for d in info.values())
    cols = [m for m in ("M0", "SC", "SCX", "Sb", "Sbs", "SbsX") if m in st]
    cols += [f"{m}@{k}" for m in ADA for k in SEEDS if f"{m}@{k}" in st]
    circ = st.index.get_level_values(0)
    row, out = [], {}
    for col in cols:
        est = 0.0
        for c, d in info.items():
            sub = st.loc[circ == c, col]
            if d["escalated"] and len(sub):
                est += (sub == "DETECTED").mean() * d["escalated"]
        out[col] = 100.0 * (base + est) / tot
        row.append(f"{col} {out[col]:.3f}")
    lines += [f"{label} coverage % of {tot:,} screened faults (screen detected {base:,}): " + ", ".join(row), ""]
    summary.setdefault(key, {})["coverage"] = out


def fp(p):
    return f"{p:.2g}"


def adapt_times(tag, flow, circuits):
    out = {}
    for k in SEEDS:
        tot = 0.0
        for c in circuits:
            fn = OUT / "adapt" / tag / f"{c}_{flow}_strict_s{k}.json"
            if fn.exists():
                j = json.loads(fn.read_text())
                tot += (j["adapt_prep_ms"] + j["adapt_train_ms"] + j["adapt_eval_ms"]) / 1e3
            else:
                tot = float("nan")
        out[k] = tot
    return out


def seed_block(lines, st, label, summary, key):
    lines += [f"### {label}: detected escalated faults per seed", "",
              "| method | seed 0 | seed 1 | seed 2 | mean +- std | [min, max] | majority vote |", "|---|---|---|---|---|---|---|"]
    res = summary.setdefault(key, {})
    for m in ("SC", "SCX", "Sb", "Sbs"):
        if m in st:
            n = int((st[m] == "DETECTED").sum())
            lines.append(f"| {m} | {n} | {n} | {n} | {n} (seed-independent) | | |")
    for m in ADA:
        cols = [f"{m}@{k}" for k in SEEDS]
        if not all(c in st for c in cols):
            continue
        v = [int((st[c] == "DETECTED").sum()) for c in cols]
        mj = int((st[f"{m}@maj"] == "DETECTED").sum())
        lines.append(f"| {m} | {v[0]} | {v[1]} | {v[2]} | {np.mean(v):.1f} +- {np.std(v, ddof=1):.1f} | "
                     f"[{min(v)}, {max(v)}] | {mj} |")
        res[m] = dict(per_seed=v, mean=float(np.mean(v)), std=float(np.std(v, ddof=1)), majority=mj)
    lines += ["", f"### {label}: paired tests (A-only / B-only, exact McNemar p)", "",
              "| A vs B | seed 0 | seed 1 | seed 2 | majority vote | circuits +/-/0 | sign p | Wilcoxon p | "
              "cluster bootstrap 95% CI (P>0) | verdict |", "|---|---|---|---|---|---|---|---|---|---|"]
    for m in ADA + ("Sbs",):
        b = REF[m]
        if b not in st:
            continue
        if m == "Sbs":
            if m not in st:
                continue
            r = pair(st, m, b)
            cl = circuit_level(st, m, b)
            lines.append(f"| Sbs vs {b} (frozen) | {r['a_only']} / {r['b_only']}, p={fp(r['p'])} | | | | "
                         f"{cl['circuits_pos']}/{cl['circuits_neg']}/{cl['circuits_zero']} | {fp(cl['sign_p'])} | "
                         f"{fp(cl['wilcoxon_p'])} | [{cl['boot_lo']:.0f}, {cl['boot_hi']:.0f}] ({cl['boot_frac_pos']:.2f}) | |")
            res[f"{m}_vs_{b}"] = dict(r, circuit=cl)
            continue
        per = [pair(st, f"{m}@{k}", b) for k in SEEDS if f"{m}@{k}" in st]
        if len(per) < 3:
            continue
        mj = pair(st, f"{m}@maj", b)
        cl = circuit_level(st, f"{m}@maj", b)
        wins = sum(r["a_only"] > r["b_only"] and r["p"] < 0.05 for r in per)
        verdict = "stable" if wins == 3 else "mostly stable" if wins == 2 else "not stable"
        cells = " | ".join(f"{r['a_only']} / {r['b_only']}, p={fp(r['p'])}" for r in per)
        lines.append(f"| {m} vs {b} | {cells} | {mj['a_only']} / {mj['b_only']}, p={fp(mj['p'])} | "
                     f"{cl['circuits_pos']}/{cl['circuits_neg']}/{cl['circuits_zero']} | {fp(cl['sign_p'])} | "
                     f"{fp(cl['wilcoxon_p'])} | [{cl['boot_lo']:.0f}, {cl['boot_hi']:.0f}] ({cl['boot_frac_pos']:.2f}) | "
                     f"{verdict} |")
        res[f"{m}_vs_{b}"] = dict(per_seed=per, majority=mj, circuit=cl, verdict=verdict)
    lines.append("")


def runtime_block(lines, st, tm, info, adapted, tag, flow, label, summary, key):
    screen = sum(d["screen_s"] for d in info.values())
    t_ad = adapt_times(tag, flow, sorted(adapted))
    sc = tm["SC"].sum() / 1e3 if "SC" in tm else float("nan")
    lines += [f"### {label}: runtime (s; single-thread CPU per process; screen = M0@10 over all {sum(d['screened'] for d in info.values()):,} screened faults = {screen:.0f} s)", "",
              "| method | seed | search + inference | adaptation | end to end | x SC end to end | x SC (Stage 14 convention: screen + search, adaptation added) |",
              "|---|---|---|---|---|---|---|"]
    rows = {}
    for m in ("SC", "SCX"):
        if m in tm:
            s = tm[m].sum() / 1e3
            lines.append(f"| {m} | | {s:.0f} | 0 | {screen + s:.0f} | {(screen + s) / (screen + sc):.2f} | |")
    for m in ADA:
        for k in SEEDS:
            col = f"{m}@{k}"
            if col not in tm:
                continue
            s = tm[col].sum() / 1e3
            a = t_ad[k]
            e2e = screen + s + a
            rows[col] = dict(search=s, adapt=a, e2e=e2e, ratio=e2e / (screen + sc))
            lines.append(f"| {m} | {k} | {s:.0f} | {a:.0f} | {e2e:.0f} | {e2e / (screen + sc):.2f} | "
                         f"{(screen + s + a) / (screen + sc):.2f} |")
    lines.append("")
    summary.setdefault(key, {})["runtime"] = dict(screen_s=screen, sc_search_s=sc, adapt_s=t_ad, rows=rows)


def main():
    lines = ["# Stages 15-18 tables (generated by scripts/stage18_report.py)", ""]
    summary = {}
    abl = OUT / "ablation.md"
    if abl.exists():
        lines += ["## Stage 15 ablation", ""] + abl.read_text().splitlines()[2:] + [""]
    s13, s14 = ROOT / "results" / "stage13" / "runs", ROOT / "results" / "stage14" / "runs"
    unseen = unseen_suite()
    for flow in ("techmap", "gates"):
        esc, info = screens(unseen, flow)
        esc = {c: e for c, e in esc.items() if e}
        adapted = adapted_set(flow, info)
        if flow == "techmap":
            base = pd.concat([read(s13 / "u_iscas", flow, methods={"M0"}), read(s13 / "u_r8", flow, methods={"M0"}),
                              read(s14 / "p1u", flow, methods={"SC", "Sb", "Sbs", "SbsX"}),
                              read(s14 / "p4x", flow, methods={"SCX"})])
        else:
            base = pd.concat([read(s14 / "g1", flow, methods={"SC", "SCX", "Sb", "Sbs"}),
                              read(OUT / "runs" / "s16_frozen", flow, methods={"SbsX"})])
        parts = [base]
        for k in SEEDS:
            d = read(OUT / "runs" / f"s16_s{k}", flow,
                     rename={"Sba": f"Sba_strict@{k}", "Sbsa": f"Sbsa_strict@{k}", "SbsaX": f"SbsaX_strict@{k}",
                             "SC": "SC@s16", "SCX": "SCX@s16"})
            parts.append(d)
        df = pd.concat(parts)
        if not len(df):
            continue
        st, tm = matrix(df, esc, adapted)
        lines += [f"## Stage 16: {flow}, unseen suite ({sum(d['screened'] for d in info.values()):,} faults, "
                  f"{sum(len(e) for e in esc.values()):,} escalated; adapted: {len(adapted)} circuits)", ""]
        # reproduction of the reused classical records inside the seed-0 pass
        rep = {}
        for m in ("SC", "SCX"):
            if f"{m}@s16" in st and m in st:
                w = st[[m, f"{m}@s16"]].dropna()
                rep[m] = dict(n=len(w), status_mismatch=int((w[m] != w[f"{m}@s16"]).sum()))
        lines += [f"Reproduction of reused baselines in the seed-0 pass: {json.dumps(rep)}", ""]
        summary[f"s16_{flow}_repro"] = rep
        seed_block(lines, st, f"Stage 16 {flow}", summary, f"s16_{flow}")
        coverage_block(lines, st, info, f"Stage 16 {flow}", summary, f"s16_{flow}")
        if "SC@s16" in tm:     # same-pass timing: the seed-0 pass's own SC / SCX
            tm2 = tm.copy()
            # adapted circuits: the seed-0 pass's own SC / SCX; frozen-twin circuits: Stage 14's pass, the
            # same pass their twin records come from
            tm2["SC"] = tm["SC@s16"].fillna(tm["SC"])
            if "SCX@s16" in tm:
                tm2["SCX"] = tm["SCX@s16"].fillna(tm["SCX"])
            runtime_block(lines, st, tm2, info, adapted, "s16", flow, f"Stage 16 {flow}", summary, f"s16_{flow}")
        st.to_pickle(OUT / f"st_s16_{flow}.pkl")
    # pooled Stage 16
    sts = [pd.read_pickle(p) for p in sorted(OUT.glob("st_s16_*.pkl"))]
    if len(sts) == 2:
        both = pd.concat([s.assign(flow=f).set_index("flow", append=True) for s, f in zip(sts, ("gates", "techmap"))])
        both.index = pd.MultiIndex.from_tuples([(f"{f}:{c}", i) for c, i, f in both.index], names=["circuit", "idx"])
        lines += ["## Stage 16 pooled (techmap + gates)", ""]
        seed_block(lines, both, "Stage 16 pooled", summary, "s16_pooled")
    # Stage 17
    n17parts, n17info, n17esc = [], {}, {}
    for flow in ("techmap", "gates"):
        esc, info = screens(N17, flow, cap=400)
        if not esc:
            continue
        adapted = adapted_set(flow, info)
        parts = [read(OUT / "runs" / "n17cap_base", flow), read(OUT / "runs" / "n17cap_base2", flow)]
        for k in SEEDS:
            parts.append(read(OUT / "runs" / f"n17cap_s{k}", flow, rename={
                "Sba": f"Sba_strict@{k}", "Sbsa": f"Sbsa_strict@{k}", "SbsaX": f"SbsaX_strict@{k}"}))
        df = pd.concat(parts)
        if not len(df):
            continue
        st, tm = matrix(df, esc, adapted)
        lines += [f"## Stage 17: {flow}, new designs", "", "| design | faults | screened | screen detected | untestable | "
                  "escalated | adapted | M0 | SC | SCX | Sb | Sbs | SbsX | Sba_strict (s0/s1/s2) | Sbsa_strict | SbsaX_strict |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for c in N17:
            if c not in info:
                continue
            d = info[c]
            sub = st.loc[st.index.get_level_values(0) == c]

            def n(col):
                return int((sub[col] == "DETECTED").sum()) if col in sub else "-"

            def seeds3(m):
                return "/".join(str(n(f"{m}@{k}")) for k in SEEDS)
            lines.append(f"| {c} | | {d['screened']:,} | {d['detected']:,} | {d['untestable']} | {d['escalated']} | "
                         f"{'yes' if c in adapted else 'no (twin)'} | {n('M0')} | {n('SC')} | {n('SCX')} | {n('Sb')} | "
                         f"{n('Sbs')} | {n('SbsX')} | {seeds3('Sba_strict')} | {seeds3('Sbsa_strict')} | "
                         f"{seeds3('SbsaX_strict')} |")
        lines.append("")
        seed_block(lines, st, f"Stage 17 {flow}", summary, f"s17_{flow}")
        coverage_block(lines, st, info, f"Stage 17 {flow}", summary, f"s17_{flow}")
        runtime_block(lines, st, tm, info, adapted, "n17", flow, f"Stage 17 {flow}", summary, f"s17_{flow}")
        n17parts.append((flow, st))
        n17info[flow] = info
    if len(n17parts) == 2:
        both = pd.concat([s.assign(flow=f).set_index("flow", append=True) for f, s in n17parts])
        both.index = pd.MultiIndex.from_tuples([(f"{f}:{c}", i) for c, i, f in both.index], names=["circuit", "idx"])
        lines += ["## Stage 17 pooled (registered N1-N3: 4 designs x 2 flows)", ""]
        seed_block(lines, both, "Stage 17 pooled", summary, "s17_pooled")
        res = summary["s17_pooled"]
        ver = {}
        for h, key in (("N1", "Sbsa_strict_vs_SC"), ("N2", "SbsaX_strict_vs_SCX")):
            r = res.get(key)
            if r:
                ok = r["majority"]["p"] < 0.0167 and all(x["a_only"] > x["b_only"] for x in r["per_seed"])
                ver[h] = "CONFIRMED" if ok else "NOT CONFIRMED"
        r = res.get("Sbs_vs_SC")
        if r:
            ver["N3"] = "CONFIRMED" if r["p"] < 0.0167 and r["a_only"] > r["b_only"] else "NOT CONFIRMED"
        summary["s17_verdicts"] = ver
        lines += [f"Registered verdicts (Bonferroni alpha 0.0167): {json.dumps(ver)}", ""]
    # audit: contradictions and unresolved anywhere in Stage 15-17 records
    allr = []
    for d in sorted((OUT / "runs").glob("*")):
        for flow in ("techmap", "gates"):
            allr.append(read(d, flow))
    if allr:
        a = pd.concat(allr)
        g = a.groupby(["flow", "circuit", "idx"]).status.agg(lambda s: set(s))
        contra = int(sum(("DETECTED" in s and "PROVEN_UNTESTABLE" in s) for s in g))
        lines += [f"Audit: {len(a):,} Stage 15-17 method records; UNRESOLVED {int((a.status == 'UNRESOLVED').sum())}; "
                  f"DETECTED-vs-PROVEN_UNTESTABLE contradictions {contra}; memo-shared searches "
                  f"{int(a.memo_of.notna().sum()):,}.", ""]
        summary["audit"] = dict(records=len(a), unresolved=int((a.status == "UNRESOLVED").sum()), contradictions=contra)
    (OUT / "tables.md").write_text("\n".join(lines) + "\n")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
