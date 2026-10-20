"""Stage 14 tables: every comparison from the per-fault JSONL. -> results/stage14/tables.md + summary.json

    python scripts/stage14_report.py

Pairing: Stage 14 reruns methods on Stage 13's escalated faults with Stage 13's `idx`, so a
(circuit, idx) row joins Stage 13's M0 / SC / Sb / S records with Stage 14's. Where Stage 14
re-ran a Stage 13 method (Sb, SC), the outcomes must agree; mismatches are counted and shown.
Whole-circuit coverage = faults the M0@10 screen detected (identical for every selective
method) + escalated faults the method detected, over every fault of the circuit.
"""

from __future__ import annotations

import glob
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from stage13_report import load as load13, mcnemar_p  # noqa: E402

OUT = ROOT / "results" / "stage14"
DEV = ["c432", "c1355", "c1908", "c6288", "c7552"]
MODEL_TRAIN = {"c432", "c1355", "c1908"}
SOLVED = ("DETECTED", "PROVEN_UNTESTABLE")
SUFFIX = {"p3s": "_strict", "g3s": "_strict"}          # tag -> method-name suffix (the strict-adaptation ablation)


def load14(tags, across_tags=True):
    """across_tags: one record per (circuit, idx, method), the first tag's; else one per tag."""
    rows = []
    for t in tags:
        d = OUT / "runs" / t
        raw = sorted(glob.glob(str(d / "*.jsonl")))
        have = {Path(f).name for f in raw}
        for fn in raw + [f for f in sorted(glob.glob(str(d / "*.jsonl.gz"))) if Path(f).name[:-3] not in have]:
            for line in (gzip.open(fn, "rt") if fn.endswith(".gz") else open(fn)):
                r = json.loads(line)
                if r["kind"] == "fault":
                    r["tag"] = t
                    if r["method"] != "FAST":
                        r["method"] = r["method"] + SUFFIX.get(t, "")
                    rows.append(r)
    df = pd.DataFrame(rows)
    if len(df):
        df = df.drop_duplicates(["circuit", "idx", "method"] + ([] if across_tags else ["tag"]), keep="first")
    return df


def frame13(tags):
    df, _ = load13(tags)
    df = df.drop_duplicates(["circuit", "idx", "method"], keep="first")
    fix = df.method.isin(["S", "Sb"]) & (df.get("escalated") == False) & (df.get("forward_passes", 0) > 0)  # noqa: E712
    df.loc[fix, ["prep_ms", "neural_ms"]] = 0.0
    df.loc[fix, "total_ms"] = df.loc[fix, ["presearch_ms", "podem_ms", "verify_ms"]].sum(axis=1)
    return df


def pair(st, a, b, keys=None):
    w = st if keys is None else st.loc[st.index.isin(keys)]
    w = w[[a, b]].dropna()
    da, db = w[a] == "DETECTED", w[b] == "DETECTED"
    g, l = int((da & ~db).sum()), int((~da & db).sum())
    return dict(a_only=g, b_only=l, p=mcnemar_p(g, l), n=len(w))


def fmt_p(p):
    return f"{p:.2g}"


def md(df, floatfmt="{:.2f}"):
    cols = list(df.columns)
    out = ["| " + " | ".join([str(df.index.name or "")] + [str(c) for c in cols]) + " |",
           "|" + "---|" * (len(cols) + 1)]
    for i, row in df.iterrows():
        cells = [str(i)]
        for c in cols:
            v = row[c]
            cells.append(floatfmt.format(v) if isinstance(v, (float, np.floating)) and not pd.isna(v) else str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def repro(s13, s14, methods):
    """Stage 14 reruns of Stage 13 methods: (status, backtracks, decisions) must agree."""
    out = {}
    for m in methods:
        a = s13[s13.method == m].set_index(["circuit", "idx"])
        b = s14[s14.method == m].set_index(["circuit", "idx"])
        j = a[["status", "backtracks", "decisions"]].join(b[["status", "backtracks", "decisions"]],
                                                          rsuffix="_14", how="inner")
        if len(j):
            out[m] = dict(n=len(j), status_mismatch=int((j.status != j.status_14).sum()),
                          search_mismatch=int(((j.backtracks != j.backtracks_14) |
                                               (j.decisions != j.decisions_14)).sum()))
    return out


def contradictions(*frames):
    st = pd.concat([f[["circuit", "idx", "status"]] for f in frames if len(f)])
    g = st.groupby(["circuit", "idx"]).status.agg(lambda s: {"DETECTED", "PROVEN_UNTESTABLE"} <= set(s))
    unresolved = int((st.status == "UNRESOLVED").sum())
    return int(g.sum()), unresolved


def flow_section(flow, tags, lines, summary):
    """Addendum B: the confirmation on another netlist flow (own screen, own adaptation)."""
    rows = []
    for fn in sorted(glob.glob(str(OUT / "screen" / flow / "*.jsonl*"))):
        for line in (gzip.open(fn, "rt") if fn.endswith(".gz") else open(fn)):
            r = json.loads(line)
            if r["kind"] == "fault":
                rows.append(r)
    if not rows:
        return
    fast = pd.DataFrame(rows).drop_duplicates(["circuit", "idx"]).set_index(["circuit", "idx"])
    esc = fast.index[~fast.status.isin(SOLVED)]
    lines += [f"## Addendum B: confirmation on the {flow} flow (registered C1, C2)", "",
              f"{fast.index.get_level_values(0).nunique()} circuits, {len(fast)} faults screened, "
              f"{int((fast.status == 'DETECTED').sum())} detected by the screen, "
              f"{int((fast.status == 'PROVEN_UNTESTABLE').sum())} proven untestable, {len(esc)} escalated.", ""]
    s14 = load14([t for t in tags if (OUT / "runs" / t).exists()])
    if not len(s14):
        return
    s14 = s14[s14.set_index(["circuit", "idx"]).index.isin(esc)]
    st = s14[s14.method != "FAST"].pivot_table(index=["circuit", "idx"], columns="method",
                                               values="status", aggfunc="first")
    st = st.reindex(esc)
    adapt, adapt_s = {}, {}
    for fn in sorted(glob.glob(str(OUT / "adapt" / f"*_{flow}.json"))):
        j = json.loads(Path(fn).read_text())
        if not j.get("strict"):
            adapt[j["circuit"]] = j
        else:
            adapt_s[j["circuit"]] = j
    if "Sbsa" in st and "SC" in st:
        use = pd.Series([adapt[c]["gate"]["use_neural"] if c in adapt else None
                         for c in st.index.get_level_values(0)], index=st.index)
        st["Sbsa_gated"] = np.where(use == True, st["Sbsa"], np.where(use == False, st["SC"], None))  # noqa: E712
    det_scr, n_all = int((fast.status == "DETECTED").sum()), len(fast)
    cov = []
    for m in ["SC", "SCX", "Sb", "Sbs", "Sba", "Sbsa", "Sbsa_gated", "SbsaX", "Sba_strict", "Sbsa_strict"]:
        if m in st:
            k = st[m].notna()
            d = int((st.loc[k, m] == "DETECTED").sum())
            cov.append(dict(method=m, escalated_with_record=int(k.sum()), detected=d,
                            coverage_pct=100 * (det_scr + d) / n_all if k.sum() == len(st) else float("nan")))
    lines += [md(pd.DataFrame(cov).set_index("method"), "{:.3f}"), ""]
    summary[f"{flow}_coverage"] = cov
    ci = st.index.get_level_values(0)
    for label, keys in [(f"All {flow}-flow escalated faults", None),
                        ("ISCAS-85 held-out", st.index[ci.str.startswith("c")]),
                        ("R8", st.index[ci.str.startswith("r8_")])]:
        pr = []
        for tagc, a, b in [("C1", "Sba", "SC"), ("C2", "SbsaX", "SCX"), ("C3", "Sba_strict", "SC"),
                           ("", "Sbsa_strict", "SC"), ("", "Sba", "Sb"), ("", "Sbs", "Sb"),
                           ("", "Sbsa", "SC"), ("", "Sbs", "SC"), ("", "Sbsa_gated", "SC"), ("", "SbsaX", "SC"),
                           ("", "SCX", "SC"), ("", "Sba", "Sbsa")]:
            if a in st and b in st:
                p = pair(st, a, b, keys)
                verdict = ""
                if tagc and keys is None:
                    # addendum C: Bonferroni over the three confirmatory tests
                    verdict = "CONFIRMED" if (p["a_only"] > p["b_only"] and p["p"] < 0.05 / 3) else "NOT CONFIRMED"
                pr.append(dict(comparison=f"{tagc + ' ' if tagc else ''}{a} vs {b}", verdict=verdict, **p))
        t = pd.DataFrame(pr)
        if len(t):
            summary[f"{flow} pairs: {label}"] = pr
            t["p"] = t.p.map(fmt_p)
            lines += [f"### {label}", "", md(t.set_index("comparison")), ""]
    rows = []
    for c in sorted(set(ci)):
        k = st.index[ci == c]
        row = dict(circuit=c, escalated=len(k))
        for a, b in [("Sba", "SC"), ("SbsaX", "SCX"), ("Sba", "Sb"), ("Sbs", "Sb")]:
            if a in st and b in st:
                p = pair(st, a, b, k)
                row[f"{a} vs {b}"] = f"{p['a_only']} / {p['b_only']}"
        if c in adapt:
            row["val det1 Z->ada"] = f"{adapt[c]['gate']['pre_det1']:.2f}->{adapt[c]['gate']['ada_det1']:.2f}"
        rows.append(row)
    lines += ["### Per circuit (A-only / B-only)", "", md(pd.DataFrame(rows).set_index("circuit")), ""]
    q = []
    for m in ("Sb", "Sba"):
        r = s14[s14.method == m]
        if len(r):
            q.append(dict(model=m, n=len(r), one_shot=float(r.shot_detected.mean()),
                          presearch_33=float(r.presearch_detected.mean()),
                          detected=float((r.status == "DETECTED").mean())))
    if q:
        lines += ["### Model quality on the escalated faults (Sb = Z, Sba = adapted)", "",
                  md(pd.DataFrame(q).set_index("model"), "{:.3f}"), ""]
    screen_s = float(fast.total_ms.sum()) / 1e3
    ad_s = sum(j["adapt_data_ms"] + j["adapt_train_ms"] + j["adapt_eval_ms"] + j["adapt_gate_ms"]
               for j in adapt.values()) / 1e3
    ad_ss = sum(j["adapt_data_ms"] + j["adapt_train_ms"] + j["adapt_eval_ms"] + j["adapt_gate_ms"]
                for j in adapt_s.values()) / 1e3
    per_tag = load14([t for t in tags if (OUT / "runs" / t).exists()], across_tags=False)
    per_tag = per_tag[(per_tag.method != "FAST") & per_tag.set_index(["circuit", "idx"]).index.isin(esc)]
    rt = []
    for t in sorted(per_tag.tag.unique()):
        src = per_tag[per_tag.tag == t]
        sc = src[src.method == "SC"].total_ms.sum() / 1e3 if (src.method == "SC").any() else float("nan")
        for m in sorted(src.method.unique()):
            esc_s = float(src[src.method == m].total_ms.sum()) / 1e3
            ac = (ad_ss if m.endswith("_strict") else ad_s) if m.startswith(("Sba", "Sbsa")) else 0.0
            rt.append(dict(row=f"{t}: {m}", escalated_s=esc_s, search_inference_s=screen_s + esc_s,
                           ratio_vs_SC=(screen_s + esc_s) / (screen_s + sc), adaptation_s=ac,
                           e2e_ratio_vs_SC=(screen_s + esc_s + ac) / (screen_s + sc)))
    if rt:
        lines += [f"### Runtime (s): screen over all {n_all} faults = {screen_s:.0f} s (this pass), "
                  f"adaptation total = {ad_s:.0f} s", "", md(pd.DataFrame(rt).set_index("row"), "{:.2f}"), ""]
        summary[f"{flow}_runtime"] = rt
    if adapt:
        at = pd.DataFrame([dict(circuit=c, escalated=j["escalated"], train=j["train"], step=j["selected_step"],
                                val_det1_Z=j["gate"]["pre_det1"], val_det1_ada=j["gate"]["ada_det1"],
                                adapt_s=(j["adapt_data_ms"] + j["adapt_train_ms"] + j["adapt_eval_ms"]
                                         + j["adapt_gate_ms"]) / 1e3, md5=j["ckpt_md5"][:8])
                           for c, j in sorted(adapt.items())]).set_index("circuit")
        lines += ["### Adaptation per circuit", "", md(at, "{:.2f}"), ""]
    c_n, unres = contradictions(s14)
    lines += [f"Correctness ({flow}): DETECTED-vs-PROVEN_UNTESTABLE contradictions {c_n}; UNRESOLVED {unres}.", ""]
    summary[f"{flow}_contradictions"], summary[f"{flow}_unresolved"] = c_n, unres


def main():
    lines = ["# Stage 14 tables (generated by scripts/stage14_report.py)", ""]
    summary = {}

    # ---------------- Phase 1, dev set ----------------
    s13d = frame13(["dev3"])
    s13d = s13d[s13d.circuit.isin(DEV)]
    esc_d = s13d[(s13d.method == "Sb") & (s13d.escalated == True)].set_index(["circuit", "idx"]).index  # noqa: E712
    s14d = load14(["p1dev"])
    if len(s14d):
        st13 = s13d[s13d.method.isin(["M0", "SC", "Sb", "S"])].pivot_table(
            index=["circuit", "idx"], columns="method", values="status", aggfunc="first")
        st14 = s14d[s14d.method != "FAST"].pivot_table(index=["circuit", "idx"], columns="method",
                                                       values="status", aggfunc="first").add_suffix("@14")
        st = st13.loc[st13.index.isin(esc_d)].join(st14, how="inner")
        rp = repro(s13d, s14d, ["Sb"])
        summary["dev_repro"] = rp
        lines += ["## Phase 1: dev escalated faults (Stage 13 dev3 fault lists, M0@10 left open)", "",
                  f"Escalated dev faults: {len(esc_d)}; with Stage 14 records: {len(st)}.",
                  f"Stage 14 rerun of Sb vs Stage 13 dev3: {rp}", ""]
        rows = []
        n_all = len(s13d[s13d.method == "Sb"])
        det_scr = n_all - len(esc_d) - int((s13d[(s13d.method == "Sb") & (s13d.escalated == False)].status  # noqa: E712
                                           != "DETECTED").sum())
        for m in ["M0", "SC", "Sb", "Sb@14", "Sb_a@14", "Sbs_r@14", "Sbs_a@14"]:
            if m not in st:
                continue
            d = int((st[m] == "DETECTED").sum())
            rows.append(dict(method=m, detected_escalated=d, of=len(st), coverage_all_dev=100 * (det_scr + d) / n_all))
        t = pd.DataFrame(rows).set_index("method")
        lines += [md(t, "{:.2f}"), ""]
        pr = []
        for a, b, keys, lab in [("Sbs_r@14", "Sb", None, "all dev"), ("Sbs_a@14", "Sb", None, "all dev"),
                                ("Sbs_a@14", "Sbs_r@14", None, "all dev"), ("Sb_a@14", "Sb", None, "all dev"),
                                ("Sbs_r@14", "SC", None, "all dev"), ("Sbs_a@14", "SC", None, "all dev")]:
            if a in st and b in st:
                pr.append(dict(comparison=f"{a} vs {b}", set=lab, **pair(st, a, b)))
                for fam, cs in (("model-training", MODEL_TRAIN), ("unseen (c6288, c7552)", {"c6288", "c7552"})):
                    k = st.index[st.index.get_level_values(0).isin(cs)]
                    pr.append(dict(comparison=f"{a} vs {b}", set=fam, **pair(st, a, b, k)))
        if pr:
            t = pd.DataFrame(pr)
            t["p"] = t.p.map(fmt_p)
            lines += [md(t.set_index("comparison")), ""]
        summary["dev"] = pr

    # ---------------- unseen circuits ----------------
    s13u = frame13(["u_iscas", "u_r8"])
    fast = s13u[s13u.method == "FAST"].set_index(["circuit", "idx"])
    esc_u = fast.index[~fast.status.isin(SOLVED)]
    tags = [t for t in ("p1u", "p3u", "p3s", "p4x") if (OUT / "runs" / t).exists()]
    s14u = load14(tags)
    if len(s14u):
        st13 = s13u[s13u.method.isin(["M0", "SC", "Sb", "S"])].pivot_table(
            index=["circuit", "idx"], columns="method", values="status", aggfunc="first")
        st14 = s14u[s14u.method != "FAST"].pivot_table(index=["circuit", "idx"], columns="method",
                                                       values="status", aggfunc="first").add_suffix("@14")
        st = st13.loc[st13.index.isin(esc_u)].join(st14, how="left")
        rp = repro(s13u, s14u, ["Sb", "SC"])
        summary["unseen_repro"] = rp
        adapt = {}
        for fn in sorted(glob.glob(str(OUT / "adapt" / "*.json"))):
            j = json.loads(Path(fn).read_text())
            if not Path(fn).stem.startswith("pilot") and j.get("flow", "techmap") == "techmap":
                adapt[Path(fn).stem] = j
        # gated: per circuit, adapted SmartPODEM iff its adapt_val 33-lane rate >= SC's random 33 lanes
        if "Sbsa@14" in st and "SC" in st:
            use = {c: adapt[c]["gate"]["use_neural"] for c in adapt if not c.endswith("_strict")}
            circ = st.index.get_level_values(0)
            g_ok = pd.Series([use.get(c) for c in circ], index=st.index)
            st["Sbsa_gated"] = np.where(g_ok == True, st["Sbsa@14"], np.where(g_ok == False, st["SC"], None))  # noqa: E712
            summary["gate"] = use
        lines += ["## Unseen circuits (addendum A fault lists: every fault, M0@10 screen)", "",
                  f"Escalated faults: {len(esc_u)}; Stage 14 tags: {tags}.",
                  f"Stage 14 reruns vs Stage 13 (status / search mismatches): {rp}", ""]
        methods = [m for m in ["M0", "SC", "Sb", "S", "SC@14", "SCX@14", "Sbs@14", "SbsX@14", "Sba@14", "Sbsa@14",
                               "Sbsa_gated", "SbsaX@14", "Sbsa_strict@14", "Sba_strict@14"] if m in st]
        n_all = len(fast)
        det_scr = int((fast.status == "DETECTED").sum())
        cov = []
        for m in methods:
            k = st[m].notna()
            d = int((st.loc[k, m] == "DETECTED").sum())
            cov.append(dict(method=m, escalated_with_record=int(k.sum()), detected=d,
                            coverage_pct=100 * (det_scr + d) / n_all if k.sum() == len(st) else float("nan")))
        lines += [md(pd.DataFrame(cov).set_index("method"), "{:.3f}"), ""]
        summary["unseen_coverage"] = cov

        def block(label, keys):
            pr = []
            for a in ["Sbs@14", "SbsX@14", "Sba@14", "Sbsa@14", "Sbsa_gated", "SbsaX@14", "Sbsa_strict@14",
                      "Sba_strict@14"]:
                for b in ["SC", "Sb", "M0"]:
                    if a in st and b in st:
                        pr.append(dict(comparison=f"{a} vs {b}", **pair(st, a, b, keys)))
            for a, b in [("Sba@14", "Sbsa@14"), ("Sbsa@14", "Sbs@14"), ("Sbs@14", "Sb"),
                         ("SbsX@14", "SCX@14"), ("SbsaX@14", "SCX@14"), ("SCX@14", "SC"), ("SbsaX@14", "SbsX@14")]:
                if a in st and b in st:
                    pr.append(dict(comparison=f"{a} vs {b}", **pair(st, a, b, keys)))
            t = pd.DataFrame(pr)
            if len(t):
                t["p"] = t.p.map(fmt_p)
                return [f"### {label}", "", md(t.set_index("comparison")), ""], pr
            return [], pr
        ci = st.index.get_level_values(0)
        for label, keys in [("All unseen escalated faults", None),
                            ("ISCAS-85 held-out", st.index[ci.str.startswith("c")]),
                            ("R8", st.index[ci.str.startswith("r8_")]),
                            ("Unseen without c6288 / c7552 (the dev-set circuits)",
                             st.index[~ci.isin(["c6288", "c7552"])])]:
            ls, pr = block(label, keys)
            lines += ls
            summary[f"pairs: {label}"] = pr

        # site-disjoint escalated faults: the wire never appears in the adaptation train sample
        dis = []
        for c, j in adapt.items():
            if c.endswith("_strict"):
                continue
            dis += [(c, i) for i, s in zip(j["esc_idx"], j["esc_site_in_train"]) if not s]
        if dis:
            keys = pd.MultiIndex.from_tuples(dis)
            ls, pr = block(f"Site-disjoint escalated faults ({len(dis)}: no adaptation-train fault on the same wire)", keys)
            lines += ls
            summary["pairs: site-disjoint"] = pr

        # per circuit
        rows = []
        for c in sorted(set(ci)):
            k = st.index[ci == c]
            row = dict(circuit=c, escalated=len(k))
            for a, b in [("Sbs@14", "SC"), ("Sba@14", "SC"), ("Sbsa@14", "SC"), ("Sbsa@14", "Sb"), ("Sba@14", "Sb")]:
                if a in st and b in st:
                    p = pair(st, a, b, k)
                    row[f"{a[:-3]} vs {b}"] = f"{p['a_only']} / {p['b_only']}"
            if c in adapt:
                gt = adapt[c]["gate"]
                row["gate"] = "neural" if gt["use_neural"] else "SC"
                row["val det1 Z->ada"] = f"{gt['pre_det1']:.2f}->{gt['ada_det1']:.2f}"
            rows.append(row)
        lines += ["### Per circuit (A-only / B-only)", "", md(pd.DataFrame(rows).set_index("circuit")), ""]

        # model quality on the escalated faults: pretrained (Sb records) vs adapted (Sba records)
        q = []
        for m, lab in [("Sb", "Z (Stage 13 Sb records)"), ("Sba", "adapted (Stage 14 Sba records)"),
                       ("Sbs", "Z (Stage 14 Sbs records)"), ("Sbsa", "adapted (Stage 14 Sbsa records)")]:
            src = s13u if m == "Sb" else s14u
            r = src[(src.method == m)]
            r = r[r.set_index(["circuit", "idx"]).index.isin(esc_u)]
            if len(r):
                q.append(dict(model=lab, n=len(r), one_shot=float(r.shot_detected.mean()),
                              presearch_33=float(r.presearch_detected.mean()),
                              detected=float((r.status == "DETECTED").mean())))
        if q:
            lines += ["### Model quality on the escalated faults (rates)", "",
                      md(pd.DataFrame(q).set_index("model"), "{:.3f}"), ""]
            summary["quality"] = q

        # runtime, per pass (methods of one tag ran in the same processes, order rotated per fault):
        # whole circuits = Stage 13's measured screen over every fault (common) + escalated part
        # (+ adaptation for the adapted methods). Ratios are against SC of the SAME pass.
        rt = []
        screen_s = float(fast.total_ms.sum()) / 1e3
        ad_s = sum(j["adapt_data_ms"] + j["adapt_train_ms"] + j["adapt_eval_ms"] + j["adapt_gate_ms"]
                   for c, j in adapt.items() if not c.endswith("_strict")) / 1e3
        ad_ss = sum(j["adapt_data_ms"] + j["adapt_train_ms"] + j["adapt_eval_ms"] + j["adapt_gate_ms"]
                    for c, j in adapt.items() if c.endswith("_strict")) / 1e3
        per_tag = load14(tags, across_tags=False)
        passes = [("stage13", s13u[s13u.method.isin(["M0", "SC", "Sb", "S"])])] +                  [(t, per_tag[(per_tag.tag == t) & (per_tag.method != "FAST")]) for t in tags]
        for t, src in passes:
            src = src[src.set_index(["circuit", "idx"]).index.isin(esc_u)]
            sc = src[src.method == "SC"].total_ms.sum() / 1e3 if (src.method == "SC").any() else float("nan")
            for m in sorted(src.method.unique()):
                r = src[src.method == m]
                esc_s = float(r.total_ms.sum()) / 1e3
                adapt_cost = (ad_ss if m.endswith("_strict") else ad_s) if m.startswith(("Sba", "Sbsa")) else 0.0
                rt.append(dict(row=f"{t}: {m}", n=len(r), escalated_s=esc_s, search_inference_s=screen_s + esc_s,
                               ratio_vs_SC=(screen_s + esc_s) / (screen_s + sc), adaptation_s=adapt_cost,
                               end_to_end_s=screen_s + esc_s + adapt_cost,
                               e2e_ratio_vs_SC=(screen_s + esc_s + adapt_cost) / (screen_s + sc),
                               ms_per_fault_e2e=1e3 * (screen_s + esc_s + adapt_cost) / n_all))
        if rt:
            lines += [f"### Runtime (s). Screen = Stage 13's measured M0@10 over all {n_all} faults = {screen_s:.0f} s, "
                      f"common to every method; adaptation total = {ad_s:.0f} s", "",
                      md(pd.DataFrame(rt).set_index("row"), "{:.2f}"), ""]
            summary["runtime"] = rt
        if adapt:
            at = pd.DataFrame([dict(circuit=c, escalated=j["escalated"], train=j["train"], val=j["val"],
                                    data_s=j["adapt_data_ms"] / 1e3, train_s=j["adapt_train_ms"] / 1e3,
                                    eval_s=j["adapt_eval_ms"] / 1e3, gate_s=j["adapt_gate_ms"] / 1e3,
                                    step=j["selected_step"], val_det1_Z=j["gate"]["pre_det1"],
                                    val_det1_ada=j["gate"]["ada_det1"], val33_ada=j["gate"]["ada_det33"],
                                    val33_rand=j["gate"]["rand_det33"], md5=j["ckpt_md5"][:8])
                               for c, j in sorted(adapt.items())]).set_index("circuit")
            lines += ["### Adaptation per circuit", "", md(at, "{:.2f}"), ""]
        c_n, unres = contradictions(s13u[s13u.idx.notna()], s14u)
        lines += [f"Correctness: faults with DETECTED and PROVEN_UNTESTABLE across methods: {c_n}; "
                  f"UNRESOLVED records: {unres}.", ""]
        summary["contradictions"], summary["unresolved"] = c_n, unres

    flow_section("gates", ["g1", "g3", "g3s"], lines, summary)
    (OUT / "tables.md").write_text("\n".join(lines) + "\n")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
