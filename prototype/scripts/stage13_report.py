"""Stage 13 tables from the per-fault JSONL (results/stage13/runs/<tag>/*.jsonl).

    python scripts/stage13_report.py --tag main            # -> results/stage13/tables_main.md, summary_main.json

Every table uses the full fault set of each circuit (no filtering) and every method on the
same faults; a fault missing for some method is reported, not dropped silently.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
ORDER = ["M0", "M1", "R1", "SC", "M2", "M2b", "M2t", "M12", "M2r", "M3", "M3b", "R", "S", "Sb", "RSb"]
CIRCS = ["c432", "c1355", "c1908", "c6288", "c7552"]
NAMES = {"M0": "PODEM (level backtrace)", "M1": "SCOAP PODEM", "M2": "neural polarity",
         "M2b": "neural polarity + backtrace", "M2t": "neural backtrace only",
         "M12": "SCOAP + neural polarity",
         "M2r": "random-p polarity + backtrace (control)", "M3": "neural shot+flips -> M2",
         "R": "random 33 vectors -> M0 (control)", "S": "M0@10 -> M3 (selective)",
         "M3b": "neural shot+flips -> M2b", "Sb": "M0@10 -> neural shot+flips -> M2b",
         "R1": "random 33 vectors -> M1", "SC": "M0@10 -> random 33 -> M1 (classical selective)"}


def run_files(tag):
    """A pass's per-fault files: <c>_s<i>of<n>.jsonl as the bench writes them, or the
    committed .jsonl.gz copy when the raw file is absent."""
    d = ROOT / "results" / "stage13" / "runs" / tag
    raw = sorted(glob.glob(str(d / "*.jsonl")))
    have = {Path(f).name for f in raw}
    gz = [f for f in sorted(glob.glob(str(d / "*.jsonl.gz"))) if Path(f).name[:-3] not in have]
    return raw + gz


def load(tags):
    """Records of several passes over the same faults; on a duplicate (circuit, fault,
    method) the FIRST tag's record wins."""
    import gzip
    rows, heads = [], []
    for t in tags:
        for fn in run_files(t):
            for line in (gzip.open(fn, "rt") if fn.endswith(".gz") else open(fn)):
                r = json.loads(line)
                r["tag"] = t
                (heads if r["kind"] == "header" else rows).append(r)
    return pd.DataFrame(rows), heads


def mcnemar_p(b, c):
    """Exact two-sided McNemar (binomial on the discordant pairs)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def pct(x, q):
    return float(np.percentile(x, q)) if len(x) else float("nan")


def md_table(df: pd.DataFrame, floatfmt="{:.1f}") -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join([df.index.name or ""] + cols) + " |",
           "|" + "---|" * (len(cols) + 1)]
    for idx, row in df.iterrows():
        cells = []
        for v in row:
            if isinstance(v, float):
                cells.append("" if math.isnan(v) else floatfmt.format(v))
            else:
                cells.append(str(v))
        out.append("| " + " | ".join([str(idx)] + cells) + " |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", nargs="+", default=["main"])
    ap.add_argument("--circuits", nargs="*", default=None)
    ap.add_argument("--name", default=None, help="output suffix (default: tags joined by +)")
    a = ap.parse_args()
    name = a.name or "+".join(a.tag)
    df, heads = load(a.tag)
    if df.empty:
        raise SystemExit("no records")
    if a.circuits:
        df = df[df.circuit.isin(a.circuits)]
        heads = [h for h in heads if h["circuit"] in a.circuits]
    df = df.drop_duplicates(["circuit", "idx", "method"], keep="first")
    # Accounting fix (bench before commit "Stage 13: Sb accounting"): Sb records that never
    # escalated were charged the fault's forward pass. They never ran it, and total_ms is a
    # plain sum, so zeroing the two terms and re-summing is exact.
    fix = df.method.isin(["S", "Sb"]) & (df.get("escalated") == False) & (df.get("forward_passes", 0) > 0)  # noqa: E712
    n_fix = int(fix.sum())
    df.loc[fix, ["prep_ms", "neural_ms"]] = 0.0
    df.loc[fix, "forward_passes"] = 0
    df.loc[fix, "total_ms"] = df.loc[fix, ["presearch_ms", "podem_ms", "verify_ms"]].sum(axis=1)
    screen = df[df.method == "FAST"]
    df = df[df.method != "FAST"]
    if len(screen):      # escalated-only passes: the M0@10 screen, then methods on the rest
        esc = screen[~screen.status.isin(["DETECTED", "PROVEN_UNTESTABLE"])]
        print(f"screen: {len(screen)} faults, {len(esc)} unresolved by M0@10 -> methods run on those only",
              file=sys.stderr)
    methods = [m for m in ORDER if m in set(df.method)]
    circs = [c for c in CIRCS if c in set(df.circuit)] + sorted(set(df.circuit) - set(CIRCS))
    lines = [f"# Stage 13 tables ({name})", "",
             f"Runtime is comparable only WITHIN one pass (tag): passes ran under different CPU load.",
             f"Accounting fix applied to {n_fix} non-escalated selective records (inference cost zeroed).", ""]
    summary = dict(tags=a.tag, methods=methods, circuits=circs)

    # completeness: every (circuit, idx) must have every method
    piv = df.pivot_table(index=["circuit", "idx"], columns="method", values="status", aggfunc="first")
    complete = piv.dropna()
    missing = len(piv) - len(complete)
    lines += [f"Faults with every method recorded: {len(complete)} (incomplete: {missing}).", ""]
    summary["faults_complete"], summary["faults_incomplete"] = len(complete), missing
    keys = set(complete.index)
    df = df[[k in keys for k in zip(df.circuit, df.idx)]]

    # correctness: contradictions between methods on the same fault
    st = complete
    contra = int(((st == "DETECTED").any(axis=1) & (st == "PROVEN_UNTESTABLE").any(axis=1)).sum())
    unres = int((df.status == "UNRESOLVED").sum())
    lines += [f"Contradictions (one method DETECTED, another PROVEN_UNTESTABLE on the same fault): **{contra}**.",
              f"UNRESOLVED records (verify failure / backtrace error): **{unres}**.", ""]
    summary["contradictions"], summary["unresolved"] = contra, unres

    hdr = {h["circuit"]: h for h in heads}
    lines += ["## Setup", "", "| circuit | nodes | PIs | faults | budget | tau | flip budget | device | ckpt md5 | graph prep ms | neural prep ms |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in circs:
        hs = [h for h in heads if h["circuit"] == c and h["tag"] == a.tag[0]] or              [h for h in heads if h["circuit"] == c]
        h = hs[0]
        lines.append(f"| {c} | {h['nodes']} | {h['pis']} | {h['faults']} | {h['limit']} | {h['tau']} | "
                     f"{h['flip_budget']} | {h['device']} | {(h['ckpt_md5'] or '')[:8]} | "
                     f"{np.mean([x['prep_graph_ms'] for x in hs]):.0f} | {np.mean([x['prep_neural_ms'] for x in hs]):.0f} |")
    lines.append("")

    m0 = df[df.method == "M0"].set_index(["circuit", "idx"])
    hard_keys = set(m0.index[(m0.status == "ABORTED") | (m0.backtracks > 10)])
    ab_keys = set(m0.index[m0.status == "ABORTED"])

    def coverage_block(sub: pd.DataFrame, title: str, key: str):
        rows = []
        for m in methods:
            s = sub[sub.method == m]
            rows.append(dict(method=m, n=len(s), det=int((s.status == "DETECTED").sum()),
                             untestable=int((s.status == "PROVEN_UNTESTABLE").sum()),
                             aborted=int((s.status == "ABORTED").sum()),
                             unresolved=int((s.status == "UNRESOLVED").sum()),
                             cov=100 * (s.status == "DETECTED").mean() if len(s) else float("nan")))
        t = pd.DataFrame(rows).set_index("method")
        summary.setdefault("coverage", {})[key] = t.reset_index().to_dict("records")
        return [f"### {title}", "", md_table(t, "{:.2f}"), ""]

    lines += ["## 1. Coverage at the fixed budget (all faults, nothing excluded)", ""]
    lines += coverage_block(df, "All circuits pooled", "all")
    for c in circs:
        lines += coverage_block(df[df.circuit == c], c, c)

    # 2. M0-aborted faults solved; 8. regressions
    lines += ["## 2. Versus M0, fault by fault (paired, same faults)", "",
              "gain = M0 not DETECTED -> method DETECTED; loss = M0 DETECTED -> method not DETECTED; "
              "p = exact McNemar on gain vs loss.", ""]
    rows = []
    for m in methods:
        if m == "M0":
            continue
        s = df[df.method == m].set_index(["circuit", "idx"]).loc[m0.index]
        d0 = m0.status == "DETECTED"
        d1 = s.status == "DETECTED"
        gain, loss = int((~d0 & d1).sum()), int((d0 & ~d1).sum())
        both = d0 & d1
        fewer_bt = int((s.backtracks[both] < m0.backtracks[both]).sum())
        more_bt = int((s.backtracks[both] > m0.backtracks[both]).sum())
        fewer_im = int((s.implications[both] < m0.implications[both]).sum())
        more_im = int((s.implications[both] > m0.implications[both]).sum())
        faster = int((s.total_ms[both] < m0.total_ms[both]).sum())
        slower = int((s.total_ms[both] > m0.total_ms[both]).sum())
        solved_ab = int((d1 & (m0.status == "ABORTED")).sum())
        rows.append(dict(method=m, gain=gain, loss=loss, p=mcnemar_p(gain, loss), solved_M0_aborted=solved_ab,
                         of_M0_aborted=int((m0.status == "ABORTED").sum()), both_det=int(both.sum()),
                         fewer_bt=fewer_bt, more_bt=more_bt, fewer_impl=fewer_im, more_impl=more_im,
                         faster=faster, slower=slower))
    t = pd.DataFrame(rows).set_index("method")
    summary["paired_vs_M0"] = t.reset_index().to_dict("records")
    lines += [md_table(t, "{:.2g}"), ""]
    lines += ["Per circuit: M0-aborted faults the method DETECTS (of M0-aborted) / regressions (M0 detected, method not)", ""]
    rows = []
    for c in circs:
        mc = m0.loc[c]
        r = dict(circuit=c, M0_aborted=int((mc.status == "ABORTED").sum()))
        for m in methods:
            if m == "M0":
                continue
            s = df[(df.method == m) & (df.circuit == c)].set_index("idx").loc[mc.index]
            r[m] = f"{int(((mc.status == 'ABORTED') & (s.status == 'DETECTED')).sum())} / " \
                   f"{int(((mc.status == 'DETECTED') & (s.status != 'DETECTED')).sum())}"
        rows.append(r)
    lines += [md_table(pd.DataFrame(rows).set_index("circuit")), ""]

    # 4-6. effort and runtime
    def effort(sub, title, key):
        rows = []
        for m in methods:
            s = sub[sub.method == m]
            rows.append(dict(method=m, n=len(s), bt_mean=s.backtracks.mean(), bt_med=s.backtracks.median(),
                             bt_p95=pct(s.backtracks, 95), impl_mean=s.implications.mean(),
                             impl_med=s.implications.median(), impl_p95=pct(s.implications, 95),
                             gate_evals_mean=s.gate_evals.mean(),
                             ms_med=s.total_ms.median(), ms_p95=pct(s.total_ms, 95), ms_mean=s.total_ms.mean(),
                             total_s=s.total_ms.sum() / 1e3, neural_s=s.neural_ms.sum() / 1e3,
                             presearch_s=s.presearch_ms.sum() / 1e3, podem_s=s.podem_ms.sum() / 1e3,
                             fwd=int(s.forward_passes.sum()), sim_calls=int(s.sim_calls.sum())))
        t = pd.DataFrame(rows).set_index("method")
        summary.setdefault("effort", {})[key] = t.reset_index().to_dict("records")
        return [f"### {title}", "", md_table(t), ""]

    lines += ["## 3. Search effort and end-to-end runtime (per fault; budget-aborted runs included)", "",
              "total_ms = prep (fault columns) + neural forward + pre-search simulation + PODEM + verification; "
              "circuit-level prep (graph, SCOAP, tensors, model warm-up) is in the Setup table and NOT in these sums.", ""]
    lines += effort(df, "All circuits pooled", "all")
    for c in circs:
        lines += effort(df[df.circuit == c], c, c)
    hard = df[[k in hard_keys for k in zip(df.circuit, df.idx)]]
    lines += ["## 4. Difficult faults: M0 aborted or needed > 10 backtracks", ""]
    lines += coverage_block(hard, f"Hard faults pooled ({len(hard_keys)} faults)", "hard")
    lines += effort(hard, "Hard faults pooled: effort", "hard")
    easy = df[[k not in hard_keys for k in zip(df.circuit, df.idx)]]
    lines += effort(easy, f"Easy faults pooled (M0 detected with <= 10 backtracks or proved)", "easy")

    # leakage view: the model was trained on some of these faults
    lines += ["## 5. By the model's training split (leakage view)", "",
              "train/val/test = Stage 4 site split of the model's training circuits (c432, c1355, c1908); "
              "none = fault PODEM never solved at build time, so never a training target; heldout = c6288 / c7552.", ""]
    rows = []
    for sp in ["train", "val", "test", "none", "heldout"]:
        s = df[df["split"] == sp]
        if s.empty:
            continue
        r = dict(split=sp, n=int((s.method == "M0").sum()))
        for m in methods:
            x = s[s.method == m]
            r[m] = 100 * (x.status == "DETECTED").mean()
        rows.append(r)
    t = pd.DataFrame(rows).set_index("split")
    summary["by_split"] = t.reset_index().to_dict("records")
    lines += ["Coverage % by split", "", md_table(t, "{:.2f}"), ""]
    rows = []
    for sp in ["train", "val", "test", "none", "heldout"]:
        s = df[df["split"] == sp]
        if s.empty:
            continue
        r = dict(split=sp)
        for m in methods:
            r[m] = s[s.method == m].backtracks.mean()
        rows.append(r)
    lines += ["Mean backtracks by split", "", md_table(pd.DataFrame(rows).set_index("split")), ""]

    # M3 / R / S pre-search and escalation
    rows = []
    for m in ("M3", "M3b", "R", "R1", "S", "Sb", "SC", "RSb"):
        s = df[df.method == m]
        if s.empty:
            continue
        pre = s[s.presearch_detected.notna()]
        rows.append(dict(method=m, n=len(s), presearch_ran=len(pre),
                         shot_hits=int((pre.shot_detected == True).sum()),  # noqa: E712
                         presearch_hits=int((pre.presearch_detected == True).sum()),  # noqa: E712
                         escalated=int((s.escalated == True).sum()) if "escalated" in s else 0))  # noqa: E712
    if rows:
        t = pd.DataFrame(rows).set_index("method")
        summary["presearch"] = t.reset_index().to_dict("records")
        lines += ["## 6. Pre-search (M3 / R) and escalation (S)", "", md_table(t), ""]

    # guidance statistics
    rows = []
    for m in ("M2", "M2b", "M2t", "M12", "M2r", "M3", "M3b", "Sb"):
        s = df[(df.method == m) & (df.decisions > 0)]
        if s.empty:
            continue
        rows.append(dict(method=m, decisions=int(s.decisions.sum()), overrides=int(s.overrides.sum()),
                         deadzone=int(s.deadzone.sum()),
                         override_pct=100 * s.overrides.sum() / max(1, s.decisions.sum()),
                         deadzone_pct=100 * s.deadzone.sum() / max(1, s.decisions.sum())))
    if rows:
        lines += ["## 7. Guidance statistics (decisions where the preference changed PODEM's value)", "",
                  md_table(pd.DataFrame(rows).set_index("method")), ""]

    out = ROOT / "results" / "stage13"
    (out / f"tables_{name}.md").write_text("\n".join(lines), encoding="utf-8")
    (out / f"summary_{name}.json").write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
