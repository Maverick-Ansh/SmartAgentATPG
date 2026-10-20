"""Stage 13: the registered hypotheses (results/stage13/protocol.md) and the paired
comparisons the report quotes, from the per-fault JSONL. -> results/stage13/hypotheses.md

    python scripts/stage13_hypotheses.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from stage13_report import load, mcnemar_p  # noqa: E402

UNSEEN = {"c2670", "c3540", "c5315", "c6288", "c7552"}


def frame(tags):
    df, _ = load(tags)
    df = df.drop_duplicates(["circuit", "idx", "method"], keep="first")
    fix = df.method.isin(["S", "Sb"]) & (df.escalated == False) & (df.forward_passes > 0)  # noqa: E712
    df.loc[fix, ["prep_ms", "neural_ms"]] = 0.0
    df.loc[fix, "total_ms"] = df.loc[fix, ["presearch_ms", "podem_ms", "verify_ms"]].sum(axis=1)
    return df


def pair(st, a, b, circuits=None):
    w = st if circuits is None else st[st.index.get_level_values(0).isin(circuits)]
    da, db = w[a] == "DETECTED", w[b] == "DETECTED"
    g, l = int((da & ~db).sum()), int((~da & db).sum())
    return g, l, mcnemar_p(g, l), len(w)


def main():
    out = ["# Stage 13: registered hypotheses and paired comparisons", ""]
    conf = frame(["conf"])
    st = conf.pivot_table(index=["circuit", "idx"], columns="method", values="status", aggfunc="first")
    tot = conf.groupby("method").total_ms.sum() / 1e3
    out += ["## Registered (confirmation circuits c499, c880, c2670, c3540, c5315; tag `conf`)", "",
            "| hypothesis | measurement | verdict |", "|---|---|---|"]
    g, l, p, n = pair(st, "Sb", "M0")
    out.append(f"| H1 Sb detects more than M0 | Sb-only {g}, M0-only {l}, McNemar p = {p:.2g}, n = {n} | "
               f"{'CONFIRMED' if g > l and p < 0.05 else 'NOT SHOWN'} |")
    g, l, p, n = pair(st, "Sb", "SC")
    out.append(f"| H2 Sb detects more than SC (classical twin) | Sb-only {g}, SC-only {l}, p = {p:.2g} | "
               f"{'CONFIRMED' if g > l and p < 0.05 else 'NOT SHOWN'} |")
    r = tot["Sb"] / tot["M0"]
    out.append(f"| H3 Sb total time <= 1.10 x M0 | Sb {tot['Sb']:.1f} s vs M0 {tot['M0']:.1f} s = {r:.3f} x | "
               f"{'CONFIRMED' if r <= 1.10 else 'REFUTED'} |")
    g2, l2, _, _ = pair(st, "M2b", "M0")
    gr, lr, _, _ = pair(st, "M2r", "M0")
    out.append(f"| H4 M2b's (gain - loss) over M0 > M2r's | M2b {g2}-{l2} = {g2 - l2}; M2r {gr}-{lr} = {gr - lr} | "
               f"{'CONFIRMED' if g2 - l2 > gr - lr else 'REFUTED'} |")
    out += ["", "## Where the gains come from (not registered; descriptive)", "",
            "| set | comparison | A-only | B-only | p | n |", "|---|---|---|---|---|---|"]
    dev = frame(["main", "dev2"])
    sd = dev.pivot_table(index=["circuit", "idx"], columns="method", values="status", aggfunc="first")
    for label, s, circs in (("conf, model-training circuits (c499, c880)", st, ["c499", "c880"]),
                            ("conf, unseen circuits (c2670, c3540, c5315)", st, ["c2670", "c3540", "c5315"]),
                            ("dev, model-training circuits (c432, c1355, c1908)", sd, ["c432", "c1355", "c1908"]),
                            ("dev, unseen circuits (c6288, c7552)", sd, ["c6288", "c7552"])):
        for a, b in (("Sb", "M0"), ("Sb", "SC"), ("Sb", "R1"), ("M2b", "M0"), ("M2b", "M1"), ("SC", "M0")):
            g, l, p, n = pair(s, a, b, circs)
            out.append(f"| {label} | {a} vs {b} | {g} | {l} | {p:.2g} | {n} |")
    (ROOT / "results" / "stage13" / "hypotheses.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
