"""Stage 13: the registered hypotheses (results/stage13/protocol.md) and the paired
comparisons the report quotes, from the per-fault JSONL. -> results/stage13/hypotheses.md

    python scripts/stage13_hypotheses.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from stage13_report import load, mcnemar_p, run_files  # noqa: E402

UNSEEN = {"c2670", "c3540", "c5315", "c6288", "c7552"}


def frame(tags):
    df, _ = load(tags)
    df = df.drop_duplicates(["circuit", "idx", "method"], keep="first")
    fix = df.method.isin(["S", "Sb"]) & (df.get("escalated") == False) & (df.get("forward_passes", 0) > 0)  # noqa: E712
    df.loc[fix, ["prep_ms", "neural_ms"]] = 0.0
    df.loc[fix, "total_ms"] = df.loc[fix, ["presearch_ms", "podem_ms", "verify_ms"]].sum(axis=1)
    return df


def pair(st, a, b, circuits=None):
    w = st if circuits is None else st[st.index.get_level_values(0).isin(circuits)]
    da, db = w[a] == "DETECTED", w[b] == "DETECTED"
    g, l = int((da & ~db).sum()), int((~da & db).sum())
    return g, l, mcnemar_p(g, l), len(w)


SCREENED = ("M0", "S", "Sb", "SC")


def screen_section():
    """Addendum A: every fault of the unseen circuits, M0@10 screen, methods on the rest.
    On a fault the screen resolves, M0@200 / S / Sb / SC all return the screen's result
    (same first 10 backtracks), so whole-circuit numbers = screen + escalated part."""
    import glob
    tags = [t for t in ("u_iscas", "u_r8") if run_files(t)]
    if not tags:
        return []
    df = frame(tags)
    fast = df[df.method == "FAST"].set_index(["circuit", "idx"])
    solved = fast.status.isin(["DETECTED", "PROVEN_UNTESTABLE"])
    esc_keys = set(fast.index[~solved])
    m = df[df.method.isin(SCREENED)]
    st = m.pivot_table(index=["circuit", "idx"], columns="method", values="status", aggfunc="first").dropna()
    missing = len(esc_keys - set(st.index))
    out = ["", "## Addendum A: every fault of the unseen circuits (screen M0@10, then M0@200 / S / Sb / SC)", "",
           f"Faults screened: {len(fast)}; resolved by the screen: {int(solved.sum())}; escalated: {len(esc_keys)}"
           f" (escalated without every method recorded: {missing}).", ""]
    ms = m.set_index(["circuit", "idx"])
    fast_ms = fast.total_ms

    def block(label, circs):
        f = fast[fast.index.get_level_values(0).isin(circs)]
        s = st[st.index.get_level_values(0).isin(circs)]
        base_det = int((f.status == "DETECTED").sum())
        base_unt = int((f.status == "PROVEN_UNTESTABLE").sum())
        rows = [f"### {label}: {len(f)} faults, {len(s)} escalated", "",
                "| method | detected (whole set) | untestable | not resolved | coverage % | end-to-end s |",
                "|---|---|---|---|---|---|"]
        nonesc = f[f.status.isin(["DETECTED", "PROVEN_UNTESTABLE"])]
        for meth in SCREENED:
            d = base_det + int((s[meth] == "DETECTED").sum())
            u = base_unt + int((s[meth] == "PROVEN_UNTESTABLE").sum())
            mm = ms[ms.method == meth]
            mm = mm[mm.index.isin(s.index)]
            t = (nonesc.total_ms.sum() + mm.total_ms.sum()) / 1e3
            rows.append(f"| {meth} | {d} | {u} | {len(f) - d - u} | {100 * d / max(1, len(f)):.3f} | {t:.1f} |")
        rows += ["", "| comparison | A-only | B-only | p |", "|---|---|---|---|"]
        res = {}
        for a, b in (("Sb", "SC"), ("Sb", "M0"), ("S", "SC"), ("SC", "M0")):
            g, l, p, _ = pair(s, a, b)
            res[(a, b)] = (g, l, p)
            rows.append(f"| {a} vs {b} | {g} | {l} | {p:.2g} |")
        return rows + [""], res

    allc = sorted(set(fast.index.get_level_values(0)))
    rows, res = block("All unseen circuits pooled", allc)
    g, l, p = res[("Sb", "SC")]
    out.append(f"* H5 Sb > SC pooled: Sb-only {g}, SC-only {l}, p = {p:.2g} -> "
               f"{'CONFIRMED' if g > l and p < 0.05 else 'NOT SHOWN'}")
    g, l, p = res[("Sb", "M0")]
    out += [f"* H6 Sb > M0@200 pooled: Sb-only {g}, M0-only {l}, p = {p:.2g} -> "
            f"{'CONFIRMED' if g > l and p < 0.05 else 'NOT SHOWN'}", ""]
    out += rows
    iscas = [c for c in allc if not c.startswith("r8_")]
    r8 = [c for c in allc if c.startswith("r8_")]
    for label, cs in (("ISCAS-85 held-out", iscas), ("R8", r8)):
        if cs:
            out += block(label, cs)[0]
    out += ["### Per circuit (escalated faults: Sb-only / SC-only; Sb-only / M0-only)", "",
            "| circuit | faults | escalated | Sb vs SC | Sb vs M0 |", "|---|---|---|---|---|"]
    for c in allc:
        s = st[st.index.get_level_values(0) == c]
        g1, l1, _, _ = pair(s, "Sb", "SC")
        g2, l2, _, _ = pair(s, "Sb", "M0")
        out.append(f"| {c} | {int((fast.index.get_level_values(0) == c).sum())} | {len(s)} | {g1} / {l1} | {g2} / {l2} |")
    return out


def rsb_section():
    """Exploratory (registered nothing): random patterns first, then Sb (tag `x_rsb`)."""
    if not run_files("x_rsb"):
        return []
    df = frame(["x_rsb"])
    st = df.pivot_table(index=["circuit", "idx"], columns="method", values="status", aggfunc="first").dropna()
    fam = {"model-training circuits (c432, c1355, c1908, c499, c880)": ["c432", "c1355", "c1908", "c499", "c880"],
           "unseen circuits (c6288, c7552, c2670, c3540, c5315; 500-fault samples)": sorted(UNSEEN)}
    out = ["", "## Exploratory: RSb = 33 random vectors, then Sb (tag `x_rsb`, one pass)", ""]
    for label, cs in fam.items():
        s = df[df.circuit.isin(cs)]
        w = st[st.index.get_level_values(0).isin(cs)]
        out += [f"### {label}: {len(w)} faults", "",
                "| method | coverage % | total s | median ms | P95 ms | forward passes |", "|---|---|---|---|---|---|"]
        for m in ("M0", "R1", "Sb", "RSb"):
            x = s[s.method == m]
            out.append(f"| {m} | {100 * (x.status == 'DETECTED').mean():.2f} | {x.total_ms.sum() / 1e3:.1f} | "
                       f"{x.total_ms.median():.1f} | {x.total_ms.quantile(0.95):.1f} | {int(x.forward_passes.sum())} |")
        out += ["", "| comparison | A-only | B-only | p |", "|---|---|---|---|"]
        for a, b in (("RSb", "R1"), ("RSb", "Sb"), ("RSb", "M0")):
            g, l, p, _ = pair(w, a, b)
            out.append(f"| {a} vs {b} | {g} | {l} | {p:.2g} |")
        out.append("")
    return out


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
    out += screen_section()
    out += rsb_section()
    (ROOT / "results" / "stage13" / "hypotheses.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
