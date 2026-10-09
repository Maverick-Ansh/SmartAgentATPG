"""Stage 4.5: the curated tables of Stage4_5.md, built from results/stage45/*.json.

    python scripts/stage45_tables.py > results/stage45/tables.md

Rows are the required ablations A to F (every seed found is used and counted);
every number is computed from the result files, nothing is typed by hand.
Detection is exact simulation by `simulate.detects` throughout.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results" / "stage45"

ROWS = [
    ("A", "stage4_hgat_full", "independent head, full loss, 2,500 steps (Stage 4)"),
    ("B", "stage4_hgat_care", "independent head, care-bit loss, 2,500 steps (Stage 4)"),
    ("C5", "independent_care_5000", "B, 5,000 steps"),
    ("C10", "independent_care_10000", "B, 10,000 steps"),
    ("D", "independent_multi-min_5000", "C5, min over verified cubes"),
    ("E", "interaction_care_5000", "C5, PI-interaction head"),
    ("E'", "independent-wide_care_5000", "C5, independent head widened to E's size"),
    ("F", "independent_care_sur0.1_1c_5000", "C5, + 0.1 x detection surrogate"),
]


def groups():
    g = defaultdict(dict)
    for f in sorted(RES.glob("*.json")):
        d = json.loads(f.read_text())
        if not isinstance(d, dict) or "results" not in d or "run" not in d:
            continue
        g[re.sub(r"_s\d+(?=$|_)", "", d["run"], count=1)][d["args"]["seed"]] = d
    return g


def ms(vals, k=100, nd=1):
    vals = [v for v in vals if v is not None]
    if not vals:
        return "n/a"
    if len(vals) == 1:
        return f"{k * vals[0]:.{nd}f}"
    return f"{k * np.mean(vals):.{nd}f} ± {k * np.std(vals, ddof=1):.{nd}f}"


def res(runs, *path):
    out = []
    for r in runs:
        d = r["results"]
        for p in path:
            d = d.get(p) if isinstance(d, dict) else None
        out.append(d)
    return out


def main_table(G):
    cols = ["", "what", "seeds", "test-fault det", "hard det (p_rand<1%)", "cube match",
            "care-bit acc", "held-out similar", "held-out larger", "val det", "train det", "params"]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for tag, name, what in ROWS:
        if name not in G:
            continue
        runs = [G[name][s] for s in sorted(G[name])]
        out.append("| " + " | ".join([
            tag, what, ",".join(str(s) for s in sorted(G[name])),
            ms(res(runs, "test-fault", "detection")), ms(res(runs, "test-fault", "hard_detection")),
            ms(res(runs, "test-fault", "cube")), ms(res(runs, "test-fault", "care_acc")),
            ms(res(runs, "held-out similar scale", "detection")),
            ms(res(runs, "held-out larger", "detection")),
            ms(res(runs, "val", "detection")), ms(res(runs, "train(sample)", "detection")),
            f"{runs[0]['params']:,}"]) + " |")
    return "\n".join(out)


def diag_table(G):
    cols = ["", "test-fault exact vector", "wrong care bits / fault", "mean conf of wrong bits",
            "wrong bits with conf > 0.8", "val care loss", "val full loss", "best step",
            "train min (shared GPU)", "ms / step"]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for tag, name, _ in ROWS:
        if name not in G:
            continue
        runs = [G[name][s] for s in sorted(G[name])]
        wb = [r["results"]["test-fault"]["wrong_bits"] / r["results"]["test-fault"]["n"] for r in runs]
        out.append("| " + " | ".join([
            tag, ms(res(runs, "test-fault", "exact")), ms(wb, k=1, nd=2),
            ms(res(runs, "test-fault", "wrong_conf_mean"), k=1, nd=3),
            ms(res(runs, "test-fault", "wrong_conf_gt_0p8")),
            ms(res(runs, "val", "loss_care"), k=1, nd=3), ms(res(runs, "val", "loss_full"), k=1, nd=3),
            ms([r.get("best_step") for r in runs], k=1, nd=0),
            ms([r.get("train_minutes") for r in runs], k=1, nd=0),
            ms([r.get("ms_per_step") for r in runs], k=1, nd=0)]) + " |")
    return "\n".join(out)


def circuit_table(G):
    tf = ["c17", "c432", "c499", "c880", "c1355", "c1908"]
    held = ["c2670", "c3540", "c5315", "c7552", "c6288"]
    cols = [""] + [f"{c}" for c in tf] + [f"**{c}**" for c in held]
    out = ["Test-fault detection per training circuit, then held-out circuits (bold), %.\n",
           "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for tag, name, _ in ROWS:
        if name not in G:
            continue
        runs = [G[name][s] for s in sorted(G[name])]
        cells = [ms(res(runs, "test-fault", "per_circuit", c, "detection")) for c in tf]
        cells += [ms(res(runs, f"test-circuit:{c}", "detection")) for c in held]
        out.append("| " + " | ".join([tag] + cells) + " |")
    return "\n".join(out)


def curve_table(G, name, every=1000):
    if name not in G:
        return ""
    runs = [G[name][s] for s in sorted(G[name])]
    steps = sorted({h["step"] for r in runs for h in r["history"] if h["step"] % every == 0})
    soft = any("train_soft_det" in h for r in runs for h in r["history"])
    cols = ["step", "train loss", "val care loss", "val det (300 faults)", "val cube", "val care-bit acc",
            "val wrong-bit conf"] + (["train-batch soft P(detect)"] if soft else [])
    out = [f"`{name}`, seeds {sorted(G[name])}, mean (± sd) over seeds\n",
           "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for s in steps:
        hs = [h for r in runs for h in r["history"] if h["step"] == s]
        f = lambda k, kk=1, nd=3: ms([h.get(k) for h in hs], k=kk, nd=nd)  # noqa: E731
        out.append("| " + " | ".join([str(s), f("train_loss"), f("val_care_loss"),
                                      f("val_detection", 100, 1), f("val_cube", 100, 1),
                                      f("val_care_acc", 100, 1), f("val_wrong_conf")] +
                                     ([f("train_soft_det", 100, 1)] if soft else [])) + " |")
    return "\n".join(out)


def failure_table():
    out = ["| model (seed 0) | set | failed / n | not excited | excited, not propagated | "
           "one care-PI flip fixes | one don't-care-PI flip fixes | needs several care PIs | "
           "surrogate >= 0.5 on a failure |",
           "|---|---|---|---|---|---|---|---|---|"]
    for tag, name, _ in ROWS:
        run = f"{name}_s0"
        f = RES / f"failures_{run}.json"
        if not f.exists():
            continue
        d = json.loads(f.read_text())
        rows = d["rows"]
        for label, keep in (("test-fault", lambda s: s == "test-fault"),
                            ("held-out (all)", lambda s: s.startswith("test-circuit"))):
            rs = [r for r in rows if keep(r["set"])]
            n = sum(v["n"] for s, v in d["sets"].items() if keep(s))
            if not rs:
                continue
            pc = lambda c: f"{100 * c / len(rs):.0f}%"  # noqa: E731
            out.append("| " + " | ".join([
                tag, label, f"{len(rs)} / {n}",
                pc(sum(r["symptom"] == "not excited" for r in rs)),
                pc(sum(r["symptom"] != "not excited" for r in rs)),
                pc(sum(r["repair"] == "one relevant-PI flip" for r in rs)),
                pc(sum(r["repair"] == "one don't-care-PI flip" for r in rs)),
                pc(sum(r["repair"] == "several relevant PIs" for r in rs)),
                pc(sum(bool(r.get("surrogate_mismatch")) for r in rs))]) + " |")
    return "\n".join(out)


def latency_table():
    out = []
    for dev in ("cuda", "cpu"):
        f = RES / f"latency_{dev}.json"
        if not f.exists():
            continue
        d = json.loads(f.read_text())
        circ = list(next(iter(d["runs"].values()))["latency"])
        out += [f"\n{d['gpu']} ({d['device']}), idle machine. ms per fault: one at a time / in a batch of 64.\n",
                "| run | params (head) | " + " | ".join(circ) + " |", "|" + "---|" * (len(circ) + 2)]
        for run, v in d["runs"].items():
            out.append(f"| {run} | {v['params']:,} ({v['head_params']:,}) | " + " | ".join(
                f"{v['latency'][c]['ms_one']:.1f} / {v['latency'][c]['ms_batched']:.2f}" for c in circ) + " |")
    return "\n".join(out)


def main():
    G = groups()
    print("## Main table\n")
    print(main_table(G))
    print("\n## Diagnostics and cost\n")
    print(diag_table(G))
    print("\n## Per circuit\n")
    print(circuit_table(G))
    print("\n## Learning curve (C)\n")
    print(curve_table(G, "independent_care_10000"))
    print("\n## Surrogate run curve (F)\n")
    print(curve_table(G, "independent_care_sur0.1_1c_5000"))
    print("\n## Failures (exact simulation)\n")
    print(failure_table())
    print("\n## Latency\n")
    print(latency_table())


if __name__ == "__main__":
    main()
