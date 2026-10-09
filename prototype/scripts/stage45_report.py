"""Stage 4.5 tables from results/stage45/*.json -> results/stage45/summary.md

    python scripts/stage45_report.py

Runs are grouped by name with the seed removed (`independent_care_5000_s1` ->
`independent_care_5000`); every number is mean +- sd over the seeds present,
and every row states how many seeds it has. Detection is exact simulation.
"""

from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results" / "stage45"


def load():
    groups = defaultdict(list)
    for f in sorted(RES.glob("*.json")):
        if f.name.startswith(("failures_", "surrogate", "latency_", "multi_")):
            continue
        d = json.loads(f.read_text())
        if "results" not in d:
            continue
        groups[re.sub(r"_s\d+(?=$|_)", "", d["run"], count=1)].append(d)
    return groups


def ms(vals, pct=True, nd=1):
    vals = [v for v in vals if v is not None]
    if not vals:
        return ""
    k = 100 if pct else 1
    if len(vals) == 1:
        return f"{k * vals[0]:.{nd}f}"
    return f"{k * np.mean(vals):.{nd}f} ± {k * np.std(vals, ddof=1):.{nd}f}"


def get(d, *path):
    for p in path:
        if d is None or p not in d:
            return None
        d = d[p]
    return d


def main_table(groups, names=None):
    cols = ["group", "seeds", "best step", "test-fault det", "cube", "exact", "care-bit acc",
            "wrong-bit conf", "wrong conf>0.8", "hard det (p_rand<1%)", "held-out similar",
            "held-out larger", "held-out all", "val det", "train det", "params", "train min",
            "ms/step"]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for g in names or sorted(groups):
        if g not in groups:
            continue
        runs = groups[g]
        R = lambda *p: [get(r, "results", *p) for r in runs]  # noqa: E731
        out.append("| " + " | ".join([
            g, str(len(runs)),
            ms([r.get("best_step") for r in runs], pct=False, nd=0),
            ms(R("test-fault", "detection")), ms(R("test-fault", "cube")),
            ms(R("test-fault", "exact")), ms(R("test-fault", "care_acc")),
            ms(R("test-fault", "wrong_conf_mean"), pct=False, nd=3),
            ms(R("test-fault", "wrong_conf_gt_0p8")),
            ms(R("test-fault", "hard_detection")),
            ms(R("held-out similar scale", "detection")), ms(R("held-out larger", "detection")),
            ms(R("held-out (all)", "detection")), ms(R("val", "detection")),
            ms(R("train(sample)", "detection")),
            str(runs[0].get("params", "")),
            ms([r.get("train_minutes") for r in runs], pct=False),
            ms([r.get("ms_per_step") for r in runs], pct=False, nd=0)]) + " |")
    return "\n".join(out)


def per_circuit_table(groups, names):
    circ = ["c17", "c432", "c499", "c880", "c1355", "c1908"]
    held = ["c2670", "c3540", "c5315", "c7552", "c6288"]
    cols = ["group"] + [f"tf {c}" for c in circ] + held
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for g in names:
        if g not in groups:
            continue
        runs = groups[g]
        cells = [ms([get(r, "results", "test-fault", "per_circuit", c, "detection") for r in runs])
                 for c in circ]
        cells += [ms([get(r, "results", f"test-circuit:{c}", "detection") for r in runs]) for c in held]
        out.append("| " + " | ".join([g] + cells) + " |")
    return "\n".join(out)


def curve_table(groups, names):
    out = []
    for g in names:
        if g not in groups:
            continue
        runs = groups[g]
        steps = sorted({h["step"] for r in runs for h in r["history"]})
        out.append(f"\n**{g}** ({len(runs)} seed(s); validation detection on the fixed 300-fault sample)\n")
        cols = ["step", "train loss", "val care loss", "val full loss", "val det", "val cube",
                "val care-bit acc", "val wrong-bit conf"]
        out += ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        for s in steps:
            hs = [h for r in runs for h in r["history"] if h["step"] == s]
            f = lambda k, pct=False, nd=3: ms([h.get(k) for h in hs], pct=pct, nd=nd)  # noqa: E731
            out.append("| " + " | ".join([str(s), f("train_loss"), f("val_care_loss"), f("val_loss"),
                                          f("val_detection", True, 1), f("val_cube", True, 1),
                                          f("val_care_acc", True, 1), f("val_wrong_conf")]) + " |")
    return "\n".join(out)


def latency_table(groups, names):
    cols = ["group", "circuit", "ms/fault one at a time", "ms/fault batch of 64"]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for g in names:
        if g not in groups:
            continue
        lat = [r.get("latency_shared_device") for r in groups[g] if r.get("latency_shared_device")]
        if not lat:
            continue
        for c in lat[0]:
            out.append("| " + " | ".join([g, c, ms([x[c]["ms_one"] for x in lat], False),
                                          ms([x[c]["ms_batched"] for x in lat], False, 2)]) + " |")
    return "\n".join(out)


def main():
    groups = load()
    names = sorted(groups)
    md = ["# Stage 4.5 results (generated by scripts/stage45_report.py)\n",
          "## All groups\n", main_table(groups, names),
          "\n## Per circuit detection (%)\n", per_circuit_table(groups, names),
          "\n## Learning curves\n", curve_table(groups, names),
          "\n## Inference latency (device shared with other runs; see Stage4_5.md for idle numbers)\n",
          latency_table(groups, names)]
    (RES / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    sys.exit(main())
