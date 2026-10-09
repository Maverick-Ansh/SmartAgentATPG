"""Stage 4.5: is the surrogate's c499 failure the surrogate, or the start point?

    python scripts/stage45_ascent_init.py

stage45_surrogate_check.py starts the model-free ascent at logits 0, i.e. every
PI at p = 0.5. Under the independence model an XOR gate has
P(a xor b) = pa + pb - 2 pa pb, so dP/dpa = 1 - 2 pb = 0 when pb = 0.5: on an
XOR-heavy circuit (c499 is 104 XOR cells under techmap) the start is a saddle
and the gradient that should flip a PI is exactly zero. This re-runs the same
ascent (same faults, 200 Adam steps, lr 0.1) from random logits N(0, std^2),
three init seeds, on every training circuit. If c499 recovers, the failure was
the start point; if not, it is the surrogate.

Writes results/stage45/surrogate_ascent_init.json.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from stage45_surrogate_check import TRAIN, check_ascent  # noqa: E402

KEYS = ("exact_detect_rate_ascent", "exact_detect_rate_random_expected",
        "surrogate_exploitation_count", "n_hard_faults_rand_lt_1pct",
        "hard_fault_detect_rate_ascent")


def main():
    out = {}
    for c in TRAIN:
        t = time.time()
        runs = {"std0": check_ascent(c, 100, 200, 0)}
        for s in range(3):
            runs[f"std1_init{s}"] = check_ascent(c, 100, 200, 0, init_std=1.0, init_seed=s)
        rnd = [runs[k]["exact_detect_rate_ascent"] for k in runs if k.startswith("std1")]
        out[c] = dict(runs={k: {q: v[q] for q in KEYS} for k, v in runs.items()},
                      std1_mean=float(np.mean(rnd)), std0=runs["std0"]["exact_detect_rate_ascent"])
        print(c, json.dumps({k: out[c][k] for k in ("std0", "std1_mean")}),
              f"({time.time() - t:.0f}s)", flush=True)
    (ROOT / "results" / "stage45" / "surrogate_ascent_init.json").write_text(json.dumps(out, indent=1))
    print("ASCENT_INIT_DONE", flush=True)


if __name__ == "__main__":
    main()
