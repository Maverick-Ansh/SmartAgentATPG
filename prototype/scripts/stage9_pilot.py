"""Stage 9 pilot: the pre-registered stop rule (results/stage9/protocol.md), R8 only.

    python scripts/stage9_pilot.py            # -> results/stage9/pilot.json; exit 0 either way

At step 1,250, raw weights (#cur): act seed k against gatesmix seed k (Stage 7 seed 0,
Stage 8 seeds 1-2), both scored on this box on R8 techmap and R8 gates. Per flow, R =
circuit-macro exact detection (Stage 8's R). D = seed-mean of (act - gatesmix), averaged over
the two flows. Continue only if D > 0. Reads R8 validation records only.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import stage8_select as s8  # noqa: E402

OUT = ROOT / "results" / "stage9"
P = "independent_care_sur0.1_1c_"
STEP = 1250


def base_id(seed: int, step=None) -> str:
    st = "s7" if seed == 0 else "s8"
    at = f"_at{step}#cur" if step else ""
    return f"{st}/{P}5000_s{seed}_enc-topo_data-gatesmix{at}"


def act_id(seed: int, step=None) -> str:
    at = f"_at{step}#cur" if step else ""
    return f"s9/{P}act0.1_5000_s{seed}_enc-topo_data-gatesmix{at}"


def rerun_id(step=STEP) -> str:
    return f"s9/{P}5000_s1_enc-topo_data-gatesmix_rerun_at{step}#cur"


def load(rep: str, cid: str):
    p = OUT / f"r8_{rep}" / f"{cid.replace('/', '__')}.json"
    if not p.exists():
        return None
    r = json.loads(p.read_text())
    if r.get("mode") != "r8" or any(k.startswith("test") for k in r["sets"]):
        raise AssertionError(f"{p.name} is not an R8 validation record")
    return r


def macro(rec, rep, key="det_bits") -> float:
    return float(np.mean([v.mean() for v in s8.per_circuit(rec, rep, key).values()]))


def main():
    rows, diffs = [], {"techmap": [], "gates": []}
    for seed in (0, 1, 2):
        row = dict(seed=seed)
        for rep in ("techmap", "gates"):
            ra, rb = load(rep, act_id(seed, STEP)), load(rep, base_id(seed, STEP))
            if ra is None or rb is None:
                row[rep] = None
                continue
            row[rep] = dict(act=macro(ra, rep), base=macro(rb, rep),
                            act_activation=macro(ra, rep, "act_bits"), base_activation=macro(rb, rep, "act_bits"))
            diffs[rep].append(row[rep]["act"] - row[rep]["base"])
        rows.append(row)
    complete = all(len(v) == 3 for v in diffs.values())
    d_flow = {rep: float(np.mean(v)) if v else None for rep, v in diffs.items()}
    D = float(np.mean([d_flow["techmap"], d_flow["gates"]])) if complete else None
    rerun = {}
    for rep in ("techmap", "gates"):
        ra, rb = load(rep, rerun_id()), load(rep, base_id(1, STEP))
        if ra is not None and rb is not None:
            ba = s8.per_circuit(ra, rep)
            bb = s8.per_circuit(rb, rep)
            rerun[rep] = dict(rerun=macro(ra, rep), committed=macro(rb, rep),
                              faults_differing=int(sum(int((ba[c] != bb[c]).sum()) for c in ba)),
                              faults=int(sum(len(v) for v in ba.values())))
    out = dict(rule="continue iff D > 0, D = mean over {techmap, gates} of seed-mean (act - gatesmix) "
                    "R8 circuit-macro detection, raw weights at step 1,250",
               step=STEP, per_seed=rows, diff_per_flow=d_flow, D=D, complete=complete,
               decision=None if not complete else ("continue" if D > 0 else "stop"),
               rerun_seed1_vs_committed=rerun)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "pilot.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    print("PILOT_DECISION", out["decision"], flush=True)


if __name__ == "__main__":
    main()
