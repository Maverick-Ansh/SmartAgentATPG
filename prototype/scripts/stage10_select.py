"""Stage 10: freeze the checkpoint selection on validation only (results/stage10/protocol.md).

    python scripts/stage10_select.py --iters N --seeds 0 1 2 3 [--det]

Rule (registered before any main run): for every run (arm x seed), among its snapshots
(build/stage10/ckpt/<arm>[_det]_<N>_s<seed>_at<it>.pt) keep the one with the highest R8 score,
R = mean over the two flows of the macro detection over R8's 18 circuits (Stage 8 / 9's `R`,
techmap and gates), ties to the earlier iteration. The start is not a candidate: it is scored
separately as "before". Reads only results/stage10/r8_* records; no test record exists yet.
Writes results/stage10/selection.json: the chosen id per run (`test_ids`), every run's final
iterate as the registered secondary analysis (`secondary_ids`), and every snapshot's R.
"""

from __future__ import annotations

import argparse
import datetime
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import stage8_select as s8sel  # noqa: E402

OUT = ROOT / "results" / "stage10"


def r8_score(cid: str):
    recs = {}
    for rep in ("techmap", "gates"):
        p = OUT / f"r8_{rep}" / (cid.replace("/", "__") + ".json")
        if not p.exists():
            return None
        recs[rep] = s8sel.R(json.loads(p.read_text()), rep)
    return dict(techmap=recs["techmap"], gates=recs["gates"], R=(recs["techmap"] + recs["gates"]) / 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--det", action="store_true", help="the main runs used --det on")
    ap.add_argument("--allow-missing", action="store_true")
    a = ap.parse_args()
    if (OUT / "test").exists() and any((OUT / "test").glob("s10__*.json")):
        raise SystemExit("a Stage 10 test record already exists: selection must come first")
    snaps = sorted((ROOT / "build" / "stage10" / "ckpt").glob("*.pt"))
    runs, missing = {}, []
    for arm in ("ppo", "sl"):
        for s in a.seeds:
            run = f"{arm}{'_det' if a.det else ''}_{a.iters}_s{s}"
            its = sorted(int(m.group(1)) for p in snaps if (m := re.fullmatch(rf"{run}_at(\d+)", p.stem)))
            scored = {it: r8_score(f"s10/{run}_at{it}") for it in its}
            if not its or any(v is None for v in scored.values()):
                missing.append(run)
                continue
            best = max(its, key=lambda it: (scored[it]["R"], -it))
            runs[run] = dict(arm=arm, seed=s, snapshots=scored, chosen_iter=best,
                             chosen_id=f"s10/{run}_at{best}", final_id=f"s10/{run}_at{max(its)}")
    if missing and not a.allow_missing:
        raise SystemExit(f"runs without complete R8 records: {missing}")
    start = r8_score("s8/independent_care_sur0.1_1c_5000_s2_enc-topo_data-gatesmix")
    sel = dict(rule="per run, the snapshot with the highest mean of R8 techmap and R8 gates macro detection; "
                    "ties to the earlier iteration; the start is not a candidate",
               written_at=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
               iters=a.iters, seeds=a.seeds, det=a.det, missing=missing, start_r8=start, runs=runs,
               test_ids=sorted(r["chosen_id"] for r in runs.values()),
               secondary_ids=sorted({r["final_id"] for r in runs.values()} - {r["chosen_id"] for r in runs.values()}))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "selection.json").write_text(json.dumps(sel, indent=1))
    for run, r in runs.items():
        print(run, "->", r["chosen_iter"], {it: round(v["R"], 4) for it, v in r["snapshots"].items()})
    print("start R8", start, "| missing", missing)


if __name__ == "__main__":
    main()
