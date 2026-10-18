"""Stage 12: freeze the checkpoint selection on validation only (results/stage12/protocol.md).

    python scripts/stage12_select.py --iters N --seeds 0 1 2 3 [--det]

Rule (Stage 10's, registered before any main run): for every run (arm x seed), among its
snapshots (build/stage12/ckpt/<arm>[_det]_<N>_s<seed>_at<it>.pt) keep the one with the highest
R = mean over techmap and gates of R8's macro detection, ties to the earlier iteration. Z
(the frozen start, Stage 11's arm A) is not a candidate: it is scored separately. Reads only
results/stage12/r8_* records; refuses to run once any Stage 12 test record exists. Writes
results/stage12/selection.json: the chosen id per run (`test_ids`), every run's final iterate
as the registered secondary analysis (`secondary_ids`), and every snapshot's R.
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

OUT = ROOT / "results" / "stage12"
ARMS = ("uni", "heur", "adv")
A_ID = "s10/ppo_det_240_s0_at160"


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
    ap.add_argument("--arms", nargs="+", default=list(ARMS))
    ap.add_argument("--det", action="store_true", help="the main runs used --det on")
    ap.add_argument("--allow-missing", action="store_true")
    a = ap.parse_args()
    for mode in ("test", "flows"):
        if (OUT / mode).exists() and any((OUT / mode).glob("s12__*.json")):
            raise SystemExit(f"a Stage 12 {mode} record already exists: selection must come first")
    snaps = sorted((ROOT / "build" / "stage12" / "ckpt").glob("*.pt"))
    runs, missing = {}, []
    for arm in a.arms:
        for s in a.seeds:
            run = f"{arm}{'_det' if a.det else ''}_{a.iters}_s{s}"
            its = sorted(int(m.group(1)) for p in snaps if (m := re.fullmatch(rf"{run}_at(\d+)", p.stem)))
            scored = {it: r8_score(f"s12/{run}_at{it}") for it in its}
            if not its or any(v is None for v in scored.values()):
                missing.append(run)
                continue
            best = max(its, key=lambda it: (scored[it]["R"], -it))
            runs[run] = dict(arm=arm, seed=s, snapshots=scored, chosen_iter=best,
                             chosen_id=f"s12/{run}_at{best}", final_id=f"s12/{run}_at{max(its)}")
    if missing and not a.allow_missing:
        raise SystemExit(f"runs without complete R8 records: {missing}")
    sel = dict(rule="per run, the snapshot with the highest mean of R8 techmap and R8 gates macro detection; "
                    "ties to the earlier iteration; Z (the frozen start) is not a candidate",
               written_at=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
               iters=a.iters, seeds=a.seeds, arms=a.arms, det=a.det, missing=missing, a_r8=r8_score(A_ID),
               runs=runs, test_ids=sorted(r["chosen_id"] for r in runs.values()),
               secondary_ids=sorted({r["final_id"] for r in runs.values()} - {r["chosen_id"] for r in runs.values()}))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "selection.json").write_text(json.dumps(sel, indent=1))
    for run, r in runs.items():
        print(run, "->", r["chosen_iter"], {it: round(v["R"], 4) for it, v in r["snapshots"].items()})
    print("Z R8", sel["a_r8"], "| missing", missing)


if __name__ == "__main__":
    main()
