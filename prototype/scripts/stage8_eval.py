"""Stage 8: score checkpoints with Stage 7's evaluator; R8 and validation first, test only
after the Stage 8 selection is frozen.

    python scripts/stage8_eval.py --mode r8 --rep techmap [--shard 0/2] [--only REGEX]
    python scripts/stage8_eval.py --mode val7 --only '^s8/'      # Stage 7's selection pool (V7 ...)
    python scripts/stage8_select.py                             # writes results/stage8/selection.json
    python scripts/stage8_eval.py --mode test --only '^s8/'     # refuses without selection.json
    python scripts/stage8_eval.py --mode flows --only '^s8/'    # gates / gates-dec / native held-out

Candidate pool: exactly the 90 checkpoints Stage 7 scored (results/stage7/val, the same ids;
Stage 7's own checkpoints load from results/stage7/ckpt, where they were committed), plus
everything Stage 8 trains (build/stage8/ckpt: final weights and each snapshot's best-so-far
and raw weights, ids `s8/...`). Scoring is Stage 7's `score` (threshold 0.5, exact
bit-parallel single-fault simulation, the first checkpoint of a process re-checked pair by
pair against simulate.detects), with activation bits on R8 and on test.

  r8     R8 (src/real8.py) in one flow per call: results/stage8/r8_<rep>/<id>.json
  val7   Stage 7's selection pool for Stage 8 checkpoints: results/stage8/val7/<id>.json
  test   Stage 7's final test sets: results/stage8/test/<id>.json (needs selection.json;
         records its md5)
  flows  Stage 7's Experiment B sets: results/stage8/flows/<id>.json (needs selection.json)
Evaluation never trains: every policy is loaded in eval mode under torch.no_grad (s45.predict),
and the checkpoint file's md5 is recorded before and after scoring (they must agree).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import stage8_data as d8  # noqa: E402  (patches Stage 7's loaders for r8_ names)
import stage7_data as d7  # noqa: E402
import stage7_eval as e7  # noqa: E402

SELECTION = d8.OUT / "selection.json"


def candidates() -> dict:
    old_ids = {json.loads(p.read_text())["id"] for p in (d7.OUT / "val").glob("*.json")}
    out = {}
    pools = list(e7.OLD) + [("s7", "results/stage7/ckpt", r".*\.pt$"), ("s8", "build/stage8/ckpt", r".*\.pt$")]
    for stage, d, pat in pools:
        for p in sorted((ROOT / d).glob("*.pt")):
            if not re.search(pat, p.name) or "_smoke" in p.name or "_timing" in p.name:
                continue
            ck = torch.load(p, map_location="cpu", weights_only=False)
            for w in ["best"] + (["current"] if ck.get("current") is not None else []):
                cid = f"{stage}/{p.stem}" + ("#cur" if w == "current" else "")
                if stage != "s8" and cid not in old_ids:
                    continue
                out[cid] = e7.describe(stage, p, w)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=("r8", "val7", "test", "flows", "list"))
    ap.add_argument("--rep", default="techmap", choices=d8.R8_REPS)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--only", default="")
    ap.add_argument("--sets", default="", help="regex on set names (val7: the parts the report reads)")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    torch.set_num_threads(1)
    cands = candidates()
    if a.only:
        cands = {k: v for k, v in cands.items() if re.search(a.only, k)}
    if a.mode == "list":
        for k, v in cands.items():
            print(k, json.dumps(v))
        print(len(cands), "candidates")
        return
    sel_md5 = None
    if a.mode in ("test", "flows"):
        if not SELECTION.exists():
            raise SystemExit("results/stage8/selection.json does not exist: select on validation first")
        sel_md5 = e7.md5(SELECTION)
    i, n = (int(x) for x in a.shard.split("/"))
    ids = sorted(cands)[i::n]
    outdir = d8.OUT / (f"r8_{a.rep}" if a.mode == "r8" else a.mode)
    outdir.mkdir(parents=True, exist_ok=True)
    todo = [c for c in ids if not (outdir / f"{c.replace('/', '__')}.json").exists()]
    print(a.mode, a.rep if a.mode == "r8" else "", len(ids), "in shard,", len(todo), "to score", flush=True)
    if not todo:
        return
    if a.mode == "r8":
        circuits, sets = d8.r8_sets(reps=(a.rep,))
        from stage65_data import load_eval_sets
        c0, train, _ = load_eval_sets("techmap", with_val=False)
        circuits["c17"] = c0["c17"]
    else:
        circuits, train, sets = {"val7": e7.val_sets, "test": e7.test_sets, "flows": e7.flow_sets}[a.mode]()
    if a.sets:
        if a.mode == "test":
            raise SystemExit("--sets is not allowed in test mode: the test record is always complete")
        sets = {k: v for k, v in sets.items() if re.search(a.sets, k)}
    print(len(sets), "sets", sum(len(v) for v in sets.values()), "examples", flush=True)
    dev = torch.device(a.device)
    cdev = {c: ct.to(dev) for c, ct in circuits.items()}
    in_dim = circuits["c17"].x_struct.size(1) + train[0].fault_x.size(1)
    for cid in todo:
        t0 = time.time()
        spec = cands[cid]
        before = e7.md5(ROOT / spec["path"])
        pol = e7.load_any_policy(spec, in_dim, dev)
        res = e7.score(pol, sets, circuits, cdev, dev, activation=a.mode in ("r8", "test"))
        after = e7.md5(ROOT / spec["path"])
        if before != after:
            raise AssertionError(f"{cid}: checkpoint file changed during evaluation")
        rec = dict(id=cid, spec=spec, md5=before, mode=a.mode, rep=a.rep if a.mode == "r8" else None, set_filter=a.sets,
                   selection_md5=sel_md5, seconds=round(time.time() - t0, 1), sets=res)
        (outdir / f"{cid.replace('/', '__')}.json").write_text(json.dumps(rec))
        print(cid, f"{rec['seconds']}s", flush=True)
    print("EVAL8_DONE", a.mode, a.shard, flush=True)


if __name__ == "__main__":
    main()
