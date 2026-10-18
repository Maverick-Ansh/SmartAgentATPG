"""Stage 12: score checkpoints with Stage 7 / 8's evaluator, unchanged; outputs under results/stage12.

    python scripts/stage12_eval.py --mode r8 --rep techmap --only REGEX [--shard 0/2]   # validation
    python scripts/stage12_eval.py --mode r8 --rep gates   --only REGEX
    python scripts/stage12_eval.py --mode test  --only REGEX     # s12/ ids refuse without selection.json
    python scripts/stage12_eval.py --mode flows --only REGEX --sets '^gates:test-circuit:'
    python scripts/stage12_eval.py --mode list
    python scripts/stage12_eval.py --mode v7 --rep techmap --only REGEX   # Stage 7's V7 suite (per-family analysis)

Pool:
  s10/   Z, the frozen generator start (Stage 11 arm A) (results/stage10/ckpt/ppo_det_240_s0_at160.pt)
  s8/    the supervised gatesmix seed-2 start, Stage 10's reference (for context only)
  s12/   every Stage 12 snapshot (build/stage12/ckpt/<run>_at<it>.pt)

Scoring is Stage 7's `score`: threshold 0.5, exact bit-parallel single-fault simulation, the
first checkpoint of each process re-checked pair by pair against simulate.detects
(STAGE7_VERIFY=1), activation bits recorded. Policies are rebuilt in eval mode and scored
under torch.no_grad; the checkpoint file's md5 is recorded before and after. Records:
results/stage12/<mode dir>/<id>.json. V7 (Stage 7's validation suite: the Stage 6 families at sizes
never trained on, plus composition variants) is scored after selection for the per-family analysis
only; no selection or tuning reads it.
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
import stage7_eval as e7  # noqa: E402

OUT = ROOT / "results" / "stage12"
SELECTION = OUT / "selection.json"
A_ID = "s10/ppo_det_240_s0_at160"
REF_ID = "s8/independent_care_sur0.1_1c_5000_s2_enc-topo_data-gatesmix"


def candidates() -> dict:
    out = {}
    out[A_ID] = e7.describe("s10", ROOT / "results" / "stage10" / "ckpt" / "ppo_det_240_s0_at160.pt", "best")
    out[REF_ID] = e7.describe("s8", ROOT / "results" / "stage8" / "ckpt" /
                              "independent_care_sur0.1_1c_5000_s2_enc-topo_data-gatesmix.pt", "best")
    for p in sorted((ROOT / "build" / "stage12" / "ckpt").glob("*.pt")):
        out[f"s12/{p.stem}"] = e7.describe("s12", p, "best")
    return out


def fname(cid: str) -> str:
    return cid.replace("/", "__") + ".json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=("r8", "test", "flows", "v7", "list"))
    ap.add_argument("--rep", default="techmap", choices=("techmap", "gates"))
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--only", default="")
    ap.add_argument("--sets", default="", help="regex on set names (flows only)")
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
    if a.mode in ("test", "flows", "v7"):
        if any(k.startswith("s12/") for k in cands):
            if not SELECTION.exists():
                raise SystemExit("results/stage12/selection.json does not exist: Stage 12 checkpoints "
                                 "are scored on test only after the selection is frozen")
            sel_md5 = e7.md5(SELECTION)
            sel = json.loads(SELECTION.read_text())
            chosen = set(sel["test_ids"]) | set(sel.get("secondary_ids", []))
            extra = [k for k in cands if k.startswith("s12/") and k not in chosen]
            if extra:
                raise SystemExit(f"not in selection.json test_ids: {extra[:3]}")
        if a.mode == "test" and a.sets:
            raise SystemExit("--sets is not allowed in test mode: the test record is always complete")
    i, n = (int(x) for x in a.shard.split("/"))
    ids = sorted(cands)[i::n]
    outdir = OUT / (f"{a.mode}_{a.rep}" if a.mode in ("r8", "v7") else a.mode)
    outdir.mkdir(parents=True, exist_ok=True)
    todo = [c for c in ids if not (outdir / fname(c)).exists()]
    print(a.mode, a.rep if a.mode in ("r8", "v7") else "", len(ids), "in shard,", len(todo), "to score", flush=True)
    if not todo:
        print("EVAL12_DONE", a.mode, a.shard, flush=True)
        return
    if a.mode == "r8":
        circuits, sets = d8.r8_sets(reps=(a.rep,))
        from stage65_data import load_eval_sets
        c0, train, _ = load_eval_sets("techmap", with_val=False)
        circuits["c17"] = c0["c17"]
    elif a.mode == "v7":
        import stage7_data as d7
        circuits, sets = d7.v7_sets(reps=(a.rep,))
        from stage65_data import load_eval_sets
        c0, train, _ = load_eval_sets("techmap", with_val=False)
        circuits["c17"] = c0["c17"]
    else:
        circuits, train, sets = {"test": e7.test_sets, "flows": e7.flow_sets}[a.mode]()
    if a.sets:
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
        res = e7.score(pol, sets, circuits, cdev, dev, activation=True)
        after = e7.md5(ROOT / spec["path"])
        if before != after:
            raise AssertionError(f"{cid}: checkpoint file changed during evaluation")
        rec = dict(id=cid, spec=spec, md5=before, mode=a.mode, rep=a.rep if a.mode in ("r8", "v7") else None,
                   set_filter=a.sets, selection_md5=sel_md5, seconds=round(time.time() - t0, 1),
                   gpu=torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu", sets=res)
        (outdir / fname(cid)).write_text(json.dumps(rec))
        print(cid, f"{rec['seconds']}s", flush=True)
    print("EVAL12_DONE", a.mode, a.shard, flush=True)


if __name__ == "__main__":
    main()
