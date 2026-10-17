"""Stage 9: score checkpoints with Stage 7 / 8's evaluator, unchanged; outputs under results/stage9.

    python scripts/stage9_eval.py --mode r8 --rep techmap --only REGEX [--shard 0/2]   # validation
    python scripts/stage9_eval.py --mode r8 --rep gates   --only REGEX
    python scripts/stage9_eval.py --mode val7 --only '^s9/' --sets '^(val$|synval:|v7:)'
    python scripts/stage9_eval.py --mode test  --only REGEX     # s9/ ids refuse without selection.json
    python scripts/stage9_eval.py --mode flows --only REGEX     # likewise
    python scripts/stage9_eval.py --mode list

Pool: the committed checkpoints Stage 9 reproduces or compares against, loaded from where
they were committed (ids as in Stages 7 / 8):
  s6/   CA, 3 seeds                                   results/stage6/ckpt
  s65/  CA10k, 3 seeds, and its 2,500-step snapshots    results/stage6_5/ckpt
        (s65/..._at2500#cur = the Stage 7 selected baseline)
  s7/   gatesmix seed 0 and its snapshots               results/stage7/ckpt
  s8/   gatesmix seeds 1, 2 and their snapshots         results/stage8/ckpt
plus everything Stage 9 trains (build/stage9/ckpt, ids s9/...: final weights, and each
snapshot's best-so-far and raw `#cur` weights).

Scoring is Stage 7's `score`: threshold 0.5, exact bit-parallel single-fault simulation, the
first checkpoint of each process re-checked pair by pair against simulate.detects; activation
bits on every mode except val7. The checkpoint file's md5 is recorded before and after scoring
(they must agree). Records: results/stage9/<r8_techmap | r8_gates | val7 | test | flows>/<id>.json.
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

OUT = ROOT / "results" / "stage9"
SELECTION = OUT / "selection.json"
SELECTION_FINAL = OUT / "selection_final.json"
P =r"independent_care_sur0\.1_1c_"
POOLS = [
    ("s6", "results/stage6/ckpt", rf"^{P}5000_s[0-2]_enc-topo_data-syn\.pt$"),
    ("s65", "results/stage6_5/ckpt", rf"^{P}10000_s[0-2]_enc-topo_data-syn(_at2500)?\.pt$"),
    ("s7", "results/stage7/ckpt", rf"^{P}5000_s0_enc-topo_data-gatesmix(_at\d+)?\.pt$"),
    ("s8", "results/stage8/ckpt", rf"^{P}5000_s[12]_enc-topo_data-gatesmix(_at\d+)?\.pt$"),
    ("s9", "build/stage9/ckpt", r".*\.pt$"),
]


def candidates() -> dict:
    out = {}
    for stage, d, pat in POOLS:
        for p in sorted((ROOT / d).glob("*.pt")):
            if not re.search(pat, p.name) or "_smoke" in p.name or "_timing" in p.name:
                continue
            ck = torch.load(p, map_location="cpu", weights_only=False)
            for w in ["best"] + (["current"] if ck.get("current") is not None else []):
                cid = f"{stage}/{p.stem}" + ("#cur" if w == "current" else "")
                out[cid] = e7.describe(stage, p, w)
                out[cid]["activation"] = (ck.get("args") or {}).get("activation", 0.0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=("r8", "val7", "test", "flows", "list"))
    ap.add_argument("--rep", default="techmap", choices=d8.R8_REPS)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--only", default="")
    ap.add_argument("--sets", default="", help="regex on set names (val7 / flows only)")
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
        if any(k.startswith("s9/") for k in cands):
            if not SELECTION.exists():
                raise SystemExit("results/stage9/selection.json does not exist: Stage 9 checkpoints "
                                 "are scored on test only after the selection is frozen")
            sel_md5 = e7.md5(SELECTION)
        added = [k for k in cands if re.search(r"_gatesmix_box|_act0\.1_5000_s[3-9]_", k)]
        if added:                                    # protocol addendum 1
            if not SELECTION_FINAL.exists():
                raise SystemExit("results/stage9/selection_final.json does not exist: the addendum-1 runs "
                                 "are scored on test only after the final selection is frozen")
            sel_md5 = e7.md5(SELECTION_FINAL)
        if a.mode == "test" and a.sets:
            raise SystemExit("--sets is not allowed in test mode: the test record is always complete")
    i, n = (int(x) for x in a.shard.split("/"))
    ids = sorted(cands)[i::n]
    outdir = OUT / (f"r8_{a.rep}" if a.mode == "r8" else a.mode)
    outdir.mkdir(parents=True, exist_ok=True)
    todo = [c for c in ids if not (outdir / f"{c.replace('/', '__')}.json").exists()]
    print(a.mode, a.rep if a.mode == "r8" else "", len(ids), "in shard,", len(todo), "to score", flush=True)
    if not todo:
        print("EVAL9_DONE", a.mode, a.shard, flush=True)
        return
    if a.mode == "r8":
        circuits, sets = d8.r8_sets(reps=(a.rep,))
        from stage65_data import load_eval_sets
        c0, train, _ = load_eval_sets("techmap", with_val=False)
        circuits["c17"] = c0["c17"]
    else:
        circuits, train, sets = {"val7": e7.val_sets, "test": e7.test_sets, "flows": e7.flow_sets}[a.mode]()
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
        res = e7.score(pol, sets, circuits, cdev, dev, activation=a.mode != "val7")
        after = e7.md5(ROOT / spec["path"])
        if before != after:
            raise AssertionError(f"{cid}: checkpoint file changed during evaluation")
        rec = dict(id=cid, spec=spec, md5=before, mode=a.mode, rep=a.rep if a.mode == "r8" else None,
                   set_filter=a.sets, selection_md5=sel_md5, seconds=round(time.time() - t0, 1),
                   gpu=torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu", sets=res)
        (outdir / f"{cid.replace('/', '__')}.json").write_text(json.dumps(rec))
        print(cid, f"{rec['seconds']}s", flush=True)
    print("EVAL9_DONE", a.mode, a.shard, flush=True)


if __name__ == "__main__":
    main()
