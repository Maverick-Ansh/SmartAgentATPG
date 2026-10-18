"""Stage 10 determinism audit, supervised half: Stage 8 / 9's gatesmix trainer, unchanged, run
twice per determinism mode from the same seed.

    F="--head independent --loss care --surrogate 0.1 --surrogate-sim cpu --surrogate-one-circuit"
    PYTHONHASHSEED=0 python scripts/stage10_train.py --det on  -- $F --steps 5000 --eval-every 50 \
        --snapshots 250 --stop-at 250 --seed 2 --tag _detA

Exactly Stage 9's code path (`stage8_train.patched_load_data("gatesmix")` -> `stage45_train.main`):
topological encoder, care-bit loss + 0.1 x detection surrogate (CPU soft simulator, one circuit
per step), Adam 2e-3, warm-up 100, cosine over --steps, batch 64, clip 1.0, the batch stream
`random.Random(1000 + seed)`, Stage 7's gatesmix list (asserted equal to Stage 8's record).
The only Stage 10 addition is `--det off|on|warn` (src/determinism.py), applied before any CUDA
work. Each run gets its own build directory (build/stage10/audit/<tag>/), so concurrent runs
never share a file. The 250-step snapshot's raw (`current`) weights are what the audit compares.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src.determinism import MODES, configure  # noqa: E402

OUT = ROOT / "results" / "stage10" / "audit"
BUILD = ROOT / "build" / "stage10" / "audit"
STAGE8_DATA = ROOT / "results" / "stage8" / "runs"


def check_same_data(out: Path, data: str) -> dict:
    mine = json.loads((out / "runs" / f"data_{data}.json").read_text())
    ref = json.loads((STAGE8_DATA / f"data_{data}.json").read_text())
    for k in ("n_train", "n_ca", "circuits", "per_circuit"):
        if mine[k] != ref[k]:
            raise AssertionError(f"Stage 10 {data} data differs from Stage 8's in {k!r}")
    return dict(checked=True, n_train=mine["n_train"], circuits=len(mine["circuits"]))


def main():
    argv = sys.argv[1:]
    mine, rest = (argv[:argv.index("--")], argv[argv.index("--") + 1:]) if "--" in argv else (argv, [])
    ap = argparse.ArgumentParser()
    ap.add_argument("--det", default="off", choices=MODES)
    ap.add_argument("--data", default="gatesmix")
    a = ap.parse_args(mine)
    det = configure(a.det)                             # before torch touches the GPU
    import stage45_train as s45
    import stage6_train as s6
    import stage8_train as t8
    tag = f"_enc-topo_data-{a.data}"
    user_tag = ""
    if "--tag" in rest:
        i = rest.index("--tag")
        user_tag = rest[i + 1]
        rest[i + 1] = tag + user_tag
    else:
        rest += ["--tag", tag]
    build = BUILD / (user_tag.strip("_") or "run")
    (OUT / "runs").mkdir(parents=True, exist_ok=True)
    (build / "ckpt").mkdir(parents=True, exist_ok=True)
    src_prand = ROOT / "build" / "stage45" / "prand.pt"
    if src_prand.exists() and not (build / "prand.pt").exists():
        shutil.copy(src_prand, build / "prand.pt")
    t8.OUT = OUT
    s45.OUT, s45.BUILD = OUT / "runs", build
    s45.make_policy = lambda head, in_dim, seed: s6.make_policy("topo", head, in_dim, seed)
    base = t8.patched_load_data(a.data)

    def load_data(heldout):
        out = base(heldout)
        print("stage10 data check:", json.dumps(check_same_data(OUT, a.data)), flush=True)
        print("stage10 determinism:", json.dumps(det), flush=True)
        return out
    s45.load_data = load_data
    s45.eval_sets = lambda test, heldout_sets: {"test-fault": []}
    s45.permutation_check = lambda *args, **kw: dict(skipped="Stage 10 audit scores no test set")
    s45.failure_report = lambda sets, preds, circuits: ({}, {})
    sys.argv = [sys.argv[0]] + rest
    s45.main()


if __name__ == "__main__":
    main()
