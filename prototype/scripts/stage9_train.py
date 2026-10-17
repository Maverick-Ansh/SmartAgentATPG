"""Stage 9: Stage 8's trainer (gatesmix recipe, unchanged) with outputs under Stage 9.

    F="--head independent --loss care --surrogate 0.1 --surrogate-sim cpu --surrogate-one-circuit"
    python scripts/stage9_train.py --data gatesmix -- $F --activation 0.1 --steps 5000 --snapshots 1250,2500,3750 --seed 0
    python scripts/stage9_train.py --data gatesmix -- $F --steps 5000 --snapshots 1250 --stop-at 1250 --seed 1 --tag _rerun

Exactly Stage 8's code path (`stage8_train.build_train` -> `stage7_train` -> `stage45_train.main`):
the topological encoder, the care-bit loss + 0.1 x detection surrogate, Adam 2e-3, warm-up 100,
cosine over --steps, batch 64, clip 1.0, the fixed 300-fault familiar validation sample every
250 steps, and Stage 7's gatesmix list byte for byte (asserted against Stage 8's data record).
The one Stage 9 change is `--activation W` (stage45_train): W x -log P(good value on the faulted
net != stuck value) from the soft simulator's pass, on the surrogate's examples. Same seed ->
same initial weights and the same batch sequence as the gatesmix run of that seed.

No test set is scored here (Stage 7's guards: eval_sets / permutation_check / failure_report
are stubbed). Writes results/stage9/runs/<run>.json and build/stage9/ckpt/<run>.pt (+ snapshots).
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

import stage45_train as s45  # noqa: E402
import stage6_train as s6  # noqa: E402
import stage8_train as t8  # noqa: E402

OUT = ROOT / "results" / "stage9"
BUILD = ROOT / "build" / "stage9"
STAGE8_DATA = ROOT / "results" / "stage8" / "runs"


def check_same_data(data: str) -> dict:
    """The data record this run wrote must equal Stage 8's for the same condition."""
    mine = json.loads((OUT / "runs" / f"data_{data}.json").read_text())
    ref_p = STAGE8_DATA / f"data_{data}.json"
    if not ref_p.exists():
        return dict(checked=False, reason=f"no Stage 8 record {ref_p.name}")
    ref = json.loads(ref_p.read_text())
    for k in ("n_train", "n_ca", "circuits", "per_circuit"):
        if mine[k] != ref[k]:
            raise AssertionError(f"Stage 9 {data} data differs from Stage 8's in {k!r}")
    return dict(checked=True, n_train=mine["n_train"], circuits=len(mine["circuits"]))


def main():
    argv = sys.argv[1:]
    mine, rest = (argv[:argv.index("--")], argv[argv.index("--") + 1:]) if "--" in argv else (argv, [])
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="gatesmix", choices=t8.DATA)
    ap.add_argument("--encoder", default="topo")
    a = ap.parse_args(mine)
    (OUT / "runs").mkdir(parents=True, exist_ok=True)
    (BUILD / "ckpt").mkdir(parents=True, exist_ok=True)
    src_prand = ROOT / "build" / "stage45" / "prand.pt"
    if src_prand.exists() and not (BUILD / "prand.pt").exists():
        shutil.copy(src_prand, BUILD / "prand.pt")
    t8.OUT = OUT                                       # Stage 8's loader writes runs/data_<data>.json here
    s45.OUT, s45.BUILD = OUT / "runs", BUILD
    s45.make_policy = lambda head, in_dim, seed: s6.make_policy(a.encoder, head, in_dim, seed)
    base = t8.patched_load_data(a.data)

    def load_data(heldout):
        out = base(heldout)
        print("stage9 data check:", json.dumps(check_same_data(a.data)), flush=True)
        return out
    s45.load_data = load_data
    s45.eval_sets = lambda test, heldout_sets: {"test-fault": []}
    s45.permutation_check = lambda *args, **kw: dict(skipped="Stage 9 trainer scores no test set")
    s45.failure_report = lambda sets, preds, circuits: ({}, {})
    tag = f"_enc-{a.encoder}_data-{a.data}"
    if "--tag" in rest:
        i = rest.index("--tag")
        rest[i + 1] = tag + rest[i + 1]
    else:
        rest += ["--tag", tag]
    sys.argv = [sys.argv[0]] + rest
    s45.main()


if __name__ == "__main__":
    main()
