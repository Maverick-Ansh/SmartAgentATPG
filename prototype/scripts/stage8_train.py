"""Stage 8: CA's trainer (Stage 7's wrapper, unchanged recipe) with outputs under Stage 8.

    F="--head independent --loss care --surrogate 0.1 --surrogate-sim cpu --surrogate-one-circuit"
    python scripts/stage8_train.py --data gatesmix -- $F --steps 5000 --snapshots 1250,2500,3750 --seed 1

Exactly Stage 7's code path (`stage7_train.build_train` -> `stage45_train.main`): the
topological encoder, the same loss, Adam 2e-3, warm-up 100, cosine over --steps, batch 64,
clip 1.0, the fixed 300-fault familiar validation sample every 250 steps. Only the training
examples differ between conditions:

  gatesmix  Stage 7's gatesmix data, byte for byte the same list (seeds 1 and 2 complete the
            three seeds Stage 7 could not run).
  x7gm      gatesmix + every detected example of the 24 X7 circuits: structural diversity
            (Stage 7 Experiment C) and gate-mix (Experiment B) together, at the same 5,000 steps.

No test set is scored here (Stage 7's guards: eval_sets / permutation_check / failure_report
are stubbed). Writes results/stage8/runs/<run>.json and build/stage8/ckpt/<run>.pt (+ snapshots).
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
import stage7_train as t7  # noqa: E402

OUT = ROOT / "results" / "stage8"
BUILD = ROOT / "build" / "stage8"
DATA = ("syn", "vocab", "gatesmix", "x7", "x7gm")


def build_train(data: str, circuits, train):
    """-> (training list, per-circuit info). `train` is CA's list."""
    if data in t7.DATA:
        return t7.build_train(data, circuits, train)
    if data == "x7gm":
        gm, info = t7.build_train("gatesmix", circuits, train)
        extra, info_x7 = t7.build_train("x7", circuits, [])
        info.update(info_x7)
        return gm + extra, info
    raise ValueError(data)


def patched_load_data(data: str):
    base = s6.patched_load_data("syn")

    def load_data(heldout):
        circuits, train, val, test, held, stats = base(heldout)
        n0 = len(train)
        train, info = build_train(data, circuits, train)
        print(f"stage8 data={data}: {len(train)} training examples (CA: {n0}); "
              f"{sum(1 for e in train if '@' in e.circuit)} in a non-techmap representation; "
              f"{len(circuits)} circuits", flush=True)
        (OUT / "runs").mkdir(parents=True, exist_ok=True)
        (OUT / "runs" / f"data_{data}.json").write_text(json.dumps(dict(
            data=data, n_train=len(train), n_ca=n0,
            circuits=sorted({e.circuit for e in train}), per_circuit=info), indent=1))
        return circuits, train, val, test, held, stats
    return load_data


def main():
    argv = sys.argv[1:]
    mine, rest = (argv[:argv.index("--")], argv[argv.index("--") + 1:]) if "--" in argv else (argv, [])
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="syn", choices=DATA)
    ap.add_argument("--encoder", default="topo")
    a = ap.parse_args(mine)
    out = OUT / "runs"
    out.mkdir(parents=True, exist_ok=True)
    (BUILD / "ckpt").mkdir(parents=True, exist_ok=True)
    src_prand = ROOT / "build" / "stage45" / "prand.pt"
    if src_prand.exists() and not (BUILD / "prand.pt").exists():
        shutil.copy(src_prand, BUILD / "prand.pt")
    s45.OUT, s45.BUILD = out, BUILD
    s45.make_policy = lambda head, in_dim, seed: s6.make_policy(a.encoder, head, in_dim, seed)
    s45.load_data = patched_load_data(a.data)
    s45.eval_sets = lambda test, heldout_sets: {"test-fault": []}
    s45.permutation_check = lambda *args, **kw: dict(skipped="Stage 8 trainer scores no test set")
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
