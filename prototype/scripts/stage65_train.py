"""Stage 6.5: Stage 6's trainer with an output directory, a synthesis flow and
learning-curve snapshots. Nothing about the model, loss or selection changes.

    # Experiment A: CA trained longer (10,000 steps), snapshots every 2,500
    python scripts/stage65_train.py --encoder topo --data syn -- --head independent --loss care \
        --surrogate 0.1 --surrogate-sim cpu --surrogate-one-circuit --steps 10000 \
        --snapshots 2500,5000,7500 --seed 0
    # Experiment B: F / CA trained and selected entirely inside another flow
    python scripts/stage65_train.py --flow aig --encoder topo --data syn -- ... --steps 5000 --seed 0

Everything after `--` goes to Stage 4.5's trainer unchanged (`stage45_train.main`,
the same code path Stage 6 used through `stage6_train`). This wrapper only:

  * points the loaders at `--flow`'s datasets (`stage65_data.use_flow`);
  * writes results/stage6_5/<run>.json and build/stage65/<flow>/ckpt/<run>.pt
    (never results/stage6 or build/stage6: no Stage 6 file is overwritten);
  * adds `_flow-<flow>` to the run tag for flows other than techmap;
  * gives p_rand its own per-flow table: fault keys are node ids, which mean
    different faults in different netlists, so Stage 4.5's table is reused for
    techmap only.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import stage45_train as s45  # noqa: E402
import stage6_train as s6  # noqa: E402
from stage65_data import FLOW_ROOT, OUT, use_flow  # noqa: E402


def run_tag(encoder: str, data: str, flow: str) -> str:
    return f"_enc-{encoder}_data-{data}" + ("" if flow == "techmap" else f"_flow-{flow}")


def main():
    argv = sys.argv[1:]
    if "--" in argv:
        mine, rest = argv[:argv.index("--")], argv[argv.index("--") + 1:]
    else:
        mine, rest = argv, []
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default="hgat", choices=("hgat", "hgat64", "topo", "topo2"))
    ap.add_argument("--data", default="orig", choices=("orig", "syn", "matched"))
    ap.add_argument("--flow", default="techmap")
    a = ap.parse_args(mine)
    use_flow(a.flow)
    build = FLOW_ROOT / a.flow
    (build / "ckpt").mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    if a.flow == "techmap":
        src_prand = ROOT / "build" / "stage45" / "prand.pt"
        if src_prand.exists() and not (build / "prand.pt").exists():
            shutil.copy(src_prand, build / "prand.pt")
    s45.OUT, s45.BUILD = OUT, build
    s45.make_policy = lambda head, in_dim, seed: s6.make_policy(a.encoder, head, in_dim, seed)
    s45.load_data = s6.patched_load_data(a.data)
    tag = run_tag(a.encoder, a.data, a.flow)
    if "--tag" in rest:
        i = rest.index("--tag")
        rest[i + 1] = tag + rest[i + 1]
    else:
        rest += ["--tag", tag]
    sys.argv = [sys.argv[0]] + rest
    s45.main()


if __name__ == "__main__":
    main()
