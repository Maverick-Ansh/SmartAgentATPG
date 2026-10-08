"""Stage 4 dataset: run the PODEM teacher over ISCAS-85 (techmap flow) and save
validated (circuit, fault, PI order, target) examples.

    python scripts/stage4_build.py --jobs 4

Training circuits: every fault (stem + branch, uncollapsed). Held-out circuits:
a fixed random sample of faults (they are only ever evaluated). Each circuit is
written to build/stage4/<circuit>.pt with the PODEM statistics.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src.fault import enumerate_faults  # noqa: E402
from src.vector_data import build_examples, circuit_tensors  # noqa: E402
from hgat_sweep import load  # noqa: E402

TRAIN_CIRCUITS = ["c17", "c432", "c499", "c880", "c1355", "c1908"]
HELDOUT_CIRCUITS = ["c2670", "c3540", "c5315", "c7552", "c6288"]


def build_one(args):
    circuit, n_faults, limit, out_dir, seed = args
    t0 = time.time()
    g = load(circuit, "techmap", ROOT / "build" / "iscas85")
    ct = circuit_tensors(g)
    faults = enumerate_faults(g)
    if n_faults and n_faults < len(faults):
        faults = random.Random(seed).sample(faults, n_faults)
    exs = build_examples(ct, faults, backtrack_limit=limit)
    stats = {s: sum(e.status == s for e in exs) for s in ("detected", "redundant", "aborted")}
    stats.update(circuit=circuit, nodes=g.num_nodes, pis=len(g.pis), pos=len(g.pos),
                 faults_total=len(enumerate_faults(g)), faults_used=len(exs),
                 seconds=round(time.time() - t0, 1), backtrack_limit=limit)
    torch.save(dict(examples=exs, stats=stats), Path(out_dir) / f"{circuit}.pt")
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--heldout-faults", type=int, default=500)
    ap.add_argument("--limit", type=int, default=2000)
    ap.add_argument("--circuits", nargs="*", default=TRAIN_CIRCUITS + HELDOUT_CIRCUITS)
    ap.add_argument("--out", default=str(ROOT / "build" / "stage4"))
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    jobs = [(c, 0 if c in TRAIN_CIRCUITS else a.heldout_faults, a.limit, a.out, 0)
            for c in a.circuits]
    with Pool(a.jobs) as pool:
        for st in pool.imap_unordered(build_one, jobs):
            print(json.dumps(st), flush=True)
    print("BUILD_DONE", flush=True)


if __name__ == "__main__":
    main()
