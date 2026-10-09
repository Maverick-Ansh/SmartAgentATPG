"""Stage 4.5: add verified alternative detecting cubes to the Stage 4 examples.

    python scripts/stage45_multi_build.py --circuits c17 c432 --k 8 --jobs 2

Reads build/stage4/<circuit>.pt (only status == "detected" examples), runs
randomized PODEM `--k` times per fault, verifies every cube with the exact
simulator, and writes build/stage45/multi/<circuit>.pt =
{"targets": {fault_key: (targets [T,P], cares [T,P])}, "stats": {...}}.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src.multi_target import build_multi  # noqa: E402
from hgat_sweep import load  # noqa: E402


def build_one(args):
    circuit, k, limit, max_faults, seed, src, out_dir = args
    exs = [e for e in torch.load(Path(src) / f"{circuit}.pt", weights_only=False)["examples"]
           if e.status == "detected"]
    if max_faults and max_faults < len(exs):
        exs = random.Random(seed).sample(exs, max_faults)
    g = load(circuit, "techmap", ROOT / "build" / "iscas85")
    t0 = time.time()
    multi, st = build_multi(g, exs, k=k, backtrack_limit=limit, seed=seed)
    secs = time.time() - t0
    hist = Counter(m.num for m in multi.values())
    stats = dict(circuit=circuit, faults_processed=len(multi),
                 faults_with_2plus=sum(v for n, v in hist.items() if n >= 2),
                 distinct_hist={str(n): hist[n] for n in sorted(hist)},
                 randomized_aborted=st.get("aborted", 0), randomized_runs=k * len(multi),
                 extra_seconds_per_fault=round(secs / max(1, len(multi)), 4),
                 k=k, backtrack_limit=limit, seed=seed, seconds=round(secs, 1))
    torch.save(dict(targets={key: (m.targets, m.cares) for key, m in multi.items()},
                    stats=stats), Path(out_dir) / f"{circuit}.pt")
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--max-faults", type=int, default=0)
    ap.add_argument("--circuits", nargs="*", default=["c17", "c432"])
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--src", default=str(ROOT / "build" / "stage4"))
    ap.add_argument("--out", default=str(ROOT / "build" / "stage45" / "multi"))
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    jobs = [(c, a.k, a.limit, a.max_faults, a.seed, a.src, a.out) for c in a.circuits]
    with Pool(a.jobs) as pool:
        for st in pool.imap_unordered(build_one, jobs):
            print(json.dumps(st), flush=True)
    print("MULTI_DONE", flush=True)


if __name__ == "__main__":
    main()
