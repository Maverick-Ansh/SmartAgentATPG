"""Stage 4 inference latency on an otherwise idle device.

    python scripts/stage4_latency.py --run hgat_full_s0 --device cuda:0
    python scripts/stage4_latency.py --run hgat_full_s0 --device cpu

Per circuit: mean wall time of (circuit, fault) -> 0/1 vector for one fault at
a time (collate + K = 32 encoder + head + threshold, synchronised), and the
per-fault time when 64 faults of the same circuit go in one batch. PODEM's time
per fault on the same circuits (CPU, pure Python) is in build/stage4 stats.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src.vector_data import collate  # noqa: E402
from stage4_train import DATA, eval_sets, forward, load_data, make_model  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="hgat_full_s0")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--n", type=int, default=64)
    a = ap.parse_args()
    ck = torch.load(DATA / "ckpt" / f"{a.run}.pt", weights_only=False)
    args = ck["args"]
    heldout = [c for c in args["heldout"] if (DATA / f"{c}.pt").exists()]
    circuits, train, val, test, heldout_sets, stats = load_data(heldout)
    dev = torch.device(a.device)
    if dev.type == "cpu":
        torch.set_num_threads(1)
    cdev = {c: ct.to(dev) for c, ct in circuits.items()}
    in_dim = circuits["c17"].x_struct.size(1) + train[0].fault_x.size(1)
    model = make_model(args["variant"], in_dim, args["seed"]).to(dev).eval()
    model.load_state_dict(ck["state"])
    sync = (lambda: torch.cuda.synchronize(dev)) if dev.type == "cuda" else (lambda: None)
    pool = test + [e for s in heldout_sets.values() for e in s]
    rows = {}
    with torch.no_grad():
        for c in sorted({e.circuit for e in pool}, key=lambda c: int(c[1:])):
            items = [e for e in pool if e.circuit == c][:a.n]
            forward(model, collate(items[:1], cdev, model.relations, dev))
            sync()
            one = []
            for ex in items:
                sync()
                t0 = time.perf_counter()
                b = collate([ex], cdev, model.relations, dev)
                (torch.sigmoid(forward(model, b)) >= 0.5).cpu()
                sync()
                one.append(time.perf_counter() - t0)
            sync()
            t0 = time.perf_counter()
            b = collate(items, cdev, model.relations, dev)
            (torch.sigmoid(forward(model, b)) >= 0.5).cpu()
            sync()
            batched = (time.perf_counter() - t0) / len(items)
            st = stats[c]
            rows[c] = dict(nodes=circuits[c].num_nodes, pis=circuits[c].num_pis,
                           ms_one=1000 * float(np.mean(one)), ms_batched=1000 * batched,
                           podem_ms_per_fault=1000 * st["seconds"] / st["faults_used"])
            print(c, json.dumps(rows[c]), flush=True)
    out = ROOT / "results" / "stage4" / f"latency_{a.run}_{dev.type}.json"
    out.write_text(json.dumps(dict(run=a.run, device=str(dev), gpu=torch.cuda.get_device_name(dev)
                                   if dev.type == "cuda" else "cpu (1 thread)", rows=rows), indent=1))


if __name__ == "__main__":
    main()
