"""Stage 6, Experiment E: train/inference depth sensitivity of the recurrent HGAT.

    python scripts/stage6_ksweep.py --run F_s0=results/stage45/ckpt/independent_care_sur0.1_1c_5000_s0.pt ... \
        --k 8 16 24 28 32 36 40 48 64

A DIAGNOSTIC, never used to select a model: a K=32-trained shared-weight
encoder is run for other K at inference (`encoder.num_steps = K`; the same
weights), and exact detection is measured on the full validation set, the
test-fault set and each held-out circuit. Writes results/stage6/ksweep.json.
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

OUT = ROOT / "results" / "stage6"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", nargs="+", required=True)
    ap.add_argument("--k", nargs="+", type=int, default=[8, 16, 24, 28, 32, 36, 40, 48, 64])
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    import stage45_train as s45
    import stage4_train as s4
    from stage4_build import HELDOUT_CIRCUITS
    from stage6_train import load_policy
    circuits, train, val, test, heldout_sets, _ = s4.load_data(list(HELDOUT_CIRCUITS))
    sets = {"val": val, "test-fault": test, **{f"test-circuit:{c}": v for c, v in heldout_sets.items()}}
    dev = torch.device(a.device)
    cdev = {c: ct.to(dev) for c, ct in circuits.items()}
    in_dim = circuits["c17"].x_struct.size(1) + train[0].fault_x.size(1)
    path = OUT / "ksweep.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    t0 = time.time()
    for spec in a.run:
        name, ck = spec.split("=", 1)
        pol = load_policy(ROOT / ck, in_dim, dev)
        if not getattr(pol.encoder, "shared_weights", False):
            raise ValueError(f"{name}: K can only be varied for a shared-weight encoder")
        k_train = pol.encoder.num_steps
        res[name] = dict(ckpt=ck, k_train=k_train, by_k={})
        for k in a.k:
            pol.encoder.num_steps = k
            row = {}
            for sname, items in sets.items():
                probs, _, _ = s45.predict(pol, items, cdev, dev)
                det = [s45.detected_by(circuits[e.circuit], e.fault, (p >= 0.5).long().tolist())
                       for e, p in zip(items, probs)]
                row[sname] = float(np.mean(det))
            ho = [c for c in row if c.startswith("test-circuit:")]
            row["held-out macro"] = float(np.mean([row[c] for c in ho]))
            res[name]["by_k"][str(k)] = row
            print(name, k, json.dumps({x: round(y, 4) for x, y in row.items()}),
                  f"{time.time() - t0:.0f}s", flush=True)
        pol.encoder.num_steps = k_train
        path.write_text(json.dumps(res, indent=1))
    print("KSWEEP_DONE", flush=True)


if __name__ == "__main__":
    main()
