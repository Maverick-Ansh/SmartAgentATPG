"""Stage 6: inference latency on an IDLE device, every Stage 6 candidate vs F.

    python scripts/stage6_latency.py --run F=results/stage45/ckpt/... C=build/stage6/ckpt/... --device cuda:0

Stage 4.5's `latency` (ms per fault, one at a time and in one batch of up to
64 from the same circuit) on the five held-out circuits and c1355, plus the
parameter count. Writes results/stage6/latency.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", nargs="+", required=True)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="results/stage6/latency.json", help="repo-relative output")
    a = ap.parse_args()
    import stage45_train as s45
    import stage4_train as s4
    from stage4_build import HELDOUT_CIRCUITS
    from stage6_train import load_policy
    circuits, train, val, test, heldout, _ = s4.load_data(list(HELDOUT_CIRCUITS))
    by_c = {"c1355": [e for e in test if e.circuit == "c1355"], **heldout}
    dev = torch.device(a.device)
    cdev = {c: ct.to(dev) for c, ct in circuits.items()}
    in_dim = circuits["c17"].x_struct.size(1) + train[0].fault_x.size(1)
    out = {}
    for spec in a.run:
        name, ck = spec.split("=", 1)
        pol = load_policy(ROOT / ck, in_dim, dev)
        out[name] = dict(ckpt=ck, params=sum(p.numel() for p in pol.parameters()),
                         ms=s45.latency(pol, by_c, cdev, dev),
                         gpu=torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu")
        print(name, json.dumps(out[name]), flush=True)
    (ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / a.out).write_text(json.dumps(out, indent=1))
    print("LATENCY_DONE", flush=True)


if __name__ == "__main__":
    main()
