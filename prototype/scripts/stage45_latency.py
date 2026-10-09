"""Stage 4.5 inference latency on an otherwise idle device, every head.

    python scripts/stage45_latency.py --runs independent_care_10000_s0 interaction_care_5000_s0 --device cuda:0

Loads best-on-validation checkpoints from build/stage45/ckpt/ (and Stage 4's
from results/stage4/ckpt/ for names starting with stage4_) and times
`stage45_train.latency` per circuit: one fault at a time, and per fault in a
batch of 64 faults of one circuit (collate + K = 32 encoder + head +
threshold, synchronised). Same circuits and faults for every head. Run it only
when nothing else is on the machine.

Writes results/stage45/latency_<device>.json.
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

from stage45_train import BUILD, OUT, latency, make_policy  # noqa: E402
from stage4_train import DATA, load_data  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--n", type=int, default=32)
    a = ap.parse_args()
    torch.set_num_threads(1)
    from stage4_build import HELDOUT_CIRCUITS
    heldout = [c for c in HELDOUT_CIRCUITS if (DATA / f"{c}.pt").exists()]
    circuits, train, _, test, heldout_sets, _ = load_data(heldout)
    dev = torch.device(a.device)
    cdev = {c: ct.to(dev) for c, ct in circuits.items()}
    by_c = {}
    for e in test + [e for s in heldout_sets.values() for e in s]:
        by_c.setdefault(e.circuit, []).append(e)
    in_dim = circuits["c17"].x_struct.size(1) + train[0].fault_x.size(1)
    out = dict(device=str(dev), gpu=torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
               runs={})
    for run in a.runs:
        if run.startswith("stage4_"):
            ck = torch.load(ROOT / "results" / "stage4" / "ckpt" / f"{run[7:]}.pt",
                            map_location="cpu", weights_only=False)
            head, seed = "independent", ck["args"]["seed"]
        else:
            ck = torch.load(BUILD / "ckpt" / f"{run}.pt", map_location="cpu", weights_only=False)
            head, seed = ck["args"]["head"], ck["args"]["seed"]
        model = make_policy(head, in_dim, seed).to(dev)
        model.load_state_dict(ck["state"])
        lat = latency(model, by_c, cdev, dev, n=a.n)
        out["runs"][run] = dict(head=head, params=sum(p.numel() for p in model.parameters()),
                                head_params=sum(p.numel() for p in model.head.parameters()),
                                latency=lat)
        print(run, json.dumps({c: {k: round(v, 2) for k, v in x.items()} for c, x in lat.items()}),
              flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"latency_{dev.type}.json").write_text(json.dumps(out, indent=1))
    print("LATENCY_DONE", flush=True)


if __name__ == "__main__":
    main()
