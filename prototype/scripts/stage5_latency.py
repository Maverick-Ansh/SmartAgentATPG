"""Stage 5 cost on an idle device: inference latency and simulator throughput.

    python scripts/stage5_latency.py --ckpts F=results/stage45/ckpt/..._s0.pt PPO=results/stage5/ckpt/..._bestdet.pt

Per circuit (the same faults for every model):
  ms_one        one fault at a time: collate + encoder (K = 32) + head + threshold
  ms_batched    per fault, in one batch of up to 64 faults of that circuit
  ms_sample_M   per fault, batched: M sampled vectors + exact simulation of all
                of them (what a sample-and-verify use of the policy costs)
and, model-free, the exact simulator's throughput (vectors / s, one CPU
core, bit-parallel `simulate_words` as used for the reward). Run only when
nothing else is on the machine. Writes results/stage5/latency_<device>.json.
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

from src.ppo_atpg import ExactReward, PPOPolicy, collate_ppo, sample_actions, split_vectors  # noqa: E402
from stage45_train import latency, make_policy  # noqa: E402
from stage4_train import load_data  # noqa: E402
from stage5_ppo import OUT  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True, help="label=path")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--m", type=int, default=32)
    a = ap.parse_args()
    torch.set_num_threads(1)
    from stage4_build import HELDOUT_CIRCUITS
    circuits, train, _, test, heldout_sets, _ = load_data(HELDOUT_CIRCUITS)
    dev = torch.device(a.device)
    cdev = {c: ct.to(dev) for c, ct in circuits.items()}
    by_c = {}
    for e in test + [e for s in heldout_sets.values() for e in s]:
        by_c.setdefault(e.circuit, []).append(e)
    in_dim = circuits["c17"].x_struct.size(1) + train[0].fault_x.size(1)
    reward = ExactReward(circuits)
    out = dict(device=str(dev), gpu=torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
               m=a.m, models={}, simulator={})
    sync = (lambda: torch.cuda.synchronize(dev)) if dev.type == "cuda" else (lambda: None)
    for spec in a.ckpts:
        label, path = spec.split("=", 1)
        ck = torch.load(ROOT / path, map_location="cpu", weights_only=False)
        pol = make_policy("independent", in_dim, ck["args"]["seed"])
        pol.load_state_dict(ck["state"], strict=True)
        pol = pol.to(dev).eval()
        lat = latency(pol, by_c, cdev, dev)
        model = PPOPolicy(pol, circuits["c17"].x_struct.size(1)).to(dev)
        gen = torch.Generator(device=dev).manual_seed(0)
        for c, items in by_c.items():
            batch = items[:64]
            with torch.no_grad():
                sync()
                t0 = time.perf_counter()
                b = collate_ppo(batch, cdev, model.relations, dev)
                z, _ = model(b)
                acts = sample_actions(z, a.m, gen)
                reward(batch, split_vectors(acts, b["pi_graph"], len(batch)))
                sync()
            lat[c]["ms_sample_M"] = 1000 * (time.perf_counter() - t0) / len(batch)
        out["models"][label] = dict(ckpt=path, per_circuit=lat)
        print(label, json.dumps({c: {k: round(v, 2) for k, v in d.items()} for c, d in lat.items()}), flush=True)
    rng = np.random.default_rng(0)
    for c, items in by_c.items():
        ct = circuits[c]
        vecs = [[rng.integers(0, 2, ct.num_pis).tolist() for _ in range(a.m)] for _ in items[:64]]
        t0 = time.perf_counter()
        reward(items[:64], vecs)
        dt = time.perf_counter() - t0
        out["simulator"][c] = dict(vectors_per_s=64 * a.m / dt, faults_per_s=64 / dt,
                                   nodes=ct.num_nodes, pis=ct.num_pis)
    print("simulator", json.dumps({c: round(v["vectors_per_s"]) for c, v in out["simulator"].items()}))
    (OUT / f"latency_{dev.type}.json").write_text(json.dumps(out, indent=1))
    print("LATENCY_DONE", flush=True)


if __name__ == "__main__":
    main()
