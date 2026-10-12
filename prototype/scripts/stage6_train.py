"""Stage 6: one trainer for every generalization experiment.

    python scripts/stage6_train.py --encoder topo --data orig  -- --head independent --loss care \
        --surrogate 0.1 --surrogate-sim cpu --surrogate-one-circuit --steps 5000 --seed 0

Everything after `--` goes to Stage 4.5's trainer (`stage45_train.main`)
UNCHANGED: the same loss, optimiser, schedule, batch sampler, 300-fault
validation sample, checkpoint selection (best validation detection) and the
same final evaluator (`stage45_train.evaluate`, exact detection by
`simulate.detects`, per-fault det_bits). Stage 6 swaps exactly two things,
each with a baseline value that reproduces model F:

  --encoder  hgat     the Stage 3.5 recurrent HGAT, K = 32 (model F's)
             hgat64   the same block run K = 64 steps (larger-K control)
             topo     src/topo_encoder.py: forward + backward topological sweeps
  --data     orig     Stage 4's six ISCAS training circuits (model F's)
             syn      orig + every fault-sampled example of the generated
                      training circuits (src/synth_circuits.py, minus VALIDATION)
             matched  syn's pool subsampled to orig's training-set size, half
                      ISCAS / half generated: diversity at a FIXED example count

The validation and test sets never change: they are Stage 4's split of the six
ISCAS circuits (seed 0) and the five held-out circuits. The generated
VALIDATION circuits are never trained on and are scored separately by
scripts/stage6_eval.py. Outputs go to results/stage6/<run>.json and
build/stage6/ckpt/<run>.pt; the run name carries `_enc-<encoder>_data-<data>`.
"""

from __future__ import annotations

import argparse
import random
import shutil
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import stage45_train as s45  # noqa: E402
import stage4_train as s4  # noqa: E402
from src.dataset import DRIVE, JUSTIFY  # noqa: E402

OUT = ROOT / "results" / "stage6"
BUILD = ROOT / "build" / "stage6"
SYN_DATA = BUILD / "synth"
RELATIONS = (DRIVE, JUSTIFY)


def make_encoder(kind: str, in_dim: int):
    from src.vector_policy import stage35_encoder
    if kind == "hgat":
        return stage35_encoder(in_dim, RELATIONS)
    if kind == "hgat64":
        return stage35_encoder(in_dim, RELATIONS, num_steps=64)
    if kind == "topo":
        from src.topo_encoder import topo_encoder
        return topo_encoder(in_dim, RELATIONS)
    if kind == "topo2":
        from src.topo_encoder import topo_encoder
        return topo_encoder(in_dim, RELATIONS, rounds=2)
    raise ValueError(f"unknown encoder {kind!r}")


def make_policy(encoder: str, head: str, in_dim: int, seed: int):
    """Same seeding as Stage 4.5's make_policy; with encoder='hgat' it builds
    exactly the Stage 4.5 model (asserted in tests/test_stage6.py)."""
    from src.vector_policy import VectorPolicy
    torch.manual_seed(seed)
    enc = make_encoder(encoder, in_dim)
    if head == "independent":
        return VectorPolicy(enc)
    if head == "interaction":
        from src.pi_interaction import InteractionVectorPolicy
        return InteractionVectorPolicy(enc)
    raise ValueError(f"unknown head {head!r}")


def encoder_of(args: dict) -> str:
    """The encoder a checkpoint was trained with: Stage 6 runs carry it in the
    run tag (`_enc-<kind>_data-`); every earlier checkpoint is the K=32 HGAT."""
    import re
    m = re.search(r"_enc-([a-z0-9]+)_data-", args.get("tag", "") or "")
    return m.group(1) if m else "hgat"


def load_policy(path, in_dim: int, device="cpu"):
    """Any Stage 4.5 / 5 / 6 policy checkpoint -> the model, strictly loaded."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    a = ck["args"]
    pol = make_policy(encoder_of(a), a.get("head", "independent"), in_dim, a.get("seed", 0))
    state = ck["state"]
    if any(k.startswith("policy.") for k in state):          # a Stage 5 PPO checkpoint
        state = {k[len("policy."):]: v for k, v in state.items() if k.startswith("policy.")}
    pol.load_state_dict(state, strict=True)
    return pol.to(device).eval()


def load_synth(names):
    """name -> (CircuitTensors, detected examples) for generated circuits."""
    from stage6_build import load_any
    from src.vector_data import circuit_tensors
    out = {}
    for c in names:
        blob = torch.load(SYN_DATA / f"{c}.pt", weights_only=False)
        out[c] = (circuit_tensors(load_any(c)),
                  [e for e in blob["examples"] if e.status == "detected"])
    return out


def train_synth_names():
    from src.synth_circuits import VALIDATION, catalogue
    return [c for c in catalogue() if c not in VALIDATION and (SYN_DATA / f"{c}.pt").exists()]


def patched_load_data(data: str):
    orig = s4.load_data

    def load_data(heldout):
        circuits, train, val, test, heldout_sets, stats = orig(heldout)
        if data == "orig":
            return circuits, train, val, test, heldout_sets, stats
        syn = load_synth(train_synth_names())
        extra = []
        for c, (ct, exs) in syn.items():
            circuits[c] = ct
            extra += exs
            stats[c] = dict(circuit=c, detected=len(exs))
        if data == "syn":
            train = train + extra
        elif data == "matched":
            rng = random.Random(0)                 # data seed, independent of the model seed
            n = len(train)
            k = min(len(extra), n // 2)
            train = rng.sample(train, n - k) + rng.sample(extra, k)
        else:
            raise ValueError(data)
        print(f"data={data}: {len(train)} training examples "
              f"({sum(e.circuit.startswith('syn_') for e in train)} generated, "
              f"{len(syn)} generated circuits)", flush=True)
        return circuits, train, val, test, heldout_sets, stats
    return load_data


def main():
    argv = sys.argv[1:]
    if "--" in argv:
        mine, rest = argv[:argv.index("--")], argv[argv.index("--") + 1:]
    else:
        mine, rest = argv, []
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default="hgat", choices=("hgat", "hgat64", "topo", "topo2"))
    ap.add_argument("--data", default="orig", choices=("orig", "syn", "matched"))
    a = ap.parse_args(mine)
    OUT.mkdir(parents=True, exist_ok=True)
    (BUILD / "ckpt").mkdir(parents=True, exist_ok=True)
    # p_rand is a property of the fault, not of the run: reuse Stage 4.5's table
    src_prand = ROOT / "build" / "stage45" / "prand.pt"
    if src_prand.exists() and not (BUILD / "prand.pt").exists():
        shutil.copy(src_prand, BUILD / "prand.pt")
    s45.OUT, s45.BUILD = OUT, BUILD
    s45.make_policy = lambda head, in_dim, seed: make_policy(a.encoder, head, in_dim, seed)
    s45.load_data = patched_load_data(a.data)
    if "--tag" in rest:
        i = rest.index("--tag")
        rest[i + 1] = f"_enc-{a.encoder}_data-{a.data}{rest[i + 1]}"
    else:
        rest += ["--tag", f"_enc-{a.encoder}_data-{a.data}"]
    sys.argv = [sys.argv[0]] + rest
    s45.main()


if __name__ == "__main__":
    main()
