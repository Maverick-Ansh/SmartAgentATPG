"""Stage 7: CA's trainer with the Stage 7 training sets, and no test evaluation.

    F="--head independent --loss care --surrogate 0.1 --surrogate-sim cpu --surrogate-one-circuit"
    python scripts/stage7_train.py --data vocab -- $F --steps 5000 --snapshots 1250,2500,3750 --seed 0

Everything after `--` goes to Stage 4.5's trainer unchanged (`stage45_train.main`,
the path every CA run took): encoder = the topological encoder (CA's), the same
loss, Adam 2e-3, warm-up 100, cosine, batch 64, clip 1.0, evaluation every 250
steps on the fixed 300-fault familiar validation sample, best-so-far weights kept.
Exactly one thing changes per condition, the training examples:

  syn       Stage 6's CA data: six ISCAS training circuits (Stage 4 split) + the
            26 generated training circuits (techmap). Reproduces CA.
  vocab     syn, but for each generated circuit a fixed random half of its
            examples (seed 0) is shown in the NATIVE netlist (NAND / NOR / XNOR
            cells, src/cell_rewrite.py): the same faults, the same PODEM targets,
            the same example count and circuit weights. Only the cell vocabulary
            of those examples differs. (Experiment B)
  gatesmix  syn, but for each generated circuit a random half of its techmap
            examples is replaced by as many of its GATES-flow examples (abc
            multi-gate netlist, its own sampled faults). Vocabulary AND
            restructuring; example count per circuit kept. (Experiment B)
  x7        syn + every detected example of the 24 X7 circuits (eight new
            structural families, src/synth7.py). More and more diverse examples
            at the same step budget. (Experiment C)

Test sets are never scored here: the final evaluation covers the validation set
and the training sample only (held-out circuits and the familiar test faults are
scored by scripts/stage7_eval.py --mode test, after selection is frozen). Writes
results/stage7/runs/<run>.json and build/stage7/ckpt/<run>.pt (+ snapshots).
"""

from __future__ import annotations

import argparse
import random
import shutil
import sys
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import stage45_train as s45  # noqa: E402
import stage6_train as s6  # noqa: E402
import stage7_data as d7  # noqa: E402

DATA = ("syn", "vocab", "gatesmix", "x7")


def _half(n: int, circuit: str):
    """A fixed random half of range(n), seeded by the circuit name (not the model seed)."""
    rng = random.Random(zlib.crc32(circuit.encode()))
    return set(rng.sample(range(n), n // 2))


def build_train(data: str, circuits, train):
    """-> new training list (and adds the circuits it needs). `train` is CA's list."""
    if data == "syn":
        return train, {}
    orig = [e for e in train if not e.circuit.startswith("syn_")]
    syn = [e for e in train if e.circuit.startswith("syn_")]
    by_c = {}
    for e in syn:
        by_c.setdefault(e.circuit, []).append(e)
    info = {}
    if data == "vocab":
        new = []
        for c, exs in by_c.items():
            nat, _ = d7.load_examples(d7.BUILD / "native" / "synth" / f"{c}.pt")
            blob_keys = __import__("torch").load(d7.BUILD / "native" / "synth" / f"{c}.pt",
                                                 weights_only=False)["src_keys"]
            m = dict(zip(blob_keys, nat))
            circuits[d7.key(c, "native")] = d7.tensors(c, "native")
            pick = _half(len(exs), c)
            for i, e in enumerate(exs):
                new.append(m[e.key] if i in pick else e)
            info[c] = dict(techmap=len(exs) - len(pick), native=len(pick))
        return orig + new, info
    if data == "gatesmix":
        new = []
        for c, exs in by_c.items():
            g, _ = d7.load_examples(ROOT / "build" / "stage65" / "gates" / "synth" / f"{c}.pt")
            for e in g:
                e.circuit = d7.key(c, "gates")
            circuits[d7.key(c, "gates")] = d7.tensors(c, "gates")
            pick = _half(len(exs), c)
            rng = random.Random(zlib.crc32(c.encode()) + 1)
            take = rng.sample(g, min(len(pick), len(g)))
            new += [e for i, e in enumerate(exs) if i not in pick] + take
            info[c] = dict(techmap=len(exs) - len(pick), gates=len(take))
        return orig + new, info
    if data == "x7":
        from src.synth7 import x7_catalogue
        extra = []
        for c in x7_catalogue():
            p = d7.BUILD / "x7" / f"{c}.pt"
            exs, _ = d7.load_examples(p)
            circuits[c] = d7.tensors(c, "techmap")
            extra += exs
            info[c] = dict(techmap=len(exs))
        return train + extra, info
    raise ValueError(data)


def patched_load_data(data: str):
    base = s6.patched_load_data("syn")

    def load_data(heldout):
        circuits, train, val, test, held, stats = base(heldout)
        n0 = len(train)
        train, info = build_train(data, circuits, train)
        print(f"stage7 data={data}: {len(train)} training examples (CA: {n0}); "
              f"{sum(1 for e in train if '@' in e.circuit)} in a non-techmap representation; "
              f"{len(circuits)} circuits", flush=True)
        import json
        (d7.OUT / "runs").mkdir(parents=True, exist_ok=True)
        (d7.OUT / "runs" / f"data_{data}.json").write_text(json.dumps(dict(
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
    out, build = d7.OUT / "runs", d7.BUILD
    out.mkdir(parents=True, exist_ok=True)
    (build / "ckpt").mkdir(parents=True, exist_ok=True)
    src_prand = ROOT / "build" / "stage45" / "prand.pt"
    if src_prand.exists() and not (build / "prand.pt").exists():
        shutil.copy(src_prand, build / "prand.pt")
    s45.OUT, s45.BUILD = out, build
    s45.make_policy = lambda head, in_dim, seed: s6.make_policy(a.encoder, head, in_dim, seed)
    s45.load_data = patched_load_data(a.data)
    # no test set is scored during training (selection is done on validation only)
    s45.eval_sets = lambda test, heldout_sets: {"test-fault": []}
    s45.permutation_check = lambda *args, **kw: dict(skipped="Stage 7 trainer scores no test set")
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
