"""Stage 8 data: the R8 real-benchmark validation tier on top of Stage 7's loaders.

R8 circuits are named `r8_<raw>` (src/real8.py). Importing this module teaches Stage 7's
loader (`stage7_data.base_json`) and its .bench equivalence check where R8's .bench files
live, so every Stage 7 code path (Yosys flow, CircuitGraph, PODEM labels, tensors, the
evaluator) runs on R8 unchanged.

  build/stage8/r8/<rep>/<r8 name>.pt   200 sampled faults (seed 0), PODEM limit 200,
                                       each flow's OWN faults (no cross-flow mapping)
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import stage7_build as b7  # noqa: E402
import stage7_data as d7  # noqa: E402
from src import real8  # noqa: E402

OUT = ROOT / "results" / "stage8"
BUILD = ROOT / "build" / "stage8"
R8_BUILD = ROOT / "build" / "real8"
R8_REPS = ("techmap", "gates")
R8_FAULTS = 200

DIAG_DIR = ROOT / "circuits" / "diag8"
_base_json7 = d7.base_json
_bench_eq7 = b7.bench_equivalence


def bench_dir(base: str):
    """R8 (`r8_`) and the Stage 8 diagnostic circuits (`d8_`, generated multipliers)."""
    if base.startswith(real8.PREFIX):
        return real8.DIR
    if base.startswith("d8_"):
        return DIAG_DIR
    return None


def diag_catalogue():
    """Generated array multipliers at sizes no pool contains (Task 5 diagnosis only)."""
    from src.synth_circuits import mult
    out = {}
    for n in (14, 16):
        out[f"d8_mult{n}"] = mult(n)
    return out


def base_json(base: str, flow: str) -> Path:
    if bench_dir(base) is None:
        return _base_json7(base, flow)
    from src.bench import bench_to_verilog, parse_bench
    from src.yosys_parser import synthesize
    R8_BUILD.mkdir(parents=True, exist_ok=True)
    path = R8_BUILD / f"{base}_{flow}.json"
    if not path.exists():
        src, _ = bench_to_verilog(parse_bench(bench_dir(base) / f"{base}.bench"))
        v = R8_BUILD / f"{base}.v"
        if not v.exists():
            v.write_text(src)
        synthesize(v, path, flow=flow)
    return path


def bench_equivalence(base: str, g) -> int:
    """Stage 7's check (4,096 random patterns, every primary output against the .bench
    file evaluated directly), with R8's directory."""
    if bench_dir(base) is None:
        return _bench_eq7(base, g)
    from src.bench import bench_to_verilog, eval_bench_words, parse_bench
    from src.podem import pi_order
    from src.simulate import simulate_words
    b = parse_bench(bench_dir(base) / f"{base}.bench")
    _, po_map = bench_to_verilog(b)
    rng = random.Random(0)
    words = {i: rng.getrandbits(b7.WIDTH) for i in b.inputs}
    ref = eval_bench_words(b, words, b7.WIDTH)
    names = [g.nodes[p].name for p in pi_order(g)]
    val = simulate_words(g, {n: words[n[1:]] for n in names}, b7.WIDTH)
    bad = sum(val[o] != ref[po_map[g.nodes[o].name[:-len(".PO")]]] for o in g.pos)
    if bad or len(g.pos) != len(po_map):
        raise AssertionError(f"{base} ({g.flow}): {bad} primary outputs differ from the .bench "
                             f"({len(g.pos)} graph POs, {len(po_map)} bench outputs)")
    return 0


d7.base_json = base_json
b7.bench_equivalence = bench_equivalence


def names():
    return [real8.r8_name(n) for n in real8.R8]


def r8_sets(reps=R8_REPS, only=None):
    """-> circuits {key: CircuitTensors}, sets {"r8:<rep>:<name>": [detected examples]}."""
    circuits, sets = {}, {}
    for rep in reps:
        for n in names():
            if only and n not in only:
                continue
            p = BUILD / "r8" / rep / f"{n}.pt"
            if not p.exists():
                continue
            exs, _ = d7.load_examples(p)
            circuits[d7.key(n, rep)] = d7.tensors(n, rep)
            sets[f"r8:{rep}:{n}"] = exs
    return circuits, sets
