"""Stage 7: one loader for every circuit representation the stage uses.

A circuit is named by its base name and a representation:

  base flows      techmap | aig | gates      Yosys flows (src/yosys_parser.py)
  derived         native    = merge_inverters(techmap)   NAND / NOR / XNOR cells
                  gatesdec  = split_inverting(gates)     NAND / NOR / XNOR -> AND/OR/XOR + NOT
                  (src/cell_rewrite.py: same nets, exact fault map)

Base names: the 11 ISCAS-85 circuits (build/iscas85), Stage 6's generated circuits
`syn_*` (build/synth), and Stage 7's `v7_*` (validation suite) and `x7_*`
(structural-expansion training circuits) in build/synth7. The key a circuit gets
in a `circuits` dict, and in Example.circuit, is `<base>` for techmap (so every
Stage 4-6 key is unchanged) and `<base>@<rep>` otherwise: the same node id means
different faults in different representations, so keys never collide.

Datasets (all written by scripts/stage7_build.py):
  build/stage7/v7/<rep>/<base>.pt          V7 validation suite, 200 sampled faults
  build/stage7/x7/<base>.pt                X7 training circuits (techmap), 400 sampled
  build/stage7/native/synth/<base>.pt      Stage 6's training circuits' examples mapped to native
  build/stage7/native/iscas/<c>.pt         ISCAS examples (test-fault, held-out) mapped to native
  build/stage7/gatesdec/iscas/<c>.pt       gates-flow held-out examples mapped to gates-dec
  build/stage7/reflow/<flow>/<c>.pt        ISCAS training circuits re-synthesized, 200 sampled
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

BUILD = ROOT / "build" / "stage7"
OUT = ROOT / "results" / "stage7"
SYN7_DIR = ROOT / "circuits" / "synth7"
SYN7_BUILD = ROOT / "build" / "synth7"
REP_BUILD = BUILD / "rep"
BASE_FLOWS = ("techmap", "aig", "gates")
DERIVED = {"native": ("techmap", "merge"), "gatesdec": ("gates", "split")}
ISCAS_TRAIN = ["c17", "c432", "c499", "c880", "c1355", "c1908"]
HELDOUT = ["c2670", "c3540", "c5315", "c7552", "c6288"]


def key(base: str, rep: str) -> str:
    return base if rep == "techmap" else f"{base}@{rep}"


def split_key(k: str):
    return tuple(k.split("@", 1)) if "@" in k else (k, "techmap")


def base_json(base: str, flow: str) -> Path:
    """Path of the Yosys JSON of a base flow, synthesizing it if needed."""
    from src.bench import bench_to_verilog, parse_bench
    from src.yosys_parser import synthesize
    if base.startswith(("v7_", "x7_")):
        d, src_dir = SYN7_BUILD, SYN7_DIR
    elif base.startswith("syn_"):
        d, src_dir = ROOT / "build" / "synth", ROOT / "circuits" / "synth"
    else:
        d, src_dir = ROOT / "build" / "iscas85", ROOT / "circuits" / "iscas85"
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{base}_{flow}.json"
    if not path.exists():
        src, _ = bench_to_verilog(parse_bench(src_dir / f"{base}.bench"))
        v = d / f"{base}.v"
        if not v.exists():
            v.write_text(src)
        synthesize(v, path, flow=flow)
    return path


def rep_json(base: str, rep: str):
    """-> (JSON path, inner_of or None) for any representation."""
    if rep in BASE_FLOWS:
        return base_json(base, rep), None
    from src.cell_rewrite import rewrite_file
    flow, how = DERIVED[rep]
    REP_BUILD.mkdir(parents=True, exist_ok=True)
    dst = REP_BUILD / f"{base}_{rep}.json"
    inner_path = REP_BUILD / f"{base}_{rep}.inner.json"
    if not dst.exists() or not inner_path.exists():
        inner = rewrite_file(base_json(base, flow), dst, how)
        inner_path.write_text(json.dumps({str(k): v for k, v in inner.items()}))
    inner = {int(k): v for k, v in json.loads(inner_path.read_text()).items()}
    return dst, inner


def graph(base: str, rep: str):
    from src.graph_builder import build_graph
    from src.yosys_parser import load_netlist
    path, _ = rep_json(base, rep)
    return build_graph(load_netlist(path), flow=rep)


def fault_map(base: str, rep: str):
    """FaultMap between `rep` (derived) and the representation it was derived from.
    native: merged = native, split = techmap. gatesdec: merged = gates, split = gatesdec."""
    from src.cell_rewrite import FaultMap
    _, inner = rep_json(base, rep)
    if rep == "native":
        return FaultMap(graph(base, "native"), graph(base, "techmap"), inner)
    if rep == "gatesdec":
        return FaultMap(graph(base, "gates"), graph(base, "gatesdec"), inner)
    raise ValueError(rep)


def load_examples(path: Path, detected_only: bool = True):
    blob = torch.load(path, weights_only=False)
    exs = blob["examples"]
    return [e for e in exs if e.status == "detected"] if detected_only else exs, blob.get("stats", {})


def tensors(base: str, rep: str):
    from src.vector_data import circuit_tensors
    return circuit_tensors(graph(base, rep))


def v7_sets(reps=BASE_FLOWS, names=None):
    """-> circuits {key: CircuitTensors}, sets {"v7:<rep>:<base>": [examples]}."""
    from src.synth7 import v7_catalogue
    names = list(v7_catalogue()) if names is None else names
    circuits, sets = {}, {}
    for rep in reps:
        for n in names:
            p = BUILD / "v7" / rep / f"{n}.pt"
            if not p.exists():
                continue
            exs, _ = load_examples(p)
            circuits[key(n, rep)] = tensors(n, rep)
            sets[f"v7:{rep}:{n}"] = exs
    return circuits, sets


def reflow_sets(flows=("aig", "gates")):
    circuits, sets = {}, {}
    for flow in flows:
        for c in ISCAS_TRAIN:
            p = BUILD / "reflow" / flow / f"{c}.pt"
            if not p.exists():
                continue
            exs, _ = load_examples(p)
            circuits[key(c, flow)] = tensors(c, flow)
            sets[f"reflow:{flow}:{c}"] = exs
    return circuits, sets
