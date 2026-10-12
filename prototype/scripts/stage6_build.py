"""Stage 6 data: PODEM targets for the generated circuits (Experiment A).

    python scripts/stage6_build.py --jobs 2 --faults 400 --limit 200

Identical to Stage 4's builder (`stage4_build.build_one`): the techmap flow,
`build_examples` (PODEM + re-simulation of every target under 0- and 1-fill,
a failing target raises), detected / redundant / aborted counted. Differences,
all for cost: a fixed random sample of at most --faults faults per generated
circuit (seed 0) and backtrack limit 200 (Stage 4 used 200 for c1355).
Writes build/stage6/synth/<name>.pt and results/stage6/synth_build.json
(seconds per circuit = the extra PODEM cost of Experiment A).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src.bench import bench_to_verilog, parse_bench  # noqa: E402
from src.fault import enumerate_faults  # noqa: E402
from src.graph_builder import build_graph  # noqa: E402
from src.vector_data import build_examples, circuit_tensors  # noqa: E402
from src.yosys_parser import load_netlist, synthesize  # noqa: E402

SYN_DIR = ROOT / "circuits" / "synth"
SYN_BUILD = ROOT / "build" / "synth"
OUT = ROOT / "build" / "stage6" / "synth"


def load_any(name: str, flow: str = "techmap"):
    """A CircuitGraph by name: generated circuits (syn_*) from circuits/synth,
    ISCAS-85 through the Stage 2 loader (hgat_sweep.load)."""
    if not name.startswith("syn_"):
        from hgat_sweep import load
        return load(name, flow, ROOT / "build" / "iscas85")
    SYN_BUILD.mkdir(parents=True, exist_ok=True)
    path = SYN_BUILD / f"{name}_{flow}.json"
    if not path.exists():
        src, _ = bench_to_verilog(parse_bench(SYN_DIR / f"{name}.bench"))
        v = SYN_BUILD / f"{name}.v"
        v.write_text(src)
        synthesize(v, path, flow=flow)
    return build_graph(load_netlist(path), flow=flow)


def build_one(args):
    name, n_faults, limit = args
    t0 = time.time()
    g = load_any(name)
    ct = circuit_tensors(g)
    faults = enumerate_faults(g)
    total = len(faults)
    if n_faults and n_faults < total:
        faults = random.Random(0).sample(faults, n_faults)
    exs = build_examples(ct, faults, backtrack_limit=limit)
    stats = {s: sum(e.status == s for e in exs) for s in ("detected", "redundant", "aborted")}
    stats.update(circuit=name, nodes=g.num_nodes, pis=len(g.pis), pos=len(g.pos),
                 faults_total=total, faults_used=len(exs),
                 seconds=round(time.time() - t0, 1), backtrack_limit=limit)
    torch.save(dict(examples=exs, stats=stats), OUT / f"{name}.pt")
    return stats


def main():
    from src.synth_circuits import write_all
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--faults", type=int, default=400)
    ap.add_argument("--limit", type=int, default=200)
    a = ap.parse_args()
    names = write_all(SYN_DIR)
    OUT.mkdir(parents=True, exist_ok=True)
    todo = [(n, a.faults, a.limit) for n in names if not (OUT / f"{n}.pt").exists()]
    allstats = []
    t0 = time.time()
    with Pool(a.jobs) as pool:
        for st in pool.imap_unordered(build_one, todo):
            print(json.dumps(st), flush=True)
            allstats.append(st)
    for n in names:                       # include circuits built by an earlier call
        if not any(s["circuit"] == n for s in allstats):
            allstats.append(torch.load(OUT / f"{n}.pt", weights_only=False)["stats"])
    res = ROOT / "results" / "stage6"
    res.mkdir(parents=True, exist_ok=True)
    (res / "synth_build.json").write_text(json.dumps(dict(
        args=vars(a), wall_seconds_this_call=round(time.time() - t0, 1),
        cpu_seconds_total=round(sum(s["seconds"] for s in allstats), 1),
        circuits=sorted(allstats, key=lambda s: s["circuit"])), indent=1))
    print("BUILD_DONE", flush=True)


if __name__ == "__main__":
    main()
