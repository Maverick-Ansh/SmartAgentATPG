"""Stage 6.5, Experiment B data: Stage 4 / Stage 6 datasets under another synthesis flow.

    python scripts/stage65_flow_build.py --flow aig --jobs 2

Synthesis (src/yosys_parser.py, the Stage 2 code path; `build/iscas85/*_<flow>.ys`
and `build/synth/*_<flow>.ys` keep the exact scripts):

    read_verilog -icells <c>.v ; hierarchy -check -auto-top ; proc ; flatten ; opt -purge
    techmap ; opt -purge ; <flow step> ; opt -purge ; splitnets -ports ; clean ; check -assert
    write_json <c>_<flow>.json
      techmap: no flow step (Stage 4-6)      aig:   abc -g AND
      gates:   abc -g AND,OR,NAND,NOR,XOR,XNOR   nand: abc -g NAND

For every ISCAS-85 circuit and every generated circuit:
  1. .bench -> Verilog -> Yosys(flow) -> CircuitGraph -> CircuitTensors.
  2. EQUIVALENCE, before anything is trusted: 4,096 random patterns simulated on
     the flow's graph and on the .bench file itself (src/bench.eval_bench_words,
     no Yosys or graph code involved), compared at every primary output; and on
     the techmap graph (Stage 4-6) by PI name. PI order (podem.pi_order, port
     order) must name the same inputs in both. Any mismatch raises.
  3. STRUCTURE: nodes, gate types, depth, fan-out, faults, and how many of the
     techmap netlist's internal net names survive in this flow (abc renames
     every internal net, so fault sites cannot be matched by name).
  4. PODEM targets exactly as Stage 4 / 6 (`build_examples`: every target
     re-simulated under 0- and 1-fill): training ISCAS circuits every fault,
     backtrack limit 2000 (c1355: 200); held-out circuits 500 faults sampled with
     seed 0; generated circuits 400 sampled with seed 0, limit 200.

The fault universe is the flow's own netlist: these faults are NOT the Stage 4
faults with new ids, and no score on them is ever compared with a techmap score
as if the faults were the same (scripts/stage65_flow_map.py builds the subset
that does correspond, primary-input stems and primary-output lines).

Writes build/stage65/<flow>/{stage4,synth}/<c>.pt and results/stage6_5/flow_<flow>_build.json.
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

from src.bench import bench_to_verilog, eval_bench_words, parse_bench  # noqa: E402
from src.fault import enumerate_faults  # noqa: E402
from src.graph_builder import GATE  # noqa: E402
from src.podem import pi_order  # noqa: E402
from src.simulate import simulate_words  # noqa: E402
from src.vector_data import build_examples, circuit_tensors  # noqa: E402
from stage65_data import OUT, data_dirs  # noqa: E402

TRAIN = ["c17", "c432", "c499", "c880", "c1355", "c1908"]
HELDOUT = ["c2670", "c3540", "c5315", "c7552", "c6288"]
WIDTH = 4096


def graph_of(name: str, flow: str):
    import stage6_build
    return stage6_build.load_any(name, flow)


def bench_of(name: str):
    d = ROOT / "circuits" / ("synth" if name.startswith("syn_") else "iscas85")
    return parse_bench(d / f"{name}.bench")


def depth(g):
    lv = {}
    for nid in g.topo_order():
        lv[nid] = 1 + max((lv[p] for p in g.predecessors(nid)), default=-1)
    return max(lv.values())


def equivalence(name: str, g, t, seed: int = 0):
    """Flow graph g vs the .bench file and vs the techmap graph t, at every PO."""
    b = bench_of(name)
    _, po_map = bench_to_verilog(b)
    gp = [g.nodes[p].name for p in pi_order(g)]
    tp = [t.nodes[p].name for p in pi_order(t)]
    if gp != tp:
        raise AssertionError(f"{name}: PI order differs between flows")
    rng = random.Random(seed)
    words = {i: rng.getrandbits(WIDTH) for i in b.inputs}
    ref = eval_bench_words(b, words, WIDTH)
    pw = {n: words[n[1:]] for n in gp}                     # port G<net> <- bench net <net>
    out = {}
    for tag, h in (("flow", g), ("techmap", t)):
        val = simulate_words(h, pw, WIDTH)
        bad = 0
        for o in h.pos:
            port = h.nodes[o].name[:-len(".PO")]
            if val[o] != ref[po_map[port]]:
                bad += 1
        out[f"{tag}_po_mismatch"] = bad
        out[f"{tag}_pos"] = len(h.pos)
    if out["flow_po_mismatch"] or out["techmap_po_mismatch"] or out["flow_pos"] != out["techmap_pos"]:
        raise AssertionError(f"{name}: not equivalent to its .bench: {out}")
    out["patterns"] = WIDTH
    return out


def structure(g, t):
    gates = [n.gate_type for n in g.nodes if n.kind == GATE]
    tnames = {n.name for n in t.nodes if n.kind == GATE}
    gnames = {n.name for n in g.nodes if n.kind == GATE}
    return dict(nodes=g.num_nodes, gates=len(gates), pis=len(g.pis), pos=len(g.pos),
                depth=depth(g), edges=g.num_edges,
                max_fanout=max(n.fanout_count for n in g.nodes),
                gate_types={k: gates.count(k) for k in sorted(set(gates))},
                faults=len(enumerate_faults(g)),
                techmap=dict(nodes=t.num_nodes, depth=depth(t), faults=len(enumerate_faults(t))),
                internal_names_kept=len(tnames & gnames), techmap_internal_names=len(tnames))


def build_one(args):
    name, flow, n_faults, limit, out_dir = args
    t0 = time.time()
    g = graph_of(name, flow)
    t = graph_of(name, "techmap")
    eq = equivalence(name, g, t)
    st = structure(g, t)
    ct = circuit_tensors(g)
    faults = enumerate_faults(g)
    total = len(faults)
    if n_faults and n_faults < total:
        faults = random.Random(0).sample(faults, n_faults)
    exs = build_examples(ct, faults, backtrack_limit=limit)
    stats = {s: sum(e.status == s for e in exs) for s in ("detected", "redundant", "aborted")}
    stats.update(circuit=name, flow=flow, faults_total=total, faults_used=len(exs),
                 seconds=round(time.time() - t0, 1), backtrack_limit=limit,
                 equivalence=eq, structure=st, nodes=g.num_nodes, pis=len(g.pis), pos=len(g.pos))
    torch.save(dict(examples=exs, stats=stats), Path(out_dir) / f"{name}.pt")
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flow", required=True)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    from src.synth_circuits import catalogue, write_all
    write_all(ROOT / "circuits" / "synth")
    (ROOT / "build" / "iscas85").mkdir(parents=True, exist_ok=True)
    iscas_dir, syn_dir = data_dirs(a.flow)
    iscas_dir.mkdir(parents=True, exist_ok=True)
    syn_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for c in TRAIN + HELDOUT:
        jobs.append((c, a.flow, 0 if c in TRAIN else 500, 200 if c == "c1355" else 2000, str(iscas_dir)))
    for n in catalogue():
        jobs.append((n, a.flow, 400, 200, str(syn_dir)))
    if a.only:
        jobs = [j for j in jobs if j[0] in a.only]
    jobs = [j for j in jobs if not (Path(j[4]) / f"{j[0]}.pt").exists()]
    # biggest first so the pool finishes together
    jobs.sort(key=lambda j: -(j[0] in ("c6288", "c7552", "c5315", "c3540", "c2670", "c1908", "c1355")))
    t0 = time.time()
    with Pool(a.jobs) as pool:
        for st in pool.imap_unordered(build_one, jobs):
            print(json.dumps({k: v for k, v in st.items() if k != "structure"}), flush=True)
    rows = []
    for c in TRAIN + HELDOUT:
        rows.append(torch.load(iscas_dir / f"{c}.pt", weights_only=False)["stats"])
    for n in catalogue():
        rows.append(torch.load(syn_dir / f"{n}.pt", weights_only=False)["stats"])
    from src.yosys_parser import yosys_version
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"flow_{a.flow}_build.json").write_text(json.dumps(dict(
        flow=a.flow, yosys=yosys_version(), wall_seconds_this_call=round(time.time() - t0, 1),
        cpu_seconds_total=round(sum(r["seconds"] for r in rows), 1), circuits=rows), indent=1))
    print("FLOW_BUILD_DONE", a.flow, flush=True)


if __name__ == "__main__":
    main()
