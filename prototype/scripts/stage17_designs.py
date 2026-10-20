"""Stage 17, step 0: build and check the N17 designs (no ATPG result is computed here).

    python scripts/stage17_designs.py [--flows techmap gates]

For each design (src/new17.py): md5 of the vendored raw .bench against the registered one,
full-scan core (real8.fullscan), Yosys synthesis per flow, CircuitGraph, and a functional
check of every graph against the core's .bench file evaluated directly (4,096 random
patterns, every primary output; the Stage 7 / Stage 8 check). Then the size facts the
protocol needs before anything is screened: gates, PIs, POs, depth (longest PI -> PO path
in graph nodes), uncollapsed fault count. -> results/stage15_18/designs.json
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from stage15_common import OUT, load_graph, md5, netlist_json  # noqa: E402

WIDTH = 4096


def depth(g) -> int:
    lev = {}
    for n in g.topo_order():
        ps = g.predecessors(n)
        lev[n] = 1 + max((lev[p] for p in ps), default=-1)
    return max(lev.values()) if lev else 0


def equivalence(c: str, g) -> int:
    from src.bench import bench_to_verilog, eval_bench_words, parse_bench
    from src.new17 import DIR
    from src.podem import pi_order
    from src.simulate import simulate_words
    b = parse_bench(DIR / f"{c}.bench")
    _, po_map = bench_to_verilog(b)
    rng = random.Random(0)
    words = {i: rng.getrandbits(WIDTH) for i in b.inputs}
    ref = eval_bench_words(b, words, WIDTH)
    names = [g.nodes[p].name for p in pi_order(g)]
    val = simulate_words(g, {n: words[n[1:]] for n in names}, WIDTH)
    bad = sum(val[o] != ref[po_map[g.nodes[o].name[:-len(".PO")]]] for o in g.pos)
    if bad or len(g.pos) != len(po_map):
        raise AssertionError(f"{c} ({g.flow}): {bad} primary outputs differ from the .bench "
                             f"({len(g.pos)} graph POs, {len(po_map)} bench outputs)")
    return len(g.pos)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flows", nargs="+", default=["techmap", "gates"])
    a = ap.parse_args()
    from src import new17
    from src.fault import enumerate_faults
    stats = new17.write_all()
    out = {}
    for c, st in stats.items():
        out[c] = dict(st, core_md5=md5(new17.DIR / f"{c}.bench"), flows={})
        for flow in a.flows:
            t0 = time.perf_counter()
            g = load_graph(c, flow)
            synth_s = time.perf_counter() - t0
            npo = equivalence(c, g)
            row = dict(nodes=g.num_nodes, gates=len(g.gates()), pis=len(g.pis), pos=npo, depth=depth(g),
                       faults=len(enumerate_faults(g)), netlist_md5=md5(netlist_json(c, flow)),
                       build_s=round(synth_s, 1), equivalence="4096 random patterns, all POs equal")
            out[c]["flows"][flow] = row
            print(c, flow, json.dumps(row), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "designs.json").write_text(json.dumps(out, indent=1))
    print("DESIGNS17_DONE", flush=True)


if __name__ == "__main__":
    main()
