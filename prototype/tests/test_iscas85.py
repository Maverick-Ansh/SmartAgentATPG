"""Beyond c17: real ISCAS-85 netlists, checked against their own .bench files.

The full sweep over all eleven circuits and every flow is
`scripts/iscas85_sweep.py` (results in results/). These tests keep a fast
slice of it in the suite, and pin down the two oracles the sweep relies on:
the .bench evaluator and the bit-parallel simulator.
"""

from __future__ import annotations

import random
from pathlib import Path

import pytest

from src.bench import bench_to_verilog, eval_bench_words, parse_bench
from src.dataset import check_heterodata, to_heterodata
from src.fault import enumerate_faults, fault_cone
from src.graph_builder import build_graph
from src.simulate import all_patterns, exhaustive_words, simulate, simulate_words
from src.yosys_parser import load_netlist, synthesize

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "circuits" / "iscas85"


@pytest.fixture(scope="module")
def iscas(tmp_path_factory):
    out = tmp_path_factory.mktemp("iscas")
    cache = {}

    def _get(circuit, flow="techmap"):
        if (circuit, flow) not in cache:
            bench = parse_bench(BENCH / f"{circuit}.bench")
            src, po_map = bench_to_verilog(bench)
            v = out / f"{circuit}.v"
            v.write_text(src)
            path = synthesize(v, out / f"{circuit}_{flow}.json", flow=flow)
            cache[(circuit, flow)] = (build_graph(load_netlist(path), flow), bench, po_map)
        return cache[(circuit, flow)]

    return _get


# --------------------------------------------------------------------------
# The oracles
# --------------------------------------------------------------------------


def test_all_eleven_benches_parse():
    sizes = {p.stem: len(parse_bench(p).gates) for p in BENCH.glob("*.bench")}
    assert sizes == {"c17": 6, "c432": 160, "c499": 202, "c880": 383,
                     "c1355": 546, "c1908": 880, "c2670": 1193, "c3540": 1669,
                     "c5315": 2307, "c6288": 2416, "c7552": 3512}


def test_bench_evaluator_is_the_c17_equations():
    b = parse_bench(BENCH / "c17.bench")
    for bits in range(32):
        p = {n: (bits >> k) & 1 for k, n in enumerate(b.inputs)}
        v = eval_bench_words(b, p, 1)
        n10, n11 = 1 - (p["1"] & p["3"]), 1 - (p["3"] & p["6"])
        n16, n19 = 1 - (p["2"] & n11), 1 - (n11 & p["7"])
        assert (v["22"], v["23"]) == (1 - (n10 & n16), 1 - (n16 & n19))


def test_input_that_is_also_an_output_gets_its_own_port():
    b = parse_bench(BENCH / "c2670.bench")
    src, po_map = bench_to_verilog(b)
    assert po_map["G143_po"] == "143"
    assert "assign G143_po = G143;" in src


@pytest.mark.parametrize("circuit,flow", [("c17", "techmap"), ("c17_gates", "nand"),
                                          ("mux_xor", "coarse")])
def test_word_simulator_matches_the_scalar_one_everywhere(synth, circuit, flow):
    """Every node, every pattern, with no fault and with every fault."""
    g, _, _ = synth(circuit, flow)
    words, width = exhaustive_words(g)
    order = g.topo_order()
    for f in [None] + enumerate_faults(g):
        vw = simulate_words(g, words, width, f, order)
        for k, p in enumerate(all_patterns(g)):
            vs = simulate(g, p, f)
            assert all(((vw[n] >> k) & 1) == vs[n] for n in vs), (circuit, f)


# --------------------------------------------------------------------------
# The pipeline on real benchmarks
# --------------------------------------------------------------------------


@pytest.mark.parametrize("circuit", ["c17", "c432", "c880"])
@pytest.mark.parametrize("flow", ["techmap", "nand"])
def test_graph_matches_the_bench_at_every_named_net(iscas, circuit, flow):
    g, bench, po_map = iscas(circuit, flow)
    W = 1024
    rng = random.Random(1)
    words = {i: rng.getrandbits(W) for i in bench.inputs}
    ref = eval_bench_words(bench, words, W)
    got = simulate_words(g, {g.nodes[i].name: words[g.nodes[i].name[1:]]
                             for i in g.pis}, W)
    nets = set(bench.inputs) | set(bench.gates)
    checked = 0
    for n in g.nodes:
        if n.kind == "PO":
            net = po_map[n.name[:-3]]
        elif n.name.startswith("G") and n.name[1:] in nets:
            net = n.name[1:]
        else:
            continue
        assert got[n.id] == ref[net], f"{circuit}/{flow}: node {n.name}"
        checked += 1
    assert checked >= len(bench.inputs) + len(bench.outputs)
    if flow == "techmap":       # techmap keeps names: check deep, not just the edges
        assert checked > len(bench.inputs) + len(bench.outputs) + len(bench.gates) // 2


@pytest.mark.parametrize("circuit", ["c432", "c880"])
def test_sampled_faults_on_real_circuits(iscas, circuit):
    g, bench, _ = iscas(circuit)
    W = 512
    rng = random.Random(2)
    words = {g.nodes[i].name: rng.getrandbits(W) for i in g.pis}
    order = g.topo_order()
    good = simulate_words(g, words, W, order=order)
    for f in random.Random(3).sample(enumerate_faults(g), 25):
        cone = fault_cone(g, f)
        bad = simulate_words(g, words, W, f, order)
        assert {n for n in bad if bad[n] != good[n]} <= cone.fanout
        check_heterodata(to_heterodata(g, f))
