"""The Stage 4 teacher: PODEM must agree with exhaustive simulation.

PODEM never runs inside the model, but every training target comes from it, so
it is held to the strongest available oracle: on every circuit small enough to
enumerate, "detected" must coincide with `simulate.is_testable` fault by fault,
and every cube must detect under every completion of its don't-cares.
"""

from __future__ import annotations

import itertools
import json
import random
from pathlib import Path

import pytest
import torch

from src.bench import bench_to_verilog, parse_bench
from src.fault import enumerate_faults
from src.graph_builder import build_graph
from src.podem import X, Podem, eval3, pi_order, to_pattern
from src.simulate import _eval, detects, is_testable
from src.vector_data import build_examples, circuit_tensors
from src.yosys_parser import load_netlist, synthesize
from test_toy_netlists import yosys_json

ROOT = Path(__file__).resolve().parent.parent

GATE_PINS = {
    "BUF": ["A"], "NOT": ["A"], "AND": ["A", "B", "C"], "NAND": ["A", "B"],
    "OR": ["A", "B", "C"], "NOR": ["A", "B"], "XOR": ["A", "B", "C"], "XNOR": ["A", "B"],
    "ANDNOT": ["A", "B"], "ORNOT": ["A", "B"], "MUX": ["A", "B", "S"], "NMUX": ["A", "B", "S"],
    "AOI3": ["A", "B", "C"], "OAI3": ["A", "B", "C"],
    "AOI4": ["A", "B", "C", "D"], "OAI4": ["A", "B", "C", "D"],
}


@pytest.mark.parametrize("gate", sorted(GATE_PINS))
def test_eval3_is_exact_three_valued_logic(gate):
    """Binary in -> _eval's answer; with X pins -> the common value of every
    completion, or X exactly when the completions disagree."""
    ports = GATE_PINS[gate]
    for vals in itertools.product((0, 1, X), repeat=len(ports)):
        got = eval3(gate, list(vals), ports)
        unknown = [i for i, v in enumerate(vals) if v == X]
        outs = set()
        for bits in itertools.product((0, 1), repeat=len(unknown)):
            full = list(vals)
            for i, b in zip(unknown, bits):
                full[i] = b
            outs.add(_eval(gate, dict(zip(ports, full))))
        want = outs.pop() if len(outs) == 1 else X
        assert got == want, (gate, vals)


def _agree_with_exhaustive(g, limit=10_000):
    pd = Podem(g)
    for f in enumerate_faults(g):
        r = pd.run(f, backtrack_limit=limit)
        assert r.status != "aborted", f.describe(g)
        assert r.detected == is_testable(g, f), f.describe(g)
        if r.detected:
            free = [g.nodes[p].name for p in g.pis if g.nodes[p].name not in r.cube]
            for bits in itertools.product((0, 1), repeat=min(len(free), 6)):
                pat = dict(r.cube)
                pat.update({n: 0 for n in free})
                pat.update(dict(zip(free, bits)))
                assert detects(g, f, pat), (f.describe(g), r.cube)


@pytest.mark.parametrize("name", ["c17", "c17_gates", "mux_xor"])
def test_podem_matches_exhaustive_on_every_flow(synth, flow, name):
    _agree_with_exhaustive(synth(name, flow)[0])


@pytest.fixture
def toy(tmp_path):
    def _toy(inputs, outputs, cells):
        path = tmp_path / "toy.json"
        path.write_text(json.dumps(yosys_json(inputs, outputs, cells)))
        return build_graph(load_netlist(path))
    return _toy


def test_podem_proves_redundancy(toy):
    """Y = A | (A & B) = A: every fault on B and G1 stuck-at-0 are redundant."""
    g = toy(["A", "B"], {"Y": "G2"}, [
        ("G1", "$_AND_", {"A": "A", "B": "B", "Y": "G1"}),
        ("G2", "$_OR_", {"A": "A", "B": "G1", "Y": "G2"}),
    ])
    pd = Podem(g)
    statuses = {f.describe(g): pd.run(f).status for f in enumerate_faults(g)}
    assert statuses["G1 SA0 (stem)"] == "redundant"
    assert statuses["B SA0 (stem)"] == "redundant" and statuses["B SA1 (stem)"] == "redundant"
    assert statuses["G1 SA1 (stem)"] == "detected"
    _agree_with_exhaustive(g)


def test_podem_on_complex_cells(toy):
    """MUX / ANDNOT / ORNOT / AOI / OAI go through the generic backtrace."""
    g = toy(["A", "B", "C", "D", "S"], {"Y": "G6", "Z": "G7"}, [
        ("G1", "$_MUX_", {"A": "A", "B": "B", "S": "S", "Y": "G1"}),
        ("G2", "$_ANDNOT_", {"A": "G1", "B": "C", "Y": "G2"}),
        ("G3", "$_ORNOT_", {"A": "D", "B": "G1", "Y": "G3"}),
        ("G4", "$_AOI3_", {"A": "G2", "B": "G3", "C": "S", "Y": "G4"}),
        ("G5", "$_OAI4_", {"A": "G4", "B": "A", "C": "C", "D": "G2", "Y": "G5"}),
        ("G6", "$_XNOR_", {"A": "G5", "B": "D", "Y": "G6"}),
        ("G7", "$_NMUX_", {"A": "G4", "B": "G2", "S": "B", "Y": "G7"}),
    ])
    _agree_with_exhaustive(g)


def test_iscas_targets_detect(tmp_path):
    """c432 (36 PIs, too big to enumerate): every accepted target detects. The
    builder re-simulates each cube with both fills and raises otherwise; here
    three random fills more."""
    src, _ = bench_to_verilog(parse_bench(ROOT / "circuits" / "iscas85" / "c432.bench"))
    v = tmp_path / "c432.v"
    v.write_text(src)
    g = build_graph(load_netlist(synthesize(v, tmp_path / "c432.json", flow="techmap")),
                    flow="techmap")
    rng = random.Random(0)
    exs = build_examples(circuit_tensors(g), rng.sample(enumerate_faults(g), 40))
    det = [e for e in exs if e.status == "detected"]
    assert len(det) >= 30
    names = [g.nodes[p].name for p in pi_order(g)]
    for e in det:
        for _ in range(3):
            pat = {n: e.cube.get(n, rng.randint(0, 1)) for n in names}
            assert detects(g, e.fault, pat)


def test_pi_order_is_heterodata_row_order(c17):
    ct = circuit_tensors(c17)
    assert ct.pi_names == [c17.nodes[p].name for p in pi_order(c17)]
    assert pi_order(c17) == sorted(c17.pis)
    v = [1, 0, 1, 1, 0]
    assert to_pattern(c17, v) == dict(zip(ct.pi_names, v))
    with pytest.raises(ValueError):
        to_pattern(c17, v[:-1])


def test_builder_rejects_an_invalid_target(c17, monkeypatch):
    """Never silently accept a target: a corrupted cube must raise."""
    from src import podem as podem_mod
    real = podem_mod.Podem.run

    def corrupt(self, fault, backtrack_limit=1000):
        r = real(self, fault, backtrack_limit)
        if r.detected:
            r.cube = {k: 1 - v for k, v in r.cube.items()}
        return r

    monkeypatch.setattr(podem_mod.Podem, "run", corrupt)
    with pytest.raises(AssertionError, match="does not detect"):
        build_examples(circuit_tensors(c17), enumerate_faults(c17))


def test_c17_examples_all_valid(c17):
    ct = circuit_tensors(c17)
    exs = build_examples(ct, enumerate_faults(c17))
    assert len(exs) == len(enumerate_faults(c17)) and all(e.status == "detected" for e in exs)
    for e in exs:
        assert e.target.shape == (5,) and e.care.dtype == torch.bool and e.care.any()
        assert detects(c17, e.fault, to_pattern(c17, e.target.tolist()))
        assert set(e.cube) == {n for n, c in zip(ct.pi_names, e.care.tolist()) if c}
