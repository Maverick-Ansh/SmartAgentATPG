"""The strongest correctness test we have: does the graph compute the circuit?

Everything else checks that objects exist and point at each other. These tests
check the meaning. The reference functions below are written from the ISCAS-85
c17 equations and from the mux_xor source, in plain Python, touching none of
the pipeline. If port order, pin naming, edge direction, gate typing, constant
handling or multi-bit splitting were wrong anywhere, the truth tables diverge.
"""

from __future__ import annotations

import pytest

from src.simulate import UnsimulatableGate, all_patterns, outputs, truth_table


def c17_golden(p):
    """ISCAS-85 c17, straight from the .bench file."""
    n10 = 1 - (p["G1"] & p["G3"])
    n11 = 1 - (p["G3"] & p["G6"])
    n16 = 1 - (p["G2"] & n11)
    n19 = 1 - (n11 & p["G7"])
    return {"G22": 1 - (n10 & n16), "G23": 1 - (n16 & n19)}


def mux_xor_golden(p):
    a = (p["a[1]"] << 1) | p["a[0]"]
    b = (p["b[1]"] << 1) | p["b[0]"]
    y = (a ^ b) if p["sel"] else (a & b)
    return {
        "y[0]": y & 1,
        "y[1]": (y >> 1) & 1,
        "parity": p["a[0]"] ^ p["a[1]"] ^ p["b[0]"] ^ p["b[1]"],
        "tied": 0,
        "passthru": p["sel"],
    }


GOLDEN = {"c17": c17_golden, "c17_gates": c17_golden, "mux_xor": mux_xor_golden}


def strip_po(d):
    return {k[:-3] if k.endswith(".PO") else k: v for k, v in d.items()}


def test_graph_computes_the_source_function(synth, circuit, flow):
    g, _, _ = synth(circuit, flow)
    golden = GOLDEN[circuit]
    for pattern in all_patterns(g):
        assert strip_po(outputs(g, pattern)) == golden(pattern), (
            f"{circuit} under flow {flow} disagrees with the reference on {pattern}")


def test_every_flow_yields_the_same_circuit(synth, circuit):
    """Yosys restructures logic. It must never change what the circuit means."""
    tables = {f: truth_table(synth(circuit, f)[0])
              for f in ("techmap", "gates", "nand", "aig", "coarse")}
    reference = tables["techmap"]
    for flow, table in tables.items():
        assert table == reference, f"flow {flow} changed the function"


def test_restructuring_does_change_the_structure(synth):
    """The flows are genuinely different netlists, so the check above has teeth."""
    shapes = {f: (synth("c17", f)[0].num_nodes, synth("c17", f)[0].num_edges)
              for f in ("techmap", "gates", "nand", "aig")}
    assert len(set(shapes.values())) > 1, shapes


def test_simulator_rejects_a_missing_input(c17):
    with pytest.raises(ValueError, match="missing primary inputs"):
        outputs(c17, {"G1": 1})


def test_simulator_refuses_to_guess_at_an_unknown_gate():
    from src.graph_builder import GATE, CircuitGraph, Node
    g = CircuitGraph("odd")
    g.nodes.append(Node(0, "u", "UNKNOWN", GATE))
    g.fanin[0], g.fanout[0] = [], []
    with pytest.raises(UnsimulatableGate):
        outputs(g, {})


def test_exhaustive_simulation_has_a_guard(c17):
    from src.simulate import all_patterns as ap
    with pytest.raises(ValueError, match="capped"):
        list(ap(c17, max_inputs=2))


def test_truth_table_is_complete(c17):
    assert len(truth_table(c17)) == 2 ** len(c17.pis) == 32
