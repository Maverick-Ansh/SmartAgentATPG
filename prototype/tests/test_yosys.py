"""Verilog really does become a Yosys JSON netlist we can read."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.yosys_parser import (
    SYNTH_FLOWS,
    SequentialCircuitError,
    build_script,
    find_yosys,
    load_netlist,
    synthesize,
    yosys_version,
)

ROOT = Path(__file__).resolve().parent.parent


def test_yosys_is_installed_and_runs():
    assert find_yosys().exists()
    assert "Yosys" in yosys_version()


def test_synthesis_writes_json_script_and_log(tmp_path):
    out = tmp_path / "c17.json"
    synthesize(ROOT / "circuits" / "c17.v", out, top="c17", flow="techmap")
    assert out.exists()
    assert out.with_suffix(".ys").exists()
    assert out.with_suffix(".log").exists()

    doc = json.loads(out.read_text())
    assert "c17" in doc["modules"]
    mod = doc["modules"]["c17"]
    assert mod["cells"] and mod["ports"] and mod["netnames"]


def test_script_is_reproducible_by_hand(tmp_path):
    out = tmp_path / "c17.json"
    script = build_script([ROOT / "circuits" / "c17.v"], "c17", out, "nand")
    assert "read_verilog" in script
    assert "hierarchy -check -top c17" in script
    assert "abc -g NAND" in script
    assert script.strip().endswith(f"write_json {out.as_posix()}")
    # deterministic: same inputs, same script
    assert script == build_script([ROOT / "circuits" / "c17.v"], "c17", out, "nand")


@pytest.mark.parametrize("bad_flow", ["", "synth", "abc9"])
def test_unknown_flow_is_rejected(tmp_path, bad_flow):
    with pytest.raises(ValueError, match="unknown flow"):
        build_script([ROOT / "circuits" / "c17.v"], "c17", tmp_path / "x.json", bad_flow)


def test_missing_source_is_reported(tmp_path):
    with pytest.raises(FileNotFoundError):
        synthesize(tmp_path / "nope.v", tmp_path / "nope.json")


def test_every_flow_produces_a_readable_netlist(synth, circuit, flow):
    _, netlist, path = synth(circuit, flow)
    assert path.exists()
    assert netlist.cells, f"{circuit}/{flow} produced no cells"
    assert netlist.input_ports() and netlist.output_ports()


def test_all_cells_have_port_directions(synth, circuit, flow):
    """The parser must never have to guess which pin is the output."""
    _, netlist, _ = synth(circuit, flow)
    for cell in netlist.cells.values():
        assert cell.output_ports, f"{cell.name} ({cell.type}) has no output port"
        assert cell.input_ports, f"{cell.name} ({cell.type}) has no input port"


def test_c17_nand_flow_reproduces_the_published_netlist(synth):
    """ISCAS-85 c17 is 5 inputs, 2 outputs, 6 NAND gates, 0 inverters."""
    _, netlist, _ = synth("c17", "nand")
    assert len(netlist.input_ports()) == 5
    assert len(netlist.output_ports()) == 2
    assert len(netlist.cells) == 6
    assert {c.type for c in netlist.cells.values()} == {"$_NAND_"}


def test_top_module_is_found_without_being_told(synth):
    _, _, path = synth("c17", "techmap")
    assert load_netlist(path).name == "c17"


def test_ambiguous_top_is_an_error(tmp_path):
    doc = {"modules": {"a": {"ports": {}, "cells": {}, "netnames": {}},
                       "b": {"ports": {}, "cells": {}, "netnames": {}}}}
    p = tmp_path / "two.json"
    p.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="no unique top"):
        load_netlist(p)


def test_sequential_netlist_is_refused(tmp_path):
    doc = {"modules": {"seq": {
        "attributes": {"top": "00000000000000000000000000000001"},
        "ports": {"d": {"direction": "input", "bits": [2]},
                  "q": {"direction": "output", "bits": [3]}},
        "cells": {"ff": {"type": "$_DFF_P_",
                         "port_directions": {"C": "input", "D": "input",
                                             "Q": "output"},
                         "connections": {"C": [2], "D": [2], "Q": [3]}}},
        "netnames": {}}}}
    p = tmp_path / "seq.json"
    p.write_text(json.dumps(doc))
    with pytest.raises(SequentialCircuitError, match="combinational"):
        load_netlist(p)


def test_unknown_cell_without_port_directions_is_refused(tmp_path):
    doc = {"modules": {"m": {
        "attributes": {"top": "00000000000000000000000000000001"},
        "ports": {}, "netnames": {},
        "cells": {"u1": {"type": "MYCELLX4", "connections": {"A": [2], "Z": [3]}}}}}}
    p = tmp_path / "unknown.json"
    p.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="port_directions"):
        load_netlist(p)


def test_flow_table_covers_the_documented_flows():
    assert set(SYNTH_FLOWS) == {"techmap", "gates", "nand", "aig", "coarse"}


def test_only_the_coarse_flow_skips_techmap(tmp_path):
    src = [ROOT / "circuits" / "c17.v"]
    for flow in SYNTH_FLOWS:
        script = build_script(src, None, tmp_path / "x.json", flow)
        assert ("techmap" in script) == (flow != "coarse"), flow
