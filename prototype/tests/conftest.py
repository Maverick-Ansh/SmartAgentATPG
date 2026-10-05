"""Shared fixtures. Synthesis is cached per session: yosys is the slow part."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.graph_builder import build_graph                       # noqa: E402
from src.yosys_parser import SYNTH_FLOWS, load_netlist, synthesize  # noqa: E402

FLOWS = sorted(SYNTH_FLOWS)
CIRCUITS = ["c17", "c17_gates", "mux_xor"]


@pytest.fixture(scope="session")
def netlist_dir(tmp_path_factory) -> Path:
    return tmp_path_factory.mktemp("netlists")


@pytest.fixture(scope="session")
def synth(netlist_dir):
    """synth(circuit, flow) -> (CircuitGraph, Netlist, json_path), memoised."""
    cache = {}

    def _synth(circuit: str, flow: str = "techmap"):
        key = (circuit, flow)
        if key not in cache:
            src = ROOT / "circuits" / f"{circuit}.v"
            path = synthesize(src, netlist_dir / f"{circuit}_{flow}.json", flow=flow)
            netlist = load_netlist(path)
            cache[key] = (build_graph(netlist, flow=flow), netlist, path)
        return cache[key]

    return _synth


@pytest.fixture(scope="session")
def c17(synth):
    """c17 under the default structure-preserving flow."""
    return synth("c17", "techmap")[0]


@pytest.fixture(scope="session")
def c17_nand(synth):
    """c17 mapped to NAND only: the canonical published ISCAS-85 netlist."""
    return synth("c17", "nand")[0]


@pytest.fixture(scope="session")
def c17_gates(synth):
    """The published 6-NAND c17 instantiated gate by gate: structure AND names."""
    return synth("c17_gates", "techmap")[0]


@pytest.fixture(params=FLOWS, scope="session")
def flow(request) -> str:
    return request.param


@pytest.fixture(params=CIRCUITS, scope="session")
def circuit(request) -> str:
    return request.param
