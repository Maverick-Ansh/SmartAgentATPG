"""(circuit + fault) -> fault-conditioned HeteroData, in one call.

This is the whole contract of graph construction:

    data = fault_conditioned_graph("build/c17_techmap.json", "G16", "SA0")

`circuit` may be a Yosys JSON netlist (taken as-is, whatever produced it), a
Verilog file (synthesised first, under a named flow), or an already built
`CircuitGraph`. Everything below is a thin composition of the modules that do
the work; nothing here adds behaviour of its own.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

from torch_geometric.data import HeteroData

from .dataset import check_heterodata, to_heterodata
from .fault import Fault, FaultEncoder
from .graph_builder import CircuitGraph, build_graph
from .yosys_parser import DEFAULT_FLOW, load_netlist, synthesize

VERILOG_SUFFIXES = (".v", ".sv", ".vh")

Circuit = Union[str, Path, CircuitGraph]


def load_circuit(
    source: Circuit,
    flow: Optional[str] = None,
    top: Optional[str] = None,
    build_dir: Union[str, Path] = "build",
) -> CircuitGraph:
    """Yosys JSON, Verilog, or a CircuitGraph -> CircuitGraph."""
    if isinstance(source, CircuitGraph):
        return source
    path = Path(source)
    if path.suffix.lower() == ".json":
        # Someone else ran Yosys. The flow is whatever they say it was.
        return build_graph(load_netlist(path, top=top), flow=flow)
    if path.suffix.lower() in VERILOG_SUFFIXES:
        flow = flow or DEFAULT_FLOW
        json_out = Path(build_dir) / f"{path.stem}_{flow}.json"
        return build_graph(load_netlist(
            synthesize(path, json_out, top=top, flow=flow), top=top), flow=flow)
    raise ValueError(f"{path}: expected a Yosys .json or a Verilog source")


def fault_conditioned_graph(
    circuit: Circuit,
    target_node,
    fault_type,
    branch_to=None,
    schema: str = "unified",
    fault_encoder: Optional[FaultEncoder] = None,
    flow: Optional[str] = None,
    top: Optional[str] = None,
) -> HeteroData:
    """The Stage 02 deliverable: a validated HeteroData(G, fault)."""
    g = load_circuit(circuit, flow=flow, top=top)
    fault = Fault.on(g, target_node, fault_type, branch_to)
    return check_heterodata(
        to_heterodata(g, fault, schema=schema, fault_encoder=fault_encoder))
