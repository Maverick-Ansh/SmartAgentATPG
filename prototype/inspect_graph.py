"""Print the fault-conditioned graph for one circuit and one fault.

    python inspect_graph.py                              canonical c17, G16 SA0
    python inspect_graph.py --fault G11:SA1              a stem fault
    python inspect_graph.py --fault "G11->G16:SA1"       one branch of G11 only
    python inspect_graph.py --json build/c17_techmap.json --fault G19:SA0
    python inspect_graph.py --verilog circuits/c17.v --flow nand --fault G23:SA1

Any Yosys JSON works with --json; it is read as-is. Every line below is read
back out of the objects the pipeline built (CircuitGraph, Fault, FaultCone,
HeteroData), not recomputed a second way. For the longer report with the
Yosys summary, logic levels and exhaustive testability, use
`python -m src.inspect_graph`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.dataset import DRIVE, JUSTIFY, NODE, check_heterodata, to_heterodata  # noqa: E402
from src.fault import Fault, fault_cone  # noqa: E402
from src.graph_builder import CircuitGraph  # noqa: E402
from src.pipeline import load_circuit  # noqa: E402
from src.yosys_parser import DEFAULT_FLOW, SYNTH_FLOWS  # noqa: E402

CATEGORY = {"PI": "INPUT", "PO": "OUTPUT", "GATE": "GATE", "CONST": "CONST"}


def parse_fault(spec: str, g: CircuitGraph) -> Fault:
    """`G16:SA0` is a stem fault, `G11->G16:SA1` a branch fault."""
    site, _, sa = spec.rpartition(":")
    if not site:
        raise SystemExit(f"bad fault {spec!r}; use NODE:SA0 or SRC->DST:SA1")
    src, arrow, dst = site.partition("->")
    return Fault.on(g, src.strip(), sa, dst.strip() if arrow else None)


def names(g: CircuitGraph, ids) -> str:
    return ", ".join(g.nodes[i].name for i in sorted(ids))


def show(g: CircuitGraph, fault: Optional[Fault], source: str) -> None:
    kinds = [n.kind for n in g.nodes]
    print(f"Circuit: {g.name}   source={source}   flow={g.flow or '(as given)'}")
    print(f"  {g.num_nodes} nodes = {kinds.count('PI')} PI + {kinds.count('GATE')} gates"
          f" + {kinds.count('PO')} PO" +
          (f" + {kinds.count('CONST')} const" if 'CONST' in kinds else "") +
          f";  {g.num_edges} DRIVE edges, {g.num_edges} JUSTIFY edges")

    print("\nNodes:")
    print(f"  {'id':>3}  {'category':<8} {'type':<6} {'name':<12} {'yosys name':<14}"
          f"{'fanin':>5} {'fanout':>6}  PI PO")
    for n in g.nodes:
        print(f"  {n.id:>3}: {CATEGORY[n.kind]:<8} "
              f"{n.gate_type if n.kind in ('GATE', 'CONST') else '-':<6} "
              f"{n.name:<12} {str(n.yosys_name or '-'):<14}"
              f"{n.fanin_count:>5} {n.fanout_count:>6}   "
              f"{int(n.is_primary_input)}  {int(n.is_primary_output)}")

    print("\nDRIVE  (source -> destination, signal flow):")
    for e in g.edges:
        pin = "" if g.nodes[e.dst].kind == "PO" else f"   (pin {e.dst_port})"
        print(f"  {g.nodes[e.src].name} -> {g.nodes[e.dst].name}{pin}")

    print("\nJUSTIFY  (destination -> source, the requirement flowing back):")
    for e in g.edges:
        print(f"  {g.nodes[e.dst].name} -> {g.nodes[e.src].name}")

    if fault is not None:
        n = g.nodes[fault.node]
        cone = fault_cone(g, fault)
        print("\nFault:")
        print(f"  target = {n.name}   (node {n.id}, {CATEGORY[n.kind]}"
              f"{' ' + n.gate_type if n.kind == 'GATE' else ''}"
              f", Yosys name {n.yosys_name})")
        print(f"  type   = {fault.stuck_at.name}")
        if fault.is_branch:
            print(f"  kind   = branch: only the wire {n.name} -> "
                  f"{g.nodes[fault.branch_to].name} is stuck")
        else:
            print(f"  kind   = stem: the whole net {n.name}, all "
                  f"{n.fanout_count} branch(es) -> {names(g, g.successors(n.id))}")

        def line(label, ids):
            print(f"  {len(ids):>3}/{g.num_nodes}  {names(g, ids)}")

        print("\nFan-in cone  FI(s)  (everything that can influence the site):")
        line("FI", cone.fanin)
        print("\nFan-out cone  FO(s)  (everything the site can influence):")
        line("FO", cone.fanout)
        print("\nFault cone  FI(s) U FO(s):")
        line("FI U FO", cone.union)
        outside = set(range(g.num_nodes)) - cone.union
        print(f"  outside the cone: {names(g, outside) or '(nothing)'}")
        obs = cone.observable_outputs(g)
        print(f"  observable at   : {names(g, obs) or 'NOTHING (structurally redundant)'}")

    data = check_heterodata(to_heterodata(g, fault))
    x = data[NODE].x
    print("\nHeteroData:")
    print("  " + str(data).replace("\n", "\n  "))
    print(f"  node shape    = {tuple(x.shape)}")
    print(f"  drive edges   = {tuple(data[NODE, DRIVE, NODE].edge_index.shape)}")
    print(f"  justify edges = {tuple(data[NODE, JUSTIFY, NODE].edge_index.shape)}")
    print(f"  JUSTIFY == DRIVE reversed, column for column: "
          f"{bool((data[NODE, JUSTIFY, NODE].edge_index == data[NODE, DRIVE, NODE].edge_index.flip(0)).all())}")
    ns = data.num_structural_features
    cols = data.feature_names
    print(f"  features      = {len(cols)} = {ns} structural + {len(cols) - ns} fault")
    print(f"    structural  : type one-hot ({len(data.gate_types)}), "
          f"{', '.join(c for c in cols[:ns] if not c.startswith('type='))}")
    print(f"    fault       : {', '.join(cols[ns:])}")

    if fault is not None:
        cone = fault_cone(g, fault)
        rows = [fault.node]
        rows += [i for i in sorted(cone.fanin) if i != fault.node][:1]
        rows += [i for i in sorted(cone.fanout) if i != fault.node][:1]
        rows += sorted(set(range(g.num_nodes)) - cone.union)[:1]
        print("\n  fault-conditioned rows (non-zero columns only):")
        for r in rows:
            nz = {cols[c]: round(float(x[r, c]), 3)
                  for c in range(x.shape[1]) if x[r, c] != 0}
            print(f"    {g.nodes[r].name:<8} {nz}")
        print(f"  graph-level   : fault_node={int(data.fault_node)}  "
              f"fault_type={int(data.fault_type)} (0=SA0, 1=SA1)  "
              f"fault_site={data.fault_site!r}")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--json", help="a Yosys JSON netlist, used as-is")
    src.add_argument("--verilog", help="a Verilog source, synthesised first")
    ap.add_argument("--flow", default=None, choices=sorted(SYNTH_FLOWS),
                    help=f"synthesis flow for --verilog (default {DEFAULT_FLOW})")
    ap.add_argument("--top", default=None)
    ap.add_argument("--fault", default="G16:SA0",
                    help="NODE:SA0 | NODE:SA1 | SRC->DST:SA1; 'none' for no fault")
    args = ap.parse_args(argv)

    here = Path(__file__).resolve().parent
    source = args.json or args.verilog or str(here / "circuits" / "c17_gates.v")
    g = load_circuit(source, flow=args.flow, top=args.top,
                     build_dir=here / "build")
    fault = None if args.fault.lower() == "none" else parse_fault(args.fault, g)
    show(g, fault, Path(source).name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
