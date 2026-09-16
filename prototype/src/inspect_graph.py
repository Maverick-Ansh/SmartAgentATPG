"""Run the whole Stage 01 pipeline on one circuit and print what came out.

    python -m src.inspect_graph --verilog circuits/c17.v --flow techmap \
        --fault G11:SA1

Everything printed here is read back out of the objects the pipeline built, not
recomputed a second way, so this doubles as a smoke test: if a section is empty
or wrong, the representation is wrong.
"""

from __future__ import annotations

import argparse
import collections
import sys
from pathlib import Path
from typing import Dict, List, Optional

if __package__ in (None, ""):                      # allow `python inspect_graph.py`
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "src"

from .dataset import DRIVE, JUSTIFY, check_heterodata, to_heterodata
from .fault import Fault, StuckAt, enumerate_faults, fault_cone
from .graph_builder import CONST, GATE, PI, PO, CircuitGraph, build_graph
from .simulate import is_testable
from .yosys_parser import DEFAULT_FLOW, SYNTH_FLOWS, load_netlist, synthesize

RULE = "=" * 78


def head(title: str) -> None:
    print(f"\n{RULE}\n{title}\n{RULE}")


def levels(g: CircuitGraph) -> Dict[int, int]:
    """Longest-path logic depth. Display only, not a model feature yet."""
    lv = {nid: 0 for nid in range(g.num_nodes)}
    for nid in g.topo_order():
        for succ in g.successors(nid):
            lv[succ] = max(lv[succ], lv[nid] + 1)
    return lv


def parse_fault(spec: str, g: CircuitGraph) -> Fault:
    """`G11:SA1` is a stem fault, `G11->G16:SA1` a branch fault."""
    try:
        site, sa = spec.rsplit(":", 1)
    except ValueError:
        raise SystemExit(f"bad fault {spec!r}; use NODE:SA0 or SRC->DST:SA1")
    sa = sa.strip().upper()
    if sa not in ("SA0", "SA1"):
        raise SystemExit(f"bad stuck-at value {sa!r}; use SA0 or SA1")
    stuck = StuckAt[sa]
    if "->" in site:
        a, b = site.split("->", 1)
        return Fault(g.id_of(a.strip()), stuck, g.id_of(b.strip())).validate(g)
    return Fault(g.id_of(site.strip()), stuck).validate(g)


# --------------------------------------------------------------------------
# Sections
# --------------------------------------------------------------------------


def show_netlist(netlist, json_path: Path, flow: str) -> None:
    head(f"1. YOSYS  (flow={flow})")
    print(f"script     : {json_path.with_suffix('.ys')}")
    print(f"json       : {json_path}")
    print(f"module     : {netlist.name}")
    hist = collections.Counter(c.type for c in netlist.cells.values())
    print(f"cells      : {len(netlist.cells)}  " +
          "  ".join(f"{t}x{n}" for t, n in sorted(hist.items())))
    print("ports      : " + ", ".join(
        f"{p.name}({p.direction[:2]})" for p in netlist.ports.values()))
    named = sorted(n for n in netlist.netnames if not n.startswith("$"))
    print(f"named nets : {len(named)}  {named}")


def show_graph(g: CircuitGraph) -> None:
    head("2. CIRCUIT GRAPH")
    kinds = collections.Counter(n.kind for n in g.nodes)
    types = collections.Counter(n.gate_type for n in g.nodes)
    print(f"nodes            : {g.num_nodes}   {dict(sorted(kinds.items()))}")
    print(f"edges (DRIVE)    : {g.num_edges}")
    print(f"edges (JUSTIFY)  : {g.num_edges}   (exact reversal of DRIVE)")
    print(f"node types       : {dict(sorted(types.items()))}")
    print(f"primary inputs   : {[g.nodes[i].name for i in g.pis]}")
    print(f"primary outputs  : {[g.nodes[i].name for i in g.pos]}")
    stems = [n.name for n in g.nodes if g.fanout_count(n.id) > 1]
    print(f"fanout stems     : {stems}")

    head("3. NODES  (id, name, type, kind, fanin, fanout, drivers)")
    print(f"{'id':>3}  {'name':<14}{'type':<8}{'kind':<6}{'fi':>3}{'fo':>4}  drivers")
    for n in g.nodes:
        preds = ",".join(g.nodes[p].name for p in g.predecessors(n.id)) or "-"
        print(f"{n.id:>3}  {n.name:<14}{n.gate_type:<8}{n.kind:<6}"
              f"{g.fanin_count(n.id):>3}{g.fanout_count(n.id):>4}  {preds}")


def show_relations(g: CircuitGraph, limit: int = 12) -> None:
    head("4. RELATIONS  (DRIVE forward, JUSTIFY backward)")
    print(f"{'#':>3}  DRIVE  src --drive--> dst @pin".ljust(46) +
          "JUSTIFY  dst --justify--> src")
    for i, e in enumerate(g.edges):
        s, d = g.nodes[e.src].name, g.nodes[e.dst].name
        pin = "" if g.nodes[e.dst].kind == PO else f".{e.dst_port}"
        fwd = f"{s} --drive--> {d}{pin}"
        rev = f"{d} --justify--> {s}"
        print(f"{i:>3}  {fwd:<46}{rev}")
        if i + 1 == limit and g.num_edges > limit:
            print(f"     ... {g.num_edges - limit} more (both relations)")
            break
    print("\nDRIVE  : signal propagation, what this gate makes happen downstream.")
    print("JUSTIFY: backward requirement, what upstream must do to satisfy me.")
    print("They are separate relations with separate weights, not one")
    print("undirected edge: the D-frontier walks DRIVE, the justification")
    print("frontier walks JUSTIFY, and an HGAT must be able to tell them apart.")


def show_flow_picture(g: CircuitGraph) -> None:
    head("5. SIGNAL FLOW  (PI -> gate -> ... -> PO, by logic level)")
    lv = levels(g)
    by_level: Dict[int, List[int]] = collections.defaultdict(list)
    for nid, l in lv.items():
        by_level[l].append(nid)
    for l in sorted(by_level):
        tag = f"level {l}"
        items = []
        for nid in sorted(by_level[l]):
            n = g.nodes[nid]
            preds = ",".join(g.nodes[p].name for p in g.predecessors(nid))
            items.append(f"{n.name}[{n.gate_type}]" +
                         (f"<-({preds})" if preds else ""))
        print(f"{tag:<9}| " + "   ".join(items))

    # One concrete path, spelled out both ways.
    path = [g.pos[0]]
    while g.predecessors(path[-1]):
        path.append(g.predecessors(path[-1])[0])
    path.reverse()
    names = [f"{g.nodes[i].name}[{g.nodes[i].gate_type}]" for i in path]
    print("\nexample path")
    print("  DRIVE  : " + "  ->  ".join(names))
    print("  JUSTIFY: " + "  ->  ".join(reversed(names)))


def show_fault(g: CircuitGraph, fault: Fault, exhaustive: bool) -> None:
    head("6. FAULT CONDITIONING")
    cone = fault_cone(g, fault)
    n = g.nodes[fault.node]
    print(f"fault            : {fault.describe(g)}")
    print(f"  target node    : id={fault.node}  name={n.name!r}  type={n.gate_type}")
    print(f"  target net     : {n.out_bit}")
    print(f"  fault type     : {fault.stuck_at.name} "
          f"(encoded as fault_sa{int(fault.stuck_at)}=1)")
    print(f"  kind           : {'branch' if fault.is_branch else 'stem'}")
    if fault.is_branch:
        print(f"  faulty wire    : {n.name} -> {g.nodes[fault.branch_to].name} only")
    else:
        outs = [g.nodes[s].name for s in g.successors(fault.node)]
        print(f"  faulty wire    : the whole net, all {len(outs)} branches {outs}")

    def show(label, ids):
        names = sorted(g.nodes[i].name for i in ids)
        print(f"  {label:<14} : {len(names):>3}/{g.num_nodes}  {names}")

    print("\nfault cones")
    show("FI (excite)", cone.fanin)
    show("FO (propagate)", cone.fanout)
    show("FI u FO", cone.union)
    obs = [g.nodes[i].name for i in cone.observable_outputs(g)]
    print(f"  observable at  : {obs or 'NOTHING (structurally redundant)'}")
    if exhaustive:
        print(f"  exhaustive ATPG: "
              f"{'TESTABLE' if is_testable(g, fault) else 'UNTESTABLE'}"
              "   (oracle, not a generator)")

    faults = enumerate_faults(g)
    print(f"\nfull stuck-at list for {g.name}: {len(faults)} faults over "
          f"{len(faults)//2} sites")


def show_heterodata(g: CircuitGraph, fault: Optional[Fault], schema: str) -> None:
    head(f"7. PyG HeteroData  (schema={schema})")
    data = check_heterodata(to_heterodata(g, fault, schema=schema))
    print(data)
    print(f"\nnode types     : {data.node_types}")
    print(f"edge types     : {data.edge_types}")
    print(f"metadata()     : {data.metadata()}")
    print(f"num_nodes      : {data.num_nodes}   num_edges: {data.num_edges}")
    print(f"fault_node     : {int(data.fault_node)}   "
          f"fault_type: {int(data.fault_type)}   "
          f"fault_branch_to: {int(data.fault_branch_to)}")
    print(f"fault_site     : {data.fault_site}")

    nt = data.node_types[0]
    names = data.feature_names
    ns = data.num_structural_features
    print(f"\nfeature columns: {len(names)} "
          f"= {ns} structural + {len(names)-ns} fault")
    print(f"  structural   : {names[:ns]}")
    print(f"  fault        : {names[ns:]}")
    print(f"edge features  : {data.edge_feature_names}")

    print(f"\nexample rows of data[{nt!r}].x  (non-zero columns only)")
    store = data[nt]
    for row in range(min(6, store.x.shape[0])):
        nz = {names[c]: float(store.x[row, c])
              for c in range(store.x.shape[1]) if store.x[row, c] != 0}
        print(f"  {store.name[row]:<14} {nz}")

    for rel in data.edge_types[:2]:
        ei = data[rel].edge_index
        print(f"\ndata[{rel}].edge_index  shape={tuple(ei.shape)}")
        print(f"  {ei[:, :min(8, ei.shape[1])].tolist()}")


# --------------------------------------------------------------------------


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--verilog", default="circuits/c17.v")
    ap.add_argument("--top", default=None)
    ap.add_argument("--flow", default=DEFAULT_FLOW, choices=sorted(SYNTH_FLOWS))
    ap.add_argument("--json", default=None, help="where to write the yosys JSON")
    ap.add_argument("--fault", default=None,
                    help="NODE:SA0 | NODE:SA1 | SRC->DST:SA1 (branch)")
    ap.add_argument("--schema", default="unified", choices=("unified", "typed"))
    ap.add_argument("--exhaustive", action="store_true",
                    help="also report exhaustive testability of the fault")
    ap.add_argument("--max-edges", type=int, default=12)
    args = ap.parse_args(argv)

    verilog = Path(args.verilog)
    json_out = Path(args.json) if args.json else (
        Path("build") / f"{verilog.stem}_{args.flow}.json")

    json_path = synthesize(verilog, json_out, top=args.top, flow=args.flow)
    netlist = load_netlist(json_path, top=args.top)
    g = build_graph(netlist, flow=args.flow)

    show_netlist(netlist, json_path, args.flow)
    show_graph(g)
    show_relations(g, args.max_edges)
    show_flow_picture(g)

    fault = None
    if args.fault:
        fault = parse_fault(args.fault, g)
        show_fault(g, fault, args.exhaustive)

    show_heterodata(g, fault, args.schema)
    print(f"\n{RULE}\nOK: {g.name} [{args.flow}] -> HeteroData validated\n{RULE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
