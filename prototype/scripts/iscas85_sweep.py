"""Every ISCAS-85 circuit through the whole pipeline, checked against its .bench.

    python scripts/iscas85_sweep.py                        all 11 circuits, all flows
    python scripts/iscas85_sweep.py c432 c880 --flows techmap --faults 50

For each (circuit, synthesis flow):

  1. .bench -> Verilog -> Yosys JSON -> CircuitGraph -> HeteroData, timed.
  2. EQUIVALENCE. `--width` random patterns, simulated on the graph and, with
     no Yosys and no graph code involved, on the .bench file itself. Compared
     at every primary output and at every node whose name is a bench net, so
     a wrong edge anywhere inside the circuit shows up, not only at outputs.
  3. RELATIONS. `check_heterodata`: PyG validation, JUSTIFY is DRIVE reversed.
  4. FAULTS, a seeded sample. For each: FI/FO cones against networkx
     ancestors/descendants; a faulty simulation that must change nothing
     outside FO(s); and the fault-conditioned HeteroData, whose site, polarity,
     cone and faulty-wire columns must say exactly what the Fault says.

Writes results/iscas85_sweep.json and results/iscas85_sweep.md, after every
row, so an interrupted run keeps what it finished.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import networkx as nx
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.bench import bench_to_verilog, eval_bench_words, parse_bench  # noqa: E402
from src.dataset import DRIVE, NODE, check_heterodata, to_heterodata  # noqa: E402
from src.fault import enumerate_faults, fault_cone, faulted_edges  # noqa: E402
from src.graph_builder import CONST, GATE, build_graph  # noqa: E402
from src.simulate import simulate_words  # noqa: E402
from src.yosys_parser import SYNTH_FLOWS, load_netlist, synthesize, yosys_version  # noqa: E402

PREFIX = "G"


def depth(g, order):
    lv = {}
    for nid in order:
        preds = g.predecessors(nid)
        lv[nid] = 1 + max((lv[p] for p in preds), default=-1)
    return max(lv.values())


def bench_net_of(g, po_map, bench):
    """graph node id -> bench net name, for every node that has one."""
    nets = set(bench.inputs) | set(bench.gates)
    out = {}
    for n in g.nodes:
        if n.kind == "PO":
            port = n.name[:-3]
            if port in po_map:
                out[n.id] = po_map[port]
        elif n.name.startswith(PREFIX) and n.name[len(PREFIX):] in nets:
            out[n.id] = n.name[len(PREFIX):]
    return out


def check_one(circuit, flow, bench, verilog, po_map, args, build_dir):
    row = {"circuit": circuit, "flow": flow}
    t0 = time.perf_counter()
    json_path = synthesize(verilog, build_dir / f"{circuit}_{flow}.json", flow=flow)
    row["t_synth_s"] = round(time.perf_counter() - t0, 2)

    t0 = time.perf_counter()
    netlist = load_netlist(json_path)
    g = build_graph(netlist, flow=flow)
    row["t_graph_s"] = round(time.perf_counter() - t0, 3)
    order = g.topo_order()

    kinds = [n.kind for n in g.nodes]
    row.update(
        pis=len(g.pis), pos=len(g.pos), bench_gates=len(bench.gates),
        yosys_cells=len(netlist.cells), nodes=g.num_nodes,
        gates=kinds.count(GATE), consts=kinds.count(CONST),
        drive_edges=g.num_edges, max_fanout=max(n.fanout_count for n in g.nodes),
        depth=depth(g, order),
        gate_types=dict(sorted({t: [n.gate_type for n in g.nodes if n.kind == GATE]
                                .count(t) for t in {n.gate_type for n in g.nodes
                                                    if n.kind == GATE}}.items())),
    )

    # -- 2. equivalence ----------------------------------------------------
    rng = random.Random(args.seed)
    W = args.width
    words = {i: rng.getrandbits(W) for i in bench.inputs}
    ref = eval_bench_words(bench, words, W)
    pi_words = {g.nodes[i].name: words[g.nodes[i].name[len(PREFIX):]] for i in g.pis}
    good = simulate_words(g, pi_words, W, order=order)
    named = bench_net_of(g, po_map, bench)
    bad = [g.nodes[n].name for n, net in named.items() if good[n] != ref[net]]
    po_checked = sum(1 for n in g.pos if n in named)
    row.update(named_nodes_checked=len(named), bench_nets=len(set(bench.inputs) | set(bench.gates)),
               pos_checked=po_checked, mismatches=len(bad), mismatch_examples=bad[:5])

    # -- 3. relations ------------------------------------------------------
    t0 = time.perf_counter()
    data = check_heterodata(to_heterodata(g))
    row["t_hetero_ms"] = round(1000 * (time.perf_counter() - t0), 1)
    row["justify_edges"] = int(data[NODE, "justify", NODE].edge_index.shape[1])
    row["x_shape"] = list(data[NODE].x.shape)

    # -- 4. faults -----------------------------------------------------------
    faults = enumerate_faults(g)
    row["faults"] = len(faults)
    row["fault_sites"] = len({(f.node, f.branch_to) for f in faults})
    sample = faults if len(faults) <= args.faults else \
        random.Random(args.seed).sample(faults, args.faults)
    d = nx.DiGraph()
    d.add_nodes_from(range(g.num_nodes))
    d.add_edges_from((e.src, e.dst) for e in g.edges)
    col = {n: i for i, n in enumerate(data.feature_names)}
    cone_bad = outside = hetero_bad = detected = 0
    for f in sample:
        cone = fault_cone(g, f)
        seed = f.node if f.branch_to is None else f.branch_to
        if cone.fanin != frozenset(nx.ancestors(d, f.node) | {f.node}) or \
           cone.fanout != frozenset(nx.descendants(d, seed) | {seed}):
            cone_bad += 1
        faulty = simulate_words(g, pi_words, W, fault=f, order=order)
        changed = {n for n in faulty if faulty[n] != good[n]}
        if not changed <= cone.fanout:
            outside += 1
        detected += any(faulty[p] != good[p] for p in g.pos)

        fd = to_heterodata(g, f)
        x = fd[NODE].x
        ok = (
            torch.nonzero(x[:, col["fault_present"]]).flatten().tolist() == [f.node]
            and x[f.node, col["fault_sa1" if int(f.stuck_at) else "fault_sa0"]] == 1
            and x[:, col["fault_sa0"]].sum() + x[:, col["fault_sa1"]].sum() == 1
            and set(torch.nonzero(x[:, col["in_fanin_cone"]]).flatten().tolist()) == set(cone.fanin)
            and set(torch.nonzero(x[:, col["in_fanout_cone"]]).flatten().tolist()) == set(cone.fanout)
            and set(torch.nonzero(fd[NODE, DRIVE, NODE].edge_attr[:, 1]).flatten().tolist())
            == faulted_edges(g, f)
        )
        hetero_bad += not ok
    row.update(faults_checked=len(sample), cone_mismatches=cone_bad,
               changes_outside_fo=outside, hetero_errors=hetero_bad,
               random_detected=round(detected / max(1, len(sample)), 3))
    row["ok"] = not (bad or cone_bad or outside or hetero_bad) and \
        row["justify_edges"] == row["drive_edges"]
    return row


def markdown(rows, meta):
    head = ("| circuit | flow | PI | PO | nodes | gates | DRIVE = JUSTIFY | max fo | depth "
            "| faults | named nets checked | mismatches | faults checked "
            "| cone errs | outside-FO changes | Hetero errs | ok |")
    lines = [f"# ISCAS-85 sweep\n",
             f"{meta['yosys']}; {meta['width']} random patterns per circuit, "
             f"seed {meta['seed']}, up to {meta['faults']} sampled faults.\n",
             head, "|" + "|".join(["---"] * (head.count("|") - 1)) + "|"]
    for r in rows:
        lines.append(
            f"| {r['circuit']} | {r['flow']} | {r['pis']} | {r['pos']} | {r['nodes']} "
            f"| {r['gates']} | {r['drive_edges']} | {r['max_fanout']} | {r['depth']} "
            f"| {r['faults']} | {r['named_nodes_checked']} | {r['mismatches']} "
            f"| {r['faults_checked']} | {r['cone_mismatches']} | {r['changes_outside_fo']} "
            f"| {r['hetero_errors']} | {'yes' if r['ok'] else '**NO**'} |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("circuits", nargs="*")
    ap.add_argument("--flows", nargs="+", default=sorted(SYNTH_FLOWS),
                    choices=sorted(SYNTH_FLOWS))
    ap.add_argument("--width", type=int, default=2048, help="random patterns")
    ap.add_argument("--faults", type=int, default=200, help="faults sampled per row")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "results" / "iscas85_sweep"))
    args = ap.parse_args()

    bench_dir = ROOT / "circuits" / "iscas85"
    names = args.circuits or sorted(
        (p.stem for p in bench_dir.glob("*.bench")), key=lambda s: int(s[1:]))
    build_dir = ROOT / "build" / "iscas85"
    build_dir.mkdir(parents=True, exist_ok=True)
    meta = {"yosys": yosys_version().split(" (")[0], "width": args.width,
            "faults": args.faults, "seed": args.seed, "flows": args.flows}
    rows = []
    for c in names:
        bench = parse_bench(bench_dir / f"{c}.bench")
        src, po_map = bench_to_verilog(bench, PREFIX)
        verilog = build_dir / f"{c}.v"
        verilog.write_text(src)
        for flow in args.flows:
            t0 = time.perf_counter()
            r = check_one(c, flow, bench, verilog, po_map, args, build_dir)
            r["t_total_s"] = round(time.perf_counter() - t0, 1)
            rows.append(r)
            print(f"{c:6} {flow:8} nodes={r['nodes']:>6} edges={r['drive_edges']:>6} "
                  f"named={r['named_nodes_checked']:>5} mism={r['mismatches']} "
                  f"faults={r['faults_checked']:>3}/{r['faults']:<6} cone={r['cone_mismatches']} "
                  f"outFO={r['changes_outside_fo']} het={r['hetero_errors']} "
                  f"det={r['random_detected']:.2f} {'OK' if r['ok'] else 'FAIL'} "
                  f"({r['t_total_s']}s)", flush=True)
            out = Path(args.out)
            out.with_suffix(".json").write_text(json.dumps({"meta": meta, "rows": rows}, indent=1))
            out.with_suffix(".md").write_text(markdown(rows, meta))
    failed = [f"{r['circuit']}/{r['flow']}" for r in rows if not r["ok"]]
    print("ALL OK" if not failed else f"FAILED: {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
