"""The HGAT encoder on every ISCAS-85 circuit under every synthesis flow.

    python scripts/hgat_sweep.py                          all 11 circuits x 5 flows
    python scripts/hgat_sweep.py c432 c7552 --flows techmap --faults 20 --layers 8

For each (circuit, flow), with a seeded, untrained encoder:

  1. CONTRACT. Stage 2 HeteroData in, [N, d] embeddings out, all finite, for a
     seeded sample of faults. Attention sums to 1 over every (relation,
     target) that has neighbours, and is absent where there are none.
  2. FAULTS. Every sampled fault gets a distinct embedding matrix.
  3. COST. Forward time with no grad (median), and one full training step
     (forward + backward) on the whole graph, on this machine's CPU.
  4. REACH. How many layers the encoder needs before a fault site and its
     whole cone can exchange information. For each sampled fault, the cone
     radius is the largest hop distance from the site to a node of FI(s)
     (backward) or FO(s) (forward). With L layers, `cone seen` is the
     fraction of cone nodes within L hops of the site. This is the number
     graph construction warned about: name-preserving flows inflate depth.

Writes results/hgat_sweep.json and results/hgat_sweep.md after every row.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from collections import deque
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.bench import bench_to_verilog, parse_bench  # noqa: E402
from src.dataset import check_heterodata, to_heterodata  # noqa: E402
from src.fault import enumerate_faults, fault_cone  # noqa: E402
from src.graph_builder import build_graph  # noqa: E402
from src.hgat import HGATEncoder  # noqa: E402
from src.yosys_parser import SYNTH_FLOWS, load_netlist, synthesize  # noqa: E402

CIRCUITS = ["c17", "c432", "c499", "c880", "c1355", "c1908", "c2670",
            "c3540", "c5315", "c6288", "c7552"]


def load(circuit, flow, build_dir):
    path = build_dir / f"{circuit}_{flow}.json"
    if not path.exists():
        src, _ = bench_to_verilog(parse_bench(ROOT / "circuits" / "iscas85" / f"{circuit}.bench"))
        v = build_dir / f"{circuit}.v"
        v.write_text(src)
        synthesize(v, path, flow=flow)
    return build_graph(load_netlist(path), flow=flow)


def hops(g, start, step):
    dist, q = {start: 0}, deque([start])
    while q:
        n = q.popleft()
        for m in step(n):
            if m not in dist:
                dist[m] = dist[n] + 1
                q.append(m)
    return dist


def cone_distances(g, f):
    """Hop distance from the fault node to every node of FI(s) u FO(s)."""
    cone = fault_cone(g, f)
    fwd = hops(g, f.node, g.successors)
    bwd = hops(g, f.node, g.predecessors)
    d = [fwd[n] for n in cone.fanout if n in fwd] + [bwd[n] for n in cone.fanin if n in bwd]
    return d or [0]


def check_one(circuit, flow, args, build_dir):
    g = load(circuit, flow, build_dir)
    rng = random.Random(args.seed)
    faults = enumerate_faults(g)
    sample = rng.sample(faults, min(args.faults, len(faults)))
    torch.manual_seed(args.seed)
    enc = HGATEncoder(in_dim=31, hidden=args.hidden, num_layers=args.layers).eval()

    row = {"circuit": circuit, "flow": flow, "nodes": g.num_nodes, "edges": g.num_edges,
           "faults": len(faults), "sampled": len(sample), "out_dim": enc.output_dim}
    seen, att_err, finite, times, radii, covered = set(), 0.0, True, [], [], []
    for f in sample:
        d = check_heterodata(to_heterodata(g, f))
        with torch.no_grad():
            t0 = time.perf_counter()
            h, att = enc(d, return_attention=True)
            times.append(time.perf_counter() - t0)
        assert h.shape == (g.num_nodes, enc.output_dim)
        finite &= bool(torch.isfinite(h).all())
        seen.add(h.numpy().tobytes())
        for layer_att in att:
            for ei, alpha in layer_att.values():
                s = torch.zeros(g.num_nodes, alpha.size(1)).index_add_(0, ei[1], alpha)
                has = torch.zeros(g.num_nodes, dtype=torch.bool)
                has[ei[1]] = True
                att_err = max(att_err, float((s[has] - 1).abs().max()),
                              float(s[~has].abs().max()) if (~has).any() else 0.0)
        dist = cone_distances(g, f)
        radii.append(max(dist))
        covered.append(sum(x <= args.layers for x in dist) / len(dist))

    # one training step on the whole graph: forward + backward + Adam
    enc.train()
    opt = torch.optim.Adam(enc.parameters(), lr=1e-3)
    d = to_heterodata(g, sample[0])
    t0 = time.perf_counter()
    opt.zero_grad()
    enc(d).pow(2).mean().backward()
    opt.step()
    row["train_step_ms"] = round(1e3 * (time.perf_counter() - t0), 1)

    row.update({
        "finite": finite,
        "attention_max_err": att_err,
        "distinct": len(seen),
        "forward_ms": round(1e3 * statistics.median(times), 2),
        "cone_radius_median": statistics.median(radii),
        "cone_radius_max": max(radii),
        "cone_seen_mean": round(statistics.mean(covered), 3),
        "ok": finite and att_err < 1e-5 and len(seen) == len(sample),
    })
    return row


def markdown(rows, meta):
    lines = ["# HGAT encoder over ISCAS-85", "",
             f"Untrained, seeded encoder: {meta['layers']} layers, hidden {meta['hidden']}, "
             f"1 head, {meta['params']:,} parameters. {meta['faults']} sampled faults per "
             f"graph. CPU: forward is no-grad median per graph, train step is one forward + "
             f"backward + Adam step on the whole graph.", "",
             f"**{sum(r['ok'] for r in rows)} / {len(rows)} graphs pass** "
             "(finite, attention normalised to 1e-5, every sampled fault distinct).", "",
             "| circuit | flow | nodes | edges | faults | distinct / sampled | attn err | "
             "forward ms | train step ms | cone radius median / max | "
             f"cone seen at L={meta['layers']} |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(
            f"| {r['circuit']} | {r['flow']} | {r['nodes']:,} | {r['edges']:,} | "
            f"{r['faults']:,} | {r['distinct']} / {r['sampled']} | {r['attention_max_err']:.1e} | "
            f"{r['forward_ms']} | {r['train_step_ms']} | "
            f"{r['cone_radius_median']:g} / {r['cone_radius_max']} | "
            f"{100 * r['cone_seen_mean']:.0f}% |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("circuits", nargs="*", default=CIRCUITS)
    ap.add_argument("--flows", nargs="*", default=sorted(SYNTH_FLOWS))
    ap.add_argument("--faults", type=int, default=50)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--build", type=Path, default=ROOT / "build" / "iscas85")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "hgat_sweep")
    ap.add_argument("--resume", action="store_true",
                    help="keep the rows already in --out (same settings) and skip them")
    args = ap.parse_args()
    args.build.mkdir(parents=True, exist_ok=True)
    params = sum(p.numel() for p in
                 HGATEncoder(in_dim=31, hidden=args.hidden, num_layers=args.layers).parameters())
    meta = {"layers": args.layers, "hidden": args.hidden, "faults": args.faults,
            "seed": args.seed, "params": params}
    rows = []
    prev = args.out.with_suffix(".json")
    if args.resume and prev.exists():
        old = json.loads(prev.read_text(encoding="utf-8"))
        if old["meta"] != meta:
            raise SystemExit(f"--resume: {prev} was made with {old['meta']}, not {meta}")
        rows = old["rows"]
        print(f"resuming: {len(rows)} rows kept", flush=True)
    done = {(r["circuit"], r["flow"]) for r in rows}
    for c in args.circuits:
        for flow in args.flows:
            if (c, flow) in done:
                continue
            t0 = time.time()
            r = check_one(c, flow, args, args.build)
            rows.append(r)
            print(f"{c:6s} {flow:8s} n={r['nodes']:5d} ok={r['ok']} distinct={r['distinct']}/"
                  f"{r['sampled']} fwd={r['forward_ms']}ms step={r['train_step_ms']}ms "
                  f"radius={r['cone_radius_median']}/{r['cone_radius_max']} "
                  f"seen={r['cone_seen_mean']} ({time.time() - t0:.0f}s)", flush=True)
            args.out.with_suffix(".json").write_text(json.dumps({"meta": meta, "rows": rows}, indent=1), encoding="utf-8")
            args.out.with_suffix(".md").write_text(markdown(rows, meta), encoding="utf-8", newline="")
    return 0 if all(r["ok"] for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
