"""Stage 3.5: encoder cost against K, measured alone on the machine.

The probe's own timings are taken while other probe processes share the CPU,
so they are not a clean cost. This script times the bare encoder, one process,
a fixed thread count, on the largest held-out graphs:

    forward    encode() under no_grad, eval mode (what a policy would pay per state)
    fwd+bwd    encode() + sum().backward(), train mode (what one training step pays)

Median of --repeats calls after --warmup calls. Parameters are counted from
the module. Untrained weights: the cost of a step does not depend on the values.

    python scripts/hgat_runtime.py                 # results/hgat_runtime.{json,md}
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src.dataset import to_heterodata  # noqa: E402
from src.hgat import HGATEncoder, unpack_heterodata  # noqa: E402
from hgat_sweep import load  # noqa: E402

CONFIGS = [  # (name, num_steps, shared_weights, input_injection)
    ("hgat:stacked:4", 4, False, False),
    ("hgat:shared:4", 4, True, False),
    ("hgat:shared:8", 8, True, False),
    ("hgat:shared:16", 16, True, False),
    ("hgat:shared:32", 32, True, False),
    ("hgat:inject:16", 16, True, True),
    ("hgat:inject:32", 32, True, True),
    ("hgat:inject:64", 64, True, True),
]


def _time(fn, warmup, repeats, device):
    sync = torch.cuda.synchronize if device.startswith("cuda") else (lambda: None)
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(repeats):
        sync()
        t0 = time.perf_counter()
        fn()
        sync()
        ts.append(time.perf_counter() - t0)
    return 1e3 * statistics.median(ts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--circuits", nargs="*", default=["c432", "c6288", "c7552"])
    ap.add_argument("--flow", default="techmap")
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--repeats", type=int, default=15)
    ap.add_argument("--build", type=Path, default=ROOT / "build" / "iscas85")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "hgat_runtime")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    graphs = {}
    for c in args.circuits:
        g = load(c, args.flow, args.build)
        d = to_heterodata(g)
        x, t, ei, _ = unpack_heterodata(d)
        ei = {r: e.to(args.device) for r, e in ei.items()}
        graphs[c] = (g.num_nodes, sum(1 for _ in g.edges),
                     (x.to(args.device), t.to(args.device), ei, None))
    rows = []
    for name, k, shared, inj in CONFIGS:
        torch.manual_seed(0)
        in_dim = next(iter(graphs.values()))[2][0].size(1)
        enc = HGATEncoder(in_dim, hidden=args.hidden, num_steps=k, shared_weights=shared,
                          input_injection=inj).to(args.device)
        row = dict(config=name, k=k, params=sum(p.numel() for p in enc.parameters()),
                   circuits={})
        for c, (n, e, (x, t, ei, _)) in graphs.items():
            def fwd():
                with torch.no_grad():
                    enc.encode(x, t, ei)

            def fwd_bwd():
                enc.zero_grad(set_to_none=True)
                enc.encode(x, t, ei).sum().backward()

            enc.eval()
            f_ms = _time(fwd, args.warmup, args.repeats, args.device)
            enc.train()
            b_ms = _time(fwd_bwd, args.warmup, args.repeats, args.device)
            row["circuits"][c] = dict(nodes=n, edges=e, forward_ms=f_ms, fwd_bwd_ms=b_ms)
            print(f"{name:16s} {c:6s} N={n:5d} forward {f_ms:7.1f} ms  fwd+bwd {b_ms:7.1f} ms",
                  flush=True)
        rows.append(row)

    meta = dict(flow=args.flow, hidden=args.hidden, threads=args.threads, device=args.device,
                repeats=args.repeats, torch=torch.__version__)
    args.out.with_suffix(".json").write_text(json.dumps({"meta": meta, "rows": rows}, indent=1),
                                             encoding="utf-8")
    cs = list(graphs)
    L = ["# Stage 3.5 encoder runtime", "",
         f"Bare encoder, untrained, hidden {args.hidden}, flow `{args.flow}`, "
         f"device `{args.device}`, {args.threads} torch threads, one process, "
         f"median of {args.repeats} calls "
         f"(torch {torch.__version__}). forward = no_grad eval; fwd+bwd = one "
         "backward through all K steps.", "",
         "Graphs: " + ", ".join(f"{c} ({graphs[c][0]} nodes, {graphs[c][1]} edges)" for c in cs),
         "",
         "| config | K | params | " + " | ".join(f"{c} fwd ms | {c} fwd+bwd ms" for c in cs)
         + " |", "|---|---|---|" + "---|---|" * len(cs)]
    for r in rows:
        L.append(f"| `{r['config']}` | {r['k']} | {r['params']:,} | " + " | ".join(
            f"{r['circuits'][c]['forward_ms']:.1f} | {r['circuits'][c]['fwd_bwd_ms']:.1f}"
            for c in cs) + " |")
    args.out.with_suffix(".md").write_text("\n".join(L) + "\n", encoding="utf-8", newline="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
