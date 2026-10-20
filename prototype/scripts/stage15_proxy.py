"""Stage 15 ablation: what an adapted checkpoint's own vectors do on the escalated faults.

    python scripts/stage15_proxy.py --circuit c3540 --flow techmap --label Z=results/stage10/... \
        --label L300on=results/stage15_18/ckpt/abl_L300on/c3540_techmap_strict_s0.pt ... --out abl_c3540

The adapted model enters SmartPODEM in two places: its 33 pre-search vectors (the model's
vector + 32 flips) and the backtrace guidance of the search that follows. The first is
cheap to measure exactly, so the step / determinism / validation-size ablation compares
checkpoints on it: for every escalated fault (screen ABORTED) of the circuit, 1-shot exact
detection of the model's vector and 33-lane detection (`neural_candidates`, as in the bench).
The full guided search is run only for the configuration that is kept (Stage 16).

This reads escalated faults, so it is a development measurement: it is run on the techmap
netlists only (Stage 14's discovery set). The gates netlists and the new designs (Stage 17)
stay untouched until the recipe is frozen. -> results/stage15_18/proxy/<out>.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--circuit", required=True)
    ap.add_argument("--flow", default="techmap")
    ap.add_argument("--label", action="append", required=True, help="name=checkpoint path")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--flip-budget", type=int, default=32)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import numpy as np
    import torch
    torch.set_num_threads(1)
    import stage6_train as s6
    from stage15_common import OUT, load_graph, md5, screen_records
    from src.dataset import DRIVE
    from src.fault import IndicatorFaultEncoder, enumerate_faults
    from src.hybrid_podem import DETECTED, PROVEN_UNTESTABLE, neural_candidates, presearch
    from src.refine import relevant_pis
    from src.vector_data import circuit_tensors

    t0 = time.perf_counter()
    c = a.circuit
    g = load_graph(c, a.flow)
    order = g.topo_order()
    faults = enumerate_faults(g)
    fast = screen_records(c, a.flow)
    esc = [i for i in sorted(fast) if fast[i]["status"] not in (DETECTED, PROVEN_UNTESTABLE)]
    for i in esc:
        assert faults[i].describe(g) == fast[i]["fault"], (c, i)
    enc = IndicatorFaultEncoder()
    fxs = [torch.from_numpy(enc(g, faults[i])) for i in esc]
    rel = [relevant_pis(g, faults[i]) for i in esc]
    ct = circuit_tensors(g)
    N, P = ct.num_nodes, ct.num_pis
    dev = torch.device(a.device)
    ctd = ct.to(dev)
    out = dict(circuit=c, flow=a.flow, escalated=len(esc), esc_idx=esc, models={})
    for lab in a.label:
        name, path = lab.split("=", 1)
        model = s6.load_policy(ROOT / path, in_dim=31, device=dev)
        rels = model.relations
        memo = {}
        if hasattr(model.encoder, "schedules"):
            orig = model.encoder.schedules

            def cached(edge_index, n, _orig=orig, _memo=memo):
                key = (edge_index[DRIVE].data_ptr(), n)
                if key not in _memo:
                    _memo[key] = _orig(edge_index, n)
                return _memo[key]
            model.encoder.schedules = cached
        probs = []
        with torch.no_grad():
            for k in range(0, len(esc), a.batch):
                B = len(fxs[k:k + a.batch])
                x = torch.cat([torch.cat([ctd.x_struct.repeat(B, 1),
                                          torch.cat(fxs[k:k + B]).to(dev, torch.float32)], 1)])
                ei = {r: torch.cat([ctd.edge_index[r] + j * N for j in range(B)], 1) for r in rels}
                logits = model(x, ctd.node_type.repeat(B), ei, ctd.is_pi.repeat(B))
                probs += list(torch.sigmoid(logits.float()).view(B, P).cpu().numpy().astype(np.float64))
        d1, d33 = [], []
        for i, p, r in zip(esc, probs, rel):
            cands = neural_candidates(p, r, a.flip_budget)
            ps = presearch(g, faults[i], cands, order=order)
            d1.append(int(ps["shot_detected"]))
            d33.append(int(ps["detected"]))
        out["models"][name] = dict(ckpt=path, md5=md5(ROOT / path), det1=d1, det33=d33,
                                   det1_n=sum(d1), det33_n=sum(d33))
        print(c, name, f"det1 {sum(d1)}/{len(esc)} det33 {sum(d33)}/{len(esc)}", flush=True)
    out["wall_s"] = time.perf_counter() - t0
    p = OUT / "proxy" / f"{a.out}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out))
    print("PROXY15_DONE", c, a.out, f"{out['wall_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
