"""Stage 4 diagnosis: WHERE does the trained policy succeed and fail?

    python scripts/stage4_analysis.py --run hgat_full_s0 --device cuda:0

Inference only, with a saved best checkpoint. Three cuts of the same
test-fault + held-out-circuit predictions:

  hardness   bin each fault by p_rand, the fraction of 1,024 random vectors
             that detect it. A policy that only detects faults random vectors
             already find has learned little; the hard bins are the test.
  reach      bin each fault by the largest hop distance (DRIVE u JUSTIFY) from
             the fault site to a PI that PODEM had to assign. Beyond K = 32 hops
             that PI's embedding cannot depend on the fault site at all.
  steps      the same weights run for K' = 8 .. 64 propagation steps at
             inference (a shared encoder allows it), test-fault set only.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src.podem import pi_order  # noqa: E402
from src.vector_data import collate, detected_by, pi_hops_from, random_detect_prob  # noqa: E402
from stage4_train import DATA, eval_sets, load_data, make_model  # noqa: E402

HARD_BINS = [(0, 0.01), (0.01, 0.05), (0.05, 0.2), (0.2, 0.5), (0.5, 1.01)]
HOP_BINS = [(0, 9), (9, 17), (17, 33), (33, 65), (65, 10 ** 9)]


@torch.no_grad()
def vectors(model, items, cdev, dev, steps=None, bs=32):
    out = []
    for i in range(0, len(items), bs):
        chunk = items[i:i + bs]
        b = collate(chunk, cdev, model.relations, dev)
        h = model.encoder.encode(b["x"], b["node_type"], b["edge_index"], num_steps=steps)
        p = torch.sigmoid(model.head(h[b["is_pi"]])).cpu()
        counts = torch.bincount(b["pi_graph"].cpu(), minlength=len(chunk)).tolist()
        out += [(q >= 0.5).long().tolist() for q in torch.split(p, counts)]
    return out


def binned(vals, det, prand, bins):
    rows = []
    for lo, hi in bins:
        m = (vals >= lo) & (vals < hi)
        if m.sum():
            rows.append(dict(bin=f"[{lo}, {hi if hi < 10 ** 8 else 'inf'})", n=int(m.sum()),
                             model=float(det[m].mean()), random=float(prand[m].mean())))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="hgat_full_s0")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    ck = torch.load(DATA / "ckpt" / f"{a.run}.pt", weights_only=False)
    args = ck["args"]
    heldout = [c for c in args["heldout"] if (DATA / f"{c}.pt").exists()]
    circuits, train, val, test, heldout_sets, _ = load_data(heldout)
    dev = torch.device(a.device)
    cdev = {c: ct.to(dev) for c, ct in circuits.items()}
    in_dim = circuits["c17"].x_struct.size(1) + train[0].fault_x.size(1)
    model = make_model(args["variant"], in_dim, args["seed"]).to(dev)
    model.load_state_dict(ck["state"])
    model.eval()
    k = model.encoder.num_steps

    res = dict(run=a.run, K=k)
    for name, items in eval_sets(test, heldout_sets).items():
        group = "test-fault" if name == "test-fault" else "test-circuit"
        v = vectors(model, items, cdev, dev)
        det = np.array([detected_by(circuits[e.circuit], e.fault, x) for e, x in zip(items, v)])
        pr = np.zeros(len(items))
        hop = np.zeros(len(items))
        for c in {e.circuit for e in items}:
            idx = [i for i, e in enumerate(items) if e.circuit == c]
            g = circuits[c].graph
            pr[idx] = random_detect_prob(g, [items[i].fault for i in idx], width=1024, seed=0)
            order = pi_order(g)
            for i in idx:
                hops = pi_hops_from(g, items[i].fault.node)
                care = [order[j] for j, cb in enumerate(items[i].care.tolist()) if cb]
                hop[i] = max(hops.get(p, 10 ** 9) for p in care)
        r = res.setdefault(group, dict(det=[], pr=[], hop=[]))
        r["det"] += det.tolist()
        r["pr"] += pr.tolist()
        r["hop"] += hop.tolist()
    for group in ("test-fault", "test-circuit"):
        r = res[group]
        det, pr, hop = (np.array(r[x]) for x in ("det", "pr", "hop"))
        res[group] = dict(n=len(det), detection=float(det.mean()), random=float(pr.mean()),
                          hardness=binned(pr, det, pr, HARD_BINS),
                          reach=binned(hop, det, pr, HOP_BINS),
                          care_pi_beyond_K=float((hop > k).mean()))
    rows = []
    for steps in (8, 16, 24, 32, 48, 64):
        v = vectors(model, test, cdev, dev, steps=steps)
        rows.append(dict(steps=steps, detection=float(np.mean(
            [detected_by(circuits[e.circuit], e.fault, x) for e, x in zip(test, v)]))))
    res["inference_steps"] = rows
    out = ROOT / "results" / "stage4" / f"analysis_{a.run}.json"
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
