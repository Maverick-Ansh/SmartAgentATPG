"""Detection vs a constant logit offset b (decode sigmoid(z + b) >= 0.5), per set.

A diagnostic of the output prior, not a selection: b is swept, nothing is chosen
on test. Also 'balanced' decode: per (circuit, fault) shift so that the median PI
logit is 0 (half the PIs 1), a label-free, circuit-free rule.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from hgat_sweep import load  # noqa
from src.vector_data import circuit_tensors, split_by_site, collate  # noqa
from src.simulate import detect_lanes  # noqa
import stage6_train as s6  # noqa

HELD = ["c2670", "c3540", "c5315", "c7552", "c6288"]
TRAIN = ["c17", "c432", "c499", "c880", "c1355", "c1908"]
ckpt, which = Path(sys.argv[1]), sys.argv[2]
SHIFTS = [-1.0, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0]


def det_of(name):
    return [e for e in torch.load(ROOT / "build" / "stage4" / f"{name}.pt", weights_only=False)["examples"]
            if e.status == "detected"]


cts, pool = {}, []
for c in TRAIN + HELD:
    cts[c] = circuit_tensors(load(c, "techmap", ROOT / "build" / "iscas85"))
for c in TRAIN:
    pool += det_of(c)
_, _, test = split_by_site(pool, seed=0)
sets = {"familiar": test}
for c in HELD:
    sets[c] = det_of(c)
ck = torch.load(ckpt, map_location="cpu", weights_only=False)
in_dim = cts["c17"].x_struct.size(1) + test[0].fault_x.size(1)
if which == "best":
    pol = s6.load_policy(ckpt, in_dim, "cpu")
else:
    a = ck["args"]
    pol = s6.make_policy(s6.encoder_of(a), a.get("head", "independent"), in_dim, a.get("seed", 0))
    pol.load_state_dict(ck["current"], strict=True)
    pol.eval()

res = {}
with torch.no_grad():
    for name, items in sets.items():
        by_c = defaultdict(list)
        for e in items:
            by_c[e.circuit].append(e)
        hits = defaultdict(int)
        n = 0
        for c, its in by_c.items():
            logits = []
            for i in range(0, len(its), 16):
                ch = its[i:i + 16]
                b = collate(ch, cts, pol.relations, "cpu")
                lg = pol(b["x"], b["node_type"], b["edge_index"], b["is_pi"])
                cnt = torch.bincount(b["pi_graph"], minlength=len(ch)).tolist()
                logits += list(torch.split(lg, cnt))
            faults = [e.fault for e in its]
            for s in SHIFTS:
                vecs = [((L + s) >= 0).long().tolist() for L in logits]
                hits[s] += sum(detect_lanes(cts[c].graph, faults, vecs)[0])
            vecs = [((L - L.median()) >= 0).long().tolist() for L in logits]
            hits["median"] += sum(detect_lanes(cts[c].graph, faults, vecs)[0])
            n += len(its)
        res[name] = {str(k): round(100 * v / n, 1) for k, v in hits.items()}
        print(name, res[name], flush=True)
held = {k: round(sum(res[c][k] * len(sets[c]) for c in HELD) / sum(len(sets[c]) for c in HELD), 1)
        for k in res["c2670"]}
print("HELD-ALL", held)
