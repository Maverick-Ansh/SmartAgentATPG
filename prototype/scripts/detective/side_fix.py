"""Zero-training check: is the side-input requirement worth having?

probes.side_inputs(g, fault) is the project's own exact Stage 3 probe label: per node,
'must be 1' / 'must be 0' if it feeds a gate of FO(s) as a side input. It was only ever
a probe label, never an input feature. Here it overrides bits of a vector, for PIs only,
and never for a PI in FI(site) (those carry the excitation):

  model             the checkpoint's deterministic vector
  model + side      model vector, PI side inputs set to their required value
  random            one uniform vector (64 draws averaged)
  random + side     the same override on uniform vectors
"""
import random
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
from src.fault import fault_cone  # noqa
from src.podem import pi_order  # noqa
from src.probes import side_inputs, NEEDS_0, NEEDS_1  # noqa
import stage6_train as s6  # noqa

HELD = ["c2670", "c3540", "c5315", "c7552", "c6288"]
TRAIN = ["c17", "c432", "c499", "c880", "c1355", "c1908"]
ckpt, which = Path(sys.argv[1]), sys.argv[2]
R = 32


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
S = cts["c17"].x_struct.size(1)
in_dim = S + test[0].fault_x.size(1)
ck = torch.load(ckpt, map_location="cpu", weights_only=False)
if which == "best":
    pol = s6.load_policy(ckpt, in_dim, "cpu")
else:
    a = ck["args"]
    pol = s6.make_policy(s6.encoder_of(a), a.get("head", "independent"), in_dim, a.get("seed", 0))
    pol.load_state_dict(ck["current"], strict=True)
    pol.eval()

rng = random.Random(0)
tot = defaultdict(lambda: defaultdict(float))
with torch.no_grad():
    for name, items in sets.items():
        for i in range(0, len(items), 16):
            ch = items[i:i + 16]
            b = collate(ch, cts, pol.relations, "cpu")
            lg = pol(b["x"], b["node_type"], b["edge_index"], b["is_pi"])
            cnt = torch.bincount(b["pi_graph"], minlength=len(ch)).tolist()
            for e, L in zip(ch, torch.split(lg, cnt)):
                g = cts[e.circuit].graph
                v = (L >= 0).long().tolist()
                lab = side_inputs(g, e.fault)
                fi = fault_cone(g, e.fault).fanin
                fix = {}
                for j, p in enumerate(pi_order(g)):
                    if p in fi:
                        continue
                    if lab[p] == NEEDS_1:
                        fix[j] = 1
                    elif lab[p] == NEEDS_0:
                        fix[j] = 0

                def apply(w):
                    w = list(w)
                    for j, val in fix.items():
                        w[j] = val
                    return w
                rnd = [[rng.randint(0, 1) for _ in v] for _ in range(R)]
                vecs = [v, apply(v)] + rnd + [apply(r) for r in rnd]
                d, _ = detect_lanes(g, [e.fault] * len(vecs), vecs)
                t = tot[name]
                t["n"] += 1
                t["model"] += d[0]
                t["model+side"] += d[1]
                t["random"] += sum(d[2:2 + R]) / R
                t["random+side"] += sum(d[2 + R:]) / R
                t["fixed_pis"] += len(fix)
                t["fixed_changed"] += sum(1 for j, val in fix.items() if v[j] != val)
        t = tot[name]
        print(f"{name:9s} n={int(t['n'])} model {100*t['model']/t['n']:.1f}  model+side {100*t['model+side']/t['n']:.1f}  "
              f"random {100*t['random']/t['n']:.1f}  random+side {100*t['random+side']/t['n']:.1f}  "
              f"PIs set/fault {t['fixed_pis']/t['n']:.1f} (model had {t['fixed_changed']/t['n']:.1f} of them wrong)",
              flush=True)
held = [tot[c] for c in HELD]
n = sum(t["n"] for t in held)
print("HELD-ALL", " ".join(f"{k} {100*sum(t[k] for t in held)/n:.1f}" for k in ("model", "model+side", "random", "random+side")))
