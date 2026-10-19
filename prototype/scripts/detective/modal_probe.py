"""Is 'familiar' performance a per-circuit lookup? A model-free baseline.

modal vector of a circuit = per PI, the majority value PODEM assigns over the TRAINING
faults of that circuit where the PI is a care bit (ties and never-care -> 0).
One constant vector per circuit, no fault information at all.

Familiar: modal from the train split, scored on the 984 test faults.
Held-out (oracle, leave-one-out): modal from the OTHER faults of the same held-out
circuit, i.e. the best a fault-blind per-circuit constant could ever do there.
Also: the fault-conditioned version, modal over training faults of the same polarity
whose site is the same NODE (stem/branch siblings), falling back to the circuit modal.
"""
import sys
from collections import defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from hgat_sweep import load  # noqa
from src.vector_data import circuit_tensors, split_by_site  # noqa
from src.simulate import detect_lanes  # noqa

HELD = ["c2670", "c3540", "c5315", "c7552", "c6288"]
TRAIN = ["c17", "c432", "c499", "c880", "c1355", "c1908"]


def det_of(name):
    return [e for e in torch.load(ROOT / "build" / "stage4" / f"{name}.pt", weights_only=False)["examples"]
            if e.status == "detected"]


def modal(exs, P, skip=None):
    s1 = torch.zeros(P); s0 = torch.zeros(P)
    for e in exs:
        if e is skip:
            continue
        s1 += (e.care & (e.target == 1)).float()
        s0 += (e.care & (e.target == 0)).float()
    return (s1 > s0).long(), s1, s0


def score(ct, items, vec_of):
    vecs = [vec_of(e) for e in items]
    det, _ = detect_lanes(ct.graph, [e.fault for e in items], [v.tolist() for v in vecs])
    agree = tot = 0
    for e, v in zip(items, vecs):
        m = e.care
        agree += int((v[m] == e.target[m]).sum()); tot += int(m.sum())
    return sum(det), len(items), agree, tot


pool, cts = [], {}
for c in TRAIN:
    cts[c] = circuit_tensors(load(c, "techmap", ROOT / "build" / "iscas85"))
    pool += det_of(c)
train, val, test = split_by_site(pool, seed=0)
print("FAMILIAR: constant per-circuit modal vector from the train split")
D = N = A = T = 0
for c in TRAIN:
    tr = [e for e in train if e.circuit == c]
    te = [e for e in test if e.circuit == c]
    if not te:
        continue
    mv, _, _ = modal(tr, cts[c].num_pis)
    d, n, a, t = score(cts[c], te, lambda e: mv)
    D += d; N += n; A += a; T += t
    print(f"  {c:6s} det {100*d/n:5.1f}%  care agree {100*a/max(1,t):5.1f}%  (n {n})")
print(f"  ALL    det {100*D/N:5.1f}%  care agree {100*A/T:5.1f}%  (n {N})")

print("HELD-OUT: leave-one-out modal of the same circuit (an oracle no model has)")
D = N = A = T = 0
for c in HELD:
    ct = circuit_tensors(load(c, "techmap", ROOT / "build" / "iscas85"))
    exs = det_of(c)
    _, s1, s0 = modal(exs, ct.num_pis)

    def loo(e, s1=s1, s0=s0):
        a1 = s1 - (e.care & (e.target == 1)).float()
        a0 = s0 - (e.care & (e.target == 0)).float()
        return (a1 > a0).long()
    d, n, a, t = score(ct, exs, loo)
    D += d; N += n; A += a; T += t
    print(f"  {c:6s} det {100*d/n:5.1f}%  care agree {100*a/max(1,t):5.1f}%  (n {n})")
print(f"  ALL    det {100*D/N:5.1f}%  care agree {100*A/T:5.1f}%  (n {N})")
