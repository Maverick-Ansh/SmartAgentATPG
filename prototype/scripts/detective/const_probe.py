"""How fault-specific is the model's vector?

constancy  = mean over faults of the share of PIs whose bit equals the circuit's
             modal model bit (1.0 = the same vector for every fault).
PODEM care constancy = the same for PODEM's care bits vs PODEM's per-circuit modal.
surprising bits = care bits whose PODEM value differs from the circuit's TRAIN-split
             modal value (the only bits that carry fault-specific information);
             model accuracy on them vs on 'typical' bits.
"""
import sys
from collections import defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from hgat_sweep import load  # noqa
from src.vector_data import circuit_tensors, split_by_site, collate  # noqa
import stage6_train as s6  # noqa

HELD = ["c2670", "c3540", "c5315", "c7552", "c6288"]
TRAIN = ["c17", "c432", "c499", "c880", "c1355", "c1908"]
ckpt, which = Path(sys.argv[1]), sys.argv[2]


def det_of(name):
    return [e for e in torch.load(ROOT / "build" / "stage4" / f"{name}.pt", weights_only=False)["examples"]
            if e.status == "detected"]


def modal(exs, P):
    s1 = torch.zeros(P); s0 = torch.zeros(P)
    for e in exs:
        s1 += (e.care & (e.target == 1)).float(); s0 += (e.care & (e.target == 0)).float()
    return (s1 > s0).long()


cts, pool = {}, []
for c in TRAIN + HELD:
    cts[c] = circuit_tensors(load(c, "techmap", ROOT / "build" / "iscas85"))
for c in TRAIN:
    pool += det_of(c)
train, _, test = split_by_site(pool, seed=0)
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

print(f"{'set':9s} {'model const':>11s} {'PODEM care const':>16s} | {'acc typical':>11s} {'acc surprising':>14s} {'share surprising':>16s}")
with torch.no_grad():
    for name, items in sets.items():
        by_c = defaultdict(list)
        for e in items:
            by_c[e.circuit].append(e)
        mc = mn = pc = pn = 0
        at = an = as_ = asn = 0
        for c, its in by_c.items():
            P = cts[c].num_pis
            vs = []
            for i in range(0, len(its), 16):
                ch = its[i:i + 16]
                b = collate(ch, cts, pol.relations, "cpu")
                lg = pol(b["x"], b["node_type"], b["edge_index"], b["is_pi"])
                cnt = torch.bincount(b["pi_graph"], minlength=len(ch)).tolist()
                vs += [(L >= 0).long() for L in torch.split(lg, cnt)]
            V = torch.stack(vs)
            mm = (V.float().mean(0) > 0.5).long()
            mc += int((V == mm).sum()); mn += V.numel()
            pm = modal(its, P)
            ref = modal([e for e in train if e.circuit == c], P) if name == "familiar" else pm
            for e, v in zip(its, vs):
                m = e.care
                pc += int((e.target[m] == pm[m]).sum()); pn += int(m.sum())
                typ = m & (e.target == ref)
                sur = m & (e.target != ref)
                at += int((v[typ] == e.target[typ]).sum()); an += int(typ.sum())
                as_ += int((v[sur] == e.target[sur]).sum()); asn += int(sur.sum())
        print(f"{name:9s} {100*mc/mn:10.1f}% {100*pc/pn:15.1f}% | {100*at/max(1,an):10.1f}% "
              f"{100*as_/max(1,asn):13.1f}% {100*asn/max(1,an+asn):15.1f}%", flush=True)
