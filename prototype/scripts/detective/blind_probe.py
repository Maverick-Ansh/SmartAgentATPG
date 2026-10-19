"""How much of the detection comes from the fault at all?

Ablations of the 5 fault columns [present, sa0, sa1, in_FI, in_FO] at inference:
  full        as trained
  no_polarity sa0 = sa1 = 0 (site known, stuck value unknown)
  swap_pol    sa0 <-> sa1 (the model is told the WRONG stuck value)
  site_only   cones zeroed
  blind       all five zeroed (one vector per circuit)
Reports detection and the share of PI bits that differ from 'full'.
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
from src.simulate import detect_lanes  # noqa
import stage6_train as s6  # noqa

HELD = ["c2670", "c3540", "c5315", "c7552", "c6288"]
TRAIN = ["c17", "c432", "c499", "c880", "c1355", "c1908"]
ckpt, which = Path(sys.argv[1]), sys.argv[2]


def det_of(name):
    return [e for e in torch.load(ROOT / "build" / "stage4" / f"{name}.pt", weights_only=False)["examples"]
            if e.status == "detected"]


cts, pool = {}, []
for c in TRAIN + HELD:
    cts[c] = circuit_tensors(load(c, "techmap", ROOT / "build" / "iscas85"))
for c in TRAIN:
    pool += det_of(c)
_, _, test = split_by_site(pool, seed=0)
sets = {"familiar": test, "held-out": [e for c in HELD for e in det_of(c)]}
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


def mod(x, how):
    f = x[:, S:]
    if how == "no_polarity":
        f[:, 1:3] = 0
    elif how == "swap_pol":
        f[:, [1, 2]] = f[:, [2, 1]].clone()
    elif how == "site_only":
        f[:, 3:5] = 0
    elif how == "blind":
        f[:] = 0
    return x


MODES = ["full", "no_polarity", "swap_pol", "site_only", "blind"]
with torch.no_grad():
    for name, items in sets.items():
        by_c = defaultdict(list)
        for e in items:
            by_c[e.circuit].append(e)
        hits = defaultdict(int)
        diff = defaultdict(int)
        nb = n = 0
        for c, its in by_c.items():
            vec = {m: [] for m in MODES}
            for i in range(0, len(its), 16):
                ch = its[i:i + 16]
                for m in MODES:
                    b = collate(ch, cts, pol.relations, "cpu")
                    b["x"] = mod(b["x"], m)
                    lg = pol(b["x"], b["node_type"], b["edge_index"], b["is_pi"])
                    cnt = torch.bincount(b["pi_graph"], minlength=len(ch)).tolist()
                    vec[m] += [(L >= 0).long() for L in torch.split(lg, cnt)]
            faults = [e.fault for e in its]
            for m in MODES:
                hits[m] += sum(detect_lanes(cts[c].graph, faults, [v.tolist() for v in vec[m]])[0])
                diff[m] += sum(int((v != w).sum()) for v, w in zip(vec[m], vec["full"]))
            nb += sum(v.numel() for v in vec["full"])
            n += len(its)
        print(name, " | ".join(f"{m}: det {100*hits[m]/n:.1f}% bits changed {100*diff[m]/nb:.1f}%" for m in MODES),
              flush=True)
