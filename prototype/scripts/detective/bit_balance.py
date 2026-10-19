"""Two checks on the care bits.

1. A zero-parameter local rule: PI value = the non-controlling value of the gates it
   reads into (AND -> 1, OR -> 0), walking through NOT / BUF (each NOT flips it).
   Majority over the PI's readers; no preference -> 0. Fault-blind, circuit-blind.
2. Bit balance: share of 1s among PODEM care bits vs among the model's bits on the
   same care positions, per circuit (from a fresh model pass).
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
from src.podem import pi_order  # noqa
import stage6_train as s6  # noqa

HELD = ["c2670", "c3540", "c5315", "c7552", "c6288"]
TRAIN = ["c17", "c432", "c499", "c880", "c1355", "c1908"]


def det_of(name):
    return [e for e in torch.load(ROOT / "build" / "stage4" / f"{name}.pt", weights_only=False)["examples"]
            if e.status == "detected"]


def local_vec(g):
    out = {n.id: g.successors(n.id) for n in g.nodes}
    typ = lambda n: str(g.nodes[n].gate_type).upper()

    def votes(n, flip, depth=0):
        s = 0
        for r in out[n]:
            t = typ(r)
            if t in ("NOT",) and depth < 8:
                s += votes(r, not flip, depth + 1)
            elif t in ("BUF",) and depth < 8:
                s += votes(r, flip, depth + 1)
            elif t in ("AND", "NAND"):
                s += -1 if flip else 1
            elif t in ("OR", "NOR"):
                s += 1 if flip else -1
        return s
    return torch.tensor([1 if votes(p, False) > 0 else 0 for p in pi_order(g)])


ckpt = ROOT / "results/stage6_5/ckpt/independent_care_sur0.1_1c_10000_s0_enc-topo_data-syn_at2500.pt"
pool, cts = [], {}
for c in TRAIN + HELD:
    cts[c] = circuit_tensors(load(c, "techmap", ROOT / "build" / "iscas85"))
for c in TRAIN:
    pool += det_of(c)
_, _, test = split_by_site(pool, seed=0)
sets = {"familiar": test}
for c in HELD:
    sets[c] = det_of(c)
ck = torch.load(ckpt, map_location="cpu", weights_only=False)
a = ck["args"]
in_dim = cts["c17"].x_struct.size(1) + test[0].fault_x.size(1)
pol = s6.make_policy(s6.encoder_of(a), "independent", in_dim, a.get("seed", 0))
pol.load_state_dict(ck["current"], strict=True)
pol.eval()

lv = {c: local_vec(cts[c].graph) for c in cts}
print(f"{'set':9s} {'rule det':>8s} {'rule agree':>10s} | {'1s PODEM care':>13s} {'1s model@care':>13s} {'1s model all':>12s} {'model agree':>11s}")
with torch.no_grad():
    for name, items in sets.items():
        by_c = defaultdict(list)
        for e in items:
            by_c[e.circuit].append(e)
        D = N = A = T = 0
        pc1 = pcn = mc1 = ma1 = man = mag = 0
        for c, its in by_c.items():
            ct = cts[c]
            v = lv[c]
            det, _ = detect_lanes(ct.graph, [e.fault for e in its], [v.tolist()] * len(its))
            D += sum(det); N += len(its)
            for e in its:
                m = e.care
                A += int((v[m] == e.target[m]).sum()); T += int(m.sum())
            for i in range(0, len(its), 16):
                ch = its[i:i + 16]
                b = collate(ch, cts, pol.relations, "cpu")
                lg = pol(b["x"], b["node_type"], b["edge_index"], b["is_pi"])
                cnt = torch.bincount(b["pi_graph"], minlength=len(ch)).tolist()
                for e, L in zip(ch, torch.split(lg, cnt)):
                    mv = (L >= 0).long()
                    m = e.care
                    pc1 += int(e.target[m].sum()); pcn += int(m.sum())
                    mc1 += int(mv[m].sum()); mag += int((mv[m] == e.target[m]).sum())
                    ma1 += int(mv.sum()); man += mv.numel()
        print(f"{name:9s} {100*D/N:7.1f}% {100*A/T:9.1f}% | {100*pc1/pcn:12.1f}% {100*mc1/pcn:12.1f}% "
              f"{100*ma1/man:11.1f}% {100*mag/pcn:10.1f}%")
