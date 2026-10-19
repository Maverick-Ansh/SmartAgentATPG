"""Which PIs listen to the fault? (SIDE is split by distance to the nearest FO(site) gate.)

Per fault, every PI gets one role:
  EXCITE  in FI(site): its own input row carries in_fanin_cone = 1
  SIDE    not in FI(site), but its fan-out cone reaches FO(site): it can only matter
          as a side input of the propagation path; its own fault columns are ALL ZERO,
          so anything it knows about the fault must arrive through the backward sweep
  NONE    neither: it cannot affect detection at all
Per role: share of PIs, share of PODEM care bits, model agreement with PODEM on care
bits, and how often the bit changes when the five fault columns are zeroed (blind).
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
from src.fault import fault_cone  # noqa
from src.podem import pi_order  # noqa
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

reach = {}   # circuit -> pi -> fanout cone set
from collections import deque


def dist_to_fo(g, fo):
    """Fewest DRIVE edges from each node outside FO to a gate inside FO (1 = direct side input)."""
    d = {}
    q = deque()
    for k in fo:
        for e in g.fanin[k]:
            u = g.edges[e].src
            if u not in fo and u not in d:
                d[u] = 1
                q.append(u)
    while q:
        u = q.popleft()
        for e in g.fanin[u]:
            w = g.edges[e].src
            if w not in fo and w not in d:
                d[w] = d[u] + 1
                q.append(w)
    return d


def pi_reach(c):
    if c not in reach:
        g = cts[c].graph
        reach[c] = {p: g.fanout_cone(p, inclusive=True) for p in pi_order(g)}
    return reach[c]


with torch.no_grad():
    for name, items in sets.items():
        st = defaultdict(lambda: defaultdict(int))
        for i in range(0, len(items), 16):
            ch = items[i:i + 16]
            out = {}
            for blind in (False, True):
                b = collate(ch, cts, pol.relations, "cpu")
                if blind:
                    b["x"][:, S:] = 0
                lg = pol(b["x"], b["node_type"], b["edge_index"], b["is_pi"])
                cnt = torch.bincount(b["pi_graph"], minlength=len(ch)).tolist()
                out[blind] = [(L >= 0).long() for L in torch.split(lg, cnt)]
            for e, v, vb in zip(ch, out[False], out[True]):
                g = cts[e.circuit].graph
                fc = fault_cone(g, e.fault)
                R = pi_reach(e.circuit)
                dd = dist_to_fo(g, fc.fanout)
                for j, p in enumerate(pi_order(g)):
                    if p in fc.fanin:
                        role = "EXCITE"
                    elif R[p] & fc.fanout:
                        h = dd.get(p, 99)
                        role = "SIDE1" if h == 1 else ("SIDE2-3" if h <= 3 else "SIDE4+")
                    else:
                        role = "NONE"
                    s = st[role]
                    s["pis"] += 1
                    s["changed"] += int(v[j] != vb[j])
                    if e.care[j]:
                        s["care"] += 1
                        s["agree"] += int(v[j] == e.target[j])
        tot_p = sum(s["pis"] for s in st.values())
        tot_c = sum(s["care"] for s in st.values())
        for role in ("EXCITE", "SIDE1", "SIDE2-3", "SIDE4+", "NONE"):
            s = st[role]
            print(f"{name:9s} {role:7s} PIs {100*s['pis']/tot_p:5.1f}%  care bits {100*s['care']/max(1,tot_c):5.1f}%  "
                  f"agree {100*s['agree']/max(1,s['care']):5.1f}%  bit moves with the fault {100*s['changed']/max(1,s['pis']):5.1f}%",
                  flush=True)
