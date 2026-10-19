"""Knowledge probe: on each fault, how much better than a coin is the model at the
three things a test needs?

  activation   P(model vector puts the site at NOT stuck)  vs  the same for 64 uniform vectors
  propagation  P(detected | activated), model vs random vectors
  care bits    agreement with PODEM's assigned bits, by hop distance from the site,
               and the confidence |p - 0.5| of right and wrong care bits

Sets: held-out techmap circuits (the project's 2,459 faults) and the 984 familiar
test faults (Stage 4 split, seed 0).
"""
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from hgat_sweep import load  # noqa
from src.vector_data import circuit_tensors, collate, split_by_site, pi_hops_from  # noqa
from src.simulate import detect_lanes  # noqa
from src.podem import pi_order  # noqa
import stage6_train as s6  # noqa

HELD = ["c2670", "c3540", "c5315", "c7552", "c6288"]
TRAIN = ["c17", "c432", "c499", "c880", "c1355", "c1908"]
ckpt, which, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
sets_wanted = sys.argv[4].split(",") if len(sys.argv) > 4 else ["held", "fam"]

circuits, sets = {}, {}
need = (HELD if "held" in sets_wanted else []) + (TRAIN if "fam" in sets_wanted else [])
pool = []
for c in need:
    circuits[c] = circuit_tensors(load(c, "techmap", ROOT / "build" / "iscas85"))
    det = [e for e in torch.load(ROOT / "build" / "stage4" / f"{c}.pt", weights_only=False)["examples"]
           if e.status == "detected"]
    if c in HELD:
        sets[c] = det
    else:
        pool += det
if pool:
    _, _, test = split_by_site(pool, seed=0)
    sets["familiar"] = test
any_c = next(iter(circuits.values()))
first = next(iter(sets.values()))[0]
in_dim = any_c.x_struct.size(1) + first.fault_x.size(1)
ck = torch.load(ckpt, map_location="cpu", weights_only=False)
if which == "best":
    pol = s6.load_policy(ckpt, in_dim, "cpu")
else:
    a = ck["args"]
    pol = s6.make_policy(s6.encoder_of(a), a.get("head", "independent"), in_dim, a.get("seed", 0))
    pol.load_state_dict(ck["current"], strict=True)
    pol.eval()

rng = random.Random(0)
R = 64
rows = []
with torch.no_grad():
    for sname, items in sets.items():
        for i in range(0, len(items), 16):
            chunk = items[i:i + 16]
            b = collate(chunk, circuits, pol.relations, "cpu")
            logits = pol(b["x"], b["node_type"], b["edge_index"], b["is_pi"])
            counts = torch.bincount(b["pi_graph"], minlength=len(chunk)).tolist()
            for ex, L in zip(chunk, torch.split(logits, counts)):
                ct = circuits[ex.circuit]
                g = ct.graph
                p = torch.sigmoid(L)
                v = (p >= 0.5).long().tolist()
                P = len(v)
                vecs = [v] + [[rng.randint(0, 1) for _ in range(P)] for _ in range(R)]
                det, words = detect_lanes(g, [ex.fault] * len(vecs), vecs)
                w = words[ex.fault.node]
                act = [((w >> k) & 1) != int(ex.fault.stuck_at) for k in range(len(vecs))]
                hops = pi_hops_from(g, ex.fault.node)
                pis = pi_order(g)
                care = ex.care.tolist()
                tgt = ex.target.tolist()
                cb = []
                for j in range(P):
                    if care[j]:
                        cb.append((hops.get(pis[j], -1), int(v[j] == tgt[j]),
                                   float(abs(p[j] - 0.5))))
                rows.append(dict(set=sname, circuit=ex.circuit, det=det[0], act=int(act[0]),
                                 r_det=sum(det[1:]) / R, r_act=sum(act[1:]) / R,
                                 r_det_given_act=(sum(d for d, a_ in zip(det[1:], act[1:]) if a_) /
                                                  max(1, sum(act[1:]))),
                                 care=cb, P=P))
        print(sname, "done", flush=True)
out.write_text(json.dumps(dict(ckpt=str(ckpt), which=which, rows=rows)))


def show(name, rs):
    n = len(rs)
    if not n:
        return
    det = sum(r["det"] for r in rs) / n
    act = sum(r["act"] for r in rs) / n
    ract = sum(r["r_act"] for r in rs) / n
    rdet = sum(r["r_det"] for r in rs) / n
    acted = [r for r in rs if r["act"]]
    prop = sum(r["det"] for r in acted) / max(1, len(acted))
    rprop = sum(r["r_det"] for r in rs) / max(1e-9, sum(r["r_act"] for r in rs))
    cbs = [c for r in rs for c in r["care"]]
    acc = sum(c[1] for c in cbs) / max(1, len(cbs))
    right = [c[2] for c in cbs if c[1]]
    wrong = [c[2] for c in cbs if not c[1]]
    bands = defaultdict(list)
    for h, ok, _ in cbs:
        bands["<=4" if h <= 4 else "5-16" if h <= 16 else "17-32" if h <= 32 else ">32"].append(ok)
    bs = " ".join(f"{k}:{100*sum(v)/len(v):.0f}%({len(v)})" for k, v in
                  sorted(bands.items(), key=lambda kv: ["<=4", "5-16", "17-32", ">32"].index(kv[0])))
    conf_wrong_hi = sum(1 for x in wrong if x > 0.4) / max(1, len(wrong))
    print(f"{name:9s} n={n:4d} det {100*det:5.1f} (rand {100*rdet:5.1f}) | "
          f"activate {100*act:5.1f} (rand {100*ract:5.1f}) | prop|act {100*prop:5.1f} (rand {100*rprop:5.1f}) | "
          f"care acc {100*acc:5.1f}  by hops {bs} | conf right {sum(right)/max(1,len(right)):.2f} "
          f"wrong {sum(wrong)/max(1,len(wrong)):.2f}, wrong&p<.1|>.9 {100*conf_wrong_hi:.0f}%")


by = defaultdict(list)
for r in rows:
    by[r["set"]].append(r)
for k in sets:
    show(k, by[k])
show("HELD-ALL", [r for r in rows if r["set"] != "familiar"])
