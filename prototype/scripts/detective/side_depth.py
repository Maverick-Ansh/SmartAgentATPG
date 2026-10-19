"""Model-free: how deep are the side inputs a test needs, per pool?

For every PODEM-detected example, each care bit is classed by its PI's role for the
fault: EXCITE (PI in FI(site)), SIDE1 (feeds a gate of FO(site) directly), SIDE2-3,
SIDE4+ (fewest DRIVE edges from the PI to a gate of FO(site)). Share of care bits per
class, per pool:

  iscas-train   the six ISCAS training circuits (every fault)
  generated     Stage 6's 26 generated training circuits (build/stage6/synth)
  held-out      the five held-out ISCAS-85 circuits (500 sampled faults each)

    python scripts/detective/side_depth.py
"""
import sys
from collections import defaultdict, deque
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from hgat_sweep import load  # noqa
from src.fault import fault_cone  # noqa
from src.podem import pi_order  # noqa
from src.synth_circuits import VALIDATION, catalogue  # noqa

HELD = ["c2670", "c3540", "c5315", "c7552", "c6288"]
TRAIN = ["c17", "c432", "c499", "c880", "c1355", "c1908"]


def dist_to_fo(g, fo):
    d, q = {}, deque()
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


def tally(g, exs, acc):
    pis = pi_order(g)
    for e in exs:
        fc = fault_cone(g, e.fault)
        dd = dist_to_fo(g, fc.fanout)
        for j in torch.nonzero(e.care).flatten().tolist():
            p = pis[j]
            if p in fc.fanin:
                acc["EXCITE"] += 1
            else:
                h = dd.get(p, 99)
                acc["SIDE1" if h == 1 else "SIDE2-3" if h <= 3 else "SIDE4+"] += 1


def detected(path):
    return [e for e in torch.load(path, weights_only=False)["examples"] if e.status == "detected"]


pools = {"iscas-train": defaultdict(int), "generated": defaultdict(int), "held-out": defaultdict(int)}
for c in TRAIN:
    tally(load(c, "techmap", ROOT / "build" / "iscas85"), detected(ROOT / "build" / "stage4" / f"{c}.pt"),
          pools["iscas-train"])
from stage6_build import load_any  # noqa: E402
for c in catalogue():
    f = ROOT / "build" / "stage6" / "synth" / f"{c}.pt"
    if c in VALIDATION or not f.exists():
        continue
    tally(load_any(c), detected(f), pools["generated"])
for c in HELD:
    tally(load(c, "techmap", ROOT / "build" / "iscas85"), detected(ROOT / "build" / "stage4" / f"{c}.pt"),
          pools["held-out"])
print(f"{'pool':12s} {'care bits':>9s}  " + "  ".join(f"{k:>7s}" for k in ("EXCITE", "SIDE1", "SIDE2-3", "SIDE4+")))
for name, acc in pools.items():
    n = sum(acc.values())
    print(f"{name:12s} {n:9d}  " + "  ".join(f"{100*acc[k]/n:6.1f}%" for k in ("EXCITE", "SIDE1", "SIDE2-3", "SIDE4+")))
