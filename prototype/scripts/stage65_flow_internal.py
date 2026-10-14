"""Stage 6.5, Experiment B: what happens to the INTERNAL nets between two flows?

    python scripts/stage65_flow_internal.py --flow aig

scripts/stage65_flow_map.py maps only primary-input stems and primary-output
lines, the faults whose correspondence follows from functional equivalence of
the two netlists alone. This script accounts for every other techmap net of
the five held-out circuits, so that none is silently assumed to correspond:

  eliminated / renamed   the techmap gate's net name does not occur in the flow
                         netlist (abc removed or renamed it)
  name kept              the name occurs in both; then, over 2,048 random
                         vectors (PI order = port order, asserted):
    same function        the good value of the net is identical in both
    different function   the name was reused for a different signal
    stem-equivalent      same function AND both stem faults (SA0, SA1) have
                         identical detection signatures in the two netlists
                         (evidence of an equivalent fault, NOT a proof: the
                         fan-out of the net may still differ, and random vectors
                         need not separate two faults)
  readers changed        same function, but the number of gates reading the net
                         differs (a merged or split net)

Nothing here enters an evaluation set: the mapped sets stay PI stems + PO lines.
Writes results/stage6_5/flow_<flow>_internal.json.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src.fault import Fault, StuckAt  # noqa: E402
from src.graph_builder import GATE  # noqa: E402
from src.podem import pi_order  # noqa: E402
from src.simulate import simulate_words  # noqa: E402
from stage65_data import OUT  # noqa: E402

HELDOUT = ["c2670", "c3540", "c5315", "c7552", "c6288"]
WIDTH = 2048


def detect_sig(g, words, good, f, topo):
    bad = simulate_words(g, words, WIDTH, fault=f, order=topo)
    d = 0
    for o in g.pos:
        d |= good[o] ^ bad[o]
    return d


def one(c, flow):
    import stage6_build
    t = stage6_build.load_any(c, "techmap")
    g = stage6_build.load_any(c, flow)
    names = [t.nodes[p].name for p in pi_order(t)]
    if names != [g.nodes[p].name for p in pi_order(g)]:
        raise AssertionError(f"{c}: PI order differs")
    rng = random.Random(0)
    words = {n: rng.getrandbits(WIDTH) for n in names}
    tt, tg = t.topo_order(), g.topo_order()
    gt = simulate_words(t, words, WIDTH, order=tt)
    gg = simulate_words(g, words, WIDTH, order=tg)
    gid = {n.name: n.id for n in g.nodes if n.kind == GATE}
    out = dict(circuit=c, techmap_gates=0, eliminated_or_renamed=0, name_kept=0, same_function=0,
               different_function=0, readers_changed=0, stem_equivalent=0, flow_gates=len(gid))
    for n in t.nodes:
        if n.kind != GATE:
            continue
        out["techmap_gates"] += 1
        j = gid.get(n.name)
        if j is None:
            out["eliminated_or_renamed"] += 1
            continue
        out["name_kept"] += 1
        if gt[n.id] != gg[j]:
            out["different_function"] += 1
            continue
        out["same_function"] += 1
        if len(t.successors(n.id)) != len(g.successors(j)):
            out["readers_changed"] += 1
        same = all(detect_sig(t, words, gt, Fault(n.id, sa), tt) == detect_sig(g, words, gg, Fault(j, sa), tg)
                   for sa in (StuckAt.SA0, StuckAt.SA1))
        out["stem_equivalent"] += int(same)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flow", required=True)
    a = ap.parse_args()
    rows = []
    for c in HELDOUT:
        r = one(c, a.flow)
        print(json.dumps(r), flush=True)
        rows.append(r)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"flow_{a.flow}_internal.json").write_text(json.dumps(dict(flow=a.flow, width=WIDTH,
                                                                       circuits=rows), indent=1))
    print("FLOW_INTERNAL_DONE", flush=True)


if __name__ == "__main__":
    main()
