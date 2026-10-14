"""Stage 6.5, Experiment B: the faults that DO correspond across synthesis flows.

    python scripts/stage65_flow_map.py --flow aig

A stuck-at fault is defined on a netlist, and two flows give two netlists.
abc renames every internal net and merges, splits or removes gates, so an
internal fault of the techmap netlist has, in general, no counterpart in the
aig netlist (none has the same name: results/stage6_5/flow_<flow>_build.json,
`internal_names_kept`). Two fault classes are the same LOGICAL fault in every
functionally equivalent netlist, because they sit on the circuit boundary:

  PI stem   input x stuck at v on its whole net: the faulty circuit computes
            the good function with x replaced by v, in any netlist
  PO line   the line into output y stuck at v: the faulty circuit computes the
            good function with y replaced by v. In the graph this is the
            driver's stem fault when the PO is its only reader, else the branch
            fault driver -> PO node; the two flows may differ in which, the
            logical fault does not

Both netlists compute the same function (checked against the .bench file by
the flow build), so these faults have the same detecting vectors in both.
This is CHECKED, per fault, not assumed: the detection signature over 2,048
random vectors (PI order is the port order in both flows, asserted) must be
identical in the two netlists, and PODEM's verdict (detected / redundant) must
agree. Duplicates (an input that is also an output with nothing else reading
it, where PI stem == PO line) are kept once. PI branch faults and every
internal fault are NOT mapped: no correspondence is claimed for them.

For each held-out circuit, writes build/stage65/<flow>/mapped/<c>.pt with the
techmap and the flow examples of the mapped faults that PODEM detects in both,
index-aligned, and results/stage6_5/flow_<flow>_map.json with the counts.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src.fault import Fault, StuckAt  # noqa: E402
from src.podem import pi_order  # noqa: E402
from src.simulate import simulate_words  # noqa: E402
from src.vector_data import build_examples, circuit_tensors  # noqa: E402
from stage65_data import FLOW_ROOT, OUT  # noqa: E402

HELDOUT = ["c2670", "c3540", "c5315", "c7552", "c6288"]
WIDTH = 2048


def boundary_faults(g):
    """logical key -> Fault in g, for PI stems and PO lines (deduplicated)."""
    out, alias = {}, 0
    seen = {}
    for p in pi_order(g):
        for sa in (StuckAt.SA0, StuckAt.SA1):
            f = Fault(p, sa, None)
            k = ("PI", g.nodes[p].name, int(sa))
            out[k] = f
            seen[f] = k
    for o in g.pos:
        (eid,) = g.fanin[o]
        d = g.edges[eid].src
        branch = o if len(g.successors(d)) > 1 else None
        for sa in (StuckAt.SA0, StuckAt.SA1):
            f = Fault(d, sa, branch)
            k = ("PO", g.nodes[o].name, int(sa))
            if f in seen:                         # the PO line is that PI's whole net
                alias += 1
                continue
            out[k] = f
            seen[f] = k
    return out, alias


def signatures(g, faults, seed=0):
    names = [g.nodes[p].name for p in pi_order(g)]
    rng = random.Random(seed)
    words = {n: rng.getrandbits(WIDTH) for n in names}
    topo = g.topo_order()
    good = simulate_words(g, words, WIDTH, order=topo)
    sig = []
    for f in faults:
        bad = simulate_words(g, words, WIDTH, fault=f, order=topo)
        d = 0
        for o in g.pos:
            d |= good[o] ^ bad[o]
        sig.append(d)
    return names, sig


def map_one(args):
    c, flow = args
    import stage6_build
    t0 = time.time()
    gt = stage6_build.load_any(c, "techmap")
    gf = stage6_build.load_any(c, flow)
    bt, at = boundary_faults(gt)
    bf, af = boundary_faults(gf)
    keys = sorted(set(bt) & set(bf))
    only = sorted(set(bt) ^ set(bf))           # duplicates resolved differently in the two flows
    nt, st = signatures(gt, [bt[k] for k in keys])
    nf, sf = signatures(gf, [bf[k] for k in keys])
    if nt != nf:
        raise AssertionError(f"{c}: PI order differs between techmap and {flow}")
    mism = [list(k) for k, a, b in zip(keys, st, sf) if a != b]
    if mism:
        raise AssertionError(f"{c}: {len(mism)} mapped faults detect differently: {mism[:3]}")
    ext = build_examples(circuit_tensors(gt), [bt[k] for k in keys], backtrack_limit=2000)
    exf = build_examples(circuit_tensors(gf), [bf[k] for k in keys], backtrack_limit=2000)
    status_disagree = [list(k) for k, a, b in zip(keys, ext, exf)
                       if {a.status, b.status} == {"detected", "redundant"}]
    if status_disagree:
        raise AssertionError(f"{c}: PODEM detected vs redundant across flows: {status_disagree[:3]}")
    both = [i for i in range(len(keys)) if ext[i].status == exf[i].status == "detected"]
    blob = dict(keys=[keys[i] for i in both], techmap=[ext[i] for i in both],
                flow=[exf[i] for i in both], flow_name=flow)
    d = FLOW_ROOT / flow / "mapped"
    d.mkdir(parents=True, exist_ok=True)
    torch.save(blob, d / f"{c}.pt")
    return dict(circuit=c, pis=len(gt.pis), pos=len(gt.pos), logical=len(keys),
                unmatched_duplicates=len(only), aliases=[at, af],
                pi_faults=sum(k[0] == "PI" for k in keys), po_faults=sum(k[0] == "PO" for k in keys),
                signature_mismatch=0, zero_signature=sum(s == 0 for s in st),
                podem=dict(techmap={s: sum(e.status == s for e in ext) for s in ("detected", "redundant", "aborted")},
                           flow={s: sum(e.status == s for e in exf) for s in ("detected", "redundant", "aborted")}),
                detected_both=len(both),
                po_line_as_branch=[sum(f.branch_to is not None for k, f in b.items() if k[0] == "PO")
                                   for b in (bt, bf)],
                techmap_faults_total=None, seconds=round(time.time() - t0, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flow", required=True)
    ap.add_argument("--jobs", type=int, default=2)
    a = ap.parse_args()
    t0 = time.time()
    with Pool(a.jobs) as pool:
        rows = list(pool.imap_unordered(map_one, [(c, a.flow) for c in HELDOUT]))
    for r in rows:
        print(json.dumps(r), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"flow_{a.flow}_map.json").write_text(json.dumps(dict(
        flow=a.flow, width=WIDTH, seconds=round(time.time() - t0, 1),
        circuits=sorted(rows, key=lambda r: HELDOUT.index(r["circuit"]))), indent=1))
    print("FLOW_MAP_DONE", a.flow, flush=True)


if __name__ == "__main__":
    main()
