"""Stage 6, Experiment B: why do generated vectors fail? (exact simulation only)

    python scripts/stage6_failures.py --run F_s0=results/stage45/ckpt/independent_care_sur0.1_1c_5000_s0.pt ...

For every model and every evaluation fault (test-fault, the five held-out
ISCAS circuits, and the generated VALIDATION circuits), the deterministic
vector (threshold 0.5, the Stage 4.5 decoder) is simulated. A failing vector
is classified by the two-valued simulator, never by neural confidence:

  1 not activated     good value on the faulted net == the stuck value
  2 not propagated    activated, but no PO differs between the good and the
                      faulty circuit; `reach` = how far the fault effect got:
                      1 - (fewest DRIVE edges from a node carrying the effect
                      to a PO) / (that distance from the site), so 0 = died at
                      the site, close to 1 = died next to an output
  3 PI assignment     OVERLAY on 1 and 2: flipping ONE primary input of the
                      vector makes it detect (checked for every PI at once,
                      bit-parallel). In exact single-fault simulation every
                      failure is 1 or 2, so "3" is reported as how many of
                      those are a single wrong PI away from success.
  4 unresolved        no verified reference cube (cannot happen in these sets,
                      which hold only PODEM-detected faults; counted anyway)

Against PODEM's verified cube: n_wrong_care = care bits the vector got wrong
(the PI changes needed to reach the reference cube), and their undirected hop
distance from the site (> 32 means a K=32 HGAT embedding of that PI provably
cannot depend on the fault bits). Per-fault structural features come from
src/circuit_stats.py and are cached in results/stage6/fault_features.json.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src.circuit_stats import all_fault_features  # noqa: E402
from src.podem import pi_order  # noqa: E402
from src.simulate import simulate_words  # noqa: E402
from src.vector_data import pi_hops_from, random_detect_prob  # noqa: E402

OUT = ROOT / "results" / "stage6"


def load_sets():
    """Stage 4.5's evaluation sets, plus the generated validation circuits."""
    import stage4_train as s4
    from stage4_build import HELDOUT_CIRCUITS
    from stage6_train import load_synth
    from src.synth_circuits import VALIDATION
    circuits, train, val, test, heldout_sets, _ = s4.load_data(list(HELDOUT_CIRCUITS))
    sets = {"test-fault": test, **{f"test-circuit:{c}": v for c, v in heldout_sets.items()}}
    for c, (ct, exs) in load_synth([c for c in VALIDATION]).items():
        circuits[c] = ct
        sets[f"synval:{c}"] = exs
    return circuits, train, sets


_PO_DIST = {}


def po_distance(g):
    """Fewest DRIVE edges from every node to some PO (multi-source BFS backwards)."""
    if g.name not in _PO_DIST:
        from collections import deque
        dist = {o: 0 for o in g.pos}
        q = deque(g.pos)
        while q:
            v = q.popleft()
            for u in g.predecessors(v):
                if u not in dist:
                    dist[u] = dist[v] + 1
                    q.append(u)
        _PO_DIST[g.name] = dist
    return _PO_DIST[g.name]


def analyse_vector(g, order, names, ex, vec):
    """-> dict for one failing vector (exact simulation, bit-parallel flips).
    Column 0 = the vector itself, column 1 + i = the vector with PI i flipped."""
    P = len(order)
    width = P + 1
    words = {}
    for i, p in enumerate(order):
        b = int(vec[i])
        w = ((1 << width) - 1) if b else 0
        w ^= 1 << (i + 1)                              # column i+1 flips PI i
        words[names[p]] = w
    good = simulate_words(g, words, width)
    bad = simulate_words(g, words, width, fault=ex.fault)
    diff = 0
    for o in g.pos:
        diff |= good[o] ^ bad[o]
    assert not (diff & 1), "analyse_vector called on a detecting vector"
    f = ex.fault
    activated = ((good[f.node] & 1) != int(f.stuck_at))
    one_flip = bool(diff >> 1)
    r = dict(activated=bool(activated), one_flip=one_flip,
             n_flip_fixes=bin(diff >> 1).count("1"))
    if activated:
        dist = po_distance(g)
        head = f.branch_to if f.branch_to is not None else f.node
        d0 = max(1, dist.get(head, 1) + (1 if f.branch_to is not None else 0))
        carrying = [v for v in range(g.num_nodes) if (good[v] ^ bad[v]) & 1 and v in dist]
        near = min([dist[v] for v in carrying] or [d0])
        r["reach"] = float(1 - min(near, d0) / d0)
    wrong = [i for i in range(P) if bool(ex.care[i]) and int(vec[i]) != int(ex.target[i])]
    hops = pi_hops_from(g, f.node)
    r.update(n_wrong_care=len(wrong), care_bits=int(ex.care.sum()),
             far_wrong=sum(1 for i in wrong if hops.get(order[i], 10 ** 9) > 32),
             max_wrong_hops=max([hops.get(order[i], 10 ** 9) for i in wrong], default=0),
             max_care_hops=max([hops.get(order[i], 10 ** 9) for i in range(P)
                                if bool(ex.care[i])], default=0))
    return r


def features(circuits, sets):
    path = OUT / "fault_features.json"
    if path.exists():
        cached = json.loads(path.read_text())
        if all(k in cached and len(cached[k]) == len(v) for k, v in sets.items()):
            return cached
    out = {}
    for name, items in sets.items():
        rows = []
        by_c = {}
        for i, e in enumerate(items):
            by_c.setdefault(e.circuit, []).append(i)
        rows = [None] * len(items)
        for c, idx in by_c.items():
            g = circuits[c].graph
            ff = all_fault_features(g, [items[i].fault for i in idx])
            order = pi_order(g)
            for i, x in zip(idx, ff):
                e = items[i]
                hops = pi_hops_from(g, e.fault.node)
                x["max_care_hops"] = max([hops.get(order[k], 10 ** 9) for k in range(len(order))
                                          if bool(e.care[k])], default=0)
                x["care_bits"] = int(e.care.sum())
                x["circuit_nodes"] = g.num_nodes
                rows[i] = x
        out[name] = rows
    path.write_text(json.dumps(out))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", nargs="+", required=True, help="NAME=checkpoint path (repo-relative)")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    import stage45_train as s45
    from stage6_train import load_policy
    OUT.mkdir(parents=True, exist_ok=True)
    circuits, train, sets = load_sets()
    t0 = time.time()
    feats = features(circuits, sets)
    print(f"features {time.time() - t0:.0f}s", flush=True)
    # p_rand for the generated validation faults (Stage 4.5's table covers the rest)
    prand_path = OUT / "prand_synval.json"
    if not prand_path.exists():
        pr = {}
        for name, items in sets.items():
            if name.startswith("synval:") and items:
                g = circuits[items[0].circuit].graph
                pr[name] = random_detect_prob(g, [e.fault for e in items], 1024, 0).tolist()
        prand_path.write_text(json.dumps(pr))
    dev = torch.device(a.device)
    cdev = {c: ct.to(dev) for c, ct in circuits.items()}
    in_dim = circuits["c17"].x_struct.size(1) + train[0].fault_x.size(1)
    for spec in a.run:
        name, ck = spec.split("=", 1)
        pol = load_policy(ROOT / ck, in_dim, dev)
        res = dict(name=name, ckpt=ck, sets={})
        for sname, items in sets.items():
            probs, _, _ = s45.predict(pol, items, cdev, dev)
            rows = []
            det_bits = []
            for i, (e, p) in enumerate(zip(items, probs)):
                v = (p >= 0.5).long().tolist()
                g = circuits[e.circuit].graph
                det = s45.detected_by(circuits[e.circuit], e.fault, v)
                det_bits.append("1" if det else "0")
                if not det:
                    r = analyse_vector(g, pi_order(g), {p_: g.nodes[p_].name for p_ in g.pis}, e, v)
                    r["i"] = i
                    rows.append(r)
            n, nf = len(items), len(rows)
            agg = dict(n=n, failed=nf, detection=1 - nf / max(1, n),
                       not_activated=sum(not r["activated"] for r in rows),
                       not_propagated=sum(r["activated"] for r in rows),
                       one_flip=sum(r["one_flip"] for r in rows),
                       one_flip_not_activated=sum(r["one_flip"] and not r["activated"] for r in rows),
                       one_flip_not_propagated=sum(r["one_flip"] and r["activated"] for r in rows),
                       far_wrong_any=sum(r["far_wrong"] > 0 for r in rows),
                       mean_wrong_care=float(np.mean([r["n_wrong_care"] for r in rows])) if rows else 0,
                       mean_reach_not_propagated=float(np.mean([r["reach"] for r in rows if r["activated"]]))
                       if any(r["activated"] for r in rows) else None)
            res["sets"][sname] = dict(agg=agg, det_bits="".join(det_bits), rows=rows)
            print(name, sname, json.dumps(agg), flush=True)
        (OUT / f"failures_{name}.json").write_text(json.dumps(res))
        print("FAILURES_DONE", name, f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
