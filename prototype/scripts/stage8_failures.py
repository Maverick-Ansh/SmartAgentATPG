"""Stage 8, Task 5: why does the model miss faults on c7552 and c6288? Exact simulation only.

    python scripts/stage8_failures.py --ids ID [ID ...]      # after results/stage8/selection.json

For every checkpoint and every sampled held-out fault of c7552 and c6288 (the final test
faults; this runs only after selection is frozen and feeds no selection), the model's
vector (threshold 0.5) is simulated exactly, one lane per (fault, vector) pair:

  detected        the vector detects the fault
  not activated   the good value on the faulted line equals the stuck value
  not propagated  activated, but the error reaches no primary output
cross-cut by
  1-flip          some single-input change of the vector detects the fault (all PIs tried)
  2-flip          (c6288 only, 32 PIs) some two-input change detects it (all 496 pairs)
and, for not-propagated faults, how far the error got: the fewest hops from any line
carrying the error to a primary output, against the fault site's own distance.

Also per fault: the fault site's topological level and PO distance, and the number of
care bits in PODEM's test cube (how many inputs must be coordinated).

Also scores the generated multipliers (src/synth_circuits.mult) the same way: the
training sizes (4, 6, 8: familiar), V7's (7, 10, 12) and two sizes no pool contains,
14 and 16 (`d8_mult14`, `d8_mult16`, built by stage8_build.py --what diag), to separate
"multiplier function / size" from "c6288's implementation".

Writes results/stage8/failures/<id>.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import deque
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import stage8_data as d8  # noqa: E402
import stage7_data as d7  # noqa: E402
import stage7_eval as e7  # noqa: E402
import stage8_eval as ev8  # noqa: E402

CIRCS = ("c7552", "c6288")
CHUNK = 4096


def levels_and_po_dist(g):
    order = g.topo_order()
    readers = {}
    for eid, e in enumerate(g.edges):
        readers.setdefault(e.src, []).append(e.dst)
    lvl = {}
    for nid in order:
        ins = [g.edges[eid].src for eid in g.fanin.get(nid, [])]
        lvl[nid] = 1 + max((lvl[i] for i in ins), default=-1)
    dist = {o: 0 for o in g.pos}
    q = deque(g.pos)
    rev = {}
    for eid, e in enumerate(g.edges):
        rev.setdefault(e.dst, []).append(e.src)
    while q:
        n = q.popleft()
        for s in rev.get(n, []):
            if s not in dist:
                dist[s] = dist[n] + 1
                q.append(s)
    return lvl, dist, order


def lanes(g, faults, vectors, order, po_dist=None):
    """detect_lanes plus, per lane, the fewest PO hops among lines carrying the error."""
    from src.podem import pi_order
    from src.simulate import _eval_words, faulted_edges, simulate_words
    from src.graph_builder import PI
    n = len(faults)
    mask = (1 << n) - 1
    pis = pi_order(g)
    words = {}
    arr = np.asarray(vectors, dtype=np.uint8)
    for j, p in enumerate(pis):
        col = arr[:, j]
        words[g.nodes[p].name] = int("".join("1" if x else "0" for x in col[::-1]), 2)
    good = simulate_words(g, words, n, order=order)
    f0, f1 = {}, {}
    for i, f in enumerate(faults):
        tgt = f1 if int(f.stuck_at) else f0
        for eid in faulted_edges(g, f):
            tgt[eid] = tgt.get(eid, 0) | (1 << i)
    bad = {}
    reach = np.full(n, 10 ** 6) if po_dist is not None else None
    for nid in order:
        node = g.nodes[nid]
        if node.kind == PI:
            bad[nid] = good[nid]
        else:
            pins = {}
            for eid in g.fanin[nid]:
                e = g.edges[eid]
                v = bad[e.src]
                if eid in f0:
                    v &= ~f0[eid] & mask
                if eid in f1:
                    v |= f1[eid]
                pins[e.dst_port] = v
            bad[nid] = _eval_words(node.gate_type, pins, mask)
        if po_dist is not None:
            d = good[nid] ^ bad[nid]
            if d and nid in po_dist:
                bits = np.unpackbits(np.frombuffer(d.to_bytes((n + 7) // 8, "little"), dtype=np.uint8),
                                     bitorder="little")[:n].astype(bool)
                reach[bits] = np.minimum(reach[bits], po_dist[nid])
    diff = 0
    for o in g.pos:
        diff |= good[o] ^ bad[o]
    det = [(diff >> i) & 1 for i in range(n)]
    return det, good, reach


def flips_detect(g, order, faults, vecs, k):
    """For each (fault, vector): does some k-input change of the vector detect the fault?"""
    if not faults:
        return np.zeros(0, dtype=bool)
    npi = len(vecs[0])
    combos = [(j,) for j in range(npi)] if k == 1 else list(combinations(range(npi), 2))
    out = np.zeros(len(faults), dtype=bool)
    pairs = [(i, c) for i in range(len(faults)) for c in combos]
    for s in range(0, len(pairs), CHUNK):
        ch = pairs[s:s + CHUNK]
        fl, vv = [], []
        for i, c in ch:
            v = list(vecs[i])
            for j in c:
                v[j] ^= 1
            fl.append(faults[i])
            vv.append(v)
        det, _, _ = lanes(g, fl, vv, order)
        for (i, _), d in zip(ch, det):
            if d:
                out[i] = True
    return out


def analyse(pol, items, ct, cdev, dev, two_flip=False):
    import stage45_train as s45
    g = ct.graph
    lvl, po_dist, order = levels_and_po_dist(g)
    probs, _, _ = s45.predict(pol, items, cdev, dev)
    vecs = [(p >= 0.5).long().tolist() for p in probs]
    faults = [e.fault for e in items]
    det, good, reach = lanes(g, faults, vecs, order, po_dist)
    act = [int(((good[f.node] >> k) & 1) != int(f.stuck_at)) for k, f in enumerate(faults)]
    miss = [i for i in range(len(items)) if not det[i]]
    one = np.zeros(len(items), dtype=bool)
    one[miss] = flips_detect(g, order, [faults[i] for i in miss], [vecs[i] for i in miss], 1)
    two = None
    if two_flip:
        rest = [i for i in miss if not one[i]]
        two = np.zeros(len(items), dtype=bool)
        if rest:
            two[rest] = flips_detect(g, order, [faults[i] for i in rest], [vecs[i] for i in rest], 2)
    site = [f.branch_to if f.branch_to is not None else f.node for f in faults]
    care = [int(e.care.sum()) if getattr(e, "care", None) is not None else len(e.cube) for e in items]
    return dict(det="".join(map(str, det)), act="".join(map(str, act)),
                one_flip="".join("1" if x else "0" for x in one),
                two_flip=None if two is None else "".join("1" if x else "0" for x in two),
                level=[int(lvl[s]) for s in site], po_dist=[int(po_dist.get(s, -1)) for s in site],
                reach=[int(r) if r < 10 ** 6 else -1 for r in reach], care=care,
                depth=int(max(lvl.values())), npi=len(vecs[0]))


def diag_sets():
    """Generated multipliers: training sizes (familiar), V7 sizes, and the two Stage 8 sizes."""
    circuits, sets = {}, {}
    for n in (4, 6, 8):
        p = ROOT / "build" / "stage6" / "synth" / f"syn_mult{n}.pt"
        if p.exists():
            exs, _ = d7.load_examples(p)
            circuits[f"syn_mult{n}"] = d7.tensors(f"syn_mult{n}", "techmap")
            sets[f"mult:{n}:train"] = exs[:200]
    for n in (7, 10, 12):
        p = d7.BUILD / "v7" / "techmap" / f"v7_mult{n}.pt"
        if p.exists():
            exs, _ = d7.load_examples(p)
            circuits[f"v7_mult{n}"] = d7.tensors(f"v7_mult{n}", "techmap")
            sets[f"mult:{n}:v7"] = exs
    for n in (14, 16):
        p = d8.BUILD / "diag" / f"d8_mult{n}.pt"
        if p.exists():
            exs, _ = d7.load_examples(p)
            circuits[f"d8_mult{n}"] = d7.tensors(f"d8_mult{n}", "techmap")
            sets[f"mult:{n}:new"] = exs
    return circuits, sets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", nargs="+", required=True)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    if not ev8.SELECTION.exists():
        raise SystemExit("results/stage8/selection.json does not exist: diagnosis runs after selection")
    torch.set_num_threads(1)
    cands = ev8.candidates()
    circuits, train, sets = e7.test_sets()
    sets = {f"test-circuit:{c}": sets[f"test-circuit:{c}"] for c in CIRCS}
    c2, s2 = diag_sets()
    circuits.update(c2)
    dev = torch.device(a.device)
    cdev = {c: ct.to(dev) for c, ct in circuits.items()}
    in_dim = circuits["c17"].x_struct.size(1) + train[0].fault_x.size(1)
    outdir = d8.OUT / "failures"
    outdir.mkdir(parents=True, exist_ok=True)
    for cid in a.ids:
        p = outdir / f"{cid.replace('/', '__')}.json"
        if p.exists():
            continue
        t0 = time.time()
        pol = e7.load_any_policy(cands[cid], in_dim, dev)
        rec = dict(id=cid, spec=cands[cid], md5=e7.md5(ROOT / cands[cid]["path"]), sets={})
        for c in CIRCS:
            items = sets[f"test-circuit:{c}"]
            rec["sets"][c] = analyse(pol, items, circuits[c], cdev, dev, two_flip=(c == "c6288"))
        for name, items in s2.items():
            ckey = items[0].circuit
            rec["sets"][name] = analyse(pol, items, circuits[ckey], cdev, dev)
        rec["seconds"] = round(time.time() - t0, 1)
        p.write_text(json.dumps(rec))
        print(cid, rec["seconds"], "s", {k: round(v["det"].count("1") / len(v["det"]), 3) for k, v in rec["sets"].items()},
              flush=True)
    print("FAIL8_DONE", flush=True)


if __name__ == "__main__":
    main()
