"""Stage 6.5, Experiments C, D, E: near misses, flip refinement, sampled vectors.

    python scripts/stage65_eval.py --run CA_s0=results/stage6/ckpt/independent_care_sur0.1_1c_5000_s0_enc-topo_data-syn.pt
    python scripts/stage65_eval.py --flow aig --run ...       # sets of another flow
    python scripts/stage65_eval.py --random-only             # the policy-free baselines

For every checkpoint and every evaluation set (test-fault, the five held-out
ISCAS circuits, the ISCAS validation faults `val`, the generated validation
circuits `synval:*`), per fault, by EXACT simulation only:

  det        the deterministic vector (threshold 0.5) detects: the CA-only
             number, scored by `simulate.detects` exactly as in Stage 4.5 / 6;
             ExactReward is asserted to agree on every fault
  sample     a stream of M vectors a ~ Bernoulli(sigmoid z) (Stage 5's sampler,
             generator seeded EVAL_SEED = 777 per model and set, chunks of 32):
             index of the first detecting sample (-1 = none) and the count
  for a FAILING deterministic vector, every single-PI flip is simulated
  (bit-parallel, one good + one faulty pass), giving
    fix      the PI positions whose flip makes the vector detect
    rank_*   the position of the first detecting flip in each flip order of
             src/refine.py (confidence / relevant / random; -1 = none), so
             refinement under ANY budget B is read off exactly afterwards
    context  activation (good value at the site != stuck value), reach, and per
             detecting flip: hop distance from the site, whether the PI is in the
             site's fan-in cone (an activation input) or only in the support of
             FO(s) (a side input), whether PODEM's cube cares about it and
             whether the policy's bit disagreed with PODEM there, and the policy's
             confidence rank of that bit

The random baselines (`--random-only`, policy-free, once per flow): per fault a
fixed stream of 64 uniform vectors (seed = crc32 of the fault key) -> index of
the first detecting one, and p_rand from 1,024 vectors (seed 0, Stage 4's).

Nothing here selects a model or a budget: scripts/stage65_report.py picks the
refinement budget on `val` + `synval:*` only, then reads the test sets.
Writes results/stage6_5/search_<name>.json and random_<flow>.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src.fault import fault_cone  # noqa: E402
from src.podem import pi_order  # noqa: E402
from src.ppo_atpg import ExactReward, sample_actions, split_vectors  # noqa: E402
from src.refine import (FLIP_ORDERS, first_success, flip_order, random_stream, refine,  # noqa: E402
                        relevant_pis)
from src.simulate import simulate_words  # noqa: E402
from src.vector_data import collate, detected_by, pi_hops_from, random_detect_prob  # noqa: E402
from stage65_data import OUT, load_eval_sets  # noqa: E402

EVAL_SEED = 777          # Stage 5's sampling seed
RANDOM_M = 64
_TOPO = {}


def fault_seed(key) -> int:
    return zlib.crc32(repr(tuple(key)).encode())


def analyse_flips(g, order, names, ex, vec):
    """Stage 6's analyse_vector (exact, bit-parallel: column 0 = the vector,
    column 1 + i = PI i flipped), returning the detecting flip positions too."""
    from stage6_failures import po_distance
    P = len(order)
    width = P + 1
    words = {}
    for i, p in enumerate(order):
        w = ((1 << width) - 1) if int(vec[i]) else 0
        w ^= 1 << (i + 1)
        words[names[p]] = w
    topo = _TOPO.get(g.name) or _TOPO.setdefault(g.name, g.topo_order())
    good = simulate_words(g, words, width, order=topo)
    bad = simulate_words(g, words, width, fault=ex.fault, order=topo)
    diff = 0
    for o in g.pos:
        diff |= good[o] ^ bad[o]
    if diff & 1:
        raise AssertionError("analyse_flips called on a detecting vector")
    f = ex.fault
    fix = [i for i in range(P) if (diff >> (i + 1)) & 1]
    r = dict(activated=bool((good[f.node] & 1) != int(f.stuck_at)), fix=fix)
    if r["activated"]:
        dist = po_distance(g)
        head = f.branch_to if f.branch_to is not None else f.node
        d0 = max(1, dist.get(head, 1) + (1 if f.branch_to is not None else 0))
        carrying = [v for v in range(g.num_nodes) if (good[v] ^ bad[v]) & 1 and v in dist]
        near = min([dist[v] for v in carrying] or [d0])
        r["reach"] = float(1 - min(near, d0) / d0)
    return r


def fault_type(g, ex):
    f = ex.fault
    n = g.nodes[f.node]
    return dict(sa=int(f.stuck_at), branch=f.branch_to is not None,
                site_type="PI" if n.kind == "PI" else n.gate_type)


def flip_context(g, order, ex, vec, probs, fix, conf_rank):
    """Per detecting flip position: where it is relative to the fault."""
    hops = pi_hops_from(g, ex.fault.node)
    fi = fault_cone(g, ex.fault).fanin
    out = []
    for i in fix:
        p = order[i]
        out.append(dict(pos=i, hops=hops.get(p, -1), in_site_fanin=p in fi,
                        care=bool(ex.care[i]),
                        disagrees_podem=bool(ex.care[i]) and int(vec[i]) != int(ex.target[i]),
                        conf=abs(float(probs[i]) - 0.5), conf_rank=conf_rank[i]))
    return out


@torch.no_grad()
def eval_model(pol, items, circuits, cdev, dev, reward, m, search, fwd):
    gen = torch.Generator(device=dev).manual_seed(EVAL_SEED)
    rows = []
    for s in range(0, len(items), 32):
        chunk = items[s:s + 32]
        b = collate(chunk, cdev, pol.relations, dev)
        z = fwd(pol, b)
        counts = torch.bincount(b["pi_graph"].cpu(), minlength=len(chunk)).tolist()
        probs = list(torch.split(torch.sigmoid(z).float().cpu(), counts))
        samples = (split_vectors(sample_actions(z, m, gen), b["pi_graph"], len(chunk))
                   if m else [[] for _ in chunk])
        dets = [(p >= 0.5).long().tolist() for p in probs]
        r_det = reward(chunk, [[v] for v in dets])
        r_smp = reward(chunk, samples) if m else [[] for _ in chunk]
        for ex, p, v, rd, rs in zip(chunk, probs, dets, r_det, r_smp):
            ct = circuits[ex.circuit]
            g = ct.graph
            det = detected_by(ct, ex.fault, v)
            if bool(rd[0]) != det:
                raise AssertionError(f"{ex.key}: ExactReward disagrees with simulate.detects")
            p_ = p.tolist()
            pc = p.double().clamp(1e-12, 1 - 1e-12)
            row = dict(det=det, P=len(v), s_first=first_success(rs), s_count=int(sum(rs)),
                       ent=float((-(pc * pc.log() + (1 - pc) * (1 - pc).log())).mean()),
                       unsure=float(((p >= 0.2) & (p <= 0.8)).float().mean()))
            if search and not det:
                order = pi_order(g)
                names = {q: g.nodes[q].name for q in g.pis}
                a = analyse_flips(g, order, names, ex, v)
                rel = relevant_pis(g, ex.fault)
                conf = flip_order("confidence", p_)
                conf_rank = {i: k for k, i in enumerate(conf)}
                fixset = set(a["fix"])
                seqs = dict(confidence=conf, relevant=flip_order("relevant", p_, rel),
                            random=flip_order("random", p_, seed=fault_seed(ex.key)))
                assert fixset <= set(rel), f"{ex.key}: a detecting flip outside the support"
                row.update(activated=a["activated"], reach=a.get("reach"), fix=a["fix"],
                           n_rel=len(rel),
                           **{f"rank_{k}": first_success([int(i in fixset) for i in seqs[k]])
                              for k in FLIP_ORDERS},
                           ctx=flip_context(g, order, ex, v, p_, a["fix"], conf_rank),
                           n_wrong_care=int(sum(1 for i in range(len(v)) if bool(ex.care[i])
                                                and v[i] != int(ex.target[i]))),
                           care_bits=int(ex.care.sum()), _p=p_, _v=v, **fault_type(g, ex))
            rows.append(row)
    return rows


def time_refine(pol, items, rows, circuits, cdev, dev, reward, fwd, budgets=(8, 32, None), n=24):
    """Wall time of the actual refine() procedure (confidence order) on the
    first n failing faults of a set, per budget. CPU, single process."""
    fails = [i for i, r in enumerate(rows) if not r["det"]][:n]
    out = {}
    for B in budgets:
        ts, calls = [], []
        for i in fails:
            ex = items[i]
            p, v = rows[i]["_p"], rows[i]["_v"]          # the vector eval_model scored
            t0 = time.perf_counter()
            r = refine(reward, ex, v, flip_order("confidence", p), B)
            ts.append(time.perf_counter() - t0)
            calls.append(r["calls"])
            assert r["calls"] == (1 + (rows[i]["rank_confidence"] + 1
                                       if 0 <= rows[i]["rank_confidence"] < (B or 10 ** 9)
                                       else min(B or rows[i]["P"], rows[i]["P"]))), "accounting"
        out["all" if B is None else str(B)] = dict(n=len(fails), ms_mean=1000 * float(np.mean(ts))
                                                  if ts else None, calls_mean=float(np.mean(calls))
                                                  if calls else None)
    return out


def random_baseline(flow, circuits, sets, reward):
    out = dict(flow=flow, m=RANDOM_M, sets={})
    for name, items in sets.items():
        firsts, counts, prand = [], [], []
        by_c = {}
        for i, e in enumerate(items):
            by_c.setdefault(e.circuit, []).append(i)
        pr = [None] * len(items)
        for c, idx in by_c.items():
            vals = random_detect_prob(circuits[c].graph, [items[i].fault for i in idx], 1024, 0)
            for i, x in zip(idx, vals):
                pr[i] = float(x)
        for e in items:
            vs = random_stream(circuits[e.circuit].num_pis, RANDOM_M, fault_seed(e.key))
            r = reward([e], [vs])[0]
            firsts.append(first_success(r))
            counts.append(int(sum(r)))
        out["sets"][name] = dict(first=firsts, count=counts, prand=pr,
                                 circuit=[e.circuit for e in items])
        print("random", name, f"best-of-1 {np.mean([0 <= f < 1 for f in firsts]):.3f}",
              f"best-of-32 {np.mean([0 <= f < 32 for f in firsts]):.3f}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", nargs="*", default=[], help="NAME=checkpoint (repo-relative)")
    ap.add_argument("--flow", default="techmap")
    ap.add_argument("--mapped", default=None, help="add the mapped:<c> sets of this flow pair")
    ap.add_argument("--tag", default="", help="suffix of the output file name")
    ap.add_argument("--m", type=int, default=32)
    ap.add_argument("--no-search", action="store_true")
    ap.add_argument("--random-only", action="store_true")
    ap.add_argument("--sets", nargs="*", default=None, help="restrict to these set names")
    ap.add_argument("--limit", type=int, default=0, help="first N faults per set (smoke tests)")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    torch.set_num_threads(1)
    import stage45_train as s45
    from stage6_train import load_policy
    OUT.mkdir(parents=True, exist_ok=True)
    circuits, train, sets = load_eval_sets(a.flow, mapped=a.mapped)
    if a.sets:
        sets = {k: v for k, v in sets.items() if k in a.sets}
    if a.limit:
        sets = {k: v[:a.limit] for k, v in sets.items()}
    keys = {e.key for e in train}
    for k, items in sets.items():
        if keys & {e.key for e in items}:
            raise AssertionError(f"{k} shares faults with the training set")
    reward = ExactReward(circuits)
    if a.random_only:
        t0 = time.time()
        res = random_baseline(a.flow, circuits, sets, reward)
        res["seconds"] = time.time() - t0
        (OUT / f"random_{a.flow}{a.tag}.json").write_text(json.dumps(res))
        print("RANDOM_DONE", a.flow, flush=True)
        return
    dev = torch.device(a.device)
    cdev = {c: ct.to(dev) for c, ct in circuits.items()}
    in_dim = circuits["c17"].x_struct.size(1) + train[0].fault_x.size(1)
    for spec in a.run:
        name, ck = spec.split("=", 1)
        pol = load_policy(ROOT / ck, in_dim, dev)
        res = dict(name=name, ckpt=ck, flow=a.flow, m=a.m, eval_seed=EVAL_SEED, sets={},
                   params=sum(p.numel() for p in pol.parameters()))
        t0 = time.time()
        for sname, items in sets.items():
            t1 = time.time()
            rows = eval_model(pol, items, circuits, cdev, dev, reward, a.m, not a.no_search, s45.fwd)
            entry = dict(rows=rows, keys=[list(e.key) for e in items],
                         circuit=[e.circuit for e in items], seconds=time.time() - t1)
            if not a.no_search and sname.startswith("test-circuit:"):
                entry["refine_wall"] = time_refine(pol, items, rows, circuits, cdev, dev,
                                                   reward, s45.fwd)
            for r in rows:
                r.pop("_p", None)
                r.pop("_v", None)
            res["sets"][sname] = entry
            d = np.mean([r["det"] for r in rows])
            b32 = np.mean([0 <= r["s_first"] < 32 for r in rows]) if a.m >= 32 else float("nan")
            print(name, sname, f"det {d:.3f} best-of-32 {b32:.3f} ({time.time() - t1:.0f}s)",
                  flush=True)
        res["seconds"] = time.time() - t0
        (OUT / f"search_{name}{a.tag}.json").write_text(json.dumps(res))
        print("SEARCH_DONE", name, f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
