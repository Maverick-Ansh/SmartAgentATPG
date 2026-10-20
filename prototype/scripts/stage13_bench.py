"""Stage 13: SmartPODEM benchmark. Every method on the SAME faults, per-fault JSONL.

    python scripts/stage13_bench.py --circuit c1355 --shard 0/2 --tag main
    python scripts/stage13_bench.py --circuit c17 --tag smoke --max-faults 20

Fault list: build/stage4/<circuit>.pt exactly as scripts/stage4_build.py wrote it (every
uncollapsed stem + branch fault of the training circuits; the fixed seed-0 sample of 500
for held-out circuits). NOTHING is filtered: PODEM-aborted and redundant faults stay in.
Each record carries the fault's Stage 4 split (train / val / test site split of the
model's training circuits, `none` = never trained on (PODEM had no target), heldout).

Methods (budget = backtracks, PODEM's own unit; one decision flipped = one backtrack):
  M0   PODEM, level backtrace (the repository's Podem, via GuidedPodem with no guidance)
  M1   PODEM, SCOAP backtrace + SCOAP side-input order (non-neural heuristic)
  M2   PODEM + neural polarity preference (dead zone tau)
  M2b  M2 + neural backtrace (prefer the X input the model's vector already sets right)
  M12  SCOAP backtrace + neural polarity
  M2r  M2b's mechanism driven by uniform random p (control: is it the model or the mechanism?)
  M3   neural vector + up to B relevant single flips (exact sim), then M2 if all miss
  R    B+1 uniform random vectors (exact sim), then M0 if all miss (control for M3's pre-search)
  S    M0 with B_fast backtracks; if unresolved, M3 with the rest of the budget (selective)
 added after the first (dev-set) pass, then frozen for the confirmation circuits:
  M2t  neural backtrace only, PODEM's own polarity (ablation of M2b)
  M3b  M3 with M2b as the fallback search
  Sb   S with M2b as the fallback search
  R1   B+1 random vectors, then M1 (best classical one-shot: random patterns + SCOAP)
  SC   M0@B_fast, then random vectors, then M1 with the rest (classical selective twin of S/Sb)
 exploratory, added after addendum A (no hypothesis registered):
  RSb  B+1 random vectors first (R1's), then Sb with the full budget

Timing per record (ms): circuit-level prep is in the header line (amortised); per fault
prep_ms (fault columns) + neural_ms (forward, synchronised) + presearch_ms + podem_ms +
verify_ms = total_ms. The neural forward is computed once per fault and charged in full
to EVERY method that uses it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src.hybrid_podem import (ABORTED, DETECTED, PROVEN_UNTESTABLE, GuidedPodem,  # noqa: E402
                              NeuralGuide, neural_candidates, presearch, random_candidates,
                              solve)
from src.podem import Podem, pi_order  # noqa: E402
from src.refine import relevant_pis  # noqa: E402

DEFAULT_CKPT = "results/stage10/ckpt/ppo_det_240_s0_at160.pt"
METHODS = ("M0", "M1", "M2", "M2b", "M2t", "M12", "M2r", "M3", "R", "S",
           "M3b", "Sb", "R1", "SC", "RSb")
MAIN_METHODS = ("M0", "M1", "M2", "M2b", "M12", "M2r", "M3", "R", "S")   # the first pass (dev set)
NEURAL = {"M2", "M2b", "M2t", "M12", "M3", "S", "M3b", "Sb", "RSb"}
TRAIN_CIRCUITS = ["c17", "c432", "c499", "c880", "c1355", "c1908"]


def md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


def fault_splits() -> dict:
    """(circuit, node, stuck, branch) -> train | val | test, exactly Stage 4's split."""
    from src.vector_data import split_by_site
    pool = []
    for c in TRAIN_CIRCUITS:
        blob = torch.load(ROOT / "build" / "stage4" / f"{c}.pt", weights_only=False)
        pool += [e for e in blob["examples"] if e.status == "detected"]
    tr, va, te = split_by_site(pool, seed=0)
    out = {}
    for name, part in (("train", tr), ("val", va), ("test", te)):
        for e in part:
            out[e.key] = name
    return out


def fault_seed(circuit: str, i: int) -> int:
    return 1_000_003 * (1 + i) + int(hashlib.md5(circuit.encode()).hexdigest()[:6], 16)


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True).stdout.strip()
    except Exception:
        return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--circuit", required=True)
    ap.add_argument("--methods", nargs="*", default=list(MAIN_METHODS))
    ap.add_argument("--limit", type=int, default=200, help="backtrack budget")
    ap.add_argument("--tau", type=float, default=0.1)
    ap.add_argument("--flip-budget", type=int, default=32)
    ap.add_argument("--fast-limit", type=int, default=10, help="S: M0 backtracks before escalating")
    ap.add_argument("--timeout", type=float, default=60.0, help="wall-clock seconds per PODEM run")
    ap.add_argument("--ckpt", default=DEFAULT_CKPT)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--max-faults", type=int, default=0)
    ap.add_argument("--only-idx", default="", help="file with fault indices to run (one per line)")
    ap.add_argument("--only-idx-dir", default="", help="dir with hard_<circuit>.txt index files")
    ap.add_argument("--check-podem", type=int, default=30,
                    help="first N faults: plain Podem.run must equal M0 to the bit")
    ap.add_argument("--tag", default="main")
    ap.add_argument("--source", default="iscas85", choices=("iscas85", "r8"),
                    help="r8: the Stage 8 real full-scan cores (src/real8.py), techmap")
    ap.add_argument("--all-faults", action="store_true",
                    help="every fault of the circuit (fault.enumerate_faults order), no Stage 4 build")
    ap.add_argument("--escalated-only", action="store_true",
                    help="screen every fault with M0 at --fast-limit (record method FAST); run --methods "
                         "only on the faults the screen leaves unresolved")
    a = ap.parse_args()
    torch.set_num_threads(1)
    bad = set(a.methods) - set(METHODS)
    if bad:
        raise SystemExit(f"unknown methods {bad}")

    from hgat_sweep import load
    import stage6_train as s6
    c = a.circuit
    t0 = time.perf_counter()
    if a.source == "r8":
        import stage8_data  # noqa: F401  (patches Stage 7's loaders for r8_ names)
        import stage7_data as d7
        g = d7.graph(c, "techmap")
    else:
        g = load(c, "techmap", ROOT / "build" / "iscas85")
    if a.all_faults:
        from src.fault import enumerate_faults
        from src.vector_data import fault_key
        faults = enumerate_faults(g)
        build_status = [None] * len(faults)
        keys = [fault_key(c, f) for f in faults]
    else:
        exs = torch.load(ROOT / "build" / "stage4" / f"{c}.pt", weights_only=False)["examples"]
        faults, build_status, keys = [e.fault for e in exs], [e.status for e in exs], [e.key for e in exs]
    splits = fault_splits() if c in TRAIN_CIRCUITS else {}
    order = g.topo_order()
    gp_level = GuidedPodem(g, "level")
    gp_scoap = GuidedPodem(g, "scoap") if {"M1", "M12", "R1", "SC"} & set(a.methods) else None
    plain = Podem(g)
    prep_graph_ms = (time.perf_counter() - t0) * 1e3

    guide, ck_md5, prep_neural_ms = None, None, 0.0
    if NEURAL & set(a.methods):
        ck = ROOT / a.ckpt
        ck_md5 = md5(ck)
        dev = torch.device(a.device)
        pol = s6.load_policy(ck, in_dim=31, device=dev)
        guide = NeuralGuide(pol, dev)
        prep_neural_ms = guide.add_circuit(g)

    idx = list(range(len(faults)))
    if a.only_idx_dir:
        a.only_idx = str(ROOT / a.only_idx_dir / f"hard_{c}.txt")
    if a.only_idx:
        keep = {int(x) for x in Path(a.only_idx).read_text().split()}
        idx = [i for i in idx if i in keep]
    if a.max_faults:
        idx = idx[:a.max_faults]
    si, sn = (int(x) for x in a.shard.split("/"))
    idx = idx[si::sn]

    out_dir = ROOT / "results" / "stage13" / "runs" / a.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{c}_s{si}of{sn}.jsonl"
    done = set()
    fast_done = {}
    if out.exists():
        for line in out.read_text().splitlines():
            r = json.loads(line)
            if r.get("kind") == "fault":
                done.add((r["idx"], r["method"]))
                if r["method"] == "FAST":
                    fast_done[r["idx"]] = r["status"]
    f = out.open("a")
    if not done:
        f.write(json.dumps(dict(kind="header", circuit=c, methods=a.methods, limit=a.limit, tau=a.tau,
                                flip_budget=a.flip_budget, fast_limit=a.fast_limit, timeout_s=a.timeout,
                                ckpt=a.ckpt if guide else None, ckpt_md5=ck_md5, device=a.device,
                                torch_threads=torch.get_num_threads(), commit=git_commit(),
                                nodes=g.num_nodes, pis=len(g.pis), pos=len(g.pos), faults=len(faults),
                                source=a.source, all_faults=a.all_faults, escalated_only=a.escalated_only,
                                shard=a.shard, n_idx=len(idx), prep_graph_ms=prep_graph_ms,
                                prep_neural_ms=prep_neural_ms,
                                gpu=torch.cuda.get_device_name(0) if a.device.startswith("cuda") else None,
                                host=os.uname().nodename if hasattr(os, "uname") else "")) + "\n")
        f.flush()

    P = len(g.pis)
    checked = 0
    for n_done, i in enumerate(idx):
        flt = faults[i]
        base = dict(kind="fault", circuit=c, idx=i, fault=flt.describe(g), node=flt.node,
                    stuck_at=int(flt.stuck_at), branch_to=flt.branch_to, build_status=build_status[i],
                    split=splits.get(keys[i], "none") if c in TRAIN_CIRCUITS else "heldout")
        if a.escalated_only:
            # the screen: exactly the fast phase S / Sb / SC begin with (and M0's first 10
            # backtracks), so on a fault it resolves all four methods return this result
            if i not in fast_done:
                gp_level.set_guidance(None)
                fr = solve(gp_level, flt, a.fast_limit, timeout_s=a.timeout)
                rec = dict(base, method="FAST", limit=a.fast_limit, **fr.as_dict())
                rec["total_ms"] = rec["podem_ms"] + rec["verify_ms"]
                f.write(json.dumps(rec) + "\n")
                fast_done[i] = fr.status
            if fast_done[i] in (DETECTED, PROVEN_UNTESTABLE):
                if n_done % 1000 == 0:
                    f.flush()
                    print(c, a.shard, n_done, "/", len(idx), f"{time.perf_counter() - t0:.0f}s", flush=True)
                continue
        todo = [m for m in a.methods if (i, m) not in done]
        if not todo:
            continue
        probs, nt, rel = None, None, None
        if NEURAL & set(todo):
            probs, nt = guide.probs(g, flt)
        rel_ms = 0.0
        if {"M3", "S", "M3b", "Sb", "RSb"} & set(todo):
            tr = time.perf_counter()
            rel = relevant_pis(g, flt)
            rel_ms = (time.perf_counter() - tr) * 1e3      # charged to M3 / S pre-search
        rot = i % len(todo)
        for m in todo[rot:] + todo[:rot]:
            rec = dict(base, method=m, limit=a.limit, prep_ms=0.0, neural_ms=0.0, presearch_ms=0.0,
                       podem_ms=0.0, verify_ms=0.0, forward_passes=0, sim_calls=0, sim_lanes=0,
                       shot_detected=None, presearch_detected=None, escalated=None)
            if m in NEURAL and m not in ("S", "Sb", "RSb"):  # selective methods pay only on escalation
                rec.update(prep_ms=nt["prep_ms"], neural_ms=nt["neural_ms"], forward_passes=1)

            def run_podem(gp, limit, guided_probs=None, polarity=False, backtrace=False):
                gp.set_guidance(guided_probs, tau=a.tau, polarity=polarity, backtrace=backtrace)
                try:
                    return solve(gp, flt, limit, timeout_s=a.timeout)
                finally:
                    gp.set_guidance(None)

            def presearch_then(cands, then, extra_ms=0.0):
                ps = presearch(g, flt, cands, order=order)
                rec.update(presearch_ms=ps["sim_ms"] + extra_ms, sim_calls=ps["calls"], sim_lanes=ps["lanes"],
                           shot_detected=ps["shot_detected"], presearch_detected=ps["detected"])
                if ps["detected"]:
                    return dict(status=DETECTED, reason="presearch", vector="".join(map(str, ps["vector"])),
                                decisions=0, backtracks=0, implications=0, gate_evals=0, overrides=0,
                                deadzone=0, podem_ms=0.0, verify_ms=0.0, cube_size=None)
                return then().as_dict()

            if m == "M0":
                r = run_podem(gp_level, a.limit).as_dict()
            elif m == "M1":
                r = run_podem(gp_scoap, a.limit).as_dict()
            elif m == "M2":
                r = run_podem(gp_level, a.limit, probs, polarity=True).as_dict()
            elif m == "M2b":
                r = run_podem(gp_level, a.limit, probs, polarity=True, backtrace=True).as_dict()
            elif m == "M2t":
                r = run_podem(gp_level, a.limit, probs, polarity=False, backtrace=True).as_dict()
            elif m == "M12":
                r = run_podem(gp_scoap, a.limit, probs, polarity=True).as_dict()
            elif m == "M2r":
                rp = np.random.default_rng(fault_seed(c, i)).random(P)
                r = run_podem(gp_level, a.limit, rp, polarity=True, backtrace=True).as_dict()
            elif m == "M3":
                r = presearch_then(neural_candidates(probs, rel, a.flip_budget),
                                   lambda: run_podem(gp_level, a.limit, probs, polarity=True), rel_ms)
            elif m == "R":
                r = presearch_then(random_candidates(P, a.flip_budget + 1, fault_seed(c, i)),
                                   lambda: run_podem(gp_level, a.limit))
            elif m == "M3b":
                r = presearch_then(neural_candidates(probs, rel, a.flip_budget),
                                   lambda: run_podem(gp_level, a.limit, probs, polarity=True, backtrace=True),
                                   rel_ms)
            elif m == "R1":
                r = presearch_then(random_candidates(P, a.flip_budget + 1, fault_seed(c, i)),
                                   lambda: run_podem(gp_scoap, a.limit))
            elif m == "RSb":
                ps0 = presearch(g, flt, random_candidates(P, a.flip_budget + 1, fault_seed(c, i)), order=order)
                if ps0["detected"]:
                    rec.update(presearch_ms=ps0["sim_ms"], sim_calls=ps0["calls"], sim_lanes=ps0["lanes"],
                               shot_detected=ps0["shot_detected"], presearch_detected=True, escalated=False)
                    r = dict(status=DETECTED, reason="presearch", vector="".join(map(str, ps0["vector"])),
                             decisions=0, backtracks=0, implications=0, gate_evals=0, overrides=0,
                             deadzone=0, podem_ms=0.0, verify_ms=0.0, cube_size=None)
                else:
                    fast = run_podem(gp_level, a.fast_limit)
                    if fast.status in (DETECTED, PROVEN_UNTESTABLE):
                        r = fast.as_dict()
                        rec.update(presearch_ms=ps0["sim_ms"], sim_calls=ps0["calls"], sim_lanes=ps0["lanes"],
                                   presearch_detected=False, escalated=False)
                    else:
                        rest = max(0, a.limit - fast.backtracks)
                        rec.update(escalated=True, prep_ms=nt["prep_ms"], neural_ms=nt["neural_ms"],
                                   forward_passes=1)
                        r = presearch_then(neural_candidates(probs, rel, a.flip_budget),
                                           lambda: run_podem(gp_level, rest, probs, polarity=True, backtrace=True),
                                           rel_ms + ps0["sim_ms"])
                        rec["sim_calls"] += ps0["calls"]
                        rec["sim_lanes"] += ps0["lanes"]
                        for k in ("backtracks", "decisions", "implications", "gate_evals", "podem_ms", "verify_ms"):
                            r[k] += getattr(fast, k)
                        rec.update(fast_status=fast.status, fast_backtracks=fast.backtracks)
            elif m in ("S", "Sb", "SC"):
                fast = run_podem(gp_level, a.fast_limit)
                if fast.status in (DETECTED, PROVEN_UNTESTABLE):
                    r = fast.as_dict()
                    rec.update(escalated=False)
                else:
                    # budget-matched: the escalation gets what the fast attempt left of the
                    # SAME backtrack budget (its aborting backtrack included)
                    rest = max(0, a.limit - fast.backtracks)
                    rec.update(escalated=True)
                    if m == "SC":       # classical: random vectors, then SCOAP PODEM
                        r = presearch_then(random_candidates(P, a.flip_budget + 1, fault_seed(c, i)),
                                           lambda: run_podem(gp_scoap, rest))
                    else:
                        rec.update(prep_ms=nt["prep_ms"], neural_ms=nt["neural_ms"], forward_passes=1)
                        bt = m == "Sb"
                        r = presearch_then(neural_candidates(probs, rel, a.flip_budget),
                                           lambda: run_podem(gp_level, rest, probs, polarity=True, backtrace=bt),
                                           rel_ms)
                    # the fast attempt's work is part of the method's cost
                    r["backtracks"] += fast.backtracks
                    r["decisions"] += fast.decisions
                    r["implications"] += fast.implications
                    r["gate_evals"] += fast.gate_evals
                    r["podem_ms"] += fast.podem_ms
                    r["verify_ms"] += fast.verify_ms
                    rec.update(fast_status=fast.status, fast_backtracks=fast.backtracks)
            rec.update(r)
            rec["total_ms"] = (rec["prep_ms"] + rec["neural_ms"] + rec["presearch_ms"] + rec["podem_ms"]
                               + rec["verify_ms"])
            if m == "M0" and checked < a.check_podem:      # the guided class IS PODEM when unguided
                ref = plain.run(flt, backtrack_limit=a.limit)
                got = (r["status"], r["backtracks"], r["decisions"])
                want = ({"detected": DETECTED, "redundant": PROVEN_UNTESTABLE, "aborted": ABORTED}[ref.status],
                        ref.backtracks, ref.decisions)
                if got != want:
                    raise AssertionError(f"{c} {flt.describe(g)}: M0 {got} != Podem {want}")
                checked += 1
            f.write(json.dumps(rec) + "\n")
        f.flush()
        if n_done % 100 == 0:
            print(c, a.shard, n_done, "/", len(idx), f"{time.perf_counter() - t0:.0f}s", flush=True)
    f.close()
    print("BENCH13_DONE", c, a.shard, a.tag, f"{time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
