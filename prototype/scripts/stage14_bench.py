"""Stage 14: SmartPODEM variants on Stage 13's escalated faults, per-fault JSONL.

    python scripts/stage14_bench.py --circuit c1355 --faults-from dev3 --methods Sb Sbs_r Sbs_a Sb_a --tag p1dev
    python scripts/stage14_bench.py --circuit c3540 --faults-from u_iscas --methods SC Sbs --tag p1u
    python scripts/stage14_bench.py --circuit r8_b14 --source r8 --faults-from u_r8 --methods Sba Sbsa \
        --adapted results/stage14/ckpt/r8_b14.pt --tag p3u --shard 0/4

Fault list: Stage 13's own records for this circuit in the tag `--faults-from`: the faults
the M0@10 screen left open (FAST records not DETECTED / PROVEN_UNTESTABLE; on a tag without
a screen, the Sb records with escalated=True). Each fault is rebuilt from its (node,
stuck_at, branch_to) and checked against the record's description, and keeps Stage 13's
`idx`, so every record here pairs with Stage 13's M0 / SC / Sb records fault by fault.
On a fault the screen resolves every method returns the screen's result (same first 10
backtracks), so nothing outside this list can differ between methods.

Every fault first re-runs the screen (M0@10, record FAST): it must ABORT again with the same
backtrack count as in Stage 13, or the run stops. The model is evaluated only here, on
faults that escalate (Stage 13 section 6: its bench computed it for every fault).

Methods (budget 200 backtracks; the escalation gets what M0@10 left of it):
  SC     M0@10 -> 33 random vectors -> SCOAP PODEM          (Stage 13's classical twin)
  Sb     M0@10 -> model vector + 32 flips -> PODEM, neural polarity + neural backtrace, level
         tie-break, hard gates "repair"                        (Stage 13's Sb, reproduced)
  Sb_a   Sb with hard="agree"                                  (Phase 1 ablation, dev only)
  Sbs_r  Sb on SCOAP PODEM: SCOAP tie-break + SCOAP side inputs, hard="repair"
  Sbs_a  the same, hard="agree"
  Sbs    Sbs_r or Sbs_a, whichever FROZEN_HARD names (frozen on the dev set, before any
         unseen-circuit run)
  Sba    Sb's mechanism with the per-circuit ADAPTED model (--adapted)
  Sbsa   Sbs's mechanism with the adapted model
  SbsX / SbsaX  extended pre-search (NOT budget-matched to SC): SC's 33 random vectors, then
         the model's 33, then Sbs's search
 exploratory, added after the p1u pass (no registered hypothesis):
  SCX    66 random vectors (SC's 33, then the next 33 of the same stream) -> SCOAP PODEM: the
         classical control with SbsX's 66 simulations
"""

from __future__ import annotations

import argparse
import glob
import gzip
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src.fault import Fault, StuckAt  # noqa: E402
from src.hybrid_podem import (DETECTED, PROVEN_UNTESTABLE, GuidedPodem, NeuralGuide,  # noqa: E402
                              neural_candidates, presearch, random_candidates, solve)
from src.refine import relevant_pis  # noqa: E402
from stage13_bench import DEFAULT_CKPT, fault_seed, git_commit, md5  # noqa: E402

FROZEN_HARD = "repair"     # set from the dev pass (results/stage14/protocol.md) before unseen runs

# name -> (model, podem kind, tie_break, hard, pre-search)
SPECS = {
    "SC": (None, "scoap", None, None, "random"),
    "Sb": ("pre", "level", "level", "repair", "neural"),
    "Sb_a": ("pre", "level", "level", "agree", "neural"),
    "Sbs_r": ("pre", "scoap", "scoap", "repair", "neural"),
    "Sbs_a": ("pre", "scoap", "scoap", "agree", "neural"),
    "Sbs": ("pre", "scoap", "scoap", FROZEN_HARD, "neural"),
    "Sba": ("ada", "level", "level", "repair", "neural"),
    "Sbsa": ("ada", "scoap", "scoap", FROZEN_HARD, "neural"),
    "SbsX": ("pre", "scoap", "scoap", FROZEN_HARD, "random+neural"),
    "SbsaX": ("ada", "scoap", "scoap", FROZEN_HARD, "random+neural"),
    "SCX": (None, "scoap", None, None, "random66"),
}
SOLVED = (DETECTED, PROVEN_UNTESTABLE)


RECORDS = {"stage13": ROOT / "results" / "stage13" / "runs",       # Stage 13's techmap passes
           "stage14": ROOT / "results" / "stage14" / "screen"}     # stage14_screen.py (other flows)


def stage13_records(tag: str, circuit: str, records: str = "stage13"):
    d = RECORDS[records] / tag
    files = sorted(glob.glob(str(d / f"{circuit}_s*of*.jsonl"))) or \
        sorted(glob.glob(str(d / f"{circuit}_s*of*.jsonl.gz")))
    out = []
    for fn in files:
        for line in (gzip.open(fn, "rt") if fn.endswith(".gz") else open(fn)):
            r = json.loads(line)
            if r.get("kind") == "fault" and r["circuit"] == circuit:
                out.append(r)
    if not out:
        raise SystemExit(f"no Stage 13 records for {circuit} in {d}")
    return out


def escalated_faults(g, recs):
    """-> sorted [(idx, Fault, stage13 fast_backtracks)] the screen left open."""
    fast = {r["idx"]: r for r in recs if r["method"] == "FAST"}
    if fast:
        pick = {i: r for i, r in fast.items() if r["status"] not in SOLVED}
        fbt = {i: r["backtracks"] for i, r in pick.items()}
    else:
        pick = {r["idx"]: r for r in recs if r["method"] == "Sb" and r.get("escalated")}
        fbt = {i: r["fast_backtracks"] for i, r in pick.items()}
    out = []
    for i in sorted(pick):
        r = pick[i]
        f = Fault(int(r["node"]), StuckAt(int(r["stuck_at"])),
                  None if r["branch_to"] is None else int(r["branch_to"])).validate(g)
        if f.describe(g) != r["fault"]:
            raise AssertionError(f"{g.name} idx {i}: rebuilt {f.describe(g)!r} != Stage 13 {r['fault']!r}")
        out.append((i, f, fbt[i]))
    return out


def load_graph(c: str, source: str, flow: str = "techmap"):
    if source == "r8":
        import stage8_data  # noqa: F401  (patches Stage 7's loaders for r8_ names)
        import stage7_data as d7
        return d7.graph(c, flow)
    from hgat_sweep import load
    return load(c, flow, ROOT / "build" / "iscas85")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--circuit", required=True)
    ap.add_argument("--source", default="iscas85", choices=("iscas85", "r8"))
    ap.add_argument("--faults-from", required=True, help="tag whose screen records give the fault list")
    ap.add_argument("--records", default="stage13", choices=sorted(RECORDS),
                    help="stage13: results/stage13/runs/<tag>; stage14: results/stage14/screen/<tag>")
    ap.add_argument("--flow", default="techmap", help="netlist flow (the screen must have used the same)")
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--fast-limit", type=int, default=10)
    ap.add_argument("--flip-budget", type=int, default=32)
    ap.add_argument("--tau", type=float, default=0.1)
    ap.add_argument("--timeout", type=float, default=60.0)
    ap.add_argument("--ckpt", default=DEFAULT_CKPT)
    ap.add_argument("--adapted", default="", help="per-circuit adapted checkpoint (Sba / Sbsa / SbsaX)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--max-faults", type=int, default=0)
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    torch.set_num_threads(1)
    bad = set(a.methods) - set(SPECS)
    if bad:
        raise SystemExit(f"unknown methods {bad}")
    if any(SPECS[m][0] == "ada" for m in a.methods) and not a.adapted:
        raise SystemExit("adapted methods need --adapted")

    import stage6_train as s6
    c = a.circuit
    t0 = time.perf_counter()
    g = load_graph(c, a.source, a.flow)
    order = g.topo_order()
    todo_faults = escalated_faults(g, stage13_records(a.faults_from, c, a.records))
    if a.max_faults:
        todo_faults = todo_faults[:a.max_faults]
    si, sn = (int(x) for x in a.shard.split("/"))
    todo_faults = todo_faults[si::sn]
    gps = {"level": GuidedPodem(g, "level"), "scoap": GuidedPodem(g, "scoap")}
    prep_graph_ms = (time.perf_counter() - t0) * 1e3

    guides, md5s, prep_neural = {}, {}, {}
    for key, path in (("pre", a.ckpt), ("ada", a.adapted)):
        if any(SPECS[m][0] == key for m in a.methods):
            p = ROOT / path
            md5s[key] = md5(p)
            guides[key] = NeuralGuide(s6.load_policy(p, in_dim=31, device=torch.device(a.device)), a.device)
            prep_neural[key] = guides[key].add_circuit(g)

    out_dir = ROOT / "results" / "stage14" / "runs" / a.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{c}_s{si}of{sn}.jsonl"
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            r = json.loads(line)
            if r.get("kind") == "fault":
                done.add((r["idx"], r["method"]))
    f = out.open("a")
    if not done:
        f.write(json.dumps(dict(
            kind="header", circuit=c, methods=a.methods, specs={m: SPECS[m] for m in a.methods},
            frozen_hard=FROZEN_HARD, limit=a.limit, fast_limit=a.fast_limit, flip_budget=a.flip_budget,
            tau=a.tau, timeout_s=a.timeout, ckpt=a.ckpt if "pre" in md5s else None, ckpt_md5=md5s.get("pre"),
            adapted=a.adapted or None, adapted_md5=md5s.get("ada"), faults_from=a.faults_from,
            device=a.device, torch_threads=torch.get_num_threads(), commit=git_commit(), source=a.source,
            flow=a.flow, records=a.records,
            nodes=g.num_nodes, pis=len(g.pis), shard=a.shard, n_idx=len(todo_faults),
            prep_graph_ms=prep_graph_ms, prep_neural_ms=prep_neural,
            host=os.uname().nodename if hasattr(os, "uname") else "")) + "\n")
        f.flush()

    P = len(g.pis)
    zero = dict(status=DETECTED, reason="presearch", decisions=0, backtracks=0, implications=0, gate_evals=0,
                overrides=0, deadzone=0, podem_ms=0.0, verify_ms=0.0, cube_size=None)
    for n_done, (i, flt, s13_fbt) in enumerate(todo_faults):
        todo = [m for m in a.methods if (i, m) not in done]
        if not todo:
            continue
        base = dict(kind="fault", circuit=c, idx=i, fault=flt.describe(g), node=flt.node,
                    stuck_at=int(flt.stuck_at), branch_to=flt.branch_to)
        gps["level"].set_guidance(None)
        fast = solve(gps["level"], flt, a.fast_limit, timeout_s=a.timeout)
        if fast.status in SOLVED or fast.backtracks != s13_fbt:
            raise AssertionError(f"{c} idx {i}: screen {fast.status}/{fast.backtracks} != Stage 13 ABORTED/{s13_fbt}")
        if (i, "FAST") not in done:
            rec = dict(base, method="FAST", limit=a.fast_limit, **fast.as_dict())
            rec["total_ms"] = rec["podem_ms"] + rec["verify_ms"]
            f.write(json.dumps(rec) + "\n")
            done.add((i, "FAST"))
        rest = max(0, a.limit - fast.backtracks)
        cache = {}

        def probs(key):                       # lazy: one forward per model per escalated fault
            if key not in cache:
                cache[key] = guides[key].probs(g, flt)
            return cache[key]

        def rel():
            if "rel" not in cache:
                tr = time.perf_counter()
                cache["rel"] = (relevant_pis(g, flt), (time.perf_counter() - tr) * 1e3)
            return cache["rel"]

        rot = i % len(todo)
        for m in todo[rot:] + todo[:rot]:
            model, kind, tie, hard, pre = SPECS[m]
            rec = dict(base, method=m, limit=a.limit, model=model, tie=tie, hard=hard, presearch_kind=pre,
                       prep_ms=0.0, neural_ms=0.0, presearch_ms=0.0, forward_passes=0, sim_calls=0,
                       sim_lanes=0, shot_detected=None, presearch_detected=None, rand_detected=None,
                       escalated=True, fast_status=fast.status, fast_backtracks=fast.backtracks)
            cands, extra_ms = [], 0.0
            nrand = 2 * (a.flip_budget + 1) if pre == "random66" else (a.flip_budget + 1 if "random" in pre else 0)
            if nrand:
                cands += random_candidates(P, nrand, fault_seed(c, i))
            if model is not None:
                p, nt = probs(model)
                r_pis, r_ms = rel()
                rec.update(prep_ms=nt["prep_ms"], neural_ms=nt["neural_ms"], forward_passes=1)
                cands += neural_candidates(p, r_pis, a.flip_budget)
                extra_ms = r_ms
            ps = presearch(g, flt, cands, order=order)
            rec.update(presearch_ms=ps["sim_ms"] + extra_ms, sim_calls=ps["calls"], sim_lanes=ps["lanes"],
                       presearch_detected=ps["detected"])
            if nrand:
                rec["rand_detected"] = bool(ps["detected"] and ps["index"] < nrand)
            if model is not None:
                # the model's own vector is candidate `nrand`: judged even if a random one hit first
                rec["shot_detected"] = bool(presearch(g, flt, [cands[nrand]], order=order)["detected"])
            if ps["detected"]:
                r = dict(zero, vector="".join(map(str, ps["vector"])))
            else:
                gp = gps[kind]
                if model is None:
                    gp.set_guidance(None)
                else:
                    gp.set_guidance(p, tau=a.tau, polarity=True, backtrace=True, tie_break=tie, hard=hard)
                try:
                    r = solve(gp, flt, rest, timeout_s=a.timeout).as_dict()
                finally:
                    gp.set_guidance(None)
            for k in ("backtracks", "decisions", "implications", "gate_evals", "podem_ms", "verify_ms"):
                r[k] += getattr(fast, k)
            rec.update(r)
            rec["total_ms"] = (rec["prep_ms"] + rec["neural_ms"] + rec["presearch_ms"] + rec["podem_ms"]
                               + rec["verify_ms"])
            f.write(json.dumps(rec) + "\n")
        f.flush()
        if n_done % 25 == 0:
            print(c, a.shard, n_done, "/", len(todo_faults), f"{time.perf_counter() - t0:.0f}s", flush=True)
    f.close()
    print("BENCH14_DONE", c, a.shard, a.tag, f"{time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
