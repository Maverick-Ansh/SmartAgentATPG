"""Stages 16 and 17: SmartPODEM methods on a circuit's escalated faults, with an exact search memo.

    python scripts/stage15_bench.py --circuit r8_b14 --flow gates --methods Sba Sbsa SbsaX \
        --adapted results/stage15_18/ckpt/s16/r8_b14_gates_strict_s1.pt --tag s16_g_s1 --shard 0/4
    python scripts/stage15_bench.py --circuit n17_b17 --flow techmap --methods M0 SC SCX Sb Sbs SbsX --tag n17_base

Stage 14's bench (scripts/stage14_bench.py, read its docstring) with three changes:
  * any circuit (unseen suite or N17) and its screen via stage15_common.screen_records; every
    escalated fault re-runs the screen first, which must reproduce the record (status, backtracks);
  * M0: PODEM with the full 200 backtracks from scratch (Stage 13's M0), no pre-search;
  * search memo: the escalation search is a pure function of (PODEM kind, guidance model, tie-break,
    hard rule, remaining budget). Methods that differ only in their pre-search (SbsaX vs Sbsa, SCX vs
    SC, SbsX vs Sbs) share it: the first one to reach it runs it, the next reuses the result and is
    charged the measured time of that run (`memo_of` names the method that ran it). --no-memo turns
    it off (the check against Stage 14's unmemoised records uses both).
-> results/stage15_18/runs/<tag>/<circuit>_<flow>_s<i>of<n>.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src.fault import enumerate_faults  # noqa: E402
from src.hybrid_podem import (DETECTED, PROVEN_UNTESTABLE, GuidedPodem, NeuralGuide,  # noqa: E402
                              neural_candidates, presearch, random_candidates, solve)
from src.refine import relevant_pis  # noqa: E402
from stage13_bench import DEFAULT_CKPT, fault_seed, git_commit  # noqa: E402
from stage14_bench import FROZEN_HARD, SPECS  # noqa: E402
from stage15_common import OUT, esc_cap, load_graph, md5, screen_records  # noqa: E402

SPECS15 = dict(SPECS, M0=(None, "level", None, None, "none"))
SOLVED = (DETECTED, PROVEN_UNTESTABLE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--circuit", required=True)
    ap.add_argument("--flow", default="techmap")
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--fast-limit", type=int, default=10)
    ap.add_argument("--flip-budget", type=int, default=32)
    ap.add_argument("--tau", type=float, default=0.1)
    ap.add_argument("--timeout", type=float, default=60.0)
    ap.add_argument("--ckpt", default=DEFAULT_CKPT)
    ap.add_argument("--adapted", default="")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--no-memo", action="store_true")
    ap.add_argument("--esc-cap", type=int, default=0, help="Stage 17: fixed sample of at most N escalated faults")
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    torch.set_num_threads(1)
    bad = set(a.methods) - set(SPECS15)
    if bad:
        raise SystemExit(f"unknown methods {bad}")
    if any(SPECS15[m][0] == "ada" for m in a.methods) and not a.adapted:
        raise SystemExit("adapted methods need --adapted")

    import stage6_train as s6
    c = a.circuit
    t0 = time.perf_counter()
    g = load_graph(c, a.flow)
    order = g.topo_order()
    faults = enumerate_faults(g)
    fast_recs = screen_records(c, a.flow)
    esc = [i for i in sorted(fast_recs) if fast_recs[i]["status"] not in SOLVED]
    for i in esc:
        if faults[i].describe(g) != fast_recs[i]["fault"]:
            raise AssertionError(f"{c} idx {i}: {faults[i].describe(g)!r} != screen {fast_recs[i]['fault']!r}")
    n_esc_all = len(esc)
    esc = esc_cap(c, a.flow, esc, a.esc_cap)
    si, sn = (int(x) for x in a.shard.split("/"))
    todo_idx = esc[si::sn]
    gps = {"level": GuidedPodem(g, "level"), "scoap": GuidedPodem(g, "scoap")}
    prep_graph_ms = (time.perf_counter() - t0) * 1e3

    guides, md5s, prep_neural = {}, {}, {}
    for key, path in (("pre", a.ckpt), ("ada", a.adapted)):
        if any(SPECS15[m][0] == key for m in a.methods):
            p = ROOT / path
            md5s[key] = md5(p)
            guides[key] = NeuralGuide(s6.load_policy(p, in_dim=31, device=torch.device(a.device)), a.device)
            prep_neural[key] = guides[key].add_circuit(g)

    out_dir = OUT / "runs" / a.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{c}_{a.flow}_s{si}of{sn}.jsonl"
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            r = json.loads(line)
            if r.get("kind") == "fault":
                done.add((r["idx"], r["method"]))
    f = out.open("a")
    if not done:
        f.write(json.dumps(dict(
            kind="header", circuit=c, flow=a.flow, methods=a.methods, specs={m: SPECS15[m] for m in a.methods},
            frozen_hard=FROZEN_HARD, limit=a.limit, fast_limit=a.fast_limit, flip_budget=a.flip_budget,
            tau=a.tau, timeout_s=a.timeout, ckpt=a.ckpt if "pre" in md5s else None, ckpt_md5=md5s.get("pre"),
            adapted=a.adapted or None, adapted_md5=md5s.get("ada"), memo=not a.no_memo,
            device=a.device, torch_threads=torch.get_num_threads(), commit=git_commit(),
            nodes=g.num_nodes, pis=len(g.pis), shard=a.shard, n_idx=len(todo_idx), n_escalated=n_esc_all, esc_cap=a.esc_cap, n_sampled=len(esc),
            prep_graph_ms=prep_graph_ms, prep_neural_ms=prep_neural,
            host=os.uname().nodename if hasattr(os, "uname") else "")) + "\n")
        f.flush()

    P = len(g.pis)
    zero = dict(status=DETECTED, reason="presearch", decisions=0, backtracks=0, implications=0, gate_evals=0,
                overrides=0, deadzone=0, podem_ms=0.0, verify_ms=0.0, cube_size=None, care=None)
    for n_done, i in enumerate(todo_idx):
        flt = faults[i]
        todo = [m for m in a.methods if (i, m) not in done]
        if not todo:
            continue
        base = dict(kind="fault", circuit=c, flow=a.flow, idx=i, fault=flt.describe(g), node=flt.node,
                    stuck_at=int(flt.stuck_at), branch_to=flt.branch_to)
        gps["level"].set_guidance(None)
        fast = solve(gps["level"], flt, a.fast_limit, timeout_s=a.timeout)
        rec_s = fast_recs[i]
        if fast.status in SOLVED or fast.status != rec_s["status"] or fast.backtracks != rec_s["backtracks"]:
            raise AssertionError(f"{c} idx {i}: screen {fast.status}/{fast.backtracks} != record "
                                 f"{rec_s['status']}/{rec_s['backtracks']}")
        if (i, "FAST") not in done:
            rec = dict(base, method="FAST", limit=a.fast_limit, **fast.as_dict())
            rec["total_ms"] = rec["podem_ms"] + rec["verify_ms"]
            f.write(json.dumps(rec) + "\n")
            done.add((i, "FAST"))
        rest = max(0, a.limit - fast.backtracks)
        cache, memo = {}, {}

        def probs(key):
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
            model, kind, tie, hard, pre = SPECS15[m]
            rec = dict(base, method=m, limit=a.limit, model=model, tie=tie, hard=hard, presearch_kind=pre,
                       prep_ms=0.0, neural_ms=0.0, presearch_ms=0.0, forward_passes=0, sim_calls=0,
                       sim_lanes=0, shot_detected=None, presearch_detected=None, rand_detected=None,
                       escalated=True, fast_status=fast.status, fast_backtracks=fast.backtracks, memo_of=None)
            if m == "M0":
                gps["level"].set_guidance(None)
                r = solve(gps["level"], flt, a.limit, timeout_s=a.timeout).as_dict()
                rec.update(r, fast_status=None, fast_backtracks=None)
                rec["total_ms"] = rec["podem_ms"] + rec["verify_ms"]
                f.write(json.dumps(rec) + "\n")
                continue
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
                rec["shot_detected"] = bool(presearch(g, flt, [cands[nrand]], order=order)["detected"])
            if ps["detected"]:
                r = dict(zero, vector="".join(map(str, ps["vector"])))
            else:
                key = (kind, model, tie, hard, rest)
                if not a.no_memo and key in memo:
                    r, rec["memo_of"] = dict(memo[key][0]), memo[key][1]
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
                    memo[key] = (dict(r), m)
            for k in ("backtracks", "decisions", "implications", "gate_evals", "podem_ms", "verify_ms"):
                r[k] += getattr(fast, k)
            rec.update(r)
            rec["total_ms"] = (rec["prep_ms"] + rec["neural_ms"] + rec["presearch_ms"] + rec["podem_ms"]
                               + rec["verify_ms"])
            f.write(json.dumps(rec) + "\n")
        f.flush()
        if n_done % 25 == 0:
            print(c, a.flow, a.shard, n_done, "/", len(todo_idx), f"{time.perf_counter() - t0:.0f}s", flush=True)
    f.close()
    print("BENCH15_DONE", c, a.flow, a.shard, a.tag, f"{time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
