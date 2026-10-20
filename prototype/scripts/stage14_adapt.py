"""Stage 14 phase 2: zero-leakage per-circuit adaptation from the M0@10 screen.

    python scripts/stage14_adapt.py --circuit c3540 --device cuda:0
    python scripts/stage14_adapt.py --circuit r8_b14 --source r8 --device cuda:1 --strict

The screen every selective method starts with (PODEM, 10 backtracks) solves ~95-98% of an
unseen circuit's faults and leaves the rest open. Those open (escalated) faults are the only
place Sb / SC / Sba can differ, so they are the EVALUATION set and are never touched here.
The faults the screen DETECTED come with a verified PODEM cube for free: they are the
ADAPTATION pool.

  partition   Stage 13's FAST records (addendum A, every fault of the circuit). Re-derived
              cubes must reproduce each record's status and backtrack count exactly.
  split       the pool by fault SITE (wire: node + branch), 90 / 10 -> adapt_train /
              adapt_val (seed 0), then at most --max-train / --max-val faults sampled.
              No escalated fault is in either part (asserted).
  --strict    ablation: drop every pool fault whose site is also an escalated fault's site
              (the other polarity of a hard wire) before the split.
  train       from the frozen Stage 10 checkpoint Z, `vector_loss` on the cube's care bits
              (Stage 4.5's loss), AdamW, --steps steps of --batch faults, grad clip 1.0,
              deterministic CUDA kernels.
  select      every --eval-every steps (and step 0 = Z itself) on adapt_val: 1-shot exact
              detection, then care-BCE. The best snapshot is saved; if nothing beats Z, Z is
              kept. Nothing about the escalated faults is read except their indices.
  gate data   on adapt_val, for Z and the adapted model: 1-shot and 33-lane (vector + 32
              flips) detection; and SC's 33 random vectors. Stage 14's registered gate uses
              the adapted model iff its 33-lane rate >= the random one.

Timing (ms): adapt_data_ms (cube re-derivation + verification + fault encoding),
adapt_train_ms (optimiser steps), adapt_eval_ms (selection), adapt_gate_ms. Stage 13's own
screen time for the whole circuit (sum of FAST total_ms) is carried along for the
end-to-end accounting; the screen is common to every selective method.
-> results/stage14/adapt/<circuit>[_strict].json, results/stage14/ckpt/<circuit>[_strict].pt
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--circuit", required=True)
    ap.add_argument("--source", default="iscas85", choices=("iscas85", "r8"))
    ap.add_argument("--ckpt", default="results/stage10/ckpt/ppo_det_240_s0_at160.pt")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--max-train", type=int, default=4000)
    ap.add_argument("--max-val", type=int, default=400)
    ap.add_argument("--flip-budget", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--flow", default="techmap")
    ap.add_argument("--records", default="stage13", help="where the screen records live (see stage14_bench)")
    ap.add_argument("--screen-tag", default="", help="screen tag (default: u_iscas / u_r8 for stage13)")
    a = ap.parse_args()

    from src.determinism import configure
    det_cfg = configure("on")
    import numpy as np
    import torch
    torch.set_num_threads(1)
    import stage6_train as s6
    from stage13_bench import fault_seed, md5
    from stage14_bench import load_graph, stage13_records
    from src.dataset import DRIVE, NODE, to_heterodata
    from src.fault import IndicatorFaultEncoder, enumerate_faults
    from src.hybrid_podem import (DETECTED, PROVEN_UNTESTABLE, GuidedPodem, neural_candidates, presearch,
                                  random_candidates, verify_vector)
    from src.podem import to_vector
    from src.refine import relevant_pis
    from src.simulate import detect_lanes
    from src.vector_data import circuit_tensors
    from src.vector_policy import vector_loss

    c = a.circuit
    sfx = ("_strict" if a.strict else "") + ("" if a.flow == "techmap" else f"_{a.flow}")
    g = load_graph(c, a.source, a.flow)
    order = g.topo_order()
    faults = enumerate_faults(g)
    tag13 = a.screen_tag or ("u_r8" if a.source == "r8" else "u_iscas")
    fast = {r["idx"]: r for r in stage13_records(tag13, c, a.records) if r["method"] == "FAST"}
    if sorted(fast) != list(range(len(faults))):
        raise AssertionError(f"{c}: Stage 13 screened {len(fast)} faults, circuit has {len(faults)}")
    for i in (0, len(faults) // 2, len(faults) - 1):
        assert faults[i].describe(g) == fast[i]["fault"], (c, i)
    screen_ms_s13 = sum(r["total_ms"] for r in fast.values())

    def site(i):
        f = faults[i]
        return (f.node, -1 if f.branch_to is None else f.branch_to)
    esc = [i for i in range(len(faults)) if fast[i]["status"] not in (DETECTED, PROVEN_UNTESTABLE)]
    pool = [i for i in range(len(faults)) if fast[i]["status"] == DETECTED]
    esc_sites = {site(i) for i in esc}
    if a.strict:
        pool = [i for i in pool if site(i) not in esc_sites]
    sites = sorted({site(i) for i in pool})
    random.Random(a.seed).shuffle(sites)
    cut = int(round(0.9 * len(sites)))
    tr_sites = set(sites[:cut])
    tr_all = [i for i in pool if site(i) in tr_sites]
    va_all = [i for i in pool if site(i) not in tr_sites]
    rng = random.Random(a.seed + 1)
    tr = sorted(rng.sample(tr_all, min(a.max_train, len(tr_all))))
    va = sorted(rng.sample(va_all, min(a.max_val, len(va_all))))
    esc_set = set(esc)
    assert not (esc_set & set(tr)) and not (esc_set & set(va)) and not (set(tr) & set(va))
    assert not ({site(i) for i in tr} & {site(i) for i in va})
    tr_used_sites = {site(i) for i in tr}
    print(f"{c}: {len(faults)} faults, escalated {len(esc)}, pool {len(pool)} -> train {len(tr)}/{len(tr_all)} "
          f"val {len(va)}/{len(va_all)}", flush=True)

    # -- adaptation data: the screen's cubes, re-derived and checked against Stage 13 ----------
    t0 = time.perf_counter()
    gp = GuidedPodem(g, "level")
    enc = IndicatorFaultEncoder()
    ct = circuit_tensors(g)
    N, P = ct.num_nodes, ct.num_pis
    s_cols = ct.x_struct.size(1)
    ref = to_heterodata(g, faults[tr[0]])[NODE].x[:, s_cols:]
    if not torch.equal(ref, torch.from_numpy(enc(g, faults[tr[0]]))):
        raise AssertionError(f"{c}: fault columns differ from to_heterodata")

    def example(i):
        f = faults[i]
        r = gp.run(f, backtrack_limit=10)
        if r.status != "detected" or r.backtracks != fast[i]["backtracks"]:
            raise AssertionError(f"{c} idx {i}: screen {r.status}/{r.backtracks} != Stage 13 "
                                 f"{fast[i]['status']}/{fast[i]['backtracks']}")
        v0, v1 = to_vector(g, r.cube, 0), to_vector(g, r.cube, 1)
        if verify_vector(g, f, [v0, v1], order=order) != [1, 1]:
            raise AssertionError(f"{c} idx {i}: cube fails exact simulation")
        if "".join(map(str, v0)) != fast[i]["vector"]:
            raise AssertionError(f"{c} idx {i}: cube differs from Stage 13's vector")
        return dict(idx=i, fx=torch.from_numpy(enc(g, f)).bool(), target=torch.tensor(v0, dtype=torch.float32),
                    care=torch.tensor([n in r.cube for n in ct.pi_names], dtype=torch.bool))
    train_ex = [example(i) for i in tr]
    val_ex = [example(i) for i in va]
    adapt_data_ms = (time.perf_counter() - t0) * 1e3
    care_bits = float(np.mean([e["care"].float().mean().item() for e in train_ex]))
    print(f"data {adapt_data_ms / 1e3:.1f}s, mean care fraction {care_bits:.3f}", flush=True)

    # -- model + a fixed batch layout (every example is this circuit) --------------------------
    dev = torch.device(a.device)
    torch.manual_seed(a.seed)
    model = s6.load_policy(ROOT / a.ckpt, in_dim=31, device=dev)
    z_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    rels = model.relations
    ctd = ct.to(dev)
    sched_memo = {}
    if hasattr(model.encoder, "schedules"):
        orig = model.encoder.schedules

        def cached(edge_index, n, _orig=orig):
            key = (edge_index[DRIVE].data_ptr(), n)
            if key not in sched_memo:
                sched_memo[key] = _orig(edge_index, n)
            return sched_memo[key]
        model.encoder.schedules = cached
    layouts = {}

    def layout(B):
        if B not in layouts:
            layouts[B] = (ctd.x_struct.repeat(B, 1), ctd.node_type.repeat(B),
                          {r: torch.cat([ctd.edge_index[r] + k * N for k in range(B)], 1) for r in rels},
                          ctd.is_pi.repeat(B), torch.arange(B, device=dev).repeat_interleave(P))
        return layouts[B]

    def forward(items):
        xs, nt, ei, isp, pig = layout(len(items))
        fx = torch.cat([e["fx"] for e in items]).to(dev, torch.float32)
        return model(torch.cat([xs, fx], 1), nt, ei, isp), pig

    @torch.no_grad()
    def val_probs(items, bs=32):
        model.eval()
        probs, bce = [], 0.0
        for k in range(0, len(items), bs):
            chunk = items[k:k + bs]
            logits, pig = forward(chunk)
            tgt = torch.cat([e["target"] for e in chunk]).to(dev)
            care = torch.cat([e["care"] for e in chunk]).to(dev)
            bce += float(vector_loss(logits, tgt, pig, len(chunk), care=care)) * len(chunk)
            probs += list(torch.sigmoid(logits.float()).view(len(chunk), P).cpu().numpy().astype(np.float64))
        return probs, bce / max(1, len(items))

    def one_shot(items, probs):
        vecs = [[int(x >= 0.5) for x in p] for p in probs]
        det, _ = detect_lanes(g, [faults[e["idx"]] for e in items], vecs, order=order)
        return float(np.mean(det)) if det else float("nan")

    # -- fine-tune, select on adapt_val ---------------------------------------------------------
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    brng = random.Random(a.seed + 2)
    hist, train_ms, eval_ms = [], 0.0, 0.0
    best = None
    losses = []
    for step in range(0, a.steps + 1):
        if step % a.eval_every == 0 or step == a.steps:
            te = time.perf_counter()
            vp, vb = val_probs(val_ex)
            d1 = one_shot(val_ex, vp)
            eval_ms += (time.perf_counter() - te) * 1e3
            h = dict(step=step, val_det1=d1, val_care_bce=vb,
                     train_loss=float(np.mean(losses)) if losses else None, train_ms=train_ms)
            hist.append(h)
            print(json.dumps(h), flush=True)
            if best is None or (d1, -vb) > (best["val_det1"], -best["val_care_bce"]):
                best = dict(h, state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
            losses = []
        if step == a.steps:
            break
        ts = time.perf_counter()
        model.train()
        batch = [train_ex[brng.randrange(len(train_ex))] for _ in range(a.batch)]
        logits, pig = forward(batch)
        tgt = torch.cat([e["target"] for e in batch]).to(dev)
        care = torch.cat([e["care"] for e in batch]).to(dev)
        loss = vector_loss(logits, tgt, pig, a.batch, care=care)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at step {step}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        losses.append(float(loss.detach()))
        train_ms += (time.perf_counter() - ts) * 1e3

    # -- save the selected snapshot ---------------------------------------------------------------
    blob = torch.load(ROOT / a.ckpt, map_location="cpu", weights_only=False)
    out_ck = ROOT / "results" / "stage14" / "ckpt" / f"{c}{sfx}.pt"
    out_ck.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(circuit=c, base=a.ckpt, base_md5=md5(ROOT / a.ckpt), selected_step=best["step"], strict=a.strict,
                flow=a.flow,
                steps=a.steps, lr=a.lr, batch=a.batch, seed=a.seed)
    torch.save(dict(args=blob["args"], state=best["state"], stage14=meta), out_ck)
    ck_md5 = md5(out_ck)
    check = s6.load_policy(out_ck, in_dim=31, device="cpu")     # loads strictly, like the bench
    assert all(torch.equal(check.state_dict()[k], v) for k, v in best["state"].items())

    # -- gate data on adapt_val: Z vs adapted, model 33 lanes vs SC's 33 random ------------------
    tg = time.perf_counter()
    model.load_state_dict({k: v.to(dev) for k, v in best["state"].items()})
    ada_p, _ = val_probs(val_ex)
    model.load_state_dict(z_state)
    pre_p, _ = val_probs(val_ex)
    lanes = dict(pre=0, ada=0, rand=0)
    for e, pp, apr in zip(val_ex, pre_p, ada_p):
        f = faults[e["idx"]]
        rel = relevant_pis(g, f)
        lanes["pre"] += presearch(g, f, neural_candidates(pp, rel, a.flip_budget), order=order)["detected"]
        lanes["ada"] += presearch(g, f, neural_candidates(apr, rel, a.flip_budget), order=order)["detected"]
        lanes["rand"] += presearch(g, f, random_candidates(P, a.flip_budget + 1, fault_seed(c, e["idx"])),
                                   order=order)["detected"]
    nv = max(1, len(val_ex))
    gate = dict(pre_det1=one_shot(val_ex, pre_p), ada_det1=one_shot(val_ex, ada_p),
                pre_det33=lanes["pre"] / nv, ada_det33=lanes["ada"] / nv, rand_det33=lanes["rand"] / nv)
    gate["use_neural"] = gate["ada_det33"] >= gate["rand_det33"]
    gate_ms = (time.perf_counter() - tg) * 1e3
    print("gate", json.dumps(gate), flush=True)

    out = ROOT / "results" / "stage14" / "adapt" / f"{c}{sfx}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(
        circuit=c, source=a.source, strict=a.strict, flow=a.flow, args=vars(a), determinism=det_cfg,
        faults=len(faults), escalated=len(esc), untestable=sum(fast[i]["status"] == PROVEN_UNTESTABLE for i in fast),
        pool=len(pool), train_pool=len(tr_all), val_pool=len(va_all), train=len(tr), val=len(va),
        nodes=N, pis=P, care_fraction=care_bits,
        esc_idx=esc, esc_site_in_train=[site(i) in tr_used_sites for i in esc],
        esc_site_in_pool=[site(i) in {site(j) for j in pool} for i in esc],
        screen_ms_stage13=screen_ms_s13, adapt_data_ms=adapt_data_ms, adapt_train_ms=train_ms,
        adapt_eval_ms=eval_ms, adapt_gate_ms=gate_ms,
        history=hist, selected_step=best["step"], selected_val_det1=best["val_det1"],
        ckpt=str(out_ck.relative_to(ROOT)).replace("\\", "/"), ckpt_md5=ck_md5, base_md5=meta["base_md5"],
        gate=gate), indent=1))
    print("ADAPT14_DONE", c, sfx, f"step {best['step']}", ck_md5, flush=True)


if __name__ == "__main__":
    main()
