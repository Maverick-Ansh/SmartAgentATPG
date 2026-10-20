"""Stage 15: fast zero-leakage per-circuit adaptation (Stage 14's recipe, minus its waste).

    python scripts/stage15_adapt.py --circuit c3540 --flow techmap --strict --seed 0 \
        --steps 100 --det off --max-val 150 --eval-at 0,final --tag fast

Same partition, split, sampling, loss, optimiser and selection rule as
scripts/stage14_adapt.py (read its docstring). What changed, each switchable so the
ablation can isolate it:

  cubes      read from the screen record (`vector` = 0-filled cube, `care` = the bits PODEM
             assigned; Stage 15's screen keeps `care`). Stage 13 / 14 screens have no `care`:
             their cubes are rebuilt ONCE by PODEM@10 (checked against the record exactly as
             Stage 14 did), stored in the validated cache, and that one-time cost is reported
             as `legacy_cube_ms`, outside the pipeline's own time. A real flow's screen
             returns the cube with the vector at no extra cost.
  encoding   `IndicatorFaultEncoder` runs only on the faults the run will touch: the val
             sample and the train faults the pre-drawn batch sequence actually hits.
  --det      off = PyTorch's default CUDA kernels (native scatter-add); on = Stage 14's
             deterministic mode (Stage 10: 1.6x per step).
  --steps / --eval-at   step budget and the snapshots selection looks at ("final" = --steps).
  --max-val  size of the adapt_val sample used for selection.
  --compute-gate        Stage 14's adapt_val gate statistics (off by default; unused).

Batches are drawn from random.Random(seed + 2) in Stage 14's order, so `--steps 300 --det on
--max-val 400 --eval-at 0,50,...,300` is Stage 14's recipe exactly and must reproduce its
checkpoint bit for bit (that is the pipeline's regression check).

Cache: build/stage15/adapt_cache/<circuit>_<flow>_<strict|recipe>.pt holds cubes and packed
fault features by fault index, with metadata (circuit, flow, source, netlist_md5, screen_md5,
fast_limit, strict, data_version). A cache whose metadata differs from the current circuit and
screen is rejected and rebuilt. --cache cold: features are always re-encoded (the cold-cache
time); warm: cached features are reused (what seeds 1 and 2 pay).

Timing (ms): adapt_prep_ms (cube lookup + feature encoding or cache read + tensors),
adapt_train_ms (optimiser steps), adapt_eval_ms (selection), adapt_gate_ms, model_ms (load Z +
save the checkpoint), legacy_cube_ms (one-time PODEM rebuild for old screens, reported apart).
-> results/stage15_18/adapt/<tag>/<circuit>_<flow>[_strict]_s<seed>.json, ckpt/<tag>/... .pt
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

DATA_VERSION = 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--circuit", required=True)
    ap.add_argument("--flow", default="techmap")
    ap.add_argument("--ckpt", default="results/stage10/ckpt/ppo_det_240_s0_at160.pt")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--eval-at", default="0,final")
    ap.add_argument("--max-train", type=int, default=4000)
    ap.add_argument("--max-val", type=int, default=150)
    ap.add_argument("--flip-budget", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--det", default="off", choices=("off", "on"))
    ap.add_argument("--compute-gate", action="store_true")
    ap.add_argument("--cache", default="cold", choices=("cold", "warm", "off"))
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()

    t_start = time.perf_counter()
    from src.determinism import configure
    det_cfg = configure(a.det)
    import numpy as np
    import torch
    torch.set_num_threads(1)
    import stage6_train as s6
    from stage13_bench import fault_seed
    from stage15_common import BUILD, OUT, load_graph, md5, netlist_json, screen_md5, screen_records, source_of
    from src.dataset import DRIVE, NODE, to_heterodata
    from src.fault import IndicatorFaultEncoder, enumerate_faults
    from src.hybrid_podem import (DETECTED, PROVEN_UNTESTABLE, GuidedPodem, neural_candidates, presearch,
                                  random_candidates, verify_vector)
    from src.podem import pi_order, to_vector
    from src.refine import relevant_pis
    from src.simulate import detect_lanes
    from src.vector_data import circuit_tensors
    from src.vector_policy import vector_loss

    c = a.circuit
    sfx = f"{c}_{a.flow}" + ("_strict" if a.strict else "") + f"_s{a.seed}"
    t0 = time.perf_counter()
    g = load_graph(c, a.flow)
    order = g.topo_order()
    faults = enumerate_faults(g)
    fast = screen_records(c, a.flow)
    for i in list(fast)[:: max(1, len(fast) // 3)]:
        assert faults[i].describe(g) == fast[i]["fault"], (c, i)
    universe = sorted(fast)
    screen_ms = sum(r["total_ms"] for r in fast.values())
    load_ms = (time.perf_counter() - t0) * 1e3

    def site(i):
        f = faults[i]
        return (f.node, -1 if f.branch_to is None else f.branch_to)
    esc = [i for i in universe if fast[i]["status"] not in (DETECTED, PROVEN_UNTESTABLE)]
    pool = [i for i in universe if fast[i]["status"] == DETECTED]
    esc_sites = {site(i) for i in esc}
    pool_all = len(pool)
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
    if a.strict:
        assert not ({site(i) for i in tr} | {site(i) for i in va}) & esc_sites
    # the batch sequence, drawn up front in Stage 14's order: only the faults it hits get encoded
    brng = random.Random(a.seed + 2)
    draws = [[brng.randrange(len(tr)) for _ in range(a.batch)] for _ in range(a.steps)]
    used = sorted({k for d in draws for k in d})
    print(f"{c} {a.flow}: {len(universe)} screened, escalated {len(esc)}, pool {len(pool)} -> train {len(tr)} "
          f"(touched {len(used)}) val {len(va)}", flush=True)

    # -- cache: cubes (+ packed features) by fault index, rejected when stale --------------------
    meta = dict(circuit=c, flow=a.flow, source=source_of(c), netlist_md5=md5(netlist_json(c, a.flow)),
                screen_md5=screen_md5(c, a.flow), fast_limit=fast[universe[0]].get("limit", 10), strict=a.strict,
                data_version=DATA_VERSION)
    cpath = BUILD / "adapt_cache" / f"{c}_{a.flow}_{'strict' if a.strict else 'recipe'}.pt"
    cache, cache_state = dict(meta=meta, cubes={}, fx={}), "new"
    if a.cache != "off" and cpath.exists():
        blob = torch.load(cpath, weights_only=False)
        if blob.get("meta") == meta:
            cache, cache_state = blob, "valid"
        else:
            cache_state = "stale_rejected"
            print("cache rejected (metadata differs):", {k: (blob.get("meta", {}).get(k), v) for k, v in meta.items()
                                                         if blob.get("meta", {}).get(k) != v}, flush=True)

    # -- legacy cubes: old screens kept no care mask; rebuild once, as Stage 14 did -------------
    need = [tr[k] for k in used] + va
    t0 = time.perf_counter()
    gp = GuidedPodem(g, "level")
    legacy_n = 0
    for i in need:
        rec = fast[i]
        if rec.get("care") is not None or i in cache["cubes"]:
            continue
        r = gp.run(faults[i], backtrack_limit=rec.get("limit", 10))
        if r.status != "detected" or r.backtracks != rec["backtracks"]:
            raise AssertionError(f"{c} idx {i}: screen {r.status}/{r.backtracks} != record "
                                 f"{rec['status']}/{rec['backtracks']}")
        v0, v1 = to_vector(g, r.cube, 0), to_vector(g, r.cube, 1)
        if verify_vector(g, faults[i], [v0, v1], order=order) != [1, 1]:
            raise AssertionError(f"{c} idx {i}: cube fails exact simulation")
        if "".join(map(str, v0)) != rec["vector"]:
            raise AssertionError(f"{c} idx {i}: cube differs from the screen's vector")
        cache["cubes"][i] = "".join("1" if g.nodes[p].name in r.cube else "0" for p in pi_order(g))
        legacy_n += 1
    legacy_cube_ms = (time.perf_counter() - t0) * 1e3

    # -- adaptation data: cubes from the record / cache, features encoded or read ----------------
    t0 = time.perf_counter()
    enc = IndicatorFaultEncoder()
    ct = circuit_tensors(g)
    N, P = ct.num_nodes, ct.num_pis
    assert list(ct.pi_names) == [g.nodes[p].name for p in pi_order(g)], "care masks are in pi_order"
    s_cols = ct.x_struct.size(1)
    ref = to_heterodata(g, faults[need[0]])[NODE].x[:, s_cols:]
    if not torch.equal(ref, torch.from_numpy(enc(g, faults[need[0]]))):
        raise AssertionError(f"{c}: fault columns differ from to_heterodata")
    check_ms = (time.perf_counter() - t0) * 1e3
    t0 = time.perf_counter()
    fx_hits = fx_miss = 0

    def example(i):
        nonlocal fx_hits, fx_miss
        rec = fast[i]
        care = rec.get("care") or cache["cubes"][i]
        if a.cache == "warm" and i in cache["fx"]:
            fx = torch.from_numpy(np.unpackbits(cache["fx"][i], count=N * 5).reshape(N, 5).astype(bool))
            fx_hits += 1
        else:
            fx = torch.from_numpy(enc(g, faults[i])).bool()
            fx_miss += 1
            if a.cache != "off":
                cache["fx"][i] = np.packbits(fx.numpy().reshape(-1))
        return dict(idx=i, fx=fx, target=torch.tensor([int(b) for b in rec["vector"]], dtype=torch.float32),
                    care=torch.tensor([b == "1" for b in care], dtype=torch.bool))
    train_ex = {k: example(tr[k]) for k in used}
    val_ex = [example(i) for i in va]
    adapt_prep_ms = (time.perf_counter() - t0) * 1e3
    care_bits = float(np.mean([e["care"].float().mean().item() for e in train_ex.values()]))
    t0 = time.perf_counter()
    if a.cache != "off":
        cpath.parent.mkdir(parents=True, exist_ok=True)
        torch.save(cache, cpath)
    cache_write_ms = (time.perf_counter() - t0) * 1e3
    print(f"prep {adapt_prep_ms / 1e3:.1f}s (fx hits {fx_hits}, encoded {fx_miss}); legacy cubes {legacy_n} in "
          f"{legacy_cube_ms / 1e3:.1f}s; care fraction {care_bits:.3f}", flush=True)

    # -- model + a fixed batch layout (every example is this circuit) -----------------------------
    t0 = time.perf_counter()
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
    model_ms = (time.perf_counter() - t0) * 1e3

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

    eval_at = sorted({a.steps if s == "final" else int(s) for s in a.eval_at.split(",")})
    assert all(0 <= s <= a.steps for s in eval_at), eval_at

    # -- fine-tune, select on adapt_val ----------------------------------------------------------
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    hist, train_ms, eval_ms = [], 0.0, 0.0
    best = None
    losses = []
    for step in range(0, a.steps + 1):
        if step in eval_at:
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
        batch = [train_ex[k] for k in draws[step]]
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
    t0 = time.perf_counter()
    blob = torch.load(ROOT / a.ckpt, map_location="cpu", weights_only=False)
    out_ck = OUT / "ckpt" / a.tag / f"{sfx}.pt"
    out_ck.parent.mkdir(parents=True, exist_ok=True)
    meta_ck = dict(circuit=c, flow=a.flow, base=a.ckpt, base_md5=md5(ROOT / a.ckpt), selected_step=best["step"],
                   strict=a.strict, steps=a.steps, lr=a.lr, batch=a.batch, seed=a.seed, det=a.det,
                   max_val=a.max_val, eval_at=eval_at, tag=a.tag)
    torch.save(dict(args=blob["args"], state=best["state"], stage14=meta_ck), out_ck)
    ck_md5 = md5(out_ck)
    model_ms += (time.perf_counter() - t0) * 1e3
    check = s6.load_policy(out_ck, in_dim=31, device="cpu")
    assert all(torch.equal(check.state_dict()[k], v) for k, v in best["state"].items())

    gate, gate_ms = None, 0.0
    if a.compute_gate:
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

    total_ms = adapt_prep_ms + train_ms + eval_ms + gate_ms
    out = OUT / "adapt" / a.tag / f"{sfx}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(
        circuit=c, source=source_of(c), flow=a.flow, strict=a.strict, seed=a.seed, tag=a.tag, args=vars(a),
        determinism=det_cfg, device_name=torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
        screened=len(universe), faults=len(faults), escalated=len(esc),
        untestable=sum(fast[i]["status"] == PROVEN_UNTESTABLE for i in universe),
        pool_all=pool_all, pool=len(pool), train_pool=len(tr_all), val_pool=len(va_all), train=len(tr),
        train_touched=len(used), val=len(va), nodes=N, pis=P, care_fraction=care_bits,
        cache=dict(path=str(cpath.relative_to(ROOT)).replace("\\", "/"), state=cache_state, mode=a.cache,
                   fx_hits=fx_hits, fx_encoded=fx_miss, legacy_cubes=legacy_n, write_ms=cache_write_ms, meta=meta),
        screen_ms=screen_ms, load_graph_ms=load_ms, legacy_cube_ms=legacy_cube_ms, check_ms=check_ms,
        adapt_prep_ms=adapt_prep_ms, adapt_train_ms=train_ms, adapt_eval_ms=eval_ms, adapt_gate_ms=gate_ms,
        model_ms=model_ms, total_adapt_ms=total_ms, wall_ms=(time.perf_counter() - t_start) * 1e3,
        history=hist, selected_step=best["step"], selected_val_det1=best["val_det1"],
        ckpt=str(out_ck.relative_to(ROOT)).replace("\\", "/"), ckpt_md5=ck_md5, base_md5=meta_ck["base_md5"],
        gate=gate), indent=1))
    print("ADAPT15_DONE", sfx, a.tag, f"step {best['step']}", ck_md5,
          f"total {total_ms / 1e3:.1f}s (prep {adapt_prep_ms / 1e3:.1f} train {train_ms / 1e3:.1f} "
          f"eval {eval_ms / 1e3:.1f})", flush=True)


if __name__ == "__main__":
    main()
