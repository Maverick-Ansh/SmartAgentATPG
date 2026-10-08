"""Stage 4: train HGAT + vector head jointly on PODEM targets, score by simulation.

    python scripts/stage4_train.py --baselines-only
    python scripts/stage4_train.py --variant hgat --loss full --seed 0 --device cuda:0

VARIANTS (the ablations; every one has the same 64-wide PI embedding and head)
  hgat          Stage 3.5: DRIVE + JUSTIFY, K = 32, shared block, input injection
  drive-only    the same with only DRIVE message passing
  justify-only  the same with only JUSTIFY message passing
  no-graph      the same with an empty edge set: each PI embedding is a learned
                function of that PI's own features (its fault/cone bits included)
  random-hgat   hgat, encoder left at its random init and frozen; head trained

LOSS
  full  BCE against the whole 0-filled PODEM vector (the Stage 4 baseline)
  care  BCE on the bits PODEM assigned only; don't-cares are free

SPLITS (fixed, independent of --seed)
  train / val / test-fault   the training circuits' detected faults, split 80/10/10
                             by fault SITE (both polarities of a wire together)
  test-circuit               held-out circuits, never trained on
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src.dataset import DRIVE, JUSTIFY  # noqa: E402
from src.podem import to_pattern  # noqa: E402
from src.simulate import detects  # noqa: E402
from src.vector_data import (circuit_tensors, classify_failure, collate, detected_by,  # noqa: E402
                             permute_nodes, random_detect_prob, split_by_site)
from src.vector_policy import NO_GRAPH, VectorPolicy, stage35_encoder, vector_loss  # noqa: E402
from hgat_sweep import load  # noqa: E402
from stage4_build import HELDOUT_CIRCUITS, TRAIN_CIRCUITS  # noqa: E402

VARIANTS = {
    "hgat": dict(relations=(DRIVE, JUSTIFY), train_encoder=True),
    "drive-only": dict(relations=(DRIVE,), train_encoder=True),
    "justify-only": dict(relations=(JUSTIFY,), train_encoder=True),
    "no-graph": dict(relations=(NO_GRAPH,), train_encoder=True),
    "random-hgat": dict(relations=(DRIVE, JUSTIFY), train_encoder=False),
}
DATA = ROOT / "build" / "stage4"


def load_data(heldout):
    circuits, train_pool, heldout_sets, stats = {}, [], {}, {}
    for c in TRAIN_CIRCUITS + heldout:
        blob = torch.load(DATA / f"{c}.pt", weights_only=False)
        stats[c] = blob["stats"]
        circuits[c] = circuit_tensors(load(c, "techmap", ROOT / "build" / "iscas85"))
        det = [e for e in blob["examples"] if e.status == "detected"]
        if c in TRAIN_CIRCUITS:
            train_pool += det
        else:
            heldout_sets[c] = det
    train, val, test = split_by_site(train_pool, seed=0)
    return circuits, train, val, test, heldout_sets, stats


def eval_sets(test, heldout_sets):
    sets = {"test-fault": test}
    sets.update({f"test-circuit:{c}": v for c, v in heldout_sets.items()})
    return sets


# --------------------------------------------------------------------------


def make_model(variant, in_dim, seed):
    torch.manual_seed(seed)
    cfg = VARIANTS[variant]
    model = VectorPolicy(stage35_encoder(in_dim, cfg["relations"]))
    if not cfg["train_encoder"]:
        model.encoder.requires_grad_(False)
    return model


def forward(model, b):
    return model(b["x"], b["node_type"], b["edge_index"], b["is_pi"])


@torch.no_grad()
def predict(model, items, circuits, device, bs=32, blind=False):
    """-> (list of per-example prob tensors in PI order, mean full-vector loss)."""
    model.eval()
    probs, tot = [], 0.0
    for i in range(0, len(items), bs):
        chunk = items[i:i + bs]
        b = collate(chunk, circuits, model.relations, device)
        if blind:
            s = next(iter(circuits.values())).x_struct.size(1)
            b["x"][:, s:] = 0
        logits = forward(model, b)
        tot += float(vector_loss(logits, b["target"], b["pi_graph"], len(chunk))) * len(chunk)
        p = torch.sigmoid(logits).float().cpu()
        counts = torch.bincount(b["pi_graph"].cpu(), minlength=len(chunk)).tolist()
        probs += list(torch.split(p, counts))
    return probs, tot / max(1, len(items))


def score(items, probs, circuits):
    rows = []
    for ex, p in zip(items, probs):
        v = (p >= 0.5).long()
        det = detected_by(circuits[ex.circuit], ex.fault, v.tolist())
        cube = bool(((v == ex.target) | ~ex.care).all())
        if cube and not det:
            raise AssertionError(f"{ex.key}: matches PODEM's cube on every care bit but "
                                 "does not detect; the cube or the simulator is wrong")
        rows.append(dict(circuit=ex.circuit, det=det, exact=bool(torch.equal(v, ex.target)),
                         cube=cube))
    return rows


def summarise(rows):
    n = len(rows)
    if not n:
        return dict(n=0)
    return dict(n=n, detection=sum(r["det"] for r in rows) / n,
                exact=sum(r["exact"] for r in rows) / n,
                cube=sum(r["cube"] for r in rows) / n)


def per_circuit(rows):
    out = {}
    for c in sorted({r["circuit"] for r in rows}, key=lambda c: int(c[1:])):
        out[c] = summarise([r for r in rows if r["circuit"] == c])
    return out


# --------------------------------------------------------------------------


def baselines(circuits, train, sets):
    """Model-free reference points for every evaluation set, per circuit."""
    out = {}
    # per-PI majority bit of each training circuit's training targets
    majority = {}
    for c in TRAIN_CIRCUITS:
        t = [e.target for e in train if e.circuit == c]
        if t:
            majority[c] = (torch.stack(t).float().mean(0) >= 0.5).long().tolist()
    for name, items in sets.items():
        res = {}
        for c in sorted({e.circuit for e in items}, key=lambda c: int(c[1:])):
            its = [e for e in items if e.circuit == c]
            ct = circuits[c]
            g = ct.graph
            prand = random_detect_prob(g, [e.fault for e in its], width=1024, seed=0)
            row = dict(n=len(its), random=float(prand.mean()),
                       all0=float(np.mean([detected_by(ct, e.fault, [0] * ct.num_pis) for e in its])),
                       all1=float(np.mean([detected_by(ct, e.fault, [1] * ct.num_pis) for e in its])))
            if c in majority:
                row["train-majority"] = float(np.mean([detected_by(ct, e.fault, majority[c]) for e in its]))
            res[c] = row
        out[name] = res
    return out


@torch.no_grad()
def inference_ms(model, items, circuits, device, n=50):
    """Mean wall time of one (circuit, fault) -> vector call, batch of 1."""
    model.eval()
    items = items[:n]
    sync = (lambda: torch.cuda.synchronize(device)) if str(device).startswith("cuda") else (lambda: None)
    b0 = collate(items[:1], circuits, model.relations, device)
    forward(model, b0)
    sync()
    t = []
    for ex in items:
        sync()
        t0 = time.perf_counter()
        b = collate([ex], circuits, model.relations, device)
        (torch.sigmoid(forward(model, b)) >= 0.5).cpu()
        sync()
        t.append(time.perf_counter() - t0)
    return 1000 * float(np.mean(t))


@torch.no_grad()
def permutation_check(model, items, circuits, device, n=40, seed=0):
    """Relabel every node at random; the vector, read back by PI identity, and
    its detection result must not change."""
    model.eval()
    gen = torch.Generator().manual_seed(seed)
    rng = random.Random(seed)
    maxdiff, same_vec, same_det, wrong_order_det, det0_n = 0.0, 0, 0, 0, 0
    for ex in rng.sample(items, min(n, len(items))):
        b = collate([ex], circuits, model.relations, device)
        p0 = torch.sigmoid(forward(model, b))
        perm = torch.randperm(b["x"].size(0), generator=gen).to(device)
        x, t, ei, is_pi, old_pi = permute_nodes(b["x"], b["node_type"], b["edge_index"], b["is_pi"], perm)
        p1 = torch.sigmoid(model(x, t, ei, is_pi))
        old_rows = torch.nonzero(b["is_pi"]).flatten().tolist()
        where = {nid: i for i, nid in enumerate(old_rows)}
        back = torch.empty_like(p1)
        back[torch.tensor([where[int(o)] for o in old_pi], device=device)] = p1
        maxdiff = max(maxdiff, float((p0 - back).abs().max()))
        v0, v1 = (p0 >= 0.5).long().tolist(), (back >= 0.5).long().tolist()
        same_vec += v0 == v1
        ct = circuits[ex.circuit]
        d0 = detected_by(ct, ex.fault, v0)
        same_det += d0 == detected_by(ct, ex.fault, v1)
        # negative control: the permuted model's bits in the permuted row order,
        # NOT mapped back, i.e. what a model that trusted PyG's order would emit
        if d0:
            det0_n += 1
            wrong_order_det += detected_by(ct, ex.fault, (p1 >= 0.5).long().tolist())
    k = min(n, len(items))
    return dict(n=k, max_abs_prob_diff=maxdiff, same_vector=same_vec / k, same_detection=same_det / k,
                detected=det0_n,
                still_detected_if_order_ignored=(wrong_order_det / det0_n) if det0_n else None)


def conditioning_check(model, sets, circuits, device, max_items=300):
    """Same circuit, different faults: do the vectors depend on the fault?"""
    out = {}
    for name, items in sets.items():
        for c in sorted({e.circuit for e in items}, key=lambda c: int(c[1:])):
            its = [e for e in items if e.circuit == c][:max_items]
            if len(its) < 2:
                continue
            probs, _ = predict(model, its, circuits, device)
            blind, _ = predict(model, its, circuits, device, blind=True)
            V = torch.stack([(p >= 0.5).long() for p in probs])
            B = torch.stack([(p >= 0.5).long() for p in blind])
            pairs = list(itertools.combinations(range(len(its)), 2))
            pairs = random.Random(0).sample(pairs, min(2000, len(pairs)))
            ham = float(np.mean([(V[i] != V[j]).float().mean().item() for i, j in pairs]))
            tgt_ham = float(np.mean([(its[i].target != its[j].target).float().mean().item()
                                     for i, j in pairs]))
            ct = circuits[c]
            out[f"{name}:{c}"] = dict(
                n=len(its), distinct_vectors=len({tuple(v.tolist()) for v in V}),
                distinct_targets=len({tuple(e.target.tolist()) for e in its}),
                mean_pairwise_hamming=ham, target_pairwise_hamming=tgt_ham,
                distinct_vectors_fault_blind=len({tuple(v.tolist()) for v in B}),
                mean_abs_prob_shift_vs_blind=float(torch.cat(
                    [(p - q).abs() for p, q in zip(probs, blind)]).mean()),
                detection=float(np.mean([detected_by(ct, e.fault, v.tolist()) for e, v in zip(its, V)])),
                detection_fault_blind=float(np.mean([detected_by(ct, e.fault, v.tolist())
                                                     for e, v in zip(its, B)])))
    return out


def failure_report(sets, preds, circuits, k=32, keep=3):
    out, examples = {}, []
    for name, items in sets.items():
        probs = preds[name]
        cnt, n_fail = Counter(), 0
        for ex, p in zip(items, probs):
            v = (p >= 0.5).long().tolist()
            if detected_by(circuits[ex.circuit], ex.fault, v):
                continue
            n_fail += 1
            info = classify_failure(circuits[ex.circuit], ex, v, p.tolist(), k=k)
            cnt[(info["symptom"], info["cause"])] += 1
            tag = (name.split(":")[0], info["symptom"], info["cause"])
            if sum(1 for e in examples if e["tag"] == list(tag)) < keep:
                g = circuits[ex.circuit].graph
                examples.append(dict(tag=list(tag), set=name, circuit=ex.circuit,
                                     fault=ex.fault.describe(g), **info))
        out[name] = dict(failed=n_fail, n=len(items),
                         table=[dict(symptom=s, cause=c, count=v) for (s, c), v in sorted(cnt.items())])
    return out, examples


# --------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="hgat", choices=sorted(VARIANTS))
    ap.add_argument("--loss", default="full", choices=("full", "care"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--val-det", type=int, default=300)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--heldout", nargs="*", default=HELDOUT_CIRCUITS)
    ap.add_argument("--out", default=str(ROOT / "results" / "stage4"))
    ap.add_argument("--baselines-only", action="store_true")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    heldout = [c for c in a.heldout if (DATA / f"{c}.pt").exists()]

    circuits, train, val, test, heldout_sets, stats = load_data(heldout)
    sets = eval_sets(test, heldout_sets)
    keys = [{e.key for e in s} for s in (train, val, test)]
    assert not (keys[0] & keys[1] or keys[0] & keys[2] or keys[1] & keys[2]), "split leak"
    sites = [{e.site for e in s} for s in (train, val, test)]
    assert not (sites[0] & sites[2] or sites[0] & sites[1]), "site leak"
    assert not ({e.circuit for e in train} & set(heldout)), "held-out circuit in train"

    if a.baselines_only:
        res = dict(podem=stats, sizes=dict(train=len(train), val=len(val), test_fault=len(test),
                                           **{k: len(v) for k, v in heldout_sets.items()}),
                   baselines=baselines(circuits, train, sets))
        (out_dir / "baselines.json").write_text(json.dumps(res, indent=1))
        print(json.dumps(res["sizes"]), "BASELINES_DONE", flush=True)
        return

    dev = torch.device(a.device)
    cdev = {c: ct.to(dev) for c, ct in circuits.items()}
    in_dim = circuits["c17"].x_struct.size(1) + train[0].fault_x.size(1)
    model = make_model(a.variant, in_dim, a.seed).to(dev)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=a.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / a.warmup) *
                                              0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps))))
    rng = random.Random(1000 + a.seed)
    val_det_items = random.Random(0).sample(val, min(a.val_det, len(val)))
    run = f"{a.variant}_{a.loss}_s{a.seed}{a.tag}"
    print(f"{run}: train {len(train)} val {len(val)} test-fault {len(test)} | "
          f"params {sum(p.numel() for p in model.parameters())} trainable "
          f"{sum(p.numel() for p in params)}", flush=True)

    hist, best, best_key, t0 = [], None, None, time.time()
    run_loss = []
    for step in range(1, a.steps + 1):
        model.train()
        batch = [train[rng.randrange(len(train))] for _ in range(a.batch)]
        b = collate(batch, cdev, model.relations, dev)
        logits = forward(model, b)
        loss = vector_loss(logits, b["target"], b["pi_graph"], b["num_graphs"],
                           care=b["care"] if a.loss == "care" else None)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at step {step}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        run_loss.append(float(loss))
        if step % a.eval_every == 0 or step == a.steps:
            _, vloss = predict(model, val, cdev, dev)
            vp, _ = predict(model, val_det_items, cdev, dev)
            vs = summarise(score(val_det_items, vp, circuits))
            h = dict(step=step, train_loss=float(np.mean(run_loss)), val_loss=vloss,
                     val_detection=vs["detection"], val_exact=vs["exact"],
                     minutes=round((time.time() - t0) / 60, 2))
            run_loss = []
            hist.append(h)
            print(json.dumps(h), flush=True)
            k = (vs["detection"], -vloss)
            if best_key is None or k > best_key:
                best_key, best = k, {n: p.detach().clone() for n, p in model.state_dict().items()}
    train_minutes = (time.time() - t0) / 60
    model.load_state_dict(best)
    ck = ROOT / "build" / "stage4" / "ckpt"
    ck.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state=best, args=vars(a)), ck / f"{run}.pt")

    # ---- final evaluation with the best-on-validation weights ----
    t1 = time.time()
    preds, results, timing = {}, {}, {}
    for name, items in sets.items():
        probs, loss = predict(model, items, cdev, dev)
        preds[name] = probs
        rows = score(items, probs, circuits)
        results[name] = dict(loss=loss, **summarise(rows), per_circuit=per_circuit(rows))
        timing[name] = inference_ms(model, items, cdev, dev)
        print(name, json.dumps({k: v for k, v in results[name].items() if k != "per_circuit"}), flush=True)
    tr_items = random.Random(0).sample(train, min(1000, len(train)))
    tp, tl = predict(model, tr_items, cdev, dev)
    results["train(sample)"] = dict(loss=tl, **summarise(score(tr_items, tp, circuits)))
    _, vloss = predict(model, val, cdev, dev)
    vp, _ = predict(model, val, cdev, dev)
    results["val"] = dict(loss=vloss, **summarise(score(val, vp, circuits)))
    perm_items = test + [e for s in heldout_sets.values() for e in s]
    diag = dict(permutation=permutation_check(model, perm_items, cdev, dev),
                conditioning=conditioning_check(model, sets, cdev, dev))
    fails, fail_examples = failure_report(sets, preds, circuits)
    res = dict(run=run, args=vars(a), history=hist, train_minutes=train_minutes,
               eval_minutes=(time.time() - t1) / 60, results=results, inference_ms=timing,
               diagnostics=diag, failures=fails, failure_examples=fail_examples,
               params=sum(p.numel() for p in model.parameters()),
               trainable=sum(p.numel() for p in params), device=str(dev),
               gpu=torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu")
    (out_dir / f"{run}.json").write_text(json.dumps(res, indent=1))
    print("RUN_DONE", run, flush=True)


if __name__ == "__main__":
    main()
