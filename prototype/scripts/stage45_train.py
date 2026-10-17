"""Stage 4.5: controlled improvements to direct neural test-vector synthesis.

    python scripts/stage45_train.py --head independent --loss care --steps 5000 --seed 0

One script for every Stage 4.5 experiment, so every model is trained and scored
by the same code. Exactly one thing changes per ablation:

  --steps     training budget (learning curve: 2500 / 5000 / 10000)
  --loss      full | care      Stage 4's two supervised losses (unchanged)
              multi-min        min over verified PODEM cubes of the care BCE
              multi-softmin    soft-min over the same cubes
  --head      independent      Stage 4's shared per-PI MLP (the baseline)
              independent-wide the same, widened to the interaction head's size
              interaction      PI embeddings attend to each other first
  --surrogate W   add W * -log(soft detection probability) to the loss
  --activation W  (Stage 9) also add W * -log(soft activation probability): P(good value
                  on the faulted net != stuck value), from the same soft-sim pass and the
                  same examples as the surrogate (needs --surrogate > 0)
  --stop-at N     (Stage 9) stop after step N's evaluation, schedule still set by --steps
  --snapshots S1,S2,...   also save best-so-far + current weights at these steps
                  (Stage 6.5 learning curves; changes nothing else)

The encoder is always the Stage 3.5 configuration (K = 32, shared weights,
input injection, DRIVE + JUSTIFY), the data and the fault-site split are Stage
4's (`stage4_train.load_data`, seed 0), the batch sampler is Stage 4's
(`random.Random(1000 + seed)`), and so is checkpoint selection: the best
validation detection on the same fixed 300-fault validation sample, ties
broken by validation loss. With --head independent --loss care --steps 2500
this is Stage 4's hgat_care run.

The metric is exact detection by `simulate.detects` on held-out examples.
Losses, cube match and care-bit accuracy are reported as diagnostics only.
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src.vector_data import collate, detected_by, random_detect_prob  # noqa: E402
from src.vector_policy import VectorPolicy, stage35_encoder, vector_loss  # noqa: E402
from src.dataset import DRIVE, JUSTIFY  # noqa: E402
from stage4_train import (DATA, eval_sets, failure_report, load_data, per_circuit,  # noqa: E402
                          permutation_check)

OUT = ROOT / "results" / "stage45"
BUILD = ROOT / "build" / "stage45"
RELATIONS = (DRIVE, JUSTIFY)
# held-out circuits by scale against the largest training circuit (c1355, 993
# nodes; at most 60 PIs): "similar" is within 1.5x its node count
SIMILAR = ("c2670", "c3540")
LARGER = ("c5315", "c7552", "c6288")
HARD = 0.01                       # p_rand below this: random vectors almost never detect


# --------------------------------------------------------------------------
# model / forward
# --------------------------------------------------------------------------


def make_policy(head, in_dim, seed):
    torch.manual_seed(seed)
    if head == "independent":
        return VectorPolicy(stage35_encoder(in_dim, RELATIONS))
    from src.pi_interaction import make_policy as mk
    return mk(head, in_dim, RELATIONS)


def takes_pi_graph(model):
    return "pi_graph" in inspect.signature(model.forward).parameters


def fwd(model, b):
    if takes_pi_graph(model):
        return model(b["x"], b["node_type"], b["edge_index"], b["is_pi"], pi_graph=b["pi_graph"])
    return model(b["x"], b["node_type"], b["edge_index"], b["is_pi"])


def split_probs(logits, b, n):
    counts = torch.bincount(b["pi_graph"].cpu(), minlength=n).tolist()
    return list(torch.split(torch.sigmoid(logits).float().cpu(), counts))


@torch.no_grad()
def predict(model, items, cdev, dev, bs=32):
    """-> per-example prob tensors (PI order), mean full-vector BCE, mean care BCE."""
    model.eval()
    probs, full, care = [], 0.0, 0.0
    for i in range(0, len(items), bs):
        chunk = items[i:i + bs]
        b = collate(chunk, cdev, model.relations, dev)
        logits = fwd(model, b)
        full += float(vector_loss(logits, b["target"], b["pi_graph"], len(chunk))) * len(chunk)
        care += float(vector_loss(logits, b["target"], b["pi_graph"], len(chunk),
                                  care=b["care"])) * len(chunk)
        probs += split_probs(logits, b, len(chunk))
    n = max(1, len(items))
    return probs, full / n, care / n


# --------------------------------------------------------------------------
# metrics (detection first)
# --------------------------------------------------------------------------


def score_rows(items, probs, circuits, prand=None, multi=None):
    rows = []
    for ex, p in zip(items, probs):
        v = (p >= 0.5).long()
        det = detected_by(circuits[ex.circuit], ex.fault, v.tolist())
        care = ex.care
        cube = bool(((v == ex.target) | ~care).all())
        if cube and not det:
            raise AssertionError(f"{ex.key}: matches PODEM's cube but does not detect")
        wrong = care & (v != ex.target)
        conf = torch.where(v == 1, p, 1 - p)              # confidence in the emitted bit
        r = dict(circuit=ex.circuit, det=det, exact=bool(torch.equal(v, ex.target)), cube=cube,
                 care_acc=1.0 - float(wrong.sum()) / max(1, int(care.sum())),
                 wrong_conf=conf[wrong].tolist(), n_wrong=int(wrong.sum()))
        if prand is not None:
            r["prand"] = prand.get(ex.key)
        if multi is not None and ex.key in multi:
            t, c = multi[ex.key].targets, multi[ex.key].cares
            r["any_cube"] = bool((((v.unsqueeze(0) == t) | ~c).all(1)).any())
        rows.append(r)
    return rows


def summarise(rows):
    n = len(rows)
    if not n:
        return dict(n=0)
    wc = [x for r in rows for x in r["wrong_conf"]]
    out = dict(n=n, detection=float(np.mean([r["det"] for r in rows])),
               exact=float(np.mean([r["exact"] for r in rows])),
               cube=float(np.mean([r["cube"] for r in rows])),
               care_acc=float(np.mean([r["care_acc"] for r in rows])),
               wrong_bits=len(wc),
               wrong_conf_mean=float(np.mean(wc)) if wc else None,
               wrong_conf_gt_0p8=float(np.mean(np.array(wc) > 0.8)) if wc else None)
    hard = [r for r in rows if r.get("prand") is not None and r["prand"] < HARD]
    if hard:
        out.update(hard_n=len(hard), hard_detection=float(np.mean([r["det"] for r in hard])),
                   hard_random=float(np.mean([r["prand"] for r in hard])))
    if any("prand" in r and r["prand"] is not None for r in rows):
        out["random"] = float(np.mean([r["prand"] for r in rows if r.get("prand") is not None]))
    if any("any_cube" in r for r in rows):
        m = [r for r in rows if "any_cube" in r]
        out["any_cube"] = float(np.mean([r["any_cube"] for r in m]))
    return out


def prand_table(circuits, sets):
    """p_rand per evaluated fault (1,024 uniform vectors, seed 0, as Stage 4),
    cached in build/stage45/prand.pt keyed by fault key."""
    path = BUILD / "prand.pt"
    table = torch.load(path, weights_only=False) if path.exists() else {}
    todo = [e for items in sets.values() for e in items if e.key not in table]
    for c in sorted({e.circuit for e in todo}):
        its = [e for e in todo if e.circuit == c]
        pr = random_detect_prob(circuits[c].graph, [e.fault for e in its], width=1024, seed=0)
        table.update({e.key: float(x) for e, x in zip(its, pr)})
    if todo:
        BUILD.mkdir(parents=True, exist_ok=True)
        torch.save(table, path)
    return table


# --------------------------------------------------------------------------
# optional pieces: multi-target supervision, detection surrogate
# --------------------------------------------------------------------------


def load_multi(circuits, examples=()):
    """Verified alternative cubes (scripts/stage45_multi_build.py), keyed by fault
    key. Row 0 of every entry must be exactly the Stage 4 target of the example
    with that key in THIS run's data (the cubes may have been built elsewhere)."""
    from src.multi_target import MultiTargets
    out = {}
    for c in circuits:
        f = BUILD / "multi" / f"{c}.pt"
        if f.exists():
            out.update({k: MultiTargets(t, cr) for k, (t, cr) in
                        torch.load(f, weights_only=False)["targets"].items()})
    for ex in examples:
        m = out.get(ex.key)
        if m is not None and not (torch.equal(m.targets[0], ex.target) and
                                  torch.equal(m.cares[0], ex.care)):
            raise AssertionError(f"{ex.key}: multi-target row 0 is not the Stage 4 target")
    return out


class Surrogate:
    """-log P(detect) from the probabilistic (good, faulty) simulator, per
    example, grouped by circuit. Used only in the loss; never for scoring.

    The soft simulator walks the circuit level by level (about 50 levels on
    the techmap training circuits), so it is launch-bound: one batch of 64
    faults costs 283 ms forward + backward on a T4 but 62 ms on one CPU core
    (c432, results/stage45/surrogate_check.json). `sim_device="cpu"` runs it on
    the CPU (autograd carries the gradient back to the GPU logits).
    `one_circuit=True` scores only the examples of the circuit of the batch's
    first example: the batch is drawn uniformly from the training set, so that
    circuit is picked with probability equal to its share of the batch, and the
    mean over its examples is an unbiased estimate of the mean over the batch
    at about 1/6 of the cost."""

    def __init__(self, circuits, dev, sim_device=None, one_circuit=False):
        from src.soft_sim import SoftCircuit
        self.sc = {c: SoftCircuit(ct.graph) for c, ct in circuits.items()}
        self.sim_device = None if sim_device is None else torch.device(sim_device)
        self.one_circuit = one_circuit

    def _scores(self, logits, b, items, activation=False):
        p = torch.sigmoid(logits)
        counts = torch.bincount(b["pi_graph"], minlength=len(items)).tolist()
        parts = list(torch.split(p, counts))
        use = [i for i, e in enumerate(items)
               if not self.one_circuit or e.circuit == items[0].circuit]
        dev = self.sim_device or logits.device
        s = torch.zeros(len(use), device=dev)
        act = torch.zeros(len(use), device=dev) if activation else None
        for c in {items[i].circuit for i in use}:
            idx = [j for j, i in enumerate(use) if items[i].circuit == c]
            pp = torch.stack([parts[use[j]] for j in idx]).to(dev)
            fs = [items[use[j]].fault for j in idx]
            if activation:
                s[idx], act[idx] = self.sc[c].detect_and_activation(pp, fs)
            else:
                s[idx] = self.sc[c].detect_prob(pp, fs)
        return s, act

    def __call__(self, logits, b, items, eps=1e-6):
        s, _ = self._scores(logits, b, items)
        return -torch.log(s.clamp_min(0) + eps).mean().to(logits.device), s.detach()

    def parts(self, logits, b, items, eps=1e-6):
        """Stage 9: (surrogate loss, s, activation loss, a) from one soft-sim pass. The
        surrogate loss is exactly what __call__ returns."""
        s, act = self._scores(logits, b, items, activation=True)
        sl = -torch.log(s.clamp_min(0) + eps).mean().to(logits.device)
        al = -torch.log(act.clamp_min(0) + eps).mean().to(logits.device)
        return sl, s.detach(), al, act.detach()


# --------------------------------------------------------------------------


def evaluate(model, sets, cdev, dev, circuits, prand, multi):
    preds, res = {}, {}
    for name, items in sets.items():
        probs, full, care = predict(model, items, cdev, dev)
        preds[name] = probs
        rows = score_rows(items, probs, circuits, prand, multi)
        res[name] = dict(loss_full=full, loss_care=care, **summarise(rows),
                         per_circuit={c: summarise([r for r in rows if r["circuit"] == c])
                                      for c in per_circuit(rows)}, _rows=rows,
                         # one character per example in set order: paired per-fault tests
                         det_bits="".join("1" if r["det"] else "0" for r in rows))
    pools = {"held-out (all)": [k for k in sets if k.startswith("test-circuit")],
             "held-out similar scale": [f"test-circuit:{c}" for c in SIMILAR if f"test-circuit:{c}" in sets],
             "held-out larger": [f"test-circuit:{c}" for c in LARGER if f"test-circuit:{c}" in sets]}
    for name, keys in pools.items():
        rows = [r for k in keys for r in res[k]["_rows"]]
        res[name] = summarise(rows)
    for v in res.values():
        v.pop("_rows", None)
    return preds, res


@torch.no_grad()
def latency(model, items_by_circuit, cdev, dev, n=32):
    """ms per fault, one at a time and in one batch of up to 64 (same circuit)."""
    model.eval()
    sync = (lambda: torch.cuda.synchronize(dev)) if dev.type == "cuda" else (lambda: None)
    out = {}
    for c, items in items_by_circuit.items():
        fwd(model, collate(items[:1], cdev, model.relations, dev))
        one = []
        for ex in items[:n]:
            sync()
            t0 = time.perf_counter()
            (torch.sigmoid(fwd(model, collate([ex], cdev, model.relations, dev))) >= 0.5).cpu()
            sync()
            one.append(time.perf_counter() - t0)
        batch = items[:64]
        sync()
        t0 = time.perf_counter()
        (torch.sigmoid(fwd(model, collate(batch, cdev, model.relations, dev))) >= 0.5).cpu()
        sync()
        out[c] = dict(ms_one=1000 * float(np.mean(one)),
                      ms_batched=1000 * (time.perf_counter() - t0) / len(batch))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", default="independent",
                    choices=("independent", "independent-wide", "interaction"))
    ap.add_argument("--loss", default="care", choices=("full", "care", "multi-min", "multi-softmin"))
    ap.add_argument("--tau", type=float, default=0.1)
    ap.add_argument("--surrogate", type=float, default=0.0)
    ap.add_argument("--surrogate-sim", default="cpu",
                    help="device for the soft simulator (cpu is faster: it is launch-bound)")
    ap.add_argument("--surrogate-one-circuit", action="store_true",
                    help="surrogate on one circuit's examples per step (unbiased, ~1/6 the cost)")
    ap.add_argument("--activation", type=float, default=0.0,
                    help="Stage 9: weight of -log(soft activation probability); needs --surrogate")
    ap.add_argument("--stop-at", type=int, default=0,
                    help="Stage 9: stop after this step's evaluation (0 = run --steps)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--val-det", type=int, default=300)
    ap.add_argument("--patience", type=int, default=0,
                    help="stop after this many evaluations without a better validation "
                         "detection (0 = run the full budget; best checkpoint is used either way)")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--tag", default="")
    ap.add_argument("--snapshots", default="",
                    help="comma-separated steps (multiples of --eval-every) at which the "
                         "best-so-far and current weights are also saved (Stage 6.5 curves)")
    ap.add_argument("--eval-only", default="",
                    help="skip training: load the best weights this run already saved (its "
                         "ckpt/<run>.pt) and redo only the final evaluation and the run JSON. "
                         "For a run that trained to the end but died before writing its JSON")
    ap.add_argument("--history-log", default="",
                    help="with --eval-only: the dead run's stdout; its per-evaluation JSON lines "
                         "become the history")
    a = ap.parse_args()
    snaps = {int(s) for s in a.snapshots.split(",") if s.strip()}
    if any(s % a.eval_every or s > a.steps for s in snaps):
        raise ValueError(f"--snapshots {sorted(snaps)} must be multiples of --eval-every "
                         f"{a.eval_every} and at most --steps {a.steps}")
    if a.activation and not a.surrogate:
        raise ValueError("--activation shares the surrogate's soft-sim pass: it needs --surrogate > 0")
    torch.set_num_threads(a.threads)
    OUT.mkdir(parents=True, exist_ok=True)
    from stage4_build import HELDOUT_CIRCUITS
    heldout = [c for c in HELDOUT_CIRCUITS if (DATA / f"{c}.pt").exists()]
    circuits, train, val, test, heldout_sets, stats = load_data(heldout)
    sets = eval_sets(test, heldout_sets)
    keys = [{e.key for e in s} for s in (train, val, test)]
    assert not (keys[0] & keys[1] or keys[0] & keys[2] or keys[1] & keys[2]), "split leak"
    sites = [{e.site for e in s} for s in (train, val, test)]
    assert not (sites[0] & sites[2] or sites[0] & sites[1] or sites[1] & sites[2]), "site leak"
    assert not ({e.circuit for e in train} & set(heldout)), "held-out circuit in train"
    sizes = dict(train=len(train), val=len(val), test_fault=len(test),
                 **{k: len(v) for k, v in heldout_sets.items()})

    dev = torch.device(a.device)
    cdev = {c: ct.to(dev) for c, ct in circuits.items()}
    in_dim = circuits["c17"].x_struct.size(1) + train[0].fault_x.size(1)
    model = make_policy(a.head, in_dim, a.seed).to(dev)
    params = list(model.parameters())
    n_params = sum(p.numel() for p in params)
    head_params = sum(p.numel() for p in model.head.parameters())
    opt = torch.optim.Adam(params, lr=a.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / a.warmup) *
                                              0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps))))
    rng = random.Random(1000 + a.seed)
    val_det_items = random.Random(0).sample(val, min(a.val_det, len(val)))

    multi = None
    if a.loss.startswith("multi"):
        from src.multi_target import collate_multi, multi_target_loss
        multi = load_multi(list(circuits), train + val + test)
        train_keys = {e.key for e in train}
        n_multi = sum(1 for k in train_keys if k in multi and multi[k].num > 1)
        print(f"multi-target: {n_multi} / {len(train)} training faults have >= 2 verified cubes",
              flush=True)
    sur = (Surrogate(cdev, dev, a.surrogate_sim, a.surrogate_one_circuit)
           if a.surrogate > 0 else None)

    run = (f"{a.head}_{a.loss}{'_sur' + str(a.surrogate) if a.surrogate else ''}"
           f"{'_1c' if a.surrogate and a.surrogate_one_circuit else ''}"
           f"{'_act' + str(a.activation) if a.activation else ''}"
           f"_{a.steps}_s{a.seed}{a.tag}")
    print(f"{run}: {json.dumps(sizes)} | params {n_params} (head {head_params})", flush=True)

    hist, best, best_key, best_step, t0, bad = [], None, None, 0, time.time(), 0
    acc = dict(loss=[], sup=[], sur=[], s=[], gn=[], act=[], a=[])
    ck = BUILD / "ckpt"
    stopped_early = False
    step = 0
    if a.eval_only:
        blob = torch.load(a.eval_only, map_location="cpu", weights_only=False)
        if blob["args"]["seed"] != a.seed or blob["args"]["steps"] != a.steps:
            raise ValueError(f"--eval-only {a.eval_only} was saved with different arguments")
        best, best_step = blob["state"], blob["best_step"]
        if a.history_log:
            hist = [json.loads(line) for line in open(a.history_log, errors="replace")
                    if line.startswith('{"step"')]
        step = hist[-1]["step"] if hist else a.steps
        print(f"eval-only: {a.eval_only}, best_step {best_step}, {len(hist)} history rows", flush=True)
    for step in range(step + 1, (0 if a.eval_only else a.steps) + 1):
        model.train()
        batch = [train[rng.randrange(len(train))] for _ in range(a.batch)]
        if multi is not None:
            b = collate_multi(batch, cdev, model.relations, multi, dev)
        else:
            b = collate(batch, cdev, model.relations, dev)
        logits = fwd(model, b)
        if multi is not None:
            sup = multi_target_loss(logits, b, mode=a.loss.split("-")[1], tau=a.tau)
        else:
            sup = vector_loss(logits, b["target"], b["pi_graph"], b["num_graphs"],
                              care=b["care"] if a.loss == "care" else None)
        loss = sup
        if sur is not None and a.activation:
            sl, s, al, am = sur.parts(logits, b, batch)
            loss = sup + a.surrogate * sl + a.activation * al
            acc["sur"].append(float(sl))
            acc["s"].append(float(s.mean()))
            acc["act"].append(float(al))
            acc["a"].append(float(am.mean()))
        elif sur is not None:
            sl, s = sur(logits, b, batch)
            loss = sup + a.surrogate * sl
            acc["sur"].append(float(sl))
            acc["s"].append(float(s.mean()))
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at step {step}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0)       # norm BEFORE clipping
        opt.step()
        sched.step()
        acc["loss"].append(float(loss))
        acc["sup"].append(float(sup))
        acc["gn"].append(float(gn))
        if step % a.eval_every == 0 or step == a.steps:
            _, vfull, vcare = predict(model, val, cdev, dev)
            vp, _, _ = predict(model, val_det_items, cdev, dev)
            vs = summarise(score_rows(val_det_items, vp, circuits))
            h = dict(step=step, train_loss=float(np.mean(acc["loss"])),
                     train_sup=float(np.mean(acc["sup"])),
                     val_loss=vfull, val_care_loss=vcare,
                     val_detection=vs["detection"], val_exact=vs["exact"], val_cube=vs["cube"],
                     val_care_acc=vs["care_acc"], val_wrong_conf=vs["wrong_conf_mean"],
                     minutes=round((time.time() - t0) / 60, 2))
            if acc["sur"]:
                h.update(train_sur=float(np.mean(acc["sur"])), train_soft_det=float(np.mean(acc["s"])))
            if acc["act"]:
                h.update(train_act=float(np.mean(acc["act"])), train_soft_act=float(np.mean(acc["a"])))
            if acc["gn"]:
                g_ = np.array(acc["gn"])
                h.update(grad_norm_mean=float(g_.mean()), grad_norm_max=float(g_.max()),
                         clipped_frac=float((g_ > 1.0).mean()))
            acc = {k: [] for k in acc}
            hist.append(h)
            print(json.dumps(h), flush=True)
            k = (vs["detection"], -vfull)
            if best_key is None or k > best_key:
                best_key, best_step, bad = k, step, 0
                best = {n: p.detach().clone() for n, p in model.state_dict().items()}
            else:
                bad += 1
            if step in snaps:
                ck.mkdir(parents=True, exist_ok=True)
                torch.save(dict(state=best, current={n: p.detach().clone()
                                                      for n, p in model.state_dict().items()},
                                args=vars(a), best_step=best_step, step=step,
                                minutes=(time.time() - t0) / 60),
                           ck / f"{run}_at{step}.pt")
            if a.stop_at and step >= a.stop_at:
                stopped_early = True
                print(f"stop at {step} (--stop-at)", flush=True)
                break
            if bad and a.patience and bad >= a.patience:
                stopped_early = True
                print(f"early stop at {step}: no better validation detection for "
                      f"{bad} evaluations", flush=True)
                break
    train_minutes = (time.time() - t0) / 60
    if a.eval_only:
        train_minutes = hist[-1]["minutes"] if hist else float("nan")
    steps_run = step
    model.load_state_dict(best)
    if not a.eval_only:
        ck.mkdir(parents=True, exist_ok=True)
        torch.save(dict(state=best, args=vars(a), best_step=best_step), ck / f"{run}.pt")

    # ---- final evaluation, best-on-validation weights, same protocol for every run ----
    t1 = time.time()
    prand = prand_table(circuits, {**sets, "val": val})
    preds, results = evaluate(model, sets, cdev, dev, circuits, prand, multi)
    tr_items = random.Random(0).sample(train, min(1000, len(train)))
    tp, tfull, tcare = predict(model, tr_items, cdev, dev)
    results["train(sample)"] = dict(loss_full=tfull, loss_care=tcare,
                                    **summarise(score_rows(tr_items, tp, circuits, prand, multi)))
    vp, vfull, vcare = predict(model, val, cdev, dev)
    results["val"] = dict(loss_full=vfull, loss_care=vcare,
                          **summarise(score_rows(val, vp, circuits, prand, multi)))
    for name in ["test-fault", "held-out similar scale", "held-out larger", "held-out (all)", "val"]:
        r = results[name]
        print(name, json.dumps({k: v for k, v in r.items() if k != "per_circuit"}), flush=True)
    by_c = {}
    for e in test + [e for s in heldout_sets.values() for e in s]:
        by_c.setdefault(e.circuit, []).append(e)
    perm_items = test + [e for s in heldout_sets.values() for e in s]
    diag = dict(permutation=permutation_check(model, perm_items, cdev, dev))
    fails, fail_examples = failure_report(sets, preds, circuits)
    try:
        lat = latency(model, by_c, cdev, dev)
    except torch.OutOfMemoryError as e:     # a shared GPU; the idle-GPU latency is measured apart
        torch.cuda.empty_cache()
        lat = dict(error=f"CUDA out of memory on a shared GPU: {str(e)[:160]}")
    res = dict(run=run, args=vars(a), sizes=sizes, history=hist, best_step=best_step,
               steps_run=steps_run, stopped_early=stopped_early,
               train_minutes=train_minutes, ms_per_step=60000 * train_minutes / steps_run,
               eval_minutes=(time.time() - t1) / 60, results=results,
               eval_only=a.eval_only or None,
               latency_shared_device=lat,
               diagnostics=diag, failures=fails, failure_examples=fail_examples,
               params=n_params, head_params=head_params, device=str(dev),
               gpu=torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu")
    (OUT / f"{run}.json").write_text(json.dumps(res, indent=1))
    print("RUN_DONE", run, flush=True)


if __name__ == "__main__":
    main()
