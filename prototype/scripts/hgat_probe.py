"""Can the HGAT embeddings carry structure and fault information? A probe.

    python scripts/hgat_probe.py                         default: techmap, 6 layers
    python scripts/hgat_probe.py --steps 300 --variants hgat drive-only   quick look

The encoder plus one LINEAR head per task is trained on six ISCAS-85 circuits
and scored on five it never saw. Every label comes from an exact oracle
(src/probes.py) and none is an input feature. Each task needs messages in a
known direction, so the relation ablations have predictions that can fail:

  task        label                                   needs     drive-only  justify-only
  fwd level   min(longest path from a PI, L)          DRIVE     can         cannot
  rev level   min(longest path to a PO, L)            JUSTIFY   cannot      can
  side input  what propagating THIS fault needs the   JUSTIFY   cannot      can
              node to hold (must be 1 / must be 0 /
              XOR-like / conflict / not a side input)
  SCOAP       log(1 + CC0, CC1, CO), long range       both      CC only     CO only

`cannot` is a theorem, not a guess: a drive-only encoder's embedding of a node
depends only on its ancestors (tests/test_hgat.py proves this exactly), and
the reverse level and side-input class are functions of its descendants.

SCOAP is the long-range control. CC and CO are defined over the whole circuit
(c432 is 51 levels deep under techmap), while L layers see L hops, so no
variant is expected to fit them exactly.

Variants (same width, depth, optimiser, data, seed):
  hgat             DRIVE + JUSTIFY, separate W_r, a_r          (the paper)
  hgat+edge        hgat with edge features in logit and message
  tied             DRIVE + JUSTIFY blocks, one shared W and a
  drive-only       DRIVE alone
  justify-only     JUSTIFY alone
  gat-undirected   one relation over DRIVE u JUSTIFY, attention    (plain GAT)
  mean-undirected  one relation over DRIVE u JUSTIFY, attention frozen to
                   uniform: a mean aggregator, the GCN of the paper's Flaw 2
  no-graph         the same stack with an empty edge set: every message is
                   zero, so a node sees only its own features. What it scores
                   is what local features alone already give away.

A majority-class row (always predict the most common training label, and the
training mean for SCOAP) is the floor every number should be read against.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.dataset import DRIVE, JUSTIFY, NODE, to_heterodata  # noqa: E402
from src.fault import enumerate_faults  # noqa: E402
from src.hgat import EDGE_DIM, HGATEncoder, unpack_heterodata  # noqa: E402
from src.probes import SIDE_CLASSES, levels, scoap, side_inputs  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
from hgat_sweep import load  # noqa: E402

ANY = "any"
NONE = "none"          # an empty edge set: the encoder with the graph removed
TRAIN = ["c17", "c432", "c499", "c880", "c1355", "c1908"]
TEST = ["c2670", "c3540", "c5315", "c6288", "c7552"]

VARIANTS = {
    "hgat":            dict(relations=(DRIVE, JUSTIFY)),
    "hgat+edge":       dict(relations=(DRIVE, JUSTIFY), edge_dim=EDGE_DIM),
    "tied":            dict(relations=(DRIVE, JUSTIFY), tie_relations=True),
    "drive-only":      dict(relations=(DRIVE,)),
    "justify-only":    dict(relations=(JUSTIFY,)),
    "gat-undirected":  dict(relations=(ANY,)),
    "mean-undirected": dict(relations=(ANY,), type_dim=0, uniform=True),
    "no-graph":        dict(relations=(NONE,)),
}


def build_items(circuits, n_faults, flow, L, rng, build_dir):
    """One item per (circuit, fault): encoder tensors + every label."""
    items = []
    for c in circuits:
        g = load(c, flow, build_dir)
        fwd, rev = levels(g)
        cc0, cc1, co = scoap(g)
        sc = np.log1p(np.stack([cc0, cc1, co], 1))           # inf stays inf
        faults = enumerate_faults(g)
        for f in rng.sample(faults, min(n_faults, len(faults))):
            d = to_heterodata(g, f)
            x, t, ei, ea = unpack_heterodata(d, with_edge_attr=True)
            ei[ANY] = torch.cat([ei[DRIVE], ei[JUSTIFY]], 1)
            ea[ANY] = torch.cat([ea[DRIVE], ea[JUSTIFY]], 0)
            ei[NONE] = ei[DRIVE][:, :0]
            ea[NONE] = ea[DRIVE][:0]
            items.append(dict(
                circuit=c, x=x, t=t, ei=ei, ea=ea,
                fwd=torch.from_numpy(np.minimum(fwd, L)),
                rev=torch.from_numpy(np.minimum(rev, L)),
                side=torch.from_numpy(side_inputs(g, f)),
                scoap=torch.from_numpy(sc).float(),
            ))
    return items


def make_model(variant, in_dim, args):
    kw = dict(VARIANTS[variant])
    uniform = kw.pop("uniform", False)
    enc = HGATEncoder(in_dim, hidden=args.hidden, num_layers=args.layers, **kw)
    if uniform:
        for layer in enc.layers:
            for a in layer.a.values():
                a.data.zero_()
                a.requires_grad_(False)
    d = enc.output_dim
    heads = torch.nn.ModuleDict({
        "fwd": torch.nn.Linear(d, args.layers + 1),
        "rev": torch.nn.Linear(d, args.layers + 1),
        "side": torch.nn.Linear(d, len(SIDE_CLASSES)),
        "scoap": torch.nn.Linear(d, 3),
    })
    return enc, heads


def run(enc, heads, it):
    h = enc.encode(it["x"], it["t"], it["ei"], it["ea"] if enc.edge_dim else None)
    return {k: head(h) for k, head in heads.items()}


def losses(out, it, side_w, mu, sd):
    sc = it["scoap"]
    ok = torch.isfinite(sc)
    z = (sc - mu) / sd
    return {
        "fwd": F.cross_entropy(out["fwd"], it["fwd"]),
        "rev": F.cross_entropy(out["rev"], it["rev"]),
        "side": F.cross_entropy(out["side"], it["side"], weight=side_w),
        "scoap": F.mse_loss(out["scoap"][ok], z[ok]),
    }


def balanced_accuracy(t, p):
    """Mean per-class recall over the classes present. Always guessing one
    class scores 1 / (number of classes present), whatever the class sizes."""
    return statistics.mean(float((p[t == c] == c).float().mean()) for c in torch.unique(t))


@torch.no_grad()
def evaluate(enc, heads, items, mu, sd):
    enc.eval()
    acc = {"fwd": {"t": [], "p": []}, "rev": {"t": [], "p": []}}
    side_true, side_pred = [], []
    sc_true, sc_pred = [], []
    for it in items:
        out = run(enc, heads, it)
        for k in acc:
            acc[k]["t"].append(it[k])
            acc[k]["p"].append(out[k].argmax(-1))
        side_true.append(it["side"])
        side_pred.append(out["side"].argmax(-1))
        sc_true.append(it["scoap"])
        sc_pred.append(out["scoap"] * sd + mu)
    enc.train()
    res = {k: balanced_accuracy(torch.cat(acc[k]["t"]), torch.cat(acc[k]["p"])) for k in acc}
    st, sp = torch.cat(side_true), torch.cat(side_pred)
    res["side_balanced"] = balanced_accuracy(st, sp)
    pos = st != 0
    res["side_recall"] = float((sp[pos] == st[pos]).float().mean())
    res["side_false_pos"] = float((sp[~pos] != 0).float().mean())
    yt, yp = torch.cat(sc_true), torch.cat(sc_pred)
    for j, name in enumerate(("cc0", "cc1", "co")):
        ok = torch.isfinite(yt[:, j])
        t, p = yt[ok, j], yp[ok, j]
        res[f"r2_{name}"] = float(1 - ((t - p) ** 2).sum() / ((t - t.mean()) ** 2).sum())
    return res


@torch.no_grad()
def majority(train_items, items, mu):
    """Always the most common training class; SCOAP: the training mean."""
    res = {}
    for k in ("fwd", "rev"):
        top = torch.bincount(torch.cat([it[k] for it in train_items])).argmax()
        t = torch.cat([it[k] for it in items])
        res[k] = balanced_accuracy(t, torch.full_like(t, int(top)))
    st = torch.cat([it["side"] for it in items])
    present = int(torch.unique(st).numel())
    res["side_balanced"] = 1.0 / present          # recall 1 on class 0, 0 elsewhere
    res["side_recall"] = 0.0
    res["side_false_pos"] = 0.0
    yt = torch.cat([it["scoap"] for it in items])
    for j, name in enumerate(("cc0", "cc1", "co")):
        t = yt[torch.isfinite(yt[:, j]), j]
        res[f"r2_{name}"] = float(1 - ((t - mu[j]) ** 2).sum() / ((t - t.mean()) ** 2).sum())
    return res


def train_variant(variant, seed, train_items, test_items, args, side_w, mu, sd):
    torch.manual_seed(seed)
    enc, heads = make_model(variant, train_items[0]["x"].size(1), args)
    params = [p for p in list(enc.parameters()) + list(heads.parameters()) if p.requires_grad]
    opt = torch.optim.Adam(params, lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
    rng = random.Random(seed)
    t0 = time.time()
    for step in range(args.steps):
        it = rng.choice(train_items)
        ls = losses(run(enc, heads, it), it, side_w, mu, sd)
        loss = sum(ls.values())
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 5.0)
        opt.step()
        sched.step()
        if (step + 1) % args.log_every == 0:
            print(f"  {variant:16s} seed {seed} step {step + 1:5d} "
                  + " ".join(f"{k}={v.item():.3f}" for k, v in ls.items())
                  + f" ({time.time() - t0:.0f}s)", flush=True)
    return {
        "variant": variant, "seed": seed,
        "params": sum(p.numel() for p in params),
        "train_s": round(time.time() - t0, 1),
        "train": evaluate(enc, heads, train_items, mu, sd),
        "test": evaluate(enc, heads, test_items, mu, sd),
    }


COLS = [("fwd", "fwd level bal. acc"), ("rev", "rev level bal. acc"), ("side_balanced", "side bal. acc"),
        ("side_recall", "side recall"), ("side_false_pos", "side false +"),
        ("r2_cc0", "R2 CC0"), ("r2_cc1", "R2 CC1"), ("r2_co", "R2 CO")]


def table(rows, split):
    by = {}
    for r in rows:
        by.setdefault(r["variant"], []).append(r[split])
    lines = ["| variant | " + " | ".join(c for _, c in COLS) + " |",
             "|---|" + "---|" * len(COLS)]
    for v, rs in by.items():
        cells = []
        for k, _ in COLS:
            xs = [r[k] for r in rs]
            m = statistics.mean(xs)
            cells.append(f"{m:.3f}" + (f" ± {statistics.stdev(xs):.3f}" if len(xs) > 1 else ""))
        lines.append(f"| {v} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def markdown(rows, meta):
    seeds = sorted({r["seed"] for r in rows if r["variant"] != "majority class"})
    return "\n".join([
        "# HGAT probe: what can the embeddings carry?", "",
        f"Flow `{meta['flow']}`, {meta['layers']} layers, hidden {meta['hidden']}, "
        f"{meta['steps']} Adam steps (lr {meta['lr']}, cosine), seeds {seeds}. "
        f"Train circuits {', '.join(meta['train'])} ({meta['n_train']} circuit-fault items); "
        f"test circuits {', '.join(meta['test'])} ({meta['n_test']} items), never seen. "
        f"Levels are clipped at L = {meta['layers']}: {meta['layers'] + 1} classes. "
        "Mean ± std over seeds. Level and side-input scores are balanced accuracy "
        "(mean recall per class), so guessing one class scores 1 / classes present; "
        "side recall is exact-class recall on the true side inputs, side false + the "
        "fraction of non-side-inputs flagged as one. R2 is on log(1 + SCOAP).", "",
        f"Side-input class counts on test nodes: {meta['side_counts_test']} "
        f"({', '.join(SIDE_CLASSES)}).", "",
        "## Held-out circuits", "", table(rows, "test"), "",
        "## Training circuits (fit)", "", table(rows, "train"), "",
    ]) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="*", default=list(VARIANTS))
    ap.add_argument("--seeds", nargs="*", type=int, default=[0])
    ap.add_argument("--flow", default="techmap")
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--faults-train", type=int, default=24)
    ap.add_argument("--faults-test", type=int, default=12)
    ap.add_argument("--log-every", type=int, default=250)
    ap.add_argument("--build", type=Path, default=ROOT / "build" / "iscas85")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "hgat_probe")
    ap.add_argument("--resume", action="store_true",
                    help="keep the (variant, seed) rows already in --out and skip them")
    args = ap.parse_args()
    args.build.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    rng = random.Random(1234)
    train_items = build_items(TRAIN, args.faults_train, args.flow, args.layers, rng, args.build)
    test_items = build_items(TEST, args.faults_test, args.flow, args.layers, rng, args.build)
    print(f"{len(train_items)} train items, {len(test_items)} test items "
          f"({time.time() - t0:.0f}s)", flush=True)

    counts = torch.bincount(torch.cat([it["side"] for it in train_items]),
                            minlength=len(SIDE_CLASSES)).float()
    side_w = (counts.sum() / counts.clamp(min=1)).sqrt()
    side_w = side_w / side_w.mean()
    sc = torch.cat([it["scoap"] for it in train_items])
    mu = torch.stack([sc[torch.isfinite(sc[:, j]), j].mean() for j in range(3)])
    sd = torch.stack([sc[torch.isfinite(sc[:, j]), j].std() for j in range(3)])

    meta = dict(flow=args.flow, layers=args.layers, hidden=args.hidden, steps=args.steps,
                lr=args.lr, train=TRAIN, test=TEST,
                n_train=len(train_items), n_test=len(test_items),
                side_counts_test=torch.bincount(torch.cat([it["side"] for it in test_items]),
                                                minlength=len(SIDE_CLASSES)).tolist())
    rows = [{"variant": "majority class", "seed": 0, "params": 0, "train_s": 0,
             "train": majority(train_items, train_items, mu),
             "test": majority(train_items, test_items, mu)}]
    prev = args.out.with_suffix(".json")
    if args.resume and prev.exists():
        old = json.loads(prev.read_text(encoding="utf-8"))
        if old["meta"] != meta:
            raise SystemExit(f"--resume: {prev} was made with {old['meta']}, not {meta}")
        rows = old["rows"]
        print(f"resuming: {len(rows) - 1} trained rows kept", flush=True)
    done = {(r["variant"], r["seed"]) for r in rows}
    for seed in args.seeds:
        for v in args.variants:
            if (v, seed) in done:
                continue
            r = train_variant(v, seed, train_items, test_items, args, side_w, mu, sd)
            rows.append(r)
            print(f"{v:16s} seed {seed} TEST " + " ".join(
                f"{k}={r['test'][k]:.3f}" for k, _ in COLS), flush=True)
            args.out.with_suffix(".json").write_text(json.dumps({"meta": meta, "rows": rows},
                                                                indent=1), encoding="utf-8")
            args.out.with_suffix(".md").write_text(markdown(rows, meta), encoding="utf-8",
                                                  newline="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
