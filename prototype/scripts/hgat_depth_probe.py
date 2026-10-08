"""Stage 3.5: how far can the HGAT see, stacked vs shared, with and without cone flags?

    python scripts/hgat_depth_probe.py --experiment depth --seeds 0 1 2
    python scripts/hgat_depth_probe.py --experiment cones --seeds 0 1 2
    python scripts/hgat_depth_probe.py --experiment depth --runs hgat:shared:8:on --steps 200

The Stage 3 probe (scripts/hgat_probe.py) clips the level labels at the number
of layers L, so a deeper encoder would be scored on a different, larger task.
Here every label is the same for every K, and it reaches far past K:

  task            label                                         needs
  input depth     longest path from a PI, in 12 fixed bins      DRIVE,   that many hops
                  0,1,2,3,4-5,6-7,8-11,12-15,16-23,24-31,32-47,48+
  output distance longest path to a PO, same bins               JUSTIFY, that many hops
  side input      what propagating THIS fault needs the node    with cone flags: 1 JUSTIFY hop
                  to hold (src/probes.py, as in Stage 3)        without: DRIVE to the path,
                                                                then 1 JUSTIFY hop back
  cone            outside / FI(s) / FO(s) / site                with cone flags: read off x
                                                                without: DRIVE for FO, JUSTIFY for FI
  SCOAP           log(1 + CC0, CC1, CO), as in Stage 3          both, whole circuit

Each node's labels also come with the least number of propagation steps after
which the encoder could know them (its level, its hop distance from the site),
so recall is reported by distance band. A K-step encoder cannot beat chance in
a band that starts beyond K, whatever it learned. That cut-off is the
receptive field, measured.

A RUN is `variant:arch:K:cones`, e.g. `hgat:shared:16:off`.
  variant  one of scripts/hgat_probe.py VARIANTS (hgat, drive-only, justify-only,
           gat-undirected, ...)
  arch     stacked = K independent layers (Stage 3); shared = one block, K steps;
           inject = shared plus input injection (H_0 added at every step)
  K        propagation steps
  cones    on = Stage 2 features as built; off = the two cone-membership
           columns (in_fanin_cone, in_fanout_cone) removed. What is left of the
           fault is the site's own three bits (fault_present, sa0, sa1).

EXPERIMENTS
  depth  the Stage 3 probe's exact (circuit, fault) items: same circuits, same
         split, same 24 / 12 faults per circuit from the same RNG, stem and
         branch faults. Cones on. Stacked K=4 (the Stage 3 baseline) against
         shared K = 4, 8, 16, 32.
  cones  stem faults only, same circuits and split. Without the cone columns a
         branch fault and the stem fault at the same driver have identical x
         (and edge features are off), so the fault itself would be ambiguous.
         Stem faults keep the ablation to one change: the two columns. hgat at
         every K with cones on and off, the direction ablations at K=16.

Every run: 1,500 Adam steps, lr 3e-3 cosine, one (circuit, fault) item per
step, hidden 32, one linear head per task, seeds as given. After training, the
oversmoothing diagnostics (src/oversmoothing.py) on one test graph per test
circuit, at every step, for the trained and the untrained encoder; and for a
shared encoder, the same evaluation run for 2K steps with the trained weights.
"""

from __future__ import annotations

import argparse
import json
import math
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

from src.dataset import DRIVE, JUSTIFY, to_heterodata  # noqa: E402
from src.fault import IndicatorFaultEncoder, enumerate_faults  # noqa: E402
from src.hgat import HGATEncoder, unpack_heterodata  # noqa: E402
from src.oversmoothing import diagnostics  # noqa: E402
from src.probes import (CONE_CLASSES, IN_FI, IN_FO, NOT_SIDE, SIDE_CLASSES, SITE,  # noqa: E402
                        cone_labels, levels, scoap, side_input_hops, side_inputs)

sys.path.insert(0, str(ROOT / "scripts"))
from hgat_probe import ANY, NONE, TEST, TRAIN, VARIANTS, balanced_accuracy  # noqa: E402
from hgat_sweep import load  # noqa: E402

LEVEL_EDGES = (0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48)
LEVEL_BINS = tuple(
    str(lo) if hi - lo == 1 else f"{lo}-{hi - 1}"
    for lo, hi in zip(LEVEL_EDGES, LEVEL_EDGES[1:])) + (f"{LEVEL_EDGES[-1]}+",)
# distance bands for "recall by how far the information has to travel"
BANDS = ((0, 4), (4, 8), (8, 16), (16, 32), (32, 48), (48, math.inf))
BAND_NAMES = tuple(f"{lo}-{hi - 1}" if hi != math.inf else f"{lo}+" for lo, hi in BANDS)
CONE_COLS = ("in_fanin_cone", "in_fanout_cone")

EXPERIMENTS = {
    "depth": dict(stem_only=False, runs=[
        "hgat:stacked:4:on", "hgat:shared:4:on", "hgat:shared:8:on",
        "hgat:shared:16:on", "hgat:shared:32:on"]),
    "cones": dict(stem_only=True, runs=[
        *(f"hgat:shared:{k}:{c}" for c in ("on", "off") for k in (4, 8, 16, 32)),
        "hgat:stacked:4:off",
        *(f"{v}:shared:16:{c}" for c in ("on", "off")
          for v in ("drive-only", "justify-only", "gat-undirected"))]),
}
# The oversmoothing mitigation (input injection). Run with --runs into their own
# part files; listed here so that reports put them after the main runs.
MITIGATION = {
    "depth": [f"hgat:inject:{k}:on" for k in (4, 8, 16, 32)],
    "cones": [f"hgat:inject:{k}:{c}" for c in ("on", "off") for k in (16, 32)],
}
ARCHS = ("stacked", "shared", "inject")


def level_bin(level: np.ndarray) -> np.ndarray:
    return np.searchsorted(np.array(LEVEL_EDGES), level, side="right") - 1


def band_of(hops: np.ndarray) -> np.ndarray:
    """Band index per node, -1 where hops is inf (no label distance)."""
    out = np.full(hops.shape, -1, dtype=np.int64)
    for b, (lo, hi) in enumerate(BANDS):
        out[(hops >= lo) & (hops < hi)] = b
    return out


def to_device(obj, device):
    """Move every tensor in a (nested dict of) item(s) to device."""
    if torch.is_tensor(obj):
        return obj.to(device)
    if isinstance(obj, dict):
        return {k: to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_device(v, device) for v in obj]
    return obj


def _sync(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize(device)


def parse_run(spec: str) -> dict:
    variant, arch, k, cones = spec.split(":")
    if variant not in VARIANTS or arch not in ARCHS or cones not in ("on", "off"):
        raise SystemExit(f"bad run {spec!r}: want variant:{'|'.join(ARCHS)}:K:on|off")
    if VARIANTS[variant].get("edge_dim"):
        raise SystemExit(f"{variant}: edge features are not part of this probe")
    return dict(name=spec, variant=variant, arch=arch, k=int(k), cones=cones == "on")


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------


def no_cone_encoder() -> IndicatorFaultEncoder:
    """The Stage 2 fault encoder with the two cone columns left out."""
    return IndicatorFaultEncoder(include_cones=False)


def build_items(circuits, n_faults, flow, rng, build_dir, stem_only):
    """One item per (circuit, fault): x with and without the cone columns,
    the shared graph tensors, every label and every label's hop distance."""
    items = []
    for c in circuits:
        g = load(c, flow, build_dir)
        fwd, rev = levels(g)
        sc = np.log1p(np.stack(scoap(g), 1))
        faults = enumerate_faults(g, include_branches=not stem_only)
        for f in rng.sample(faults, min(n_faults, len(faults))):
            on = to_heterodata(g, f)
            off = to_heterodata(g, f, fault_encoder=no_cone_encoder())
            x, t, ei, _ = unpack_heterodata(on)
            x_off, _, ei_off, _ = unpack_heterodata(off)
            assert all(torch.equal(ei[r], ei_off[r]) for r in (DRIVE, JUSTIFY))
            ei[ANY] = torch.cat([ei[DRIVE], ei[JUSTIFY]], 1)
            ei[NONE] = ei[DRIVE][:, :0]
            cone, cone_hops = cone_labels(g, f)
            cone_band = band_of(cone_hops)
            cone_band[cone == SITE] = -1      # the site is marked in x; band the rest
            side_hops = side_input_hops(g, f)
            items.append(dict(
                circuit=c, fault=f.describe(g), x={True: x, False: x_off}, t=t, ei=ei,
                fwd=torch.from_numpy(level_bin(fwd)), rev=torch.from_numpy(level_bin(rev)),
                fwd_band=torch.from_numpy(band_of(fwd.astype(float))),
                rev_band=torch.from_numpy(band_of(rev.astype(float))),
                side=torch.from_numpy(side_inputs(g, f)),
                side_band=torch.from_numpy(band_of(side_hops)),
                cone=torch.from_numpy(cone), cone_band=torch.from_numpy(cone_band),
                scoap=torch.from_numpy(sc).float(),
            ))
    return items


# --------------------------------------------------------------------------
# Model, loss, metrics
# --------------------------------------------------------------------------


def make_model(run, in_dim, args):
    kw = dict(VARIANTS[run["variant"]])
    uniform = kw.pop("uniform", False)
    enc = HGATEncoder(in_dim, hidden=args.hidden, num_steps=run["k"],
                      shared_weights=run["arch"] != "stacked",
                      input_injection=run["arch"] == "inject", **kw)
    if uniform:
        for layer in enc.layers:
            for a in layer.a.values():
                a.data.zero_()
                a.requires_grad_(False)
    d = enc.output_dim
    heads = torch.nn.ModuleDict({
        "fwd": torch.nn.Linear(d, len(LEVEL_BINS)),
        "rev": torch.nn.Linear(d, len(LEVEL_BINS)),
        "side": torch.nn.Linear(d, len(SIDE_CLASSES)),
        "cone": torch.nn.Linear(d, len(CONE_CLASSES)),
        "scoap": torch.nn.Linear(d, 3),
    })
    return enc, heads


def run_model(enc, heads, it, cones, num_steps=None, return_hidden=False):
    out = enc.encode(it["x"][cones], it["t"], it["ei"], num_steps=num_steps,
                     return_hidden=return_hidden)
    h, hidden = out if return_hidden else (out, None)
    pred = {k: head(h) for k, head in heads.items()}
    return (pred, hidden) if return_hidden else pred


CLASS_TASKS = ("fwd", "rev", "side", "cone")


def losses(out, it, w, mu, sd):
    sc = it["scoap"]
    ok = torch.isfinite(sc)
    ls = {k: F.cross_entropy(out[k], it[k], weight=w[k]) for k in CLASS_TASKS}
    ls["scoap"] = F.mse_loss(out["scoap"][ok], ((sc - mu) / sd)[ok])
    return ls


def band_recall(t, p, band):
    """Exact-class recall per distance band, over nodes that have a band."""
    res = {}
    for b, name in enumerate(BAND_NAMES):
        m = band == b
        res[name] = float((p[m] == t[m]).float().mean()) if m.any() else None
    return res


def scores(cat, mu, sd):
    """Every metric from concatenated (true, predicted) tensors."""
    res = {}
    for k in ("fwd", "rev"):
        t, p = cat[k]
        res[k] = balanced_accuracy(t, p)
        res[f"{k}_bands"] = band_recall(t, p, cat[f"{k}_band"])
    t, p = cat["side"]
    res["side_balanced"] = balanced_accuracy(t, p)
    pos = t != NOT_SIDE
    res["side_recall"] = float((p[pos] == t[pos]).float().mean())
    res["side_false_pos"] = float((p[~pos] != NOT_SIDE).float().mean())
    res["side_bands"] = band_recall(t, p, cat["side_band"])
    t, p = cat["cone"]
    res["cone_balanced"] = balanced_accuracy(t, p)
    res["fo_recall"] = float((p[t == IN_FO] == IN_FO).float().mean())
    res["fi_recall"] = float((p[t == IN_FI] == IN_FI).float().mean())
    res["cone_bands"] = band_recall(t, p, cat["cone_band"])
    yt, yp = cat["scoap"]
    yp = yp * sd + mu
    for j, name in enumerate(("cc0", "cc1", "co")):
        ok = torch.isfinite(yt[:, j])
        a, b = yt[ok, j], yp[ok, j]
        res[f"r2_{name}"] = float(1 - ((a - b) ** 2).sum() / ((a - a.mean()) ** 2).sum())
    return res


@torch.no_grad()
def evaluate(enc, heads, items, cones, mu, sd, num_steps=None, per_circuit=False):
    enc.eval()
    buf, by_circuit, ms = {}, {}, {}
    for it in items:
        _sync(it["t"].device)
        t0 = time.perf_counter()
        out = run_model(enc, heads, it, cones, num_steps)
        _sync(it["t"].device)
        ms.setdefault(it["circuit"], []).append(1e3 * (time.perf_counter() - t0))
        rows = {k: (it[k], out[k].argmax(-1)) for k in CLASS_TASKS}
        rows["scoap"] = (it["scoap"], out["scoap"])
        for k in ("fwd", "rev", "side", "cone"):
            rows[f"{k}_band"] = it[f"{k}_band"]
        for dst in (buf, by_circuit.setdefault(it["circuit"], {})):
            for k, v in rows.items():
                dst.setdefault(k, []).append(v)
    enc.train()

    def cat(d):
        return {k: (tuple(torch.cat(x) for x in zip(*v)) if isinstance(v[0], tuple)
                    else torch.cat(v)) for k, v in d.items()}

    res = scores(cat(buf), mu, sd)
    res["eval_ms"] = {c: round(statistics.mean(v), 1) for c, v in ms.items()}
    if per_circuit:
        res["circuits"] = {}
        for c, d in by_circuit.items():
            s = scores(cat(d), mu, sd)
            res["circuits"][c] = {k: s[k] for k in ("fwd", "rev", "side_recall", "cone_balanced",
                                                    "fwd_bands", "rev_bands")}
    return res


@torch.no_grad()
def collapse(enc, heads, items, cones, num_steps=None):
    """Oversmoothing curves on the first test item of every test circuit."""
    enc.eval()
    out, seen = {}, set()
    for it in items:
        if it["circuit"] in seen:
            continue
        seen.add(it["circuit"])
        _, hidden = run_model(enc, heads, it, cones, num_steps, return_hidden=True)
        out[it["circuit"]] = diagnostics(hidden)
    enc.train()
    return out


def class_weights(items, key, n):
    counts = torch.bincount(torch.cat([it[key] for it in items]), minlength=n).float()
    w = (counts.sum() / counts.clamp(min=1)).sqrt()
    w[counts == 0] = 0.0
    return w / w[counts > 0].mean()


def train_run(run, seed, train_items, test_items, args, w, mu, sd):
    torch.manual_seed(seed)
    cones = run["cones"]
    enc, heads = make_model(run, train_items[0]["x"][cones].size(1), args)
    enc, heads = enc.to(args.device), heads.to(args.device)
    untrained = collapse(enc, heads, test_items, cones)
    params = [p for p in list(enc.parameters()) + list(heads.parameters()) if p.requires_grad]
    opt = torch.optim.Adam(params, lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
    rng = random.Random(seed)
    t0 = time.time()
    for step in range(args.steps):
        it = rng.choice(train_items)
        ls = losses(run_model(enc, heads, it, cones), it, w, mu, sd)
        loss = sum(ls.values())
        if not torch.isfinite(loss):
            raise SystemExit(f"{run['name']} seed {seed}: non-finite loss at step {step}")
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 5.0)
        opt.step()
        sched.step()
        if (step + 1) % args.log_every == 0:
            print(f"  {run['name']:24s} seed {seed} step {step + 1:5d} "
                  + " ".join(f"{k}={v.item():.3f}" for k, v in ls.items())
                  + f" ({time.time() - t0:.0f}s)", flush=True)
    _sync(args.device)
    train_s = time.time() - t0
    row = {
        "run": run["name"], **{k: run[k] for k in ("variant", "arch", "k", "cones")},
        "seed": seed, "device": str(args.device),
        "params_encoder": sum(p.numel() for p in enc.parameters()),
        "params": sum(p.numel() for p in params),
        "train_s": round(train_s, 1),
        "train_step_ms": round(1e3 * train_s / args.steps, 1),
        "train": evaluate(enc, heads, train_items, cones, mu, sd),
        "test": evaluate(enc, heads, test_items, cones, mu, sd, per_circuit=True),
        "collapse_untrained": untrained,
        "collapse": collapse(enc, heads, test_items, cones),
    }
    if run["arch"] != "stacked" and args.extend:
        k2 = 2 * run["k"]
        row["extended_k"] = k2
        row["test_extended"] = evaluate(enc, heads, test_items, cones, mu, sd,
                                        num_steps=k2, per_circuit=True)
        row["collapse_extended"] = collapse(enc, heads, test_items, cones, num_steps=k2)
    ck = args.ckpt / args.experiment
    ck.mkdir(parents=True, exist_ok=True)
    torch.save({"run": run, "seed": seed, "encoder": enc.state_dict(),
                "heads": heads.state_dict()},
               ck / f"{run['name'].replace(':', '_')}_s{seed}.pt")
    return row


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------


def _ms(xs, digits=3):
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    if not xs:
        return "-"
    m = statistics.mean(xs)
    return f"{m:.{digits}f}" + (f" ± {statistics.stdev(xs):.{digits}f}" if len(xs) > 1 else "")


def _group(rows):
    by = {}
    for r in rows:
        by.setdefault(r["run"], []).append(r)
    return by


def _final(r, key="collapse", metric="varying_fraction"):
    return statistics.mean(c[metric][-1] for c in r[key].values())


def markdown(rows, meta):
    by = _group(rows)
    L = [f"# Stage 3.5 probe, experiment `{meta['experiment']}`", "",
         f"Flow `{meta['flow']}`, hidden {meta['hidden']}, {meta['steps']} Adam steps "
         f"(lr {meta['lr']}, cosine). Train {', '.join(meta['train'])} "
         f"({meta['n_train']} circuit-fault items); test {', '.join(meta['test'])} "
         f"({meta['n_test']} items, never seen). Faults: "
         f"{'stem faults only' if meta['stem_only'] else 'stem and branch, the Stage 3 items'}. "
         "Mean ± std over seeds. Level and cone scores are balanced accuracy over the classes "
         "present; side recall is exact-class recall on true side inputs.", "",
         f"Level bins: {', '.join(LEVEL_BINS)}. Distance bands: {', '.join(BAND_NAMES)}.", "",
         "## Held-out circuits", "",
         "| run | params | train step ms | eval ms c6288 | input depth | output distance "
         "| side recall | side false + | cone bal. | FO recall | FI recall "
         "| R2 CC0 | R2 CC1 | R2 CO | varying fraction (final) | pairwise cos (final) |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, rs in by.items():
        te = [r["test"] for r in rs]
        L.append(
            f"| {name} | {rs[0]['params_encoder']:,} | {_ms([r['train_step_ms'] for r in rs], 1)} "
            f"| {_ms([t['eval_ms'].get('c6288') for t in te], 0)} "
            f"| {_ms([t['fwd'] for t in te])} | {_ms([t['rev'] for t in te])} "
            f"| {_ms([t['side_recall'] for t in te])} | {_ms([t['side_false_pos'] for t in te])} "
            f"| {_ms([t['cone_balanced'] for t in te])} | {_ms([t['fo_recall'] for t in te])} "
            f"| {_ms([t['fi_recall'] for t in te])} "
            f"| {_ms([t['r2_cc0'] for t in te])} | {_ms([t['r2_cc1'] for t in te])} "
            f"| {_ms([t['r2_co'] for t in te])} "
            f"| {_ms([_final(r) for r in rs])} | {_ms([_final(r, metric='cosine') for r in rs])} |")
    for task, title in (("fwd", "Input depth"), ("rev", "Output distance"),
                        ("side", "Side input (band = hops the requirement must travel)"),
                        ("cone", "Cone class (band = hops from the site)")):
        L += ["", f"## {title}: exact-class recall by distance band, held out", "",
              "| run | " + " | ".join(BAND_NAMES) + " |", "|---|" + "---|" * len(BAND_NAMES)]
        for name, rs in by.items():
            cells = [_ms([r["test"][f"{task}_bands"][b] for r in rs], 2) for b in BAND_NAMES]
            L.append(f"| {name} | " + " | ".join(cells) + " |")
    L += ["", "## Per held-out circuit: input depth / output distance balanced accuracy", "",
          "| run | " + " | ".join(meta["test"]) + " |", "|---|" + "---|" * len(meta["test"])]
    for name, rs in by.items():
        cells = [f"{_ms([r['test']['circuits'][c]['fwd'] for r in rs], 2)} / "
                 f"{_ms([r['test']['circuits'][c]['rev'] for r in rs], 2)}" for c in meta["test"]]
        L.append(f"| {name} | " + " | ".join(cells) + " |")
    L += ["", "## Oversmoothing, held out (mean over one graph per test circuit)", "",
          "varying fraction = share of embedding energy that differs between nodes (0 = all "
          "nodes identical). step cos = mean cos(H_k[i], H_{k-1}[i]) at the last step. "
          "eff. rank of H_K (64 columns).", "",
          "| run | untrained final varying fr. | trained: H_1 | H_K/2 | H_K | pairwise cos H_K "
          "| eff. rank H_K | step cos (last) |",
          "|---|---|---|---|---|---|---|---|"]
    for name, rs in by.items():
        k = rs[0]["k"]
        def at(r, s, key="collapse", m="varying_fraction"):
            return statistics.mean(c[m][s] for c in r[key].values())
        L.append(
            f"| {name} | {_ms([_final(r, 'collapse_untrained') for r in rs])} "
            f"| {_ms([at(r, 1) for r in rs])} | {_ms([at(r, k // 2) for r in rs])} "
            f"| {_ms([at(r, k) for r in rs])} | {_ms([at(r, k, m='cosine') for r in rs])} "
            f"| {_ms([at(r, k, m='effective_rank') for r in rs], 1)} "
            f"| {_ms([at(r, k - 1, m='step_cosine') for r in rs], 4)} |")
    ext = {n: rs for n, rs in by.items() if "test_extended" in rs[0]}
    if ext:
        L += ["", "## Shared encoders run for 2K steps with the trained weights, held out", "",
              "| run | 2K | input depth K -> 2K | output distance K -> 2K | side recall K -> 2K "
              "| cone bal. K -> 2K | varying fraction H_2K |",
              "|---|---|---|---|---|---|---|"]
        for name, rs in ext.items():
            def pair(key):
                return (f"{_ms([r['test'][key] for r in rs])} -> "
                        f"{_ms([r['test_extended'][key] for r in rs])}")
            L.append(f"| {name} | {rs[0]['extended_k']} | {pair('fwd')} | {pair('rev')} "
                     f"| {pair('side_recall')} | {pair('cone_balanced')} "
                     f"| {_ms([_final(r, 'collapse_extended') for r in rs])} |")
    L += ["", "## Training circuits (fit)", "",
          "| run | input depth | output distance | side recall | cone bal. | R2 CO |",
          "|---|---|---|---|---|---|"]
    for name, rs in by.items():
        tr = [r["train"] for r in rs]
        L.append(f"| {name} | {_ms([t['fwd'] for t in tr])} | {_ms([t['rev'] for t in tr])} "
                 f"| {_ms([t['side_recall'] for t in tr])} | {_ms([t['cone_balanced'] for t in tr])} "
                 f"| {_ms([t['r2_co'] for t in tr])} |")
    L += ["", "## Label counts on held-out nodes", "",
          f"Input depth bins: {meta['counts_test']['fwd']}", "",
          f"Output distance bins: {meta['counts_test']['rev']}", "",
          f"Side classes ({', '.join(SIDE_CLASSES)}): {meta['counts_test']['side']}", "",
          f"Cone classes ({', '.join(CONE_CLASSES)}): {meta['counts_test']['cone']}", "",
          "Cone nodes (site excluded) per hop band, by test circuit: "
          + "; ".join(f"{c} {v}" for c, v in meta["cone_bands_test"].items()), ""]
    return "\n".join(L) + "\n"


def sort_rows(rows, experiment):
    order = {s: i for i, s in
             enumerate(EXPERIMENTS[experiment]["runs"] + MITIGATION[experiment])}
    return sorted(rows, key=lambda x: (order.get(x["run"], len(order)), x["run"], x["seed"]))


def merge(parts, out, experiment):
    """Part files written by parallel processes -> one result. The settings
    (meta) must be identical, and a (run, seed) may appear only once."""
    meta, rows = None, []
    for p in parts:
        d = json.loads(p.read_text(encoding="utf-8"))
        if meta is not None and d["meta"] != meta:
            raise SystemExit(f"{p} was made with different settings")
        meta = d["meta"]
        rows += d["rows"]
    keys = [(r["run"], r["seed"]) for r in rows]
    if len(keys) != len(set(keys)):
        raise SystemExit("a (run, seed) appears in more than one part")
    rows = sort_rows(rows, experiment)
    out.with_suffix(".json").write_text(json.dumps({"meta": meta, "rows": rows}, indent=1),
                                        encoding="utf-8")
    out.with_suffix(".md").write_text(markdown(rows, meta), encoding="utf-8", newline="")
    print(f"{len(rows)} rows from {len(parts)} parts -> {out.with_suffix('.md')}")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", choices=sorted(EXPERIMENTS), default="depth")
    ap.add_argument("--runs", nargs="*", default=None,
                    help="variant:arch:K:cones specs; default: the experiment's list")
    ap.add_argument("--seeds", nargs="*", type=int, default=[0])
    ap.add_argument("--flow", default="techmap")
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--faults-train", type=int, default=24)
    ap.add_argument("--faults-test", type=int, default=12)
    ap.add_argument("--log-every", type=int, default=250)
    ap.add_argument("--no-extend", dest="extend", action="store_false",
                    help="skip the 2K-step evaluation of shared encoders")
    ap.add_argument("--threads", type=int, default=0, help="torch threads (0 = default)")
    ap.add_argument("--device", default="cpu",
                    help="cpu or cuda[:i]; results are not bit-identical across devices")
    ap.add_argument("--build", type=Path, default=ROOT / "build" / "iscas85")
    ap.add_argument("--ckpt", type=Path, default=ROOT / "build" / "ckpt")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--resume", action="store_true",
                    help="keep the (run, seed) rows already in --out and skip them")
    ap.add_argument("--merge", nargs="*", type=Path, default=None,
                    help="combine these part files (same settings) into --out and stop")
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    exp = EXPERIMENTS[args.experiment]
    runs = [parse_run(s) for s in (args.runs or exp["runs"])]
    args.out = args.out or ROOT / "results" / f"hgat_depth_{args.experiment}"
    if args.merge is not None:
        return merge(args.merge, args.out, args.experiment)
    args.build.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    rng = random.Random(1234)
    train_items = build_items(TRAIN, args.faults_train, args.flow, rng, args.build,
                              exp["stem_only"])
    test_items = build_items(TEST, args.faults_test, args.flow, rng, args.build,
                             exp["stem_only"])
    print(f"{len(train_items)} train items, {len(test_items)} test items "
          f"({time.time() - t0:.0f}s)", flush=True)

    w = {k: class_weights(train_items, k, n) for k, n in
         (("fwd", len(LEVEL_BINS)), ("rev", len(LEVEL_BINS)), ("side", len(SIDE_CLASSES)),
          ("cone", len(CONE_CLASSES)))}
    sc = torch.cat([it["scoap"] for it in train_items])
    mu = torch.stack([sc[torch.isfinite(sc[:, j]), j].mean() for j in range(3)])
    sd = torch.stack([sc[torch.isfinite(sc[:, j]), j].std() for j in range(3)])

    def counts(key, n):
        return torch.bincount(torch.cat([it[key] for it in test_items]), minlength=n).tolist()

    cone_bands = {}
    for c in TEST:
        b = torch.cat([it["cone_band"] for it in test_items if it["circuit"] == c])
        cone_bands[c] = torch.bincount(b[b >= 0], minlength=len(BANDS)).tolist()
    meta = dict(experiment=args.experiment, flow=args.flow, hidden=args.hidden,
                steps=args.steps, lr=args.lr, train=TRAIN, test=TEST,
                stem_only=exp["stem_only"], n_train=len(train_items), n_test=len(test_items),
                faults_test=[it["fault"] for it in test_items],
                counts_test={k: counts(k, n) for k, n in
                             (("fwd", len(LEVEL_BINS)), ("rev", len(LEVEL_BINS)),
                              ("side", len(SIDE_CLASSES)), ("cone", len(CONE_CLASSES)))},
                cone_bands_test=cone_bands)
    if args.device != "cpu":
        train_items, test_items = to_device(train_items, args.device), to_device(test_items, args.device)
        w, mu, sd = to_device(w, args.device), mu.to(args.device), sd.to(args.device)
    rows = []
    prev = args.out.with_suffix(".json")
    if args.resume and prev.exists():
        old = json.loads(prev.read_text(encoding="utf-8"))
        if old["meta"] != meta:
            raise SystemExit(f"--resume: {prev} was made with different settings")
        rows = old["rows"]
        print(f"resuming: {len(rows)} rows kept", flush=True)
    done = {(r["run"], r["seed"]) for r in rows}
    for seed in args.seeds:
        for run in runs:
            if (run["name"], seed) in done:
                continue
            r = train_run(run, seed, train_items, test_items, args, w, mu, sd)
            rows = sort_rows(rows + [r], args.experiment)
            te = r["test"]
            print(f"{run['name']:24s} seed {seed} TEST in={te['fwd']:.3f} out={te['rev']:.3f} "
                  f"side={te['side_recall']:.3f} cone={te['cone_balanced']:.3f} "
                  f"co={te['r2_co']:.3f} varfrac={_final(r):.3f} ({r['train_s']:.0f}s)",
                  flush=True)
            prev.write_text(json.dumps({"meta": meta, "rows": rows}, indent=1), encoding="utf-8")
            args.out.with_suffix(".md").write_text(markdown(rows, meta), encoding="utf-8",
                                                  newline="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
