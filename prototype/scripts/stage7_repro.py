"""Stage 7 section 1: freeze and reproduce every baseline before any Stage 7 experiment.

    python scripts/stage7_repro.py

1. Stage 6.5's reproduction (scripts/stage65_repro.py: F, C, CA at 5,000 steps,
   seeds 0-2, every per-fault detection bit against Stage 6's stored bits),
   re-run on this box with its output redirected to results/stage7/ (no Stage
   6.5 file is written).
2. The Stage 6.5 learning-curve checkpoints that Stage 7 compares (CA trained
   10,000 steps: the snapshots at 2,500 / 5,000 / 7,500 steps, best-so-far and
   raw weights, and the final validation-selected model), re-scored with the
   same evaluator and compared bit for bit with results/stage6_5/curve_s<s>.json.
3. A manifest of every checkpoint Stage 7 reads: md5, seed, steps, run tag,
   encoder, head, best step, training flow. Checkpoints are only ever read.

Writes results/stage7/repro.json (part 1) and results/stage7/repro_curve.json
(parts 2-3).
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

OUT = ROOT / "results" / "stage7"
RUN10 = "results/stage6_5/ckpt/independent_care_sur0.1_1c_10000_s{s}_enc-topo_data-syn{x}.pt"
CA5 = "results/stage6/ckpt/independent_care_sur0.1_1c_5000_s{s}_enc-topo_data-syn.pt"
POINTS = [("10k@2500", "_at2500"), ("10k@5000", "_at5000"), ("10k@7500", "_at7500"),
          ("10k@10000", "")]


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def manifest():
    rows = {}
    for d in ("results/stage45/ckpt", "results/stage5/ckpt", "results/stage6/ckpt",
              "results/stage6_5/ckpt"):
        for p in sorted((ROOT / d).glob("*.pt")):
            ck = torch.load(p, map_location="cpu", weights_only=False)
            a = ck.get("args", {})
            tag = a.get("tag", "") or ""
            rows[f"{d}/{p.name}"] = dict(
                md5=md5(p), seed=a.get("seed"), steps=a.get("steps"), tag=tag,
                head=a.get("head"), loss=a.get("loss"), surrogate=a.get("surrogate"),
                best_step=ck.get("best_step"), snapshot_step=ck.get("step"),
                has_current="current" in ck,
                flow=tag.split("_flow-")[1] if "_flow-" in tag else "techmap",
                bytes=p.stat().st_size)
    return rows


def curve_check(sets, circuits, cdev, dev, in_dim, prand):
    import stage45_train as s45
    import stage6_train as s6
    out = {}
    main_sets = {k: v for k, v in sets.items() if k == "test-fault" or k.startswith("test-circuit:")}
    for s in range(3):
        stored = json.loads((ROOT / "results" / "stage6_5" / f"curve_s{s}.json").read_text())["points"]
        pts = [(lb, ROOT / RUN10.format(s=s, x=x)) for lb, x in POINTS] + [("5k", ROOT / CA5.format(s=s))]
        for label, path in pts:
            blob = torch.load(path, map_location="cpu", weights_only=False)
            for which in ("best", "current"):
                state = blob["state"] if which == "best" else blob.get("current")
                if state is None:
                    continue
                pol = s6.make_policy("topo", "independent", in_dim, s)
                pol.load_state_dict(state, strict=True)
                pol = pol.to(dev).eval()
                key = f"{label}/{which}"
                ref = stored[key]["results"]
                row = dict(ckpt=str(path.relative_to(ROOT)), md5=md5(path), sets={})
                for name, items in list(main_sets.items()) + [("val", sets["val"])]:
                    probs, _, _ = s45.predict(pol, items, cdev, dev)
                    bits = "".join("1" if s45.detected_by(circuits[e.circuit], e.fault,
                                                          (p >= 0.5).long().tolist()) else "0"
                                   for e, p in zip(items, probs))
                    rb = ref.get(name, {}).get("det_bits")
                    row["sets"][name] = dict(n=len(bits), detection=bits.count("1") / max(1, len(bits)),
                                             mismatches=None if rb is None else
                                             sum(x != y for x, y in zip(bits, rb)))
                held = [row["sets"][f"test-circuit:{c}"] for c in s45.SIMILAR + s45.LARGER]
                row["held_out_micro"] = (sum(r["detection"] * r["n"] for r in held)
                                         / sum(r["n"] for r in held))
                row["stored_held_out_micro"] = ref["held-out (all)"]["detection"]
                out[f"s{s}/{key}"] = row
                print(s, key, f"held-out {row['held_out_micro']:.4f} stored "
                      f"{row['stored_held_out_micro']:.4f}",
                      {k: v["mismatches"] for k, v in row["sets"].items()}, flush=True)
    return out


def main():
    import stage65_repro
    import stage45_train as s45
    from stage65_data import FLOW_ROOT, load_eval_sets
    OUT.mkdir(parents=True, exist_ok=True)
    rep = dict(manifest=manifest())
    print(len(rep["manifest"]), "checkpoints in the manifest", flush=True)
    stage65_repro.OUT = OUT                       # part 1 -> results/stage7/repro.json
    stage65_repro.main()
    circuits, train, sets = load_eval_sets("techmap", with_val=True)
    s45.BUILD = FLOW_ROOT / "techmap"
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    cdev = {c: ct.to(dev) for c, ct in circuits.items()}
    in_dim = circuits["c17"].x_struct.size(1) + train[0].fault_x.size(1)
    prand = s45.prand_table(circuits, {k: v for k, v in sets.items() if not k.startswith("synval")})
    rep["curve"] = curve_check(sets, circuits, cdev, dev, in_dim, prand)
    rep["versions"] = stage65_repro.versions()
    bad = {k: {s: v["mismatches"] for s, v in r["sets"].items() if v["mismatches"]}
           for k, r in rep["curve"].items()}
    rep["curve_mismatch_total"] = sum(sum(v.values()) for v in bad.values())
    (OUT / "repro_curve.json").write_text(json.dumps(rep, indent=1))
    print("curve mismatches", rep["curve_mismatch_total"], {k: v for k, v in bad.items() if v})
    print("STAGE7_REPRO_DONE", flush=True)


if __name__ == "__main__":
    main()
