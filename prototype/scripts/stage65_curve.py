"""Stage 6.5, Experiment A: score every learning-curve checkpoint with ONE protocol.

    python scripts/stage65_curve.py --seed 0

For CA trained 10,000 steps (cosine schedule over 10,000), the snapshots at
2,500 / 5,000 / 7,500 steps and the final checkpoint, plus Stage 6's CA at its
own 5,000-step budget (cosine over 5,000) with the same seed:

  best     the best-on-validation weights up to that step (the selection
           protocol: what training to that step would have shipped)
  current  the raw weights at that step (diagnostic; not saved at 10,000)

Each is scored by Stage 4.5's evaluator (`stage45_train.evaluate`: threshold
0.5, `simulate.detects`, per-fault det_bits) on test-fault and the five held-out
circuits, plus the full validation set, the generated validation circuits and
the same fixed 1,000-example training sample the trainer uses. Detection is the
metric; exact match / cube match / care-bit accuracy / losses are reported to
tell genuine detection gains from better imitation of PODEM's targets.

Writes results/stage6_5/curve_s<seed>.json.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from stage65_data import FLOW_ROOT, OUT, load_eval_sets  # noqa: E402

RUN10 = "independent_care_sur0.1_1c_10000_s{s}_enc-topo_data-syn"
CA5 = "results/stage6/ckpt/independent_care_sur0.1_1c_5000_s{s}_enc-topo_data-syn.pt"
STEPS = (2500, 5000, 7500)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    torch.set_num_threads(1)
    import stage45_train as s45
    import stage6_train as s6
    circuits, train, sets = load_eval_sets("techmap", with_val=True)
    s45.BUILD = FLOW_ROOT / "techmap"
    dev = torch.device(a.device)
    cdev = {c: ct.to(dev) for c, ct in circuits.items()}
    in_dim = circuits["c17"].x_struct.size(1) + train[0].fault_x.size(1)
    main_sets = {k: v for k, v in sets.items() if k == "test-fault" or k.startswith("test-circuit:")}
    side = {k: v for k, v in sets.items() if k not in main_sets}
    side["train(sample)"] = random.Random(0).sample(train, min(1000, len(train)))
    prand = s45.prand_table(circuits, {**main_sets, "val": sets["val"]})
    ck = FLOW_ROOT / "techmap" / "ckpt"
    run = RUN10.format(s=a.seed)
    points = [(f"10k@{st}", ck / f"{run}_at{st}.pt", st) for st in STEPS]
    points += [("10k@10000", ck / f"{run}.pt", 10000), ("5k", ROOT / CA5.format(s=a.seed), 5000)]
    out = dict(seed=a.seed, run=run, points={})
    for label, path, step in points:
        blob = torch.load(path, map_location="cpu", weights_only=False)
        for which in ("best", "current"):
            state = blob["state"] if which == "best" else blob.get("current")
            if state is None:
                continue
            pol = s6.make_policy("topo", "independent", in_dim, a.seed)
            pol.load_state_dict(state, strict=True)
            pol = pol.to(dev).eval()
            _, res = s45.evaluate(pol, main_sets, cdev, dev, circuits, prand, None)
            for name, items in side.items():
                probs, full, care = s45.predict(pol, items, cdev, dev)
                rows = s45.score_rows(items, probs, circuits, prand if name == "val" else None)
                res[name] = dict(loss_full=full, loss_care=care, **s45.summarise(rows),
                                 per_circuit={c: s45.summarise([r for r in rows if r["circuit"] == c])
                                              for c in sorted({r["circuit"] for r in rows})},
                                 det_bits="".join("1" if r["det"] else "0" for r in rows))
            out["points"][f"{label}/{which}"] = dict(step=step, best_step=blob.get("best_step"),
                                                     which=which, results=res)
            h = res["held-out (all)"]
            print(label, which, "best_step", blob.get("best_step"),
                  f"held-out {h['detection']:.3f} familiar {res['test-fault']['detection']:.3f}",
                  f"val {res['val']['detection']:.3f} train {res['train(sample)']['detection']:.3f}",
                  f"cube {res['test-fault']['cube']:.3f} care_acc {res['test-fault']['care_acc']:.3f}",
                  flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"curve_s{a.seed}.json").write_text(json.dumps(out))
    print("CURVE_DONE", a.seed, flush=True)


if __name__ == "__main__":
    main()
