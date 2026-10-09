"""Re-score the preserved Stage 4 checkpoints with the Stage 4.5 evaluation.

    python scripts/stage45_reeval.py --runs hgat_full_s0 hgat_care_s0 --device cuda:0

Stage 4's baselines (A: independent head + full loss, B: + care loss) are not
retrained here. Their best-on-validation checkpoints (results/stage4/ckpt/,
untouched) are loaded and scored by `stage45_train.evaluate`, the same function
every Stage 4.5 model goes through, so every row of the Stage 4.5 tables comes
from one evaluation procedure. The Stage 4 dataset is rebuilt by the unchanged
`stage4_build.py`; the script asserts the split sizes equal Stage 4's.

Writes results/stage45/stage4_<run>.json in the stage45_train result format.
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

from src.vector_policy import VectorPolicy, stage35_encoder  # noqa: E402
from stage45_train import (OUT, RELATIONS, evaluate, latency, predict, prand_table,  # noqa: E402
                           score_rows, summarise)
from stage4_train import DATA, eval_sets, load_data  # noqa: E402

STAGE4_SIZES = {"train": 7838, "val": 973, "test_fault": 984, "test-circuit:c2670": 490,
                "test-circuit:c3540": 480, "test-circuit:c5315": 498,
                "test-circuit:c7552": 492, "test-circuit:c6288": 499}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=[f"hgat_{l}_s{s}" for l in ("full", "care")
                                                  for s in range(3)])
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    torch.set_num_threads(1)
    from stage4_build import HELDOUT_CIRCUITS
    heldout = [c for c in HELDOUT_CIRCUITS if (DATA / f"{c}.pt").exists()]
    circuits, train, val, test, heldout_sets, _ = load_data(heldout)
    sets = eval_sets(test, heldout_sets)
    sizes = dict(train=len(train), val=len(val), test_fault=len(test),
                 **{f"test-circuit:{k}": len(v) for k, v in heldout_sets.items()})
    assert sizes == STAGE4_SIZES, f"rebuilt data differs from Stage 4: {sizes}"
    dev = torch.device(a.device)
    cdev = {c: ct.to(dev) for c, ct in circuits.items()}
    in_dim = circuits["c17"].x_struct.size(1) + train[0].fault_x.size(1)
    prand = prand_table(circuits, {**sets, "val": val})
    for run in a.runs:
        ck = torch.load(ROOT / "results" / "stage4" / "ckpt" / f"{run}.pt", map_location=dev,
                        weights_only=False)
        assert ck["args"]["variant"] == "hgat", "only the hgat Stage 4 runs are re-scored"
        model = VectorPolicy(stage35_encoder(in_dim, RELATIONS)).to(dev)
        model.load_state_dict(ck["state"])
        _, results = evaluate(model, sets, cdev, dev, circuits, prand, None)
        tr = random.Random(0).sample(train, min(1000, len(train)))
        tp, tf, tc = predict(model, tr, cdev, dev)
        results["train(sample)"] = dict(loss_full=tf, loss_care=tc,
                                        **summarise(score_rows(tr, tp, circuits, prand)))
        vp, vf, vc = predict(model, val, cdev, dev)
        results["val"] = dict(loss_full=vf, loss_care=vc, **summarise(score_rows(val, vp, circuits, prand)))
        old = json.loads((ROOT / "results" / "stage4" / f"{run}.json").read_text())
        by_c = {}
        for e in test + [e for s in heldout_sets.values() for e in s]:
            by_c.setdefault(e.circuit, []).append(e)
        a4 = ck["args"]
        res = dict(run=f"stage4_{run}", source=f"results/stage4/ckpt/{run}.pt",
                   args=dict(head="independent", loss=a4["loss"], steps=a4["steps"], seed=a4["seed"],
                             batch=a4["batch"], lr=a4["lr"], surrogate=0.0),
                   sizes=sizes, history=old["history"], train_minutes=old["train_minutes"],
                   ms_per_step=60000 * old["train_minutes"] / a4["steps"], results=results,
                   latency_shared_device=latency(model, by_c, cdev, dev),
                   params=sum(p.numel() for p in model.parameters()),
                   head_params=sum(p.numel() for p in model.head.parameters()))
        # the re-scored detection must equal Stage 4's own number for the same weights
        d_old = old["results"]["test-fault"]["detection"]
        d_new = results["test-fault"]["detection"]
        res["stage4_test_fault_detection"] = d_old
        print(run, "test-fault detection: stage4", d_old, "re-scored", d_new, flush=True)
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / f"stage4_{run}.json").write_text(json.dumps(res, indent=1))
    print("REEVAL_DONE", flush=True)


if __name__ == "__main__":
    main()
