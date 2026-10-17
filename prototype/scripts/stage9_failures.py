"""Stage 9, Task 3: activation vs propagation, every held-out circuit, techmap and gates flows.

    python scripts/stage9_failures.py --ids ID [ID ...]      # after results/stage9/selection.json

Stage 8's exact per-lane diagnosis (`stage8_failures.analyse`, unchanged) on every sampled
held-out fault of c2670, c3540, c5315, c7552 and c6288, in the techmap test sets and in the
gates flow's own held-out sets (Stage 7's `gates:test-circuit:<c>`). For each miss, exactly one of

  not activated   the good value on the faulted line equals the stuck value
  not propagated  activated, but the error reaches no primary output

(there is no third class: exact simulation decides every miss), cross-cut by

  1-flip   some single-input change of the vector detects the fault (every input tried)
  2-flip   some two-input change detects it: exhaustive (every pair) on c6288 (32 inputs) in
           both flows; elsewhere on a fixed sample of at most SAMPLE2 misses per circuit that
           no single flip fixes (random.Random(0) over the sorted miss indices)

Runs only after the Stage 9 selection is frozen and feeds no choice. Writes
results/stage9/failures/<id>.json.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import stage7_eval as e7  # noqa: E402
import stage8_failures as f8  # noqa: E402
import stage9_eval as ev9  # noqa: E402

CIRCS = ("c2670", "c3540", "c5315", "c7552", "c6288")
SAMPLE2 = 20


def two_flip_sample(g, order, items, vecs, out, seed=0):
    """2-flip on a fixed sample of the misses no single flip fixes."""
    miss = [i for i in range(len(items)) if out["det"][i] == "0" and out["one_flip"][i] == "0"]
    pick = sorted(random.Random(seed).sample(miss, min(SAMPLE2, len(miss))))
    two = f8.flips_detect(g, order, [items[i].fault for i in pick], [vecs[i] for i in pick], 2)
    return dict(idx=pick, two_flip="".join("1" if x else "0" for x in two))


def analyse(pol, items, ct, cdev, dev, exhaustive_two: bool):
    import stage45_train as s45
    out = f8.analyse(pol, items, ct, cdev, dev, two_flip=exhaustive_two)
    if not exhaustive_two:
        probs, _, _ = s45.predict(pol, items, cdev, dev)
        vecs = [(p >= 0.5).long().tolist() for p in probs]
        g = ct.graph
        _, _, order = f8.levels_and_po_dist(g)
        out["two_flip_sample"] = two_flip_sample(g, order, items, vecs, out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", nargs="+", required=True)
    ap.add_argument("--flows", nargs="+", default=["techmap", "gates"])
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    if not ev9.SELECTION.exists():
        raise SystemExit("results/stage9/selection.json does not exist: diagnosis runs after selection")
    torch.set_num_threads(1)
    cands = ev9.candidates()
    circuits, train, tsets = e7.test_sets()
    sets = {("techmap", c): tsets[f"test-circuit:{c}"] for c in CIRCS}
    if "gates" in a.flows:
        fc, _, fsets = e7.flow_sets()
        circuits.update(fc)
        sets.update({("gates", c): fsets[f"gates:test-circuit:{c}"] for c in CIRCS})
    sets = {k: v for k, v in sets.items() if k[0] in a.flows}
    dev = torch.device(a.device)
    cdev = {c: ct.to(dev) for c, ct in circuits.items()}
    in_dim = circuits["c17"].x_struct.size(1) + train[0].fault_x.size(1)
    outdir = ev9.OUT / "failures"
    outdir.mkdir(parents=True, exist_ok=True)
    for cid in a.ids:
        p = outdir / f"{cid.replace('/', '__')}.json"
        if p.exists():
            continue
        t0 = time.time()
        pol = e7.load_any_policy(cands[cid], in_dim, dev)
        rec = dict(id=cid, spec=cands[cid], md5=e7.md5(ROOT / cands[cid]["path"]),
                   sample2=SAMPLE2, sets={})
        for (flow, c), items in sets.items():
            ckey = items[0].circuit
            rec["sets"][f"{flow}:{c}"] = analyse(pol, items, circuits[ckey], cdev, dev,
                                                 exhaustive_two=(c == "c6288"))
            print(cid, flow, c, round(time.time() - t0), "s", flush=True)
        rec["seconds"] = round(time.time() - t0, 1)
        p.write_text(json.dumps(rec))
        print(cid, rec["seconds"], "s", {k: round(v["det"].count("1") / len(v["det"]), 3)
                                         for k, v in rec["sets"].items()}, flush=True)
    print("FAIL9_DONE", flush=True)


if __name__ == "__main__":
    main()
