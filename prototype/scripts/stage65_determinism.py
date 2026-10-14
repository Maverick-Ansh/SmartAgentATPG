"""Stage 6.5: is checkpoint scoring deterministic run to run?

    python scripts/stage65_determinism.py --run CA_s0=results/stage6/ckpt/...s0_enc-topo_data-syn.pt --reps 5

stage65_repro found that one of nine checkpoints (CA seed 0) gave a different
deterministic-vector detection on a second fresh load on the GPU, while the
first load matched Stage 6's stored per-fault bits exactly. This scores the
checkpoint `--reps` times on the GPU and twice on the CPU over every Stage 6
evaluation set and reports, per set, how many faults change detection, how
many output bits change, and the largest |p - p_ref| on the probabilities, so
the size of the effect is measured rather than assumed. GPU scatter-adds use
atomics, whose summation order is not fixed; a PI probability within float
rounding of 0.5 can then threshold either way.

Writes results/stage6_5/determinism.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from stage65_data import OUT, load_eval_sets  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", nargs="+", required=True)
    ap.add_argument("--reps", type=int, default=5)
    a = ap.parse_args()
    torch.set_num_threads(1)
    import stage45_train as s45
    from stage6_train import load_policy
    circuits, train, sets = load_eval_sets("techmap", with_val=True)
    in_dim = circuits["c17"].x_struct.size(1) + train[0].fault_x.size(1)
    out = {}
    for spec in a.run:
        name, ck = spec.split("=", 1)
        res = {}
        for devname, reps in (("cuda:0", a.reps), ("cpu", 2)):
            if devname.startswith("cuda") and not torch.cuda.is_available():
                continue
            dev = torch.device(devname)
            cdev = {c: ct.to(dev) for c, ct in circuits.items()}
            runs = []
            for _ in range(reps):
                pol = load_policy(ROOT / ck, in_dim, dev)
                runs.append({k: torch.cat(s45.predict(pol, v, cdev, dev)[0]) for k, v in sets.items()})
            res[devname] = runs
        ref = res["cuda:0"][0] if "cuda:0" in res else res["cpu"][0]
        rep = {}
        for devname, runs in res.items():
            for i, r in enumerate(runs):
                for k, items in sets.items():
                    p, q = r[k], ref[k]
                    bits = int(((p >= 0.5) != (q >= 0.5)).sum())
                    counts = [len(e.care) for e in items]
                    det_r = det_ref = 0
                    changed = 0
                    off = 0
                    for e, n in zip(items, counts):
                        vp = (p[off:off + n] >= 0.5).long().tolist()
                        vq = (q[off:off + n] >= 0.5).long().tolist()
                        if vp != vq:
                            a_ = s45.detected_by(circuits[e.circuit], e.fault, vp)
                            b_ = s45.detected_by(circuits[e.circuit], e.fault, vq)
                            changed += int(a_ != b_)
                        off += n
                    rep.setdefault(f"{devname}#{i}", {})[k] = dict(
                        bits_changed=bits, det_changed=changed, max_abs_dp=float((p - q).abs().max()))
        out[name] = dict(ckpt=ck, reference="cuda:0#0", runs=rep,
                         total={r: dict(bits=sum(v["bits_changed"] for v in d.values()),
                                        det=sum(v["det_changed"] for v in d.values()),
                                        max_dp=max(v["max_abs_dp"] for v in d.values()))
                                for r, d in rep.items()})
        print(name, json.dumps(out[name]["total"]), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "determinism.json").write_text(json.dumps(out, indent=1))
    print("DETERMINISM_DONE", flush=True)


if __name__ == "__main__":
    main()
