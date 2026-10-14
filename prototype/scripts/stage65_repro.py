"""Stage 6.5 section 1: freeze and reproduce the baselines before any experiment.

    python scripts/stage65_repro.py

For CA (the Stage 6 baseline), C (topological encoder only) and F (Stage 4.5's
model), seeds 0-2:
  * md5 of every checkpoint (none is ever written by Stage 6.5);
  * the checkpoint loads strictly and is scored again with the Stage 6
    evaluator (threshold 0.5, `simulate.detects`) on every fixed set; the
    per-fault det_bits are compared with the ones stored in Stage 6's
    failures_<model>.json and in the run JSON (Stage 4.5 / 6 trainer output);
  * the reported numbers (held-out micro / macro, familiar, hard) are recomputed
    from the re-scored bits;
  * the same model is scored twice (fresh load) to check run-to-run determinism.
Data isolation: train / val / test-fault keys and sites pairwise disjoint, no
held-out or generated-validation circuit in any training set (orig and syn),
checkpoint selection only ever saw `val` (the run args record it).
Versions: Yosys, torch, PyG, Python, GPU, git commit.

Writes results/stage6_5/repro.json.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from stage65_data import OUT, load_eval_sets  # noqa: E402

F = "results/stage45/ckpt/independent_care_sur0.1_1c_5000_s{s}.pt"
C = "results/stage6/ckpt/independent_care_sur0.1_1c_5000_s{s}_enc-topo_data-orig.pt"
CA = "results/stage6/ckpt/independent_care_sur0.1_1c_5000_s{s}_enc-topo_data-syn.pt"
MODELS = {f"{m}_s{s}": (p.format(s=s), m) for m, p in (("F", F), ("C", C), ("CA", CA))
          for s in range(3)}
HELD = ["c2670", "c3540", "c5315", "c7552", "c6288"]
# Stage 6 report, section 8 (mean over 3 seeds, %), for the recomputation check
REPORTED = {"F": dict(micro=27.2, familiar=60.9), "C": dict(micro=30.3, familiar=68.8),
            "CA": dict(micro=37.9, familiar=62.8, held_hard=7.0)}


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def run_json(ckpt: str) -> Path:
    name = Path(ckpt).stem
    stage = "stage45" if "stage45" in ckpt else "stage6"
    return ROOT / "results" / stage / f"{name}.json"


def versions():
    import torch_geometric
    from src.yosys_parser import yosys_version
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    return dict(yosys=yosys_version(), torch=torch.__version__, pyg=torch_geometric.__version__,
                python=platform.python_version(), numpy=np.__version__,
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                git=git.stdout.strip())


def isolation():
    import stage6_train as s6
    from stage4_build import HELDOUT_CIRCUITS
    from src.synth_circuits import VALIDATION
    out = {}
    for data in ("orig", "syn"):
        circuits, train, val, test, held, _ = s6.patched_load_data(data)(list(HELDOUT_CIRCUITS))
        k = [{e.key for e in s} for s in (train, val, test)]
        st = [{e.site for e in s} for s in (train, val, test)]
        tc = {e.circuit for e in train}
        out[data] = dict(
            sizes=dict(train=len(train), val=len(val), test=len(test),
                       **{c: len(v) for c, v in held.items()}),
            key_overlaps=[len(k[0] & k[1]), len(k[0] & k[2]), len(k[1] & k[2])],
            site_overlaps=[len(st[0] & st[1]), len(st[0] & st[2]), len(st[1] & st[2])],
            heldout_in_train=sorted(tc & set(HELDOUT_CIRCUITS)),
            synval_in_train=sorted(tc & set(VALIDATION)),
            train_circuits=len(tc))
    return out


def main():
    import stage45_train as s45
    from stage6_train import load_policy
    OUT.mkdir(parents=True, exist_ok=True)
    res = dict(versions=versions(), isolation=isolation(), models={})
    print(json.dumps(res["versions"]), flush=True)
    print(json.dumps(res["isolation"]), flush=True)
    circuits, train, sets = load_eval_sets("techmap", with_val=True)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    cdev = {c: ct.to(dev) for c, ct in circuits.items()}
    in_dim = circuits["c17"].x_struct.size(1) + train[0].fault_x.size(1)
    prand = s45.prand_table(circuits, {k: v for k, v in sets.items() if not k.startswith("synval")})
    for name, (ck, kind) in MODELS.items():
        path = ROOT / ck
        ckd = torch.load(path, map_location="cpu", weights_only=False)
        m = dict(ckpt=ck, md5=md5(path), best_step=ckd.get("best_step"),
                 selection=dict(val_det=ckd["args"].get("val_det"),
                                eval_every=ckd["args"].get("eval_every"),
                                steps=ckd["args"].get("steps")), sets={})
        bits = {}
        for rep in (0, 1):
            pol = load_policy(path, in_dim, dev)
            for sname, items in sets.items():
                probs, _, _ = s45.predict(pol, items, cdev, dev)
                b = "".join("1" if s45.detected_by(circuits[e.circuit], e.fault,
                                                   (p >= 0.5).long().tolist()) else "0"
                            for e, p in zip(items, probs))
                bits.setdefault(sname, []).append(b)
        stored_f = json.loads((OUT.parent / "stage6" / f"failures_{name}.json").read_text())["sets"]
        stored_r = json.loads(run_json(ck).read_text())["results"]
        for sname, (b0, b1) in bits.items():
            sf = stored_f.get(sname, {}).get("det_bits")
            sr = stored_r.get(sname, {}).get("det_bits")
            m["sets"][sname] = dict(
                n=len(b0), detection=b0.count("1") / max(1, len(b0)),
                repeat_identical=b0 == b1,
                vs_stage6_failures=None if sf is None else sum(x != y for x, y in zip(b0, sf)),
                vs_run_json=None if sr is None else sum(x != y for x, y in zip(b0, sr)))
        held = "".join(bits[f"test-circuit:{c}"][0] for c in HELD)
        hk = [e.key for c in HELD for e in sets[f"test-circuit:{c}"]]
        hard = [i for i, k in enumerate(hk) if prand[k] < s45.HARD]
        m["summary"] = dict(
            micro=100 * held.count("1") / len(held),
            macro=100 * float(np.mean([m["sets"][f"test-circuit:{c}"]["detection"] for c in HELD])),
            familiar=100 * m["sets"]["test-fault"]["detection"],
            held_hard=100 * float(np.mean([held[i] == "1" for i in hard])), held_hard_n=len(hard))
        res["models"][name] = m
        print(name, m["md5"], json.dumps(m["summary"]),
              {k: (v["vs_stage6_failures"], v["vs_run_json"], v["repeat_identical"])
               for k, v in m["sets"].items()}, flush=True)
    for kind, rep in REPORTED.items():
        got = {k: float(np.mean([res["models"][f"{kind}_s{s}"]["summary"][k] for s in range(3)]))
               for k in rep}
        res.setdefault("reported_vs_recomputed", {})[kind] = dict(reported=rep, recomputed=got)
    (OUT / "repro.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res["reported_vs_recomputed"]), flush=True)
    print("REPRO_DONE", flush=True)


if __name__ == "__main__":
    main()
