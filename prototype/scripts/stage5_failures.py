"""Stage 5 near-miss analysis: does PPO convert F's near misses, or just move them?

    python scripts/stage5_failures.py --seed 0 --ppo ppo_kl0.1         --ckpt results/stage5/ckpt/ppo_critic_400_s0_kl0.1_bestdet.pt

For model F (seed s) and the PPO model selected on validation (seed s, the
deterministic `bestdet` checkpoint), the deterministic vector of every
evaluated fault. Every class below is decided by EXACT simulation:

  symptom     not excited / excited but not propagated (good value at the site)
  distance    the fewest PI flips that turn the vector into a detecting one:
              1 (some single flip detects, bit-parallel over all PIs),
              2 (no single flip, some pair of flips detects: all pairs tested),
              >=3 (no pair either; an upper bound is the number of PODEM care
              bits the vector gets wrong, since copying them is verified to
              detect)
  repair      Stage 4.5's classes (one care-PI flip / one don't-care-PI flip /
              several care PIs), from `stage45_failures.classify`

and per fault the transition F -> PPO (both detect, only F, only PPO, neither),
split by F's distance: a near miss (distance 1) that PPO detects is a converted
near miss. The single-sample detection probabilities of both models (from
eval_*.json, if present) show whether the sampled policy moved on that fault.

Writes results/stage5/failures_<ppo>_s<seed>.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src.podem import pi_order  # noqa: E402
from src.simulate import simulate_words  # noqa: E402
from src.vector_data import detected_by  # noqa: E402
from stage45_failures import classify  # noqa: E402
from stage45_train import make_policy, predict  # noqa: E402
from stage4_train import eval_sets, load_data  # noqa: E402
from stage5_ppo import F_DIR, F_RUN, OUT  # noqa: E402


def flip_distance(g, fault, vector, pairs=True, chunk=40000):
    """Exact smallest number of PI flips (1 or 2) that makes `vector` detect,
    3 meaning '>= 3'. Single flips and all pairs are each tested in bit-parallel
    passes (column k = one flip set). With pairs=False, '2+' when no single
    flip detects."""
    order = pi_order(g)
    n = len(order)
    topo = g.topo_order()
    names = [g.nodes[p].name for p in order]

    def detects_any(flip_sets):
        width = len(flip_sets)
        member = np.zeros((n, width), dtype=bool)
        for k, fs in enumerate(flip_sets):
            member[list(fs), k] = True
        full = (1 << width) - 1
        words = {}
        for i in range(n):
            mask = int.from_bytes(np.packbits(member[i], bitorder="little").tobytes(), "little")
            words[names[i]] = (full if vector[i] else 0) ^ mask
        good = simulate_words(g, words, width, order=topo)
        bad = simulate_words(g, words, width, fault=fault, order=topo)
        diff = 0
        for o in g.pos:
            diff |= good[o] ^ bad[o]
        return diff

    if detects_any([(i,) for i in range(n)]):
        return 1
    if not pairs:
        return "2+"
    all_pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    for s in range(0, len(all_pairs), chunk):
        if detects_any(all_pairs[s:s + chunk]):
            return 2
    return 3


def counts_of(name, set_name):
    p = OUT / f"eval_{name}.json"
    if not p.exists():
        return None
    ev = json.loads(p.read_text())
    return [c / ev["m"] for c in ev["sets"][set_name]["sample_counts"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ppo", required=True,
                    help="PPO group label: eval_<ppo>_s<seed>_bestsample.json holds its sampled counts")
    ap.add_argument("--ckpt", default=None,
                    help="the selected deterministic PPO checkpoint (default results/stage5/ckpt/<ppo>_s<seed>_bestdet.pt)")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--sets", nargs="+", default=["test-fault", "held-out"])
    ap.add_argument("--pairs-on", nargs="*", default=["test-fault"],
                    help="groups where the exact pair search runs (else distance '2+')")
    a = ap.parse_args()
    torch.set_num_threads(1)
    from stage4_build import HELDOUT_CIRCUITS
    circuits, train, val, test, heldout_sets, _ = load_data(HELDOUT_CIRCUITS)
    sets = eval_sets(test, heldout_sets)
    dev = torch.device(a.device)
    cdev = {c: ct.to(dev) for c, ct in circuits.items()}
    in_dim = circuits["c17"].x_struct.size(1) + train[0].fault_x.size(1)

    def load_model(path):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        m = make_policy("independent", in_dim, ck["args"]["seed"])
        m.load_state_dict(ck["state"], strict=True)
        return m.to(dev).eval()

    run = f"{a.ppo}_s{a.seed}"
    models = {"F": load_model(F_DIR / f"{F_RUN}_s{a.seed}.pt"),
              "PPO": load_model(ROOT / a.ckpt if a.ckpt else OUT / "ckpt" / f"{run}_bestdet.pt")}
    out_ckpt = a.ckpt or str(OUT / "ckpt" / f"{run}_bestdet.pt")
    out = dict(seed=a.seed, ppo=run, ppo_ckpt=out_ckpt, sets={}, rows=[])
    for group in a.sets:
        names = ["test-fault"] if group == "test-fault" else [k for k in sets if k.startswith("test-circuit")]
        rows = []
        for name in names:
            items = sets[name]
            vecs = {k: [(p >= 0.5).long().tolist() for p in predict(m, items, cdev, dev)[0]]
                    for k, m in models.items()}
            q = {"F": counts_of(f"F_s{a.seed}", name), "PPO": counts_of(f"{run}_bestsample", name)}
            for j, ex in enumerate(items):
                ct = circuits[ex.circuit]
                row = dict(set=name, circuit=ex.circuit, key=list(ex.key))
                for k in ("F", "PPO"):
                    v = vecs[k][j]
                    det = detected_by(ct, ex.fault, v)
                    row[f"{k}_det"] = det
                    if q[k] is not None:
                        row[f"{k}_q"] = q[k][j]
                    if not det:
                        info = classify(ct, ex, v)
                        row[f"{k}_symptom"] = info["symptom"]
                        row[f"{k}_repair"] = info["repair"]
                        row[f"{k}_wrong_care"] = info["wrong_care_bits"]
                        row[f"{k}_dist"] = 1 if info["single_flips_that_detect"] else \
                            flip_distance(ct.graph, ex.fault, v, pairs=group in a.pairs_on)
                rows.append(row)
        out["rows"] += rows
        out["sets"][group] = summarise(rows)
        print(group, json.dumps(out["sets"][group]), flush=True)
    (OUT / f"failures_{run}.json").write_text(json.dumps(out, indent=1))
    print("FAILURES_DONE", run, flush=True)


def summarise(rows):
    n = len(rows)
    s = dict(n=n)
    for k in ("F", "PPO"):
        fails = [r for r in rows if not r[f"{k}_det"]]
        d = Counter(r[f"{k}_dist"] for r in fails)
        s[k] = dict(failed=len(fails), not_excited=sum(r[f"{k}_symptom"] == "not excited" for r in fails),
                    dist1=d[1], dist2=d[2], dist3plus=d[3], dist2plus_unsearched=d["2+"],
                    repair=dict(Counter(r[f"{k}_repair"] for r in fails)),
                    mean_wrong_care=float(np.mean([r[f"{k}_wrong_care"] for r in fails])) if fails else None)
    tr = Counter((r["F_det"], r["PPO_det"]) for r in rows)
    s["both"], s["only_F"], s["only_PPO"], s["neither"] = (tr[(True, True)], tr[(True, False)],
                                                          tr[(False, True)], tr[(False, False)])
    conv = {}
    for dist in (1, 2, 3, "2+"):
        m = [r for r in rows if not r["F_det"] and r.get("F_dist") == dist]
        conv[f"F_dist{dist}"] = dict(n=len(m), ppo_detects=sum(r["PPO_det"] for r in m))
        if m and "F_q" in m[0] and "PPO_q" in m[0]:
            conv[f"F_dist{dist}"]["mean_q_F"] = float(np.mean([r["F_q"] for r in m]))
            conv[f"F_dist{dist}"]["mean_q_PPO"] = float(np.mean([r["PPO_q"] for r in m]))
    s["conversion"] = conv
    lost = [r for r in rows if r["F_det"] and not r["PPO_det"]]
    s["lost_by_PPO"] = dict(n=len(lost), dist=dict(Counter(r["PPO_dist"] for r in lost)))
    return s


if __name__ == "__main__":
    main()
