"""Stage 9 selection: H1 and the Stage 10 starting checkpoint (results/stage9/protocol.md).

    python scripts/stage9_select.py            # -> results/stage9/selection.json

Validation only: reads results/stage9/r8_techmap and r8_gates (refuses any record holding a
test set). Final weights, seed-matched: act seed k vs gatesmix seed k (Stage 7 seed 0, Stage 8
seeds 1-2). Per flow R = circuit-macro exact detection on R8 (Stage 8's R).

H1: mean over the two flows of the seed-mean (act - gatesmix) > 0, its 95% bootstrap interval
(2,000 resamples of the R8 faults within each circuit, the same resample for every checkpoint)
excludes 0, and all three seeds agree in sign. act is recommended only if H1 holds; otherwise
gatesmix. Within the chosen configuration: the seed with the highest mean of R techmap and R
gates.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import stage8_select as s8  # noqa: E402
from stage9_pilot import act_id, base_id, load  # noqa: E402

OUT = ROOT / "results" / "stage9"
REPS = ("techmap", "gates")
N_BOOT = 2000


def bits(cid):
    out = {}
    for rep in REPS:
        r = load(rep, cid)
        if r is None:
            return None
        out[rep] = s8.per_circuit(r, rep)
        out[rep + ":act"] = s8.per_circuit(r, rep, "act_bits")
    return out


def macro(pc) -> float:
    return float(np.mean([v.mean() for v in pc.values()]))


def main():
    arms = {"gatesmix": [base_id(k) for k in range(3)], "act": [act_id(k) for k in range(3)]}
    B = {arm: [bits(c) for c in ids] for arm, ids in arms.items()}
    if any(b is None for b in B["gatesmix"]):
        raise SystemExit("gatesmix R8 records missing")
    have_act = all(b is not None for b in B["act"])
    score = {arm: [None if b is None else {rep: macro(b[rep]) for rep in REPS} |
                   {rep + "_activation": macro(b[rep + ":act"]) for rep in REPS} for b in bs]
             for arm, bs in B.items()}
    res = dict(rule=__doc__.split("\n\n", 2)[2].strip(), arms=arms, scores=score, have_act=have_act)
    if have_act:
        rng = np.random.default_rng(0)
        per_seed = [{rep: score["act"][k][rep] - score["gatesmix"][k][rep] for rep in REPS} for k in range(3)]
        d_flow = {rep: float(np.mean([p[rep] for p in per_seed])) for rep in REPS}
        D = float(np.mean(list(d_flow.values())))
        boots = {rep: [] for rep in REPS}
        for _ in range(N_BOOT):
            for rep in REPS:
                names = sorted(B["gatesmix"][0][rep])
                idx = {n: rng.integers(0, len(B["gatesmix"][0][rep][n]), len(B["gatesmix"][0][rep][n])) for n in names}
                diffs = [np.mean([B["act"][k][rep][n][idx[n]].mean() for n in names]) -
                         np.mean([B["gatesmix"][k][rep][n][idx[n]].mean() for n in names]) for k in range(3)]
                boots[rep].append(float(np.mean(diffs)))
        both = np.mean([boots[rep] for rep in REPS], axis=0)
        ci = {rep: [float(np.percentile(boots[rep], 2.5)), float(np.percentile(boots[rep], 97.5))] for rep in REPS}
        ci_D = [float(np.percentile(both, 2.5)), float(np.percentile(both, 97.5))]
        seed_D = [float(np.mean([p[rep] for rep in REPS])) for p in per_seed]
        h1 = bool(D > 0 and ci_D[0] > 0 and all(x > 0 for x in seed_D))
        res.update(per_seed_diff=per_seed, seed_D=seed_D, diff_per_flow=d_flow, ci_per_flow=ci, D=D, ci_D=ci_D,
                   H1=h1, activation_diff={rep: float(np.mean([score["act"][k][rep + "_activation"] -
                                                               score["gatesmix"][k][rep + "_activation"]
                                                               for k in range(3)])) for rep in REPS})
    else:
        res.update(H1=None, note="act final weights not available (pilot stop or unfinished): H1 not tested")
    chosen_arm = "act" if res["H1"] else "gatesmix"
    cand = [(np.mean([score[chosen_arm][k][rep] for rep in REPS]), k) for k in range(3)]
    best_k = max(cand)[1]
    res.update(chosen_config=chosen_arm, chosen_seed=best_k, chosen_id=arms[chosen_arm][best_k],
               chosen_ids=arms[chosen_arm], chosen_val=float(max(cand)[0]))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "selection.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k not in ("rule", "arms")}, indent=1))


if __name__ == "__main__":
    main()
