"""Stage 9 protocol addendum 1: H1b (same box), the run-level interval for H1, and the final
Stage 10 recommendation.

    python scripts/stage9_select_b.py          # -> results/stage9/selection_final.json

Validation only (R8 techmap + gates records of final weights; refuses any record holding a test
set). Arms: act seeds 0-4 (this box), gatesmix-box seeds 0-4 (this box, `_box`), committed
gatesmix seeds 0-2 (Stage 7 / 8 boxes). Per flow R = R8 circuit-macro exact detection.

  D_b = mean over the two flows of (mean over act seeds) - (mean over gatesmix-box seeds)
  interval: 2,000 two-level bootstrap resamples: seeds with replacement within each arm (one
            resample per arm per draw, shared by both flows: a run is one object), and R8 faults
            within each circuit (one resample per draw, shared by every checkpoint)
  H1b holds if D_b > 0 and the interval excludes 0

The same two-level interval is computed for H1's comparison (act seeds 0-2 vs committed
gatesmix); H1 itself stays the registered rule in selection.json. act is recommended only if H1
AND H1b hold; otherwise gatesmix. Within the chosen arm: the final checkpoint with the highest mean
of R techmap and R gates among that arm's finals (act: seeds 0-4; gatesmix: committed 0-2 and
box 0-4).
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
P = "independent_care_sur0.1_1c_"
N_BOOT = 2000


def box_id(seed: int) -> str:
    return f"s9/{P}5000_s{seed}_enc-topo_data-gatesmix_box"


ARMS = {"act": [act_id(k) for k in range(5)],
        "gatesmix_box": [box_id(k) for k in range(5)],
        "gatesmix_committed": [base_id(k) for k in range(3)]}


def arrays(cid):
    out = {}
    for rep in REPS:
        r = load(rep, cid)
        if r is None:
            return None
        out[rep] = s8.per_circuit(r, rep)
    return out


def macro(pc, idx=None):
    if idx is None:
        return float(np.mean([v.mean() for v in pc.values()]))
    return float(np.mean([pc[c][idx[c]].mean() for c in pc]))


def two_level(A, B, rng, n_boot=N_BOOT):
    """A, B: lists of per-checkpoint {rep: {circuit: bits}}. -> point, (lo, hi), per-flow points."""
    names = {rep: sorted(A[0][rep]) for rep in REPS}
    point = float(np.mean([np.mean([macro(a[rep]) for a in A]) - np.mean([macro(b[rep]) for b in B]) for rep in REPS]))
    per_flow = {rep: float(np.mean([macro(a[rep]) for a in A]) - np.mean([macro(b[rep]) for b in B])) for rep in REPS}
    draws, fault_only = [], []
    for _ in range(n_boot):
        ia = rng.integers(0, len(A), len(A))
        ib = rng.integers(0, len(B), len(B))
        d, d0 = [], []
        for rep in REPS:
            idx = {c: rng.integers(0, len(A[0][rep][c]), len(A[0][rep][c])) for c in names[rep]}
            ma = [macro(A[i][rep], idx) for i in range(len(A))]
            mb = [macro(B[i][rep], idx) for i in range(len(B))]
            d.append(np.mean([ma[i] for i in ia]) - np.mean([mb[i] for i in ib]))
            d0.append(np.mean(ma) - np.mean(mb))
        draws.append(float(np.mean(d)))
        fault_only.append(float(np.mean(d0)))
    q = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]  # noqa: E731
    return point, q(draws), per_flow, q(fault_only)


def main():
    sel = json.loads((OUT / "selection.json").read_text())
    data = {arm: {cid: arrays(cid) for cid in ids} for arm, ids in ARMS.items()}
    avail = {arm: [c for c, v in d.items() if v is not None] for arm, d in data.items()}
    scores = {arm: {c: {rep: macro(data[arm][c][rep]) for rep in REPS} for c in avail[arm]} for arm in ARMS}
    rng = np.random.default_rng(0)
    res = dict(rule=__doc__.split("\n\n", 2)[2].strip(), arms=ARMS, available=avail, scores=scores,
               H1_registered=sel.get("H1"))
    sd = {arm: {rep: float(np.std([s[rep] for s in scores[arm].values()], ddof=1)) if len(scores[arm]) > 1 else None
                for rep in REPS} for arm in ARMS}
    res["run_to_run_sd"] = sd
    A = [data["act"][c] for c in avail["act"]]
    Bb = [data["gatesmix_box"][c] for c in avail["gatesmix_box"]]
    if len(A) >= 2 and len(Bb) >= 2:
        pt, ci, pf, ci0 = two_level(A, Bb, rng)
        res["H1b"] = dict(D_b=pt, ci_two_level=ci, ci_fault_only=ci0, per_flow=pf, n_act=len(A), n_box=len(Bb),
                          holds=bool(pt > 0 and ci[0] > 0),
                          partial=len(A) < 5 or len(Bb) < 5)
    else:
        res["H1b"] = dict(holds=None, note="fewer than two finished runs in an arm")
    A3 = [data["act"][act_id(k)] for k in range(3) if data["act"][act_id(k)] is not None]
    Bc = [data["gatesmix_committed"][c] for c in avail["gatesmix_committed"]]
    if len(A3) >= 2 and len(Bc) >= 2:
        pt, ci, pf, ci0 = two_level(A3, Bc, rng)
        res["H1_two_level"] = dict(D=pt, ci_two_level=ci, ci_fault_only=ci0, per_flow=pf)
    # pooled gatesmix (committed + box) vs act, reported only
    Bp = Bc + Bb
    if len(A) >= 2 and len(Bp) >= 2:
        pt, ci, pf, ci0 = two_level(A, Bp, rng)
        res["act_vs_all_gatesmix"] = dict(D=pt, ci_two_level=ci, per_flow=pf, n_act=len(A), n_gatesmix=len(Bp))
    ok = bool(res.get("H1_registered")) and bool(res["H1b"].get("holds"))
    arm = "act" if ok else "gatesmix"
    pool = scores["act"] if ok else {**scores["gatesmix_committed"], **scores["gatesmix_box"]}
    best = max(pool, key=lambda c: np.mean([pool[c][rep] for rep in REPS]))
    res.update(recommended_arm=arm, recommended_id=best,
               recommended_val={rep: pool[best][rep] for rep in REPS},
               recommended_pool_size=len(pool))
    (OUT / "selection_final.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k not in ("rule", "arms", "scores")}, indent=1))


if __name__ == "__main__":
    main()
