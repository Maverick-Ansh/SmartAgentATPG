"""Stage 7: checkpoint selection, from validation results ONLY. Pre-registered.

    python scripts/stage7_select.py --phase 1     # Experiment A (existing checkpoints)
    python scripts/stage7_select.py --phase 2     # every configuration, after Stage 7 training

This file was committed before any Stage 7 validation number existed; the rules
below are the pre-registration. It reads results/stage7/val/*.json and nothing else
(no test file is opened: `load_val` refuses any set whose name starts with "test").

THE PRIMARY SELECTION METRIC  M = V7-tm
  For each of the eight families, the mean over that family's V7 circuits (composition
  variants included) of per-circuit exact detection on the techmap netlists; M is the
  mean of the eight family means. Family-balanced so that no family with more members
  dominates, macro over circuits so that no large circuit dominates, techmap because
  the final test is techmap.

SECONDARY METRICS (reported and analysed in Experiment D, never used to select)
  v7_aig, v7_gates     the same formula on the aig / gates netlists (own faults)
  v7_all               mean of v7_tm, v7_aig, v7_gates
  v7_tm_micro          detection pooled over every V7 techmap fault
  v7_large             M restricted to V7 circuits whose techmap netlist has more primary
                       inputs or more depth than every training circuit (membership from
                       results/stage7/coverage.json, structure only)
  reflow               mean over the 12 re-synthesized training-circuit sets
  old_val              Stage 4's 973 familiar validation faults (Stage 6.5's rule)
  old_synval           Stage 6's six generated validation circuits, pooled

RULES
  Phase 1 (Experiment A). Configurations: CA10k@2500 (best-so-far weights at 2,500
    steps of the 10,000-step runs), CA5k (Stage 6's CA), CA10k (the 10,000-step runs'
    final validation-selected weights); three seeds each. Selected: the configuration
    with the highest seed-mean M. Validation noise is reported as the share of 2,000
    bootstrap resamples of the V7 faults (within each circuit set) in which each
    configuration wins.
  Phase 2. A configuration is (stage, training data, encoder, steps, checkpoint point,
    best/raw). Eligible: CA's architecture and loss (topological encoder, independent
    head, care loss + 0.1 surrogate), trained on techmap netlists, with >= 3 seeds.
    Selected: the highest seed-mean M. That configuration's seeds are the Stage 7
    baseline. Also reported, for each Stage 7 run family, the best point by M.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import stage7_data as d7  # noqa: E402

VAL = d7.OUT / "val"
PHASE1 = {"CA10k@2500": r"^s65/independent_care_sur0\.1_1c_10000_s(\d)_enc-topo_data-syn_at2500$",
          "CA5k": r"^s6/independent_care_sur0\.1_1c_5000_s(\d)_enc-topo_data-syn$",
          "CA10k": r"^s65/independent_care_sur0\.1_1c_10000_s(\d)_enc-topo_data-syn$"}


def load_val():
    recs = {}
    for p in sorted(VAL.glob("*.json")):
        r = json.loads(p.read_text())
        if any(k.startswith("test") for k in r["sets"]):
            raise AssertionError(f"{p.name} holds a test set: selection reads validation only")
        recs[r["id"]] = r
    return recs


def large_members():
    p = d7.OUT / "coverage.json"
    if not p.exists():
        return None
    return set(json.loads(p.read_text()).get("v7_large", []))


def det_vec(rec, name):
    return np.frombuffer(rec["sets"][name]["det_bits"].encode(), dtype=np.uint8) - 48


def family_metric(per_circuit: dict, members=None) -> float:
    from src.synth7 import V7_FAMILY
    fam = {}
    for c, v in per_circuit.items():
        if members is not None and c not in members:
            continue
        fam.setdefault(V7_FAMILY[c], []).append(v)
    return float(np.mean([np.mean(v) for v in fam.values()])) if fam else float("nan")


def v7_per_circuit(rec, flow, vecs=None):
    out = {}
    for name in rec["sets"]:
        if name.startswith(f"v7:{flow}:"):
            c = name.split(":", 2)[2]
            v = vecs[name] if vecs is not None else det_vec(rec, name)
            out[c] = float(v.mean()) if len(v) else float("nan")
    return out


def metrics(rec, large=None) -> dict:
    m = {f"v7_{f}": family_metric(v7_per_circuit(rec, f)) for f in d7.BASE_FLOWS}
    m["v7_all"] = float(np.mean([m["v7_techmap"], m["v7_aig"], m["v7_gates"]]))
    tm = [det_vec(rec, k) for k in rec["sets"] if k.startswith("v7:techmap:")]
    m["v7_tm_micro"] = float(np.concatenate(tm).mean()) if tm else float("nan")
    if large:
        m["v7_large"] = family_metric(v7_per_circuit(rec, "techmap"), large)
    rf = [det_vec(rec, k).mean() for k in rec["sets"] if k.startswith("reflow:")]
    m["reflow"] = float(np.mean(rf)) if rf else float("nan")
    m["old_val"] = float(det_vec(rec, "val").mean())
    sv = [det_vec(rec, k) for k in rec["sets"] if k.startswith("synval:")]
    m["old_synval"] = float(np.concatenate(sv).mean())
    m["M"] = m["v7_techmap"]
    return m


def config_of(spec: dict) -> str:
    """Configuration = everything but the seed."""
    return (f"{spec['stage']}|{spec['data']}|{spec['encoder']}|{spec['head']}|{spec['loss']}|"
            f"sur{spec['surrogate']}|{spec['steps']}|@{spec['point']}|{spec['which']}|{spec['flow']}")


def bootstrap_wins(recs_by_cfg: dict, n_boot: int = 2000, seed: int = 0) -> dict:
    """Share of resamples (faults within each V7 techmap set) in which each config has the
    highest seed-mean M. recs_by_cfg: cfg -> list of records (seeds)."""
    rng = np.random.default_rng(seed)
    names = sorted(k for k in next(iter(recs_by_cfg.values()))[0]["sets"] if k.startswith("v7:techmap:"))
    vec = {cfg: [{n: det_vec(r, n) for n in names} for r in rs] for cfg, rs in recs_by_cfg.items()}
    wins = {cfg: 0 for cfg in recs_by_cfg}
    for _ in range(n_boot):
        idx = {n: rng.integers(0, len(vec[next(iter(vec))][0][n]), len(vec[next(iter(vec))][0][n]))
               for n in names}
        score = {}
        for cfg, seeds in vec.items():
            vals = []
            for sv in seeds:
                pc = {n.split(":", 2)[2]: float(sv[n][idx[n]].mean()) for n in names}
                vals.append(family_metric(pc))
            score[cfg] = np.mean(vals)
        wins[max(score, key=score.get)] += 1
    return {k: v / n_boot for k, v in wins.items()}


def phase1(recs, large):
    groups = {}
    for cfg, pat in PHASE1.items():
        for cid, r in recs.items():
            m = re.match(pat, cid)
            if m and r["spec"]["which"] == "best":
                groups.setdefault(cfg, {})[int(m.group(1))] = r
    table = {}
    for cfg, by_seed in groups.items():
        ms = {s: metrics(r, large) for s, r in sorted(by_seed.items())}
        table[cfg] = dict(seeds=sorted(by_seed), ids=[by_seed[s]["id"] for s in sorted(by_seed)],
                          per_seed={s: m["M"] for s, m in ms.items()},
                          mean={k: float(np.mean([m[k] for m in ms.values()])) for k in next(iter(ms.values()))})
    if len(table) != 3 or any(len(t["seeds"]) != 3 for t in table.values()):
        raise SystemExit(f"phase 1 needs 3 configurations x 3 seeds, have {[(k, t['seeds']) for k, t in table.items()]}")
    chosen = max(table, key=lambda k: table[k]["mean"]["M"])
    per_seed_choice = {s: max(table, key=lambda k: table[k]["per_seed"][s]) for s in (0, 1, 2)}
    wins = bootstrap_wins({k: [groups[k][s] for s in (0, 1, 2)] for k in table})
    return dict(rule="highest seed-mean M (V7 techmap, family-balanced macro)", configs=table,
                chosen=chosen, per_seed_choice=per_seed_choice, bootstrap_win_share=wins)


def eligible(spec):
    return (spec["encoder"] == "topo" and spec["head"] == "independent" and spec["loss"] == "care"
            and spec["surrogate"] == 0.1 and spec["flow"] == "techmap" and not spec["ppo"])


def phase2(recs, large):
    by_cfg = {}
    for cid, r in recs.items():
        if eligible(r["spec"]):
            by_cfg.setdefault(config_of(r["spec"]), {})[r["spec"]["seed"]] = r
    table = {}
    for cfg, by_seed in by_cfg.items():
        ms = [metrics(r, large) for r in by_seed.values()]
        table[cfg] = dict(seeds=sorted(by_seed), ids=[by_seed[s]["id"] for s in sorted(by_seed)],
                          per_seed={s: metrics(by_seed[s], large)["M"] for s in sorted(by_seed)},
                          mean={k: float(np.nanmean([m.get(k, np.nan) for m in ms])) for k in ms[0]})
    ok = {k: v for k, v in table.items() if len(v["seeds"]) >= 3}
    chosen = max(ok, key=lambda k: ok[k]["mean"]["M"])
    fam_best = {}
    for k, v in ok.items():
        fam = k.split("|@")[0]
        if fam not in fam_best or v["mean"]["M"] > ok[fam_best[fam]]["mean"]["M"]:
            fam_best[fam] = k
    return dict(rule="eligible = CA architecture+loss, techmap-trained, >=3 seeds; highest seed-mean M",
                configs=table, chosen=chosen, chosen_ids=ok[chosen]["ids"], best_point_per_run_family=fam_best)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", type=int, required=True, choices=(1, 2))
    a = ap.parse_args()
    recs = load_val()
    large = large_members()
    out = d7.OUT / ("selection.json" if a.phase == 1 else "selection_final.json")
    res = phase1(recs, large) if a.phase == 1 else phase2(recs, large)
    res.update(phase=a.phase, n_val_records=len(recs), v7_large_members=sorted(large or []))
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "configs"}, indent=1))


if __name__ == "__main__":
    main()
