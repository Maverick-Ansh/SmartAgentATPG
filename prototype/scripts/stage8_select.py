"""Stage 8 selection: the pre-registered rule (results/stage8/protocol.md), validation only.

    python scripts/stage8_select.py            # -> results/stage8/selection.json

Reads results/stage8/r8_techmap/*.json (R8 detection bits) and nothing else; refuses any
record that holds a test set. R = R8 techmap circuit-macro detection (per-circuit exact
detection, averaged over the 18 circuits with equal weight). A configuration is a training
condition at one checkpoint point and weight type, seeds pooled (Stage 7's `config_of`, with
Stage 7 and Stage 8 runs of the same condition pooled, since Stage 8 only adds seeds to them).
Eligible: CA architecture and loss, techmap test flow, no PPO (Stage 7's `eligible`), at least
two seeds. Chosen: highest seed-mean R. The winner's share of 2,000 bootstrap resamples of
the R8 faults (within each circuit) is recorded; under 80% the selection is "unresolved".
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import stage7_select as s7  # noqa: E402

OUT = ROOT / "results" / "stage8"
R8_TM = OUT / "r8_techmap"
UNRESOLVED_BELOW = 0.80


def load_r8(d: Path = R8_TM) -> dict:
    recs = {}
    for p in sorted(d.glob("*.json")):
        r = json.loads(p.read_text())
        if any(k.startswith("test") for k in r["sets"]) or r.get("mode") != "r8":
            raise AssertionError(f"{p.name} is not an R8 validation record: selection reads validation only")
        recs[r["id"]] = r
    return recs


def per_circuit(rec, rep="techmap", key="det_bits") -> dict:
    out = {}
    for name, s in rec["sets"].items():
        if name.startswith(f"r8:{rep}:"):
            v = np.frombuffer(s[key].encode(), dtype=np.uint8) - 48
            out[name.split(":", 2)[2]] = v
    return out


def R(rec, rep="techmap") -> float:
    pc = per_circuit(rec, rep)
    return float(np.mean([v.mean() for v in pc.values()])) if pc else float("nan")


def config8(spec) -> str:
    c = s7.config_of(spec)
    stage, rest = c.split("|", 1)
    return ("s7/8" if stage in ("s7", "s8") else stage) + "|" + rest


def bootstrap_wins(by_cfg: dict, n_boot: int = 2000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    vec = {cfg: [per_circuit(r) for r in rs] for cfg, rs in by_cfg.items()}
    names = sorted(next(iter(vec.values()))[0])
    wins = {cfg: 0 for cfg in by_cfg}
    for _ in range(n_boot):
        idx = {n: rng.integers(0, len(vec[next(iter(vec))][0][n]), len(vec[next(iter(vec))][0][n])) for n in names}
        score = {cfg: np.mean([np.mean([sv[n][idx[n]].mean() for n in names]) for sv in seeds])
                 for cfg, seeds in vec.items()}
        wins[max(score, key=score.get)] += 1
    return {k: v / n_boot for k, v in wins.items()}


def select(recs: dict) -> dict:
    by_cfg = {}
    for cid, r in recs.items():
        if s7.eligible(r["spec"]):
            by_cfg.setdefault(config8(r["spec"]), {})[(r["spec"]["stage"], r["spec"]["seed"])] = r
    table = {}
    for cfg, by_seed in by_cfg.items():
        keys = sorted(by_seed)
        table[cfg] = dict(seeds=[s for _, s in keys], ids=[by_seed[k]["id"] for k in keys],
                          per_seed={f"{st}:{s}": R(by_seed[(st, s)]) for st, s in keys},
                          R=float(np.mean([R(by_seed[k]) for k in keys])))
    ok = {k: v for k, v in table.items() if len(set(v["seeds"])) >= 2}
    ranked = sorted(ok, key=lambda k: -ok[k]["R"])
    chosen = ranked[0]
    top = ranked[:8]
    wins = bootstrap_wins({k: [recs[i] for i in ok[k]["ids"]] for k in top})
    return dict(rule="eligible = CA architecture+loss, techmap-trained, no PPO, >=2 seeds; highest seed-mean R "
                     "(R8 techmap circuit-macro); unresolved if the winner wins < 80% of 2,000 fault resamples",
                configs=table, ranked=ranked, chosen=chosen, chosen_ids=ok[chosen]["ids"],
                bootstrap_win_share_top8=wins, winner_share=wins[chosen],
                resolved=bool(wins[chosen] >= UNRESOLVED_BELOW), n_records=len(recs))


def main():
    recs = load_r8()
    res = select(recs)
    (OUT / "selection.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k not in ("configs", "ranked")}, indent=1))
    for k in res["ranked"][:10]:
        print(f"{100 * res['configs'][k]['R']:.2f}", k, res["configs"][k]["seeds"])


if __name__ == "__main__":
    main()
