"""Stage 8, Task 1: re-score Stage 7's headline checkpoints from the committed checkpoints on
data rebuilt from scratch, and compare every per-fault bit with Stage 7's stored records.

    python scripts/stage8_repro.py          # -> results/stage8/repro.json

  test   held-out + familiar test sets: Stage 6's CA (3 seeds), CA10k@2500 raw weights (the
         Stage 7 selected baseline, 3 seeds), Stage 7's gatesmix seed 0
  flows  the held-out gates / gates-dec sets behind "25.4 -> 43.6" (CA, 3 seeds) and the
         gatesmix seed-0 cross-flow numbers
A mismatch is a fault whose recomputed detection bit differs from the stored one; GPU
scoring was measured nondeterministic at <= 1 fault in 6,300 (Stage 6.5).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import stage8_data as d8  # noqa: E402
import stage7_data as d7  # noqa: E402
import stage7_eval as e7  # noqa: E402
import stage8_eval as ev8  # noqa: E402

CA = [f"s6/independent_care_sur0.1_1c_5000_s{s}_enc-topo_data-syn" for s in range(3)]
SEL7 = [f"s65/independent_care_sur0.1_1c_10000_s{s}_enc-topo_data-syn_at2500#cur" for s in range(3)]
GM0 = ["s7/independent_care_sur0.1_1c_5000_s0_enc-topo_data-gatesmix"]
FLOW_SETS = ("gates:test-circuit:", "gatesdec:test-circuit:")


def run(mode, ids, cands, dev):
    if mode == "test":
        circuits, train, sets = e7.test_sets()
    else:
        circuits, train, sets = e7.flow_sets()
        sets = {k: v for k, v in sets.items() if k.startswith(FLOW_SETS)}
    cdev = {c: ct.to(dev) for c, ct in circuits.items()}
    in_dim = circuits["c17"].x_struct.size(1) + train[0].fault_x.size(1)
    out = {}
    for cid in ids:
        stored = json.loads((d7.OUT / mode / f"{cid.replace('/', '__')}.json").read_text())
        pol = e7.load_any_policy(cands[cid], in_dim, dev)
        res = e7.score(pol, sets, circuits, cdev, dev, activation=mode == "test")
        per = {}
        for name, r in res.items():
            a, b = r["det_bits"], stored["sets"][name]["det_bits"]
            per[name] = dict(n=len(a), mismatches=sum(x != y for x, y in zip(a, b)) + abs(len(a) - len(b)),
                             detection_now=r["detection"], detection_stored=stored["sets"][name]["detection"])
        out[cid] = dict(md5_now=e7.md5(ROOT / cands[cid]["path"]), md5_stored=stored["md5"], sets=per,
                        mismatches=sum(p["mismatches"] for p in per.values()), n=sum(p["n"] for p in per.values()))
        print(mode, cid, out[cid]["mismatches"], "/", out[cid]["n"], flush=True)
    return out


def main():
    torch.set_num_threads(1)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    cands = ev8.candidates()
    e7.VERIFY[0] = True
    res = dict(test=run("test", CA + SEL7 + GM0, cands, dev), flows=run("flows", CA + GM0, cands, dev))

    def mean_of(mode, ids, prefix):
        vals = []
        for i in ids:
            sets = res[mode][i]["sets"]
            bits = [s for k, s in sets.items() if k.startswith(prefix)]
            vals.append(sum(s["detection_now"] * s["n"] for s in bits) / sum(s["n"] for s in bits))
        return float(np.mean(vals))
    res["claims"] = {
        "CA held-out gates (Stage 7: 25.4)": mean_of("flows", CA, "gates:"),
        "CA held-out gates-dec, same faults (Stage 7: 43.6)": mean_of("flows", CA, "gatesdec:"),
        "Stage 7 selected held-out micro (Stage 7: 44.0)": mean_of("test", SEL7, "test-circuit:"),
        "CA held-out micro (Stage 7: 37.9)": mean_of("test", CA, "test-circuit:"),
        "gatesmix s0 held-out gates (Stage 7: 51.1)": mean_of("flows", GM0, "gates:"),
    }
    res["total_mismatches"] = sum(v["mismatches"] for m in ("test", "flows") for v in res[m].values())
    res["total_scored"] = sum(v["n"] for m in ("test", "flows") for v in res[m].values())
    (d8.OUT / "repro.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res["claims"], indent=1), res["total_mismatches"], "/", res["total_scored"])
    print("REPRO8_DONE", flush=True)


if __name__ == "__main__":
    main()
