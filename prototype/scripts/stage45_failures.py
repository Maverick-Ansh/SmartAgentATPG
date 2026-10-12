"""Stage 4.5 failure analysis: WHY did a generated vector not detect its fault?

    python scripts/stage45_failures.py --run independent_care_5000_s0 --device cuda:0

Stage 4 classified failures partly by the model's confidence. Here every class
is decided by exact simulation (`simulate.simulate`, `simulate_words`), never by
confidence:

  symptom   (from the good-circuit value at the fault site)
    not excited             the site already carries the stuck value
    excited, not propagated the site is excited but no output differs

  repair    (what is the smallest change that makes the SAME vector detect?)
    one relevant-PI flip    flipping one PI that PODEM assigned (a care PI) detects
    one don't-care-PI flip  no care-PI flip works, but flipping one PI PODEM left
                            free does: the model's own assignment elsewhere made a
                            normally irrelevant PI matter
    several relevant PIs    no single flip detects; the vector differs from
                            PODEM's cube on k >= 2 care bits (copying those bits
                            is verified to detect)
    other / unresolved      none of the above (copying PODEM's care bits does
                            not detect: would mean a broken target, never seen)

All single flips of one vector are simulated in one bit-parallel pass (column 0
is the vector, column j + 1 flips PI j), so the analysis is exact and cheap.
If `src/soft_sim.py` is present the surrogate detection probability at the
model's soft output is recorded too, and a failure with surrogate >= 0.5 is
flagged as a surrogate / exact mismatch.

Writes results/stage45/failures_<run>.json: a table per evaluation set, a few
representative failures per class, and one machine-readable row per failure.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src.podem import pi_order  # noqa: E402
from src.simulate import simulate, simulate_words  # noqa: E402
from src.vector_data import detected_by  # noqa: E402
from stage45_train import BUILD, OUT, eval_sets, load_data, load_multi, make_policy, predict  # noqa: E402
from stage4_train import DATA  # noqa: E402

SYMPTOMS = ("not excited", "excited, not propagated")
REPAIRS = ("one relevant-PI flip", "one don't-care-PI flip", "several relevant PIs",
           "other / unresolved")


def single_flip_detects(g, fault, vector):
    """-> list of bools, one per PI: does flipping that PI make `vector` detect?"""
    order = pi_order(g)
    n = len(order)
    width = n + 1
    words = {}
    for i, p in enumerate(order):
        w = 0
        for col in range(width):
            bit = vector[i] ^ (1 if col == i + 1 else 0)
            w |= bit << col
        words[g.nodes[p].name] = w
    topo = g.topo_order()
    good = simulate_words(g, words, width, order=topo)
    bad = simulate_words(g, words, width, fault=fault, order=topo)
    diff = 0
    for o in g.pos:
        diff |= good[o] ^ bad[o]
    if diff & 1:
        raise AssertionError("column 0 detects, but the vector was scored as a failure")
    return [bool((diff >> (i + 1)) & 1) for i in range(n)]


def classify(ct, ex, vector, alt=None):
    g, f = ct.graph, ex.fault
    vals = simulate(g, {g.nodes[p].name: b for p, b in zip(pi_order(g), vector)})
    symptom = SYMPTOMS[1] if vals[f.node] != int(f.stuck_at) else SYMPTOMS[0]
    care = ex.care.tolist()
    tgt = ex.target.tolist()
    flips = single_flip_detects(g, f, vector)
    wrong = [i for i, c in enumerate(care) if c and vector[i] != tgt[i]]
    care_fix = [i for i, ok in enumerate(flips) if ok and care[i]]
    free_fix = [i for i, ok in enumerate(flips) if ok and not care[i]]
    fixed = list(vector)
    for i in wrong:
        fixed[i] = tgt[i]
    if care_fix:
        repair = REPAIRS[0]
    elif free_fix:
        repair = REPAIRS[1]
    elif wrong and detected_by(ct, f, fixed):
        repair = REPAIRS[2]
    else:
        repair = REPAIRS[3]
    row = dict(symptom=symptom, repair=repair, wrong_care_bits=len(wrong),
               care_bits=sum(care), pis=len(care), single_flips_that_detect=sum(flips),
               care_flips_that_detect=len(care_fix), free_flips_that_detect=len(free_fix))
    if alt is not None:
        t, c = alt.targets, alt.cares
        v = torch.tensor(vector)
        row["nearest_verified_cube_wrong_bits"] = int(((v.unsqueeze(0) != t) & c).sum(1).min())
        row["verified_cubes"] = int(t.size(0))
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--keep", type=int, default=4)
    ap.add_argument("--out", default=None, help="output directory (default results/stage45)")
    ap.add_argument("--ckpt", default=None,
                    help="checkpoint path (default build/stage45/ckpt/<run>.pt); a preserved "
                         "Stage 4 checkpoint (results/stage4/ckpt/hgat_*.pt) has no 'head' "
                         "argument and is the independent head")
    a = ap.parse_args()
    ck = torch.load(Path(a.ckpt) if a.ckpt else BUILD / "ckpt" / f"{a.run}.pt",
                    map_location="cpu", weights_only=False)
    args = ck["args"]
    if "head" not in args:
        assert args.get("variant") == "hgat", "only the hgat Stage 4 runs have this encoder"
    from stage4_build import HELDOUT_CIRCUITS
    heldout = [c for c in HELDOUT_CIRCUITS if (DATA / f"{c}.pt").exists()]
    circuits, train, val, test, heldout_sets, _ = load_data(heldout)
    sets = eval_sets(test, heldout_sets)
    dev = torch.device(a.device)
    cdev = {c: ct.to(dev) for c, ct in circuits.items()}
    in_dim = circuits["c17"].x_struct.size(1) + train[0].fault_x.size(1)
    model = make_policy(args.get("head", "independent"), in_dim, args["seed"]).to(dev)
    model.load_state_dict(ck["state"])
    model.eval()
    multi = load_multi(list(circuits), train + val + test)
    sur = None
    try:
        from stage45_train import Surrogate
        sur = Surrogate({c: cdev[c] for c in circuits}, dev)
    except ImportError:
        pass

    out = dict(run=a.run, sets={}, examples=[], rows=[])
    for name, items in sets.items():
        probs, _, _ = predict(model, items, cdev, dev)
        cnt, n_fail = Counter(), 0
        for ex, p in zip(items, probs):
            v = (p >= 0.5).long().tolist()
            ct = circuits[ex.circuit]
            if detected_by(ct, ex.fault, v):
                continue
            n_fail += 1
            info = classify(ct, ex, v, multi.get(ex.key))
            if sur is not None:
                with torch.no_grad():
                    s = sur.sc[ex.circuit].detect_prob(p.to(dev).unsqueeze(0), [ex.fault])
                info["surrogate"] = float(s[0])
                info["surrogate_mismatch"] = info["surrogate"] >= 0.5
            cnt[(info["symptom"], info["repair"])] += 1
            g = ct.graph
            row = dict(set=name, circuit=ex.circuit, key=list(ex.key),
                       fault=ex.fault.describe(g), **info)
            out["rows"].append(row)
            tag = (name.split(":")[0], info["symptom"], info["repair"])
            if sum(1 for e in out["examples"] if tuple(e["tag"]) == tag) < a.keep:
                out["examples"].append(dict(tag=list(tag), **row))
        out["sets"][name] = dict(n=len(items), failed=n_fail,
                                 table=[dict(symptom=s, repair=r, count=c)
                                        for (s, r), c in sorted(cnt.items())])
        if sur is not None:
            out["sets"][name]["surrogate_mismatch"] = sum(
                r.get("surrogate_mismatch", False) for r in out["rows"] if r["set"] == name)
        print(name, json.dumps(out["sets"][name]), flush=True)
    out_dir = Path(a.out) if a.out else OUT
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"failures_{a.run}.json").write_text(json.dumps(out, indent=1))
    print("FAILURES_DONE", a.run, flush=True)


if __name__ == "__main__":
    main()
