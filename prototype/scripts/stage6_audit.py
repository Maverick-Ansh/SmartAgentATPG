"""Stage 6, sections 2-3: circuit audit and split / protocol audit (CPU only).

    python scripts/stage6_audit.py

Circuit audit, per circuit (6 ISCAS train, 5 ISCAS held out, every generated
circuit): node / gate / PI / PO counts, depth, gate types, fan-in / fan-out,
fault counts by PODEM status, and fault-cone statistics over a fixed sample
of 200 faults.

Split audit, on Stage 4's split exactly as every trainer loads it:
  * train / val / test fault keys and wire sites pairwise disjoint;
    no held-out circuit (and no generated VALIDATION circuit) in training
  * every target in every set re-simulated with `simulate.detects` (0-fill)
  * fault-level leakage by EQUIVALENCE: per training circuit, each fault's
    detection signature over 1,024 random vectors plus every PODEM target of
    that circuit; a test fault whose signature equals some training fault's
    is "indistinguishable" from it on that pattern set (a superset of true
    equivalence). Reported as a fraction, and the test-fault detection of
    every model on the subset WITHOUT a training twin is in stage6_compare.
  * redundant / aborted faults: in no denominator, the same for every model
Writes results/stage6/audit.json and audit.md.
"""

from __future__ import annotations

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

from src.circuit_stats import all_fault_features, circuit_summary, dist_summary  # noqa: E402
from src.fault import enumerate_faults  # noqa: E402
from src.podem import to_pattern  # noqa: E402
from src.simulate import detects, simulate_words  # noqa: E402
from src.synth_circuits import VALIDATION, catalogue  # noqa: E402
from stage4_build import HELDOUT_CIRCUITS, TRAIN_CIRCUITS  # noqa: E402
from stage6_build import load_any  # noqa: E402

OUT = ROOT / "results" / "stage6"


def signatures(g, faults, targets, width_rand=1024, seed=0):
    """Per fault: the bit string of which patterns detect it (as a Python int)."""
    rng = random.Random(seed)
    pis = [g.nodes[p].name for p in g.pis]
    words = {n: rng.getrandbits(width_rand) for n in pis}
    width = width_rand
    for t in targets:                              # append each target as one more column
        pat = to_pattern(g, t)
        for n in pis:
            words[n] |= (int(pat[n]) & 1) << width
        width += 1
    order = g.topo_order()
    good = simulate_words(g, words, width, order=order)
    sig = []
    for f in faults:
        bad = simulate_words(g, words, width, fault=f, order=order)
        d = 0
        for o in g.pos:
            d |= good[o] ^ bad[o]
        sig.append(d)
    return sig


def main():
    import stage4_train as s4
    from stage6_train import SYN_DATA
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    circuits, train, val, test, heldout_sets, stats = s4.load_data(list(HELDOUT_CIRCUITS))
    rep = dict(circuits={}, split={}, leakage={}, targets={})

    # ---------------- circuit audit ----------------
    syn_names = list(catalogue())
    for c in TRAIN_CIRCUITS + list(HELDOUT_CIRCUITS) + syn_names:
        g = circuits[c].graph if c in circuits else load_any(c)
        s = circuit_summary(g)
        if c.startswith("syn_"):
            p = SYN_DATA / f"{c}.pt"
            blob = torch.load(p, weights_only=False) if p.exists() else None
            role = "generated-validation" if c in VALIDATION else "generated-train"
        else:
            blob = torch.load(s4.DATA / f"{c}.pt", weights_only=False)
            role = "iscas-train" if c in TRAIN_CIRCUITS else "iscas-heldout"
        s["role"] = role
        if blob is not None:
            st = blob["stats"]
            s.update({k: st.get(k) for k in ("faults_total", "faults_used", "detected",
                                              "redundant", "aborted", "seconds", "backtrack_limit")})
        faults = enumerate_faults(g)
        sample = random.Random(0).sample(faults, min(200, len(faults)))
        ff = all_fault_features(g, sample)
        s["fault_sample"] = {k: dist_summary([x[k] for x in ff])
                             for k in ("site_level", "cone_depth", "po_hops", "cone",
                                       "fanin_cone", "fanout_cone")}
        rep["circuits"][c] = s
        print(c, role, s["nodes"], s["depth"], f"{time.time() - t0:.0f}s", flush=True)

    # ---------------- split audit ----------------
    keys = [{e.key for e in x} for x in (train, val, test)]
    sites = [{e.site for e in x} for x in (train, val, test)]
    rep["split"] = dict(
        sizes=dict(train=len(train), val=len(val), test_fault=len(test),
                   **{f"heldout:{c}": len(v) for c, v in heldout_sets.items()}),
        key_overlap=[len(keys[i] & keys[j]) for i, j in ((0, 1), (0, 2), (1, 2))],
        site_overlap=[len(sites[i] & sites[j]) for i, j in ((0, 1), (0, 2), (1, 2))],
        heldout_in_train=sorted({e.circuit for e in train} & set(HELDOUT_CIRCUITS)),
        validation_synth_in_syn_train=sorted(
            set(VALIDATION) & {c for c in syn_names if c not in VALIDATION}),
        train_circuits=sorted({e.circuit for e in train}),
        untestable={c: {k: stats[c].get(k) for k in ("redundant", "aborted", "detected")}
                    for c in TRAIN_CIRCUITS + list(HELDOUT_CIRCUITS)})

    # ---------------- every target re-simulated ----------------
    bad = 0
    n = 0
    for name, items in [("train", train), ("val", val), ("test", test)] + \
            [(f"heldout:{c}", v) for c, v in heldout_sets.items()]:
        for e in items:
            g = circuits[e.circuit].graph
            n += 1
            if not detects(g, e.fault, to_pattern(g, e.target.tolist())):
                bad += 1
    rep["targets"] = dict(checked=n, failing=bad)
    print("targets", n, "failing", bad, f"{time.time() - t0:.0f}s", flush=True)

    # ---------------- equivalence leakage (train circuits) ----------------
    twin_keys = []
    for c in TRAIN_CIRCUITS:
        g = circuits[c].graph
        ex = [e for e in train + val + test if e.circuit == c]
        sig = signatures(g, [e.fault for e in ex], [e.target.tolist() for e in ex])
        tr = {s for e, s in zip(ex, sig) if e.key in keys[0]}
        te = [(e, s) for e, s in zip(ex, sig) if e.key in keys[2]]
        tw = [e.key for e, s in te if s in tr]
        twin_keys += tw
        rep["leakage"][c] = dict(test=len(te), with_train_twin=len(tw),
                                 frac=len(tw) / max(1, len(te)))
        print("leak", c, len(te), len(tw), f"{time.time() - t0:.0f}s", flush=True)
    rep["leakage"]["all"] = dict(test=len(test), with_train_twin=len(twin_keys),
                                 frac=len(twin_keys) / max(1, len(test)))
    # test-set index mask (in set order) for the no-twin robustness check
    tw = set(twin_keys)
    rep["leakage"]["test_twin_bits"] = "".join("1" if e.key in tw else "0" for e in test)
    rep["seconds"] = round(time.time() - t0, 1)
    (OUT / "audit.json").write_text(json.dumps(rep, indent=1))
    write_md(rep)
    print("AUDIT_DONE", flush=True)


def write_md(rep):
    L = ["# Stage 6 audit (generated by scripts/stage6_audit.py)", "",
         "| circuit | role | nodes | gates | PI | PO | depth | XOR share | max fan-in | fan-out p90 / max |"
         " faults (det / red / abort) | median cone | median cone depth | PODEM s |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c, s in rep["circuits"].items():
        fs = s["fault_sample"]
        L.append(f"| {c} | {s['role']} | {s['nodes']} | {s['gates']} | {s['pis']} | {s['pos']} | "
                 f"{s['depth']} | {s['xor_share']:.2f} | {s['fanin'].get('max', 0):.0f} | "
                 f"{s['fanout'].get('p90', 0):.0f} / {s['fanout'].get('max', 0):.0f} | "
                 f"{s.get('detected')} / {s.get('redundant')} / {s.get('aborted')} | "
                 f"{fs['cone']['median']:.0f} | {fs['cone_depth']['median']:.0f} | {s.get('seconds')} |")
    sp = rep["split"]
    L += ["", f"Split sizes: {json.dumps(sp['sizes'])}",
          f"Key overlap (train/val, train/test, val/test): {sp['key_overlap']}; "
          f"site overlap: {sp['site_overlap']}; held-out circuits in train: {sp['heldout_in_train']}",
          f"Targets re-simulated: {rep['targets']['checked']}, failing: {rep['targets']['failing']}",
          "", "| train circuit | test faults | with an indistinguishable training fault | fraction |",
          "|---|---|---|---|"]
    for c, v in rep["leakage"].items():
        if isinstance(v, dict):
            L.append(f"| {c} | {v['test']} | {v['with_train_twin']} | {v['frac']:.3f} |")
    (OUT / "audit.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
