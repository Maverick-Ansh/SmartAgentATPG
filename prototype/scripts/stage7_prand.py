"""Stage 7: random-vector reference and fault-signature duplication (sections 8-9).

    python scripts/stage7_prand.py

1. p_rand for every fault of every Stage 7 evaluation set (validation pool, test sets,
   cross-representation sets): the share of 1,024 uniform random vectors (seed 0,
   bit-parallel `simulate_words`, Stage 4's definition) that detect it. A fault is
   "hard" when p_rand < 1%. The expected detection of ONE random vector on a set is
   the mean p_rand. Written as results/stage7/prand.json {set: [p, ...]} in set order.
2. PODEM reference: for each evaluated circuit the teacher's verdicts over the faults
   it was given (detected / proved redundant / aborted at the backtrack limit). Every
   evaluation set holds only PODEM-detected faults, so PODEM's detection on these sets
   is 100% BY CONSTRUCTION; the share it aborted on is what that 100% leaves out.
3. Duplication, on Stage 4's split (seed 0, by wire site) exactly as every model was
   trained: for each training ISCAS circuit, the detection signature of every fault
   (4,096 random vectors plus every PODEM target of that circuit, as extra columns).
   A familiar test fault is a "twin" when some TRAINING fault of the same circuit has
   an identical signature on that pattern set (necessary for equivalence, so a superset
   of truly equivalent faults). Written as twin bits in test-fault order.

Writes results/stage7/prand.json, podem_reference.json, dup.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import stage7_data as d7  # noqa: E402


def site_info(circuits, sets, features=False):
    """Per fault: gate type of the faulted node, of the branch's reader ('' for a stem),
    and (features=True) cone size / cone depth / site level / PO hops."""
    from src.circuit_stats import fault_features, levels
    out = {}
    for name, items in sets.items():
        lv = {}
        rows = []
        for e in items:
            g = circuits[e.circuit].graph
            f = e.fault
            r = dict(site=g.nodes[f.node].gate_type,
                     reader="" if f.branch_to is None else g.nodes[f.branch_to].gate_type)
            if features:
                if e.circuit not in lv:
                    lv[e.circuit] = levels(g)
                ff = fault_features(g, f, *lv[e.circuit])
                r.update({k: ff[k] for k in ("cone", "cone_depth", "site_level", "po_hops")})
            rows.append(r)
        out[name] = rows
    return out


def prand_sets(circuits, sets):
    from src.vector_data import random_detect_prob
    out = {}
    for name, items in sets.items():
        by_c = {}
        for i, e in enumerate(items):
            by_c.setdefault(e.circuit, []).append(i)
        p = [None] * len(items)
        for c, idx in by_c.items():
            pr = random_detect_prob(circuits[c].graph, [items[i].fault for i in idx], width=1024, seed=0)
            for i, x in zip(idx, pr):
                p[i] = float(x)
        out[name] = p
        print("prand", name, len(items), flush=True)
    return out


def podem_reference():
    rows = {}
    for c in d7.ISCAS_TRAIN + d7.HELDOUT:
        st = torch.load(ROOT / "build" / "stage4" / f"{c}.pt", weights_only=False)["stats"]
        rows[f"{c}@techmap"] = {k: st.get(k) for k in ("detected", "redundant", "aborted", "faults_total",
                                                         "faults_used", "backtrack_limit")}
    for flow in ("aig", "gates"):
        for c in d7.ISCAS_TRAIN + d7.HELDOUT:
            p = ROOT / "build" / "stage65" / flow / "stage4" / f"{c}.pt"
            if p.exists():
                st = torch.load(p, weights_only=False)["stats"]
                rows[f"{c}@{flow}"] = {k: st.get(k) for k in ("detected", "redundant", "aborted",
                                                              "faults_total", "faults_used", "backtrack_limit")}
    for rep in d7.BASE_FLOWS:
        for p in sorted((d7.BUILD / "v7" / rep).glob("*.pt")):
            st = torch.load(p, weights_only=False)["stats"]
            rows[f"{p.stem}@{rep}"] = {k: st.get(k) for k in ("detected", "redundant", "aborted",
                                                              "faults_total", "faults_used", "backtrack_limit")}
    return rows


def duplication():
    import stage4_train as s4
    from stage4_build import HELDOUT_CIRCUITS
    from stage6_audit import signatures
    circuits, train, val, test, held, _ = s4.load_data(list(HELDOUT_CIRCUITS))
    trk = {e.key for e in train}
    twin = {}
    per = {}
    for c in d7.ISCAS_TRAIN:
        g = circuits[c].graph
        ex = [e for e in train + val + test if e.circuit == c]
        sig = signatures(g, [e.fault for e in ex], [e.target.tolist() for e in ex], width_rand=4096)
        tr = {s for e, s in zip(ex, sig) if e.key in trk}
        n = t = 0
        tk = {x.key for x in test if x.circuit == c}
        for e, s in zip(ex, sig):
            if e.key in tk:
                twin[e.key] = s in tr
                n += 1
                t += s in tr
        per[c] = dict(test=n, twin=t)
        print("dup", c, n, t, flush=True)
    bits = "".join("1" if twin[e.key] else "0" for e in test)
    return dict(per_circuit=per, test_twin_bits=bits, n=len(test), twins=bits.count("1"),
                patterns="4096 random (seed 0) + every PODEM target of the circuit")


def main():
    import stage7_eval as e7
    d7.OUT.mkdir(parents=True, exist_ok=True)
    out, info = {}, {}
    for mode, fn in (("val", e7.val_sets), ("test", e7.test_sets), ("flows", e7.flow_sets)):
        try:
            circuits, _, sets = fn()
        except FileNotFoundError as ex:
            print("skip", mode, ex, flush=True)
            continue
        out.update({f"{mode}|{k}": v for k, v in prand_sets(circuits, sets).items()})
        info.update({f"{mode}|{k}": v for k, v in site_info(circuits, sets, features=mode == "test").items()})
    (d7.OUT / "prand.json").write_text(json.dumps(out))
    (d7.OUT / "siteinfo.json").write_text(json.dumps(info))
    (d7.OUT / "podem_reference.json").write_text(json.dumps(podem_reference(), indent=1))
    (d7.OUT / "dup.json").write_text(json.dumps(duplication(), indent=1))
    print("PRAND_DONE", flush=True)


if __name__ == "__main__":
    main()
