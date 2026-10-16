"""Stage 8 data: the R8 real-benchmark validation tier, and the cross-pool duplicate audit.

    python scripts/stage8_build.py --what r8 --jobs 2
    python scripts/stage8_build.py --what audit

  r8     the 18 R8 circuits (src/real8.py) as full-scan cores, in techmap (the test flow)
         and gates (abc multi-gate netlist, NAND / NOR / XNOR cells): 200 of each flow's
         OWN faults sampled with seed 0, PODEM backtrack limit 200 (Stage 6 / 7's rule).
         Every netlist is checked against its .bench file on 4,096 random patterns at
         every output before anything is labelled (stage8_data.bench_equivalence).
         No fault is mapped between flows: a gates fault is a fault of the gates netlist.
  diag   generated 14x14 and 16x16 array multipliers (d8_mult14, d8_mult16; sizes no pool
         contains), techmap, 200 sampled faults: Task 5's multiplier-size diagnosis only.
  audit  every circuit of every pool (ISCAS-85 training / held-out, Stage 6 generated
         training / validation, V7, X7, R8) fingerprinted from its .bench file
         (inputs, outputs, gate-type multiset) and from a structural hash of the
         gate list with net names erased; any fingerprint shared across pools is reported.

Writes results/stage8/build_r8.json and results/stage8/audit_pools.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import stage8_data as d8  # noqa: E402  (patches the Stage 7 loaders for r8_ names)
import stage7_build as b7  # noqa: E402
import stage7_data as d7  # noqa: E402


def t_r8(args):
    base, rep = args
    return b7.podem_set(base, rep, d8.R8_FAULTS, d8.BUILD / "r8" / rep / f"{base}.pt")


def t_diag(base):
    return b7.podem_set(base, "techmap", d8.R8_FAULTS, d8.BUILD / "diag" / f"{base}.pt")


def fingerprint(path: Path) -> dict:
    """Name-free fingerprints of a .bench netlist: counts, and a hash of the gate DAG
    with every net renamed by its (type, sorted fan-in shape) signature, iterated."""
    from src.bench import parse_bench
    b = parse_bench(path)
    types = Counter(t for t, _ in b.gates.values())
    sig = {i: "I" for i in b.inputs}
    for o in b.topo_gates():
        t, ins = b.gates[o]
        sig[o] = hashlib.md5((t + "(" + ",".join(sorted(sig[i] for i in ins)) + ")").encode()).hexdigest()[:16]
    dag = hashlib.md5("|".join(sorted(sig[o] for o in b.outputs)).encode()).hexdigest()
    return dict(inputs=len(b.inputs), outputs=len(b.outputs), gates=len(b.gates),
                types=dict(sorted(types.items())), count_key=f"{len(b.inputs)}/{len(b.outputs)}/"
                + ",".join(f"{k}{v}" for k, v in sorted(types.items())), dag=dag)


def pools() -> dict:
    from src.synth7 import v7_catalogue, write, x7_catalogue
    from src.synth_circuits import VALIDATION, catalogue, write_all
    from src import real8
    write_all(ROOT / "circuits" / "synth")
    write(v7_catalogue(), d7.SYN7_DIR)
    write(x7_catalogue(), d7.SYN7_DIR)
    real8.write_all()
    iscas = ROOT / "circuits" / "iscas85"
    syn = ROOT / "circuits" / "synth"
    return {
        "iscas_train": [iscas / f"{c}.bench" for c in d7.ISCAS_TRAIN],
        "iscas_heldout_TEST": [iscas / f"{c}.bench" for c in d7.HELDOUT],
        "syn_train": [syn / f"{c}.bench" for c in catalogue() if c not in VALIDATION],
        "syn_val": [syn / f"{c}.bench" for c in catalogue() if c in VALIDATION],
        "v7_val": [d7.SYN7_DIR / f"{c}.bench" for c in v7_catalogue()],
        "x7_train": [d7.SYN7_DIR / f"{c}.bench" for c in x7_catalogue()],
        "r8_val": [real8.DIR / f"{c}.bench" for c in d8.names()],
    }


def audit() -> dict:
    fps = {}
    for pool, paths in pools().items():
        for p in paths:
            fps[(pool, p.stem)] = fingerprint(p)
    clashes = []
    for kind in ("count_key", "dag"):
        by = {}
        for (pool, name), fp in fps.items():
            by.setdefault(fp[kind], []).append((pool, name))
        for k, members in by.items():
            if len({m[0] for m in members}) > 1:
                clashes.append(dict(kind=kind, members=members))
    return dict(n=len(fps), clashes=clashes,
                circuits={f"{pool}:{name}": fp for (pool, name), fp in fps.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", nargs="+", required=True, choices=("r8", "audit", "diag"))
    ap.add_argument("--jobs", type=int, default=2)
    a = ap.parse_args()
    from src import real8
    d8.OUT.mkdir(parents=True, exist_ok=True)
    if "audit" in a.what:
        res = audit()
        (d8.OUT / "audit_pools.json").write_text(json.dumps(res, indent=1))
        print("AUDIT", res["n"], "circuits,", len(res["clashes"]), "cross-pool fingerprint clashes", flush=True)
        for c in res["clashes"]:
            print("  CLASH", c, flush=True)
    if "diag" in a.what:
        from src.synth7 import write
        write(d8.diag_catalogue(), d8.DIAG_DIR)
        rows = []
        with Pool(a.jobs) as pool:
            for st in pool.imap_unordered(t_diag, sorted(d8.diag_catalogue())):
                print("diag", json.dumps({k: v for k, v in st.items() if k != "structure"}), flush=True)
                rows.append(st)
        (d8.OUT / "build_diag.json").write_text(json.dumps(dict(what="diag", rows=rows), indent=1))
        print("BUILD8_DONE diag", flush=True)
    if "r8" in a.what:
        scan = real8.write_all()
        t0 = time.time()
        items = sorted(((n, r) for n in d8.names() for r in d8.R8_REPS),
                       key=lambda x: -scan[x[0]]["gates"])
        rows = []
        with Pool(a.jobs) as pool:
            for st in pool.imap_unordered(t_r8, items):
                print("r8", json.dumps({k: v for k, v in st.items() if k != "structure"}), flush=True)
                rows.append(st)
        from src.yosys_parser import yosys_version
        (d8.OUT / "build_r8.json").write_text(json.dumps(dict(
            what="r8", yosys=yosys_version(), fullscan=scan, wall_seconds=round(time.time() - t0, 1),
            rows=sorted(rows, key=lambda r: (r["circuit"], r.get("rep", "")))), indent=1))
        print("BUILD8_DONE r8", f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
