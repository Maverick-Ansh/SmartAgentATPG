"""Stage 7 data: the validation suite, the expansion circuits and every mapped set.

    python scripts/stage7_build.py --what native_synth x7 --jobs 3
    python scripts/stage7_build.py --what v7 v7der reflow iscas_maps --jobs 3

  native_synth  Stage 6's 26 generated TRAINING circuits: each detected techmap
                example mapped to the native netlist (NAND / NOR cells) with
                cell_rewrite.FaultMap, same fault, same PODEM target. Feeds the
                Experiment B "vocab" training data.
  x7            the 24 X7 circuits (src/synth7.py), techmap, 400 sampled faults,
                PODEM backtrack limit 200 (Stage 6's rule). Experiment C data.
  v7            the 31 V7 validation circuits in techmap, aig and gates: 200
                sampled faults each (seed 0), limit 200.
  v7der         V7 in native (from techmap) and gates-dec (from gates): the SAME
                sampled faults, mapped exactly.
  reflow        the six ISCAS training circuits re-synthesized (aig, gates): 200 of
                each flow's own detected faults (seed 0), from Stage 6.5's flow
                builds (scripts/stage65_flow_build.py must have run).
  iscas_maps    ISCAS examples mapped to native (every techmap example of all 11
                circuits) and the gates held-out examples mapped to gates-dec, plus
                the Stage 6.5 PI/PO mapped faults carried into native / gates-dec.

Every netlist is checked against its .bench file on 4,096 random patterns (base
flows) or against the netlist it was rewritten from (derived), every mapped fault
pair is checked by its detection signature on 2,048 random vectors, and every
transferred PODEM target is re-simulated under 0- and 1-fill. Any mismatch raises.
Writes results/stage7/build_<what>.json.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import stage7_data as d7  # noqa: E402

V7_FAULTS, X7_FAULTS, LIMIT, WIDTH = 200, 400, 200, 4096


def bench_equivalence(base: str, g) -> int:
    from src.bench import bench_to_verilog, eval_bench_words, parse_bench
    from src.podem import pi_order
    from src.simulate import simulate_words
    d = d7.SYN7_DIR if base.startswith(("v7_", "x7_")) else (
        ROOT / "circuits" / ("synth" if base.startswith("syn_") else "iscas85"))
    b = parse_bench(d / f"{base}.bench")
    _, po_map = bench_to_verilog(b)
    rng = random.Random(0)
    words = {i: rng.getrandbits(WIDTH) for i in b.inputs}
    ref = eval_bench_words(b, words, WIDTH)
    names = [g.nodes[p].name for p in pi_order(g)]
    val = simulate_words(g, {n: words[n[1:]] for n in names}, WIDTH)
    bad = sum(val[o] != ref[po_map[g.nodes[o].name[:-len(".PO")]]] for o in g.pos)
    if bad or len(g.pos) != len(po_map):
        raise AssertionError(f"{base} ({g.flow}): {bad} primary outputs differ from the .bench")
    return 0


def transfer(ct_dst, circuit_key, ex, f_dst):
    """The same fault and PODEM cube, in another representation (verified)."""
    from src.dataset import NODE, to_heterodata
    from src.podem import to_pattern, to_vector
    from src.simulate import detects
    from src.vector_data import Example
    g = ct_dst.graph
    data = to_heterodata(g, f_dst)
    s = ct_dst.x_struct.size(1)
    x = data[NODE].x
    if not torch.equal(x[:, :s], ct_dst.x_struct):
        raise AssertionError("structural features changed")
    new = Example(circuit_key, f_dst, x[:, s:].bool(), ex.status, dict(ex.cube))
    if ex.status == "detected":
        for fill in (0, 1):
            if not detects(g, f_dst, to_pattern(g, to_vector(g, ex.cube, fill))):
                raise AssertionError(f"{circuit_key}: transferred target does not detect ({fill}-fill)")
        new.target = torch.tensor(to_vector(g, ex.cube, 0), dtype=torch.long)
        new.care = torch.tensor([n in ex.cube for n in ct_dst.pi_names], dtype=torch.bool)
        if ex.target is not None and not torch.equal(new.target, ex.target):
            raise AssertionError(f"{circuit_key}: PI order differs between representations")
    return new


def map_examples(base, rep, exs, direction):
    """direction 'to_merged' (techmap -> native) or 'to_split' (gates -> gates-dec)."""
    from src.cell_rewrite import check_equivalent, check_mapping
    from src.vector_data import circuit_tensors
    fm = d7.fault_map(base, rep)
    src_g, dst_g = (fm.s, fm.m) if direction == "to_merged" else (fm.m, fm.s)
    eq = check_equivalent(src_g, dst_g)
    if eq:
        raise AssertionError(f"{base}@{rep}: {eq} outputs differ from the source netlist")
    fn = fm.to_merged if direction == "to_merged" else fm.to_split
    dst_faults = [fn(e.fault) for e in exs]
    bad = check_mapping(src_g, [e.fault for e in exs], dst_g, dst_faults)
    if bad:
        raise AssertionError(f"{base}@{rep}: {bad} mapped faults have a different detection signature")
    ct = circuit_tensors(dst_g)
    out = [transfer(ct, d7.key(base, rep), e, f) for e, f in zip(exs, dst_faults)]
    flipped = sum(int(a.fault.stuck_at) != int(b.stuck_at) for a, b in zip(exs, dst_faults))
    return out, dict(n=len(out), equivalence_po_mismatch=eq, signature_mismatch=bad,
                     polarity_flipped=flipped, rewritten_cells=len(fm.inner_of),
                     src_nodes=src_g.num_nodes, dst_nodes=dst_g.num_nodes)


def structure(g):
    from src.circuit_stats import circuit_summary
    return circuit_summary(g)


def podem_set(base, rep, n_faults, out_path):
    from src.fault import enumerate_faults
    from src.vector_data import build_examples, circuit_tensors
    t0 = time.time()
    g = d7.graph(base, rep)
    bench_equivalence(base, g)
    ct = circuit_tensors(g)
    faults = enumerate_faults(g)
    total = len(faults)
    if n_faults and n_faults < total:
        faults = random.Random(0).sample(faults, n_faults)
    exs = build_examples(ct, faults, backtrack_limit=LIMIT)
    for e in exs:
        e.circuit = d7.key(base, rep)
    st = {s: sum(e.status == s for e in exs) for s in ("detected", "redundant", "aborted")}
    st.update(circuit=base, rep=rep, faults_total=total, faults_used=len(exs),
              backtrack_limit=LIMIT, structure=structure(g), seconds=round(time.time() - t0, 1))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(examples=exs, stats=st), out_path)
    return st


# -------------------------------------------------------------------------- tasks


def t_x7(base):
    return podem_set(base, "techmap", X7_FAULTS, d7.BUILD / "x7" / f"{base}.pt")


def t_v7(args):
    base, rep = args
    return podem_set(base, rep, V7_FAULTS, d7.BUILD / "v7" / rep / f"{base}.pt")


def t_v7der(args):
    base, rep = args
    t0 = time.time()
    src_rep, direction = ("techmap", "to_merged") if rep == "native" else ("gates", "to_split")
    exs, src_stats = d7.load_examples(d7.BUILD / "v7" / src_rep / f"{base}.pt", detected_only=False)
    out, st = map_examples(base, rep, exs, direction)
    st.update(circuit=base, rep=rep, structure=structure(d7.graph(base, rep)),
              detected=sum(e.status == "detected" for e in out), seconds=round(time.time() - t0, 1))
    p = d7.BUILD / "v7" / rep / f"{base}.pt"
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(examples=out, stats=st, src_keys=[e.key for e in exs]), p)
    return st


def t_native_synth(base):
    t0 = time.time()
    exs, _ = d7.load_examples(ROOT / "build" / "stage6" / "synth" / f"{base}.pt")
    out, st = map_examples(base, "native", exs, "to_merged")
    st.update(circuit=base, rep="native", structure=structure(d7.graph(base, "native")),
              seconds=round(time.time() - t0, 1))
    p = d7.BUILD / "native" / "synth" / f"{base}.pt"
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(examples=out, stats=st, src_keys=[e.key for e in exs]), p)
    return st


def t_reflow(args):
    c, flow = args
    exs, _ = d7.load_examples(ROOT / "build" / "stage65" / flow / "stage4" / f"{c}.pt")
    pick = random.Random(0).sample(exs, min(V7_FAULTS, len(exs)))
    for e in pick:
        if e.circuit != d7.key(c, flow):
            e.circuit = d7.key(c, flow)
    g = d7.graph(c, flow)
    st = dict(circuit=c, rep=flow, n=len(pick), detected_pool=len(exs), structure=structure(g))
    p = d7.BUILD / "reflow" / flow / f"{c}.pt"
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(examples=pick, stats=st), p)
    return st


def t_iscas_native(c):
    t0 = time.time()
    exs, _ = d7.load_examples(ROOT / "build" / "stage4" / f"{c}.pt")
    out, st = map_examples(c, "native", exs, "to_merged")
    st.update(circuit=c, rep="native", structure=structure(d7.graph(c, "native")),
              seconds=round(time.time() - t0, 1))
    p = d7.BUILD / "native" / "iscas" / f"{c}.pt"
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(examples=out, stats=st, src_keys=[e.key for e in exs]), p)
    return st


def t_iscas_gatesdec(c):
    t0 = time.time()
    exs, _ = d7.load_examples(ROOT / "build" / "stage65" / "gates" / "stage4" / f"{c}.pt")
    out, st = map_examples(c, "gatesdec", exs, "to_split")
    st.update(circuit=c, rep="gatesdec", structure=structure(d7.graph(c, "gatesdec")),
              seconds=round(time.time() - t0, 1))
    # the Stage 6.5 PI-stem / PO-line faults, carried into native and gates-dec
    blob = torch.load(ROOT / "build" / "stage65" / "gates" / "mapped" / f"{c}.pt", weights_only=False)
    tm_side, g_side = blob["techmap"], blob["flow"]
    nat, _ = map_examples(c, "native", tm_side, "to_merged")
    dec, _ = map_examples(c, "gatesdec", g_side, "to_split")
    st["mapped"] = len(tm_side)
    p = d7.BUILD / "gatesdec" / "iscas" / f"{c}.pt"
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(examples=out, stats=st, src_keys=[e.key for e in exs],
                    mapped=dict(techmap=tm_side, gates=g_side, native=nat, gatesdec=dec)), p)
    return st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", nargs="+", required=True,
                    choices=("native_synth", "x7", "v7", "v7der", "reflow", "iscas_maps"))
    ap.add_argument("--jobs", type=int, default=2)
    a = ap.parse_args()
    from src.synth7 import disjointness, v7_catalogue, write, x7_catalogue
    from src.synth_circuits import VALIDATION, catalogue
    write(v7_catalogue(), d7.SYN7_DIR)
    write(x7_catalogue(), d7.SYN7_DIR)
    dj = disjointness()
    if any(dj.values()):
        raise AssertionError(f"circuit pools overlap: {dj}")
    syn_train = [c for c in catalogue() if c not in VALIDATION]
    plan = []
    for w in a.what:
        if w == "native_synth":
            plan.append((w, t_native_synth, syn_train))
        elif w == "x7":
            plan.append((w, t_x7, sorted(x7_catalogue(), key=lambda n: -len(x7_catalogue()[n].lines))))
        elif w == "v7":
            names = sorted(v7_catalogue(), key=lambda n: -len(v7_catalogue()[n].lines))
            plan.append((w, t_v7, [(n, r) for n in names for r in d7.BASE_FLOWS]))
        elif w == "v7der":
            plan.append((w, t_v7der, [(n, r) for n in v7_catalogue() for r in ("native", "gatesdec")]))
        elif w == "reflow":
            plan.append((w, t_reflow, [(c, f) for c in d7.ISCAS_TRAIN for f in ("aig", "gates")]))
        elif w == "iscas_maps":
            plan.append(("iscas_native", t_iscas_native, d7.ISCAS_TRAIN + d7.HELDOUT))
            plan.append(("iscas_gatesdec", t_iscas_gatesdec, d7.HELDOUT))
    d7.OUT.mkdir(parents=True, exist_ok=True)
    for name, fn, items in plan:
        t0 = time.time()
        rows = []
        with Pool(a.jobs) as pool:
            for st in pool.imap_unordered(fn, items):
                print(name, json.dumps({k: v for k, v in st.items() if k != "structure"}), flush=True)
                rows.append(st)
        from src.yosys_parser import yosys_version
        (d7.OUT / f"build_{name}.json").write_text(json.dumps(dict(
            what=name, yosys=yosys_version(), disjointness=dj, wall_seconds=round(time.time() - t0, 1),
            rows=sorted(rows, key=lambda r: (r["circuit"], r.get("rep", ""))) ), indent=1))
        print("BUILD7_DONE", name, f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
