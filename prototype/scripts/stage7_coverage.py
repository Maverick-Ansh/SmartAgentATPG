"""Stage 7 section 2: structural coverage of every pool, and the representation gap.

    python scripts/stage7_coverage.py

Per circuit and representation (structure only, no model output):
  nodes, gates, wires (edges), PIs, POs, depth (longest DRIVE path), gate-type counts,
  fan-in / fan-out distributions, faults by type (stem / branch x SA0 / SA1), and over
  a fixed sample of 200 faults (seed 0) the fault-cone size and depth distributions.
  Flow and Yosys version.

Pools: CA's training circuits (six ISCAS + 26 generated, techmap); the same generated
circuits in native (Experiment B "vocab") and gates (Experiment B "gatesmix"); X7
(Experiment C); Stage 6's six generated validation circuits; V7 in techmap / aig /
gates / native / gates-dec; the training ISCAS circuits re-synthesized (aig, gates);
the held-out circuits in techmap / aig / gates / native / gates-dec.

The representation gap, each evaluation pool against CA's training pool:
  * share of gate nodes whose type never occurs in any training netlist;
  * share of DRIVE edges whose (reader type, driver type) pair never occurs: the
    encoder's phi(t_i, t_j) row for such a pair was never trained;
  * total-variation distance between gate-type distributions;
  * share of gates with a fan-in, and of nets with a fan-out, above the training max;
  * PI count and depth against the training maxima.
And per gate type, how many training EXAMPLES put the fault site on that type.

Whether CA's encoder ever trained the NAND / NOR parameters is checked directly:
the policy is rebuilt with the checkpoint's seed (the exact initialisation, same
code path as training) and compared with the trained weights, per type column of the
input projection and per phi row of both sweeps. A column that equals its initial
value bit for bit never received a gradient.

Writes results/stage7/coverage.json and coverage.md; `v7_large` lists the V7 circuits
whose techmap netlist has more PIs or more depth than every training circuit.
"""

from __future__ import annotations

import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import stage7_data as d7  # noqa: E402


def summary(g, rep):
    from src.circuit_stats import all_fault_features, circuit_summary, dist_summary
    from src.fault import enumerate_faults
    s = circuit_summary(g)
    faults = enumerate_faults(g)
    s["faults"] = dict(total=len(faults),
                       stem_sa0=sum(f.branch_to is None and int(f.stuck_at) == 0 for f in faults),
                       stem_sa1=sum(f.branch_to is None and int(f.stuck_at) == 1 for f in faults),
                       branch_sa0=sum(f.branch_to is not None and int(f.stuck_at) == 0 for f in faults),
                       branch_sa1=sum(f.branch_to is not None and int(f.stuck_at) == 1 for f in faults))
    sample = random.Random(0).sample(faults, min(200, len(faults)))
    ff = all_fault_features(g, sample)
    s["fault_sample"] = {k: dist_summary([x[k] for x in ff]) for k in ("cone", "cone_depth", "site_level", "po_hops")}
    s["fanin_values"] = dict(Counter(g.fanin_count(n.id) for n in g.nodes if n.kind == "GATE"))
    s["fanout_values"] = dict(Counter(g.fanout_count(v) for v in range(g.num_nodes) if g.fanout_count(v) > 0))
    pairs = Counter()
    for e in g.edges:
        pairs[(g.nodes[e.dst].gate_type, g.nodes[e.src].gate_type)] += 1
    s["edge_pairs"] = {f"{a}<-{b}": n for (a, b), n in pairs.items()}
    s["rep"] = rep
    return s


def pools():
    from src.synth7 import v7_catalogue, x7_catalogue
    from src.synth_circuits import VALIDATION, catalogue
    syn_train = [c for c in catalogue() if c not in VALIDATION]
    P = {"train(CA)": [(c, "techmap") for c in d7.ISCAS_TRAIN + syn_train],
         "train-gen native (vocab)": [(c, "native") for c in syn_train],
         "train-gen gates (gatesmix)": [(c, "gates") for c in syn_train],
         "X7 (expanded)": [(c, "techmap") for c in x7_catalogue()],
         "old synval": [(c, "techmap") for c in VALIDATION]}
    for rep in ("techmap", "aig", "gates", "native", "gatesdec"):
        P[f"V7 {rep}"] = [(c, rep) for c in v7_catalogue()]
    for rep in ("aig", "gates"):
        P[f"reflow {rep}"] = [(c, rep) for c in d7.ISCAS_TRAIN]
    for rep in ("techmap", "aig", "gates", "native", "gatesdec"):
        P[f"held-out {rep}"] = [(c, rep) for c in d7.HELDOUT]
    return P


def gap(train_rows, rows):
    tr_types = Counter()
    tr_pairs = Counter()
    max_fi = max_fo = max_pi = max_depth = 0
    for s in train_rows:
        tr_types.update(s["gate_types"])
        tr_pairs.update(s["edge_pairs"])
        max_fi = max(max_fi, max(int(k) for k in s["fanin_values"]))
        max_fo = max(max_fo, max(int(k) for k in s["fanout_values"]))
        max_pi, max_depth = max(max_pi, s["pis"]), max(max_depth, s["depth"])
    types, pairs = Counter(), Counter()
    fi_over = fo_over = n_g = n_nets = 0
    for s in rows:
        types.update(s["gate_types"])
        pairs.update(s["edge_pairs"])
        for k, v in s["fanin_values"].items():
            n_g += v
            fi_over += v if int(k) > max_fi else 0
        for k, v in s["fanout_values"].items():
            n_nets += v
            fo_over += v if int(k) > max_fo else 0
    tot = sum(types.values())
    unseen_types = {t: n for t, n in types.items() if t not in tr_types}
    unseen_pairs = {p: n for p, n in pairs.items() if p not in tr_pairs}
    trt = sum(tr_types.values())
    keys = set(types) | set(tr_types)
    tv = 0.5 * sum(abs(types.get(k, 0) / max(1, tot) - tr_types.get(k, 0) / max(1, trt)) for k in keys)
    return dict(gates=tot, unseen_type_share=sum(unseen_types.values()) / max(1, tot), unseen_types=unseen_types,
                edges=sum(pairs.values()), unseen_pair_share=sum(unseen_pairs.values()) / max(1, sum(pairs.values())),
                unseen_pairs=dict(sorted(unseen_pairs.items(), key=lambda x: -x[1])[:12]),
                type_tv_distance=tv, fanin_over_train_max=fi_over / max(1, n_g),
                fanout_over_train_max=fo_over / max(1, n_nets),
                pis_max=max(s["pis"] for s in rows), depth_max=max(s["depth"] for s in rows),
                pis_over_train_max=sum(s["pis"] > max_pi for s in rows),
                depth_over_train_max=sum(s["depth"] > max_depth for s in rows), circuits=len(rows),
                train_max=dict(fanin=max_fi, fanout=max_fo, pis=max_pi, depth=max_depth))


def site_types_in_training():
    """Gate type of the fault site of every CA training example (and vocab's)."""
    import stage6_train as s6
    import stage7_train as t7
    from stage4_build import HELDOUT_CIRCUITS
    out = {}
    for data in ("syn", "vocab", "x7"):
        circuits, train, *_ = s6.patched_load_data("syn")(list(HELDOUT_CIRCUITS))
        train, _ = t7.build_train(data, circuits, train)
        c = Counter()
        node_c = Counter()
        for e in train:
            g = circuits[e.circuit].graph
            c[g.nodes[e.fault.node].gate_type] += 1
            if e.fault.branch_to is not None:
                node_c[g.nodes[e.fault.branch_to].gate_type] += 1
        out[data] = dict(examples=len(train), site_type=dict(c), branch_reader_type=dict(node_c))
    return out


def untrained_params():
    import stage6_train as s6
    from src.graph_builder import GATE_TYPES
    rows = {}
    paths = {f"CA_s{s}": ROOT / f"results/stage6/ckpt/independent_care_sur0.1_1c_5000_s{s}_enc-topo_data-syn.pt"
             for s in range(3)}
    paths.update({f"CA10k_s{s}": ROOT / f"results/stage6_5/ckpt/independent_care_sur0.1_1c_10000_s{s}_enc-topo_data-syn.pt"
                  for s in range(3)})
    for name, p in paths.items():
        ck = torch.load(p, map_location="cpu", weights_only=False)
        seed = ck["args"]["seed"]
        st = ck["state"]
        in_dim = st["encoder.input_proj.weight"].shape[1]
        init = s6.make_policy("topo", "independent", in_dim, seed).state_dict()
        W0, W = init["encoder.input_proj.weight"], st["encoder.input_proj.weight"]
        col = {t: float((W[:, i] - W0[:, i]).abs().max()) for i, t in enumerate(GATE_TYPES)}
        nt = len(GATE_TYPES)
        phi = {}
        for sweep in ("fwd", "bwd"):
            P0, P = init[f"encoder.{sweep}.phi.weight"], st[f"encoder.{sweep}.phi.weight"]
            moved = (P - P0).abs().max(1).values
            for t, ti in ((t, i) for i, t in enumerate(GATE_TYPES)):
                idx = [ti * nt + j for j in range(nt)] + [j * nt + ti for j in range(nt)]
                phi[f"{sweep}:{t}"] = float(moved[idx].max())
        rows[name] = dict(input_proj_col_change=col, phi_row_change=phi,
                          types_at_init=[t for t, v in col.items() if v == 0.0])
    return rows


def main():
    d7.OUT.mkdir(parents=True, exist_ok=True)
    from src.yosys_parser import yosys_version
    rep = dict(yosys=yosys_version(), pools={}, circuits={})
    rows = {}
    for pool, members in pools().items():
        rep["pools"][pool] = [f"{c}@{r}" for c, r in members]
        for c, r in members:
            k = f"{c}@{r}"
            if k in rows:
                continue
            try:
                rows[k] = summary(d7.graph(c, r), r)
            except Exception as ex:                     # a representation not built yet
                rows[k] = dict(error=repr(ex)[:200])
            print(pool, k, rows[k].get("nodes"), rows[k].get("depth"), flush=True)
    rep["circuits"] = rows
    ok = lambda ks: [rows[k] for k in ks if "error" not in rows[k]]
    train_rows = ok(rep["pools"]["train(CA)"])
    rep["gap"] = {p: gap(train_rows, ok(ks)) for p, ks in rep["pools"].items() if ok(ks)}
    mx_pi = max(s["pis"] for s in train_rows)
    mx_d = max(s["depth"] for s in train_rows)
    rep["v7_large"] = sorted(k.split("@")[0] for k in rep["pools"]["V7 techmap"]
                             if "error" not in rows[k] and (rows[k]["pis"] > mx_pi or rows[k]["depth"] > mx_d))
    rep["train_max"] = dict(pis=mx_pi, depth=mx_d)
    rep["site_types"] = site_types_in_training()
    rep["untrained"] = untrained_params()
    (d7.OUT / "coverage.json").write_text(json.dumps(rep, indent=1))
    write_md(rep)
    print("COVERAGE_DONE", flush=True)


def write_md(rep):
    L = ["# Stage 7 coverage (generated by scripts/stage7_coverage.py)", "",
         f"Yosys: {rep['yosys']}", "", "## Representation gap against CA's training netlists", "",
         "| pool | circuits | gates | unseen gate types | unseen (reader, driver) pairs | type TV | fan-in > train max | fan-out > train max | max PIs | max depth |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for p, g in rep["gap"].items():
        L.append(f"| {p} | {g['circuits']} | {g['gates']} | {100 * g['unseen_type_share']:.1f}% "
                 f"{', '.join(f'{t} {n}' for t, n in g['unseen_types'].items())} | {100 * g['unseen_pair_share']:.1f}% | "
                 f"{g['type_tv_distance']:.2f} | {100 * g['fanin_over_train_max']:.1f}% | "
                 f"{100 * g['fanout_over_train_max']:.1f}% | {g['pis_max']} | {g['depth_max']} |")
    L += ["", f"Training maxima: {rep['train_max']}. V7 circuits larger than every training circuit: "
          f"{', '.join(rep['v7_large'])}", "", "## Per circuit", "",
          "| circuit | rep | nodes | gates | wires | PIs | POs | depth | gate types | fan-in mean / max | fan-out mean / max | faults (stem 0/1, branch 0/1) | cone median | cone depth median |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, s in rep["circuits"].items():
        if "error" in s:
            L.append(f"| {k} | | {s['error']} |")
            continue
        f = s["faults"]
        L.append(f"| {k.split('@')[0]} | {s['rep']} | {s['nodes']} | {s['gates']} | {s['edges']} | {s['pis']} | {s['pos']} | "
                 f"{s['depth']} | {' '.join(f'{t}:{n}' for t, n in s['gate_types'].items())} | "
                 f"{s['fanin']['mean']:.2f} / {s['fanin']['max']:.0f} | {s['fanout']['mean']:.2f} / {s['fanout']['max']:.0f} | "
                 f"{f['stem_sa0']}/{f['stem_sa1']}, {f['branch_sa0']}/{f['branch_sa1']} | "
                 f"{s['fault_sample']['cone']['median']:.0f} | {s['fault_sample']['cone_depth']['median']:.0f} |")
    L += ["", "## Training examples by fault-site gate type", ""]
    for data, v in rep["site_types"].items():
        L.append(f"* {data} ({v['examples']} examples): " + ", ".join(f"{t} {n}" for t, n in sorted(v["site_type"].items())))
    L += ["", "## Did CA ever train its NAND / NOR parameters?", "",
          "Largest absolute change from the exact initial value (same seed, same code path).", "",
          "| checkpoint | input column NAND | NOR | XNOR | AND | OR | phi rows NAND (fwd/bwd) | NOR (fwd/bwd) | types still at init |",
          "|---|---|---|---|---|---|---|---|---|"]
    for n, r in rep["untrained"].items():
        c, p = r["input_proj_col_change"], r["phi_row_change"]
        L.append(f"| {n} | {c['NAND']:.3g} | {c['NOR']:.3g} | {c['XNOR']:.3g} | {c['AND']:.3g} | {c['OR']:.3g} | "
                 f"{p['fwd:NAND']:.3g} / {p['bwd:NAND']:.3g} | {p['fwd:NOR']:.3g} / {p['bwd:NOR']:.3g} | "
                 f"{', '.join(r['types_at_init'])} |")
    (d7.OUT / "coverage.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
