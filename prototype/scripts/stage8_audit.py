"""Stage 8, Tasks 1-2: audit Stage 7's data and the Stage 8 training sets, exactly.

    python scripts/stage8_audit.py            # -> results/stage8/audit.json

  split      for every training condition (syn, vocab, gatesmix, x7, x7gm): no training
             example's circuit (any representation) is a held-out test circuit, a Stage 6
             validation circuit, a V7 / R8 / diagnostic circuit; the training fault keys and
             wire sites are disjoint from the familiar test and validation faults; every
             non-techmap training example belongs to a generated TRAINING circuit (no
             synthesis flow of a test or validation circuit is trained on).
  same_data  Stage 8's gatesmix list equals Stage 7's (the run's data_gatesmix.json: count,
             circuit list, per-circuit split), so seeds 1-2 complete the same condition.
  rebuild    the box rebuilt Stage 6.5 / 7 data from scratch; per-circuit detected /
             redundant / aborted counts are compared with the committed build records.
  vocab      gate types in every condition's training graphs (nodes and fault sites),
             NAND / NOR / XNOR separately.
  weights    for every CA-architecture checkpoint of Stages 6-8: the largest change of each
             gate type's input-projection column and phi rows from the exact initial value
             (rebuilt with the checkpoint's seed through the same code path). A type whose
             column is unchanged to the bit never received gradient.
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import stage8_data as d8  # noqa: E402
import stage7_data as d7  # noqa: E402

LOG = Path("/kaggle/working/logs8")


def training_lists():
    import stage6_train as s6
    import stage8_train as t8
    from stage4_build import HELDOUT_CIRCUITS
    out = {}
    for data in ("syn", "gatesmix", "x7", "x7gm"):   # vocab: Stage 7 asserted it (native data not rebuilt here)
        circuits, train, val, test, held, _ = s6.patched_load_data("syn")(list(HELDOUT_CIRCUITS))
        train, info = t8.build_train(data, circuits, train)
        out[data] = (circuits, train, val, test, held, info)
    return out


def split_check(lists):
    from src.synth7 import v7_catalogue
    from src.synth_circuits import VALIDATION, catalogue
    from src import real8
    forbidden = set(d7.HELDOUT) | set(VALIDATION) | set(v7_catalogue()) | set(d8.names()) \
        | set(d8.diag_catalogue())
    syn_train = {c for c in catalogue() if c not in VALIDATION}
    res = {}
    for data, (circuits, train, val, test, held, _) in lists.items():
        bases = {d7.split_key(e.circuit)[0] for e in train}
        reps = Counter(d7.split_key(e.circuit)[1] for e in train)
        nontech = {d7.split_key(e.circuit)[0] for e in train if "@" in e.circuit}
        tkeys = {(e.circuit, e.fault.node, int(e.fault.stuck_at), e.fault.branch_to) for e in train
                 if "@" not in e.circuit}
        tsites = {e.site for e in train if "@" not in e.circuit}
        tnodes = {(e.circuit, e.fault.node) for e in train if "@" not in e.circuit}
        def keys(xs):
            return {(e.circuit, e.fault.node, int(e.fault.stuck_at), e.fault.branch_to) for e in xs}
        def sites(xs):
            # the split's unit (vector_data.split_by_site): one WIRE = (circuit, node, branch);
            # a stem and each of its branches are different wires
            return {e.site for e in xs}
        def nodes(xs):
            return {(e.circuit, e.fault.node) for e in xs}
        r = dict(n=len(train), reps=dict(reps), circuits=len(bases),
                 forbidden_circuits=sorted(bases & forbidden),
                 nontechmap_outside_syn_train=sorted(nontech - syn_train),
                 r8_in_training=sorted(b for b in bases if b.startswith(real8.PREFIX)),
                 test_key_overlap=len(tkeys & keys(test)), val_key_overlap=len(tkeys & keys(val)),
                 test_site_overlap=len(tsites & sites(test)), val_site_overlap=len(tsites & sites(val)),
                 test_node_overlap_info=len(tnodes & nodes(test)), test_nodes=len(nodes(test)),
                 heldout_in_circuits=sorted(c for c in held if c in bases))
        r["ok"] = not (r["forbidden_circuits"] or r["nontechmap_outside_syn_train"] or r["r8_in_training"]
                       or r["test_key_overlap"] or r["val_key_overlap"] or r["test_site_overlap"]
                       or r["val_site_overlap"] or r["heldout_in_circuits"])
        res[data] = r
    return res


def vocab_counts(lists):
    from src.graph_builder import GATE_TYPES
    out = {}
    for data, (circuits, train, *_rest) in lists.items():
        used = sorted({e.circuit for e in train})
        nodes = Counter()
        for c in used:
            g = circuits[c].graph
            nodes.update(n.gate_type for n in g.nodes)
        site = Counter()
        reader = Counter()
        for e in train:
            g = circuits[e.circuit].graph
            site[g.nodes[e.fault.node].gate_type] += 1
            if e.fault.branch_to is not None:
                reader[g.nodes[e.fault.branch_to].gate_type] += 1
        out[data] = dict(examples=len(train), node_types={t: nodes.get(t, 0) for t in GATE_TYPES},
                         site_types={t: site.get(t, 0) for t in GATE_TYPES},
                         branch_reader_types={t: reader.get(t, 0) for t in GATE_TYPES})
    return out


def same_data():
    a = json.loads((d7.OUT / "runs" / "data_gatesmix.json").read_text())
    p = d8.OUT / "runs" / "data_gatesmix.json"
    if not p.exists():
        return dict(available=False)
    b = json.loads(p.read_text())
    return dict(available=True, n_train=(a["n_train"], b["n_train"]), circuits_equal=a["circuits"] == b["circuits"],
                per_circuit_equal=a["per_circuit"] == b["per_circuit"],
                ok=a["n_train"] == b["n_train"] and a["circuits"] == b["circuits"] and a["per_circuit"] == b["per_circuit"])


def rebuild():
    pairs = {"flow_gates_build": d7.OUT.parent / "stage6_5" / "flow_gates_build.json",
             "flow_aig_build": d7.OUT.parent / "stage6_5" / "flow_aig_build.json",
             "flow_gates_map": d7.OUT.parent / "stage6_5" / "flow_gates_map.json",
             "flow_aig_map": d7.OUT.parent / "stage6_5" / "flow_aig_map.json",
             "build_x7": d7.OUT / "build_x7.json", "build_v7": d7.OUT / "build_v7.json",
             "build_v7der": d7.OUT / "build_v7der.json", "build_reflow": d7.OUT / "build_reflow.json",
             "build_iscas_native": d7.OUT / "build_iscas_native.json",
             "build_iscas_gatesdec": d7.OUT / "build_iscas_gatesdec.json"}
    keys = ("detected", "redundant", "aborted", "n", "faults_total", "faults_used", "signature_mismatch",
            "equivalence_po_mismatch", "polarity_flipped", "rewritten_cells")
    out = {}
    for name, committed in pairs.items():
        box = LOG / f"{name}_box.json"
        if not box.exists() or not committed.exists():
            out[name] = dict(available=False)
            continue
        a, b = json.loads(committed.read_text()), json.loads(box.read_text())

        def rows(d):
            rs = d.get("rows") or d.get("circuits") or []
            if isinstance(rs, dict):
                rs = [dict(v, circuit=k) for k, v in rs.items()]
            return {(r.get("circuit"), r.get("rep", r.get("flow", ""))): {k: r.get(k) for k in keys if k in r}
                    for r in rs if isinstance(r, dict)}
        ra, rb = rows(a), rows(b)
        diff = [k for k in ra if k in rb and ra[k] != rb[k]]
        out[name] = dict(available=True, rows_committed=len(ra), rows_box=len(rb),
                         missing=len(set(ra) ^ set(rb)), differing=len(diff), examples=[str(k) for k in diff[:5]],
                         ok=not diff and set(ra) == set(rb) and len(ra) > 0)
    return out


def weights():
    import stage6_train as s6
    from src.graph_builder import GATE_TYPES
    paths = {}
    for s in range(3):
        paths[f"CA_s{s}"] = ROOT / f"results/stage6/ckpt/independent_care_sur0.1_1c_5000_s{s}_enc-topo_data-syn.pt"
        paths[f"CA10k_s{s}"] = ROOT / f"results/stage6_5/ckpt/independent_care_sur0.1_1c_10000_s{s}_enc-topo_data-syn.pt"
        for data in ("vocab", "x7", "gatesmix"):
            paths[f"{data}_s{s}"] = ROOT / f"results/stage7/ckpt/independent_care_sur0.1_1c_5000_s{s}_enc-topo_data-{data}.pt"
    for p in sorted((ROOT / "build" / "stage8" / "ckpt").glob("*_5000_s?_enc-topo_data-*.pt")):
        m = re.search(r"_5000_s(\d)_enc-topo_data-(gatesmix|x7gm)$", p.stem)
        if m:                                                   # final weights only
            paths[f"{m.group(2)}_s{m.group(1)}_stage8"] = p
    rows = {}
    nt = len(GATE_TYPES)
    for name, p in paths.items():
        if not p.exists():
            continue
        ck = torch.load(p, map_location="cpu", weights_only=False)
        seed = ck["args"]["seed"]
        rec = {}
        for which in ("state", "current"):
            st = ck.get(which)
            if st is None:
                continue
            in_dim = st["encoder.input_proj.weight"].shape[1]
            init = s6.make_policy("topo", "independent", in_dim, seed).state_dict()
            W0, W = init["encoder.input_proj.weight"], st["encoder.input_proj.weight"]
            col = {t: float((W[:, i] - W0[:, i]).abs().max()) for i, t in enumerate(GATE_TYPES)}
            phi = {}
            for sweep in ("fwd", "bwd"):
                P0, P = init[f"encoder.{sweep}.phi.weight"], st[f"encoder.{sweep}.phi.weight"]
                moved = (P - P0).abs().max(1).values
                for ti, t in enumerate(GATE_TYPES):
                    idx = [ti * nt + j for j in range(nt)] + [j * nt + ti for j in range(nt)]
                    phi[f"{sweep}:{t}"] = float(moved[idx].max())
            rec[which] = dict(input_proj_col_change=col, phi_row_change=phi,
                              types_at_init=[t for t, v in col.items() if v == 0.0])
        rows[name] = dict(path=str(p.relative_to(ROOT)), **rec)
    return rows


def main():
    lists = training_lists()
    res = dict(split=split_check(lists), vocab=vocab_counts(lists), same_data=same_data(),
               rebuild=rebuild(), weights=weights())
    res["ok"] = all(v["ok"] for v in res["split"].values())
    d8.OUT.mkdir(parents=True, exist_ok=True)
    (d8.OUT / "audit.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({"split_ok": {k: v["ok"] for k, v in res["split"].items()}, "same_data": res["same_data"],
                      "rebuild": {k: v.get("ok") for k, v in res["rebuild"].items()},
                      "at_init": {k: v.get("state", {}).get("types_at_init") for k, v in res["weights"].items()}},
                     indent=1, default=str))
    print("AUDIT8_DONE", flush=True)


if __name__ == "__main__":
    main()
