"""Stage 7: exact cell rewrites and fault maps, generated-circuit validity and pool
isolation, coverage arithmetic, validation-only selection, no test leakage, seeds,
aggregation, and Stage 4.5's --eval-only mode."""

from __future__ import annotations

import itertools
import json
import random
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from src.bench import eval_bench_words, parse_bench  # noqa: E402
from src.cell_rewrite import (FaultMap, check_equivalent, check_mapping, merge_inverters,  # noqa: E402
                              split_inverting)
from src.fault import Fault, StuckAt, enumerate_faults  # noqa: E402
from src.graph_builder import build_graph  # noqa: E402
from src.podem import pi_order, to_pattern  # noqa: E402
from src.simulate import detects  # noqa: E402
from src.yosys_parser import load_netlist  # noqa: E402

BUILT = (ROOT / "build" / "stage7" / "native" / "synth").exists()


def graph_of(doc, tmp_path, name):
    p = tmp_path / f"{name}.json"
    p.write_text(json.dumps(doc))
    return build_graph(load_netlist(p))


def exhaustive_sigs(g, faults):
    names = [g.nodes[p].name for p in pi_order(g)]
    out = []
    for f in faults:
        s = 0
        for i, v in enumerate(itertools.product((0, 1), repeat=len(names))):
            if detects(g, f, dict(zip(names, v))):
                s |= 1 << i
        out.append(s)
    return out


@pytest.fixture(scope="module")
def c17_pair(synth, tmp_path_factory):
    """(techmap graph, native graph, FaultMap) for c17."""
    tmp = tmp_path_factory.mktemp("c17rw")
    _, _, path = synth("c17", "techmap")
    doc = json.loads(Path(path).read_text())
    native, inner = merge_inverters(doc)
    t = build_graph(load_netlist(path))
    n = graph_of(native, tmp, "c17_native")
    return t, n, FaultMap(n, t, inner)


# ---------------------------------------------------------------- rewrites

def test_merging_techmap_c17_gives_the_published_6_nand_netlist(c17_pair):
    t, n, fm = c17_pair
    gates = sorted(x.gate_type for x in n.nodes if x.kind == "GATE")
    assert gates == ["NAND"] * 6
    assert len(fm.inner_of) == 6
    assert len(enumerate_faults(n)) == 34          # the ISCAS-85 literature's uncollapsed count
    assert check_equivalent(t, n) == 0


def test_fault_map_is_exact_in_both_directions(c17_pair):
    """Every native fault maps to a techmap fault with the identical detection set over
    ALL 32 input vectors, and every techmap fault (inner nets included) maps back."""
    t, n, fm = c17_pair
    fn = enumerate_faults(n)
    ft = enumerate_faults(t)
    assert exhaustive_sigs(n, fn) == exhaustive_sigs(t, [fm.to_split(f) for f in fn])
    back = [fm.to_merged(f) for f in ft]
    assert exhaustive_sigs(t, ft) == exhaustive_sigs(n, back)
    flipped = [(a, b) for a, b in zip(ft, back) if int(a.stuck_at) != int(b.stuck_at)]
    assert len(flipped) == 2 * 6                   # both polarities of the 6 inner AND nets
    assert all(t.nodes[a.node].out_bit in fm.outer_of and a.branch_to is None for a, _ in flipped)
    assert {fm.to_merged(fm.to_split(f)) for f in fn} == set(fn)   # round trip


def test_split_of_the_gates_flow_is_exact(synth, tmp_path):
    for circuit in ("c17", "mux_xor"):
        _, _, path = synth(circuit, "gates")
        doc = json.loads(Path(path).read_text())
        dec, inner = split_inverting(doc)
        g = build_graph(load_netlist(path))
        s = graph_of(dec, tmp_path, f"{circuit}_dec")
        assert not any(x.gate_type in ("NAND", "NOR", "XNOR") for x in s.nodes)
        assert check_equivalent(g, s) == 0
        fm = FaultMap(g, s, inner)
        fg = enumerate_faults(g)
        assert exhaustive_sigs(g, fg) == exhaustive_sigs(s, [fm.to_split(f) for f in fg])
        fs = enumerate_faults(s)
        assert exhaustive_sigs(s, fs) == exhaustive_sigs(g, [fm.to_merged(f) for f in fs])
        again, _ = merge_inverters(dec)
        types = lambda d: sorted(c["type"] for c in next(iter(d["modules"].values()))["cells"].values())
        assert types(again) == types(doc)          # split then merge restores the cell multiset


def test_equivalence_and_mapping_checks_catch_errors(c17_pair, synth, tmp_path):
    t, n, fm = c17_pair
    _, _, path = synth("c17", "techmap")
    native, _ = merge_inverters(json.loads(Path(path).read_text()))
    cells = next(iter(native["modules"].values()))["cells"]
    cells[sorted(cells)[0]]["type"] = "$_AND_"     # break one gate
    assert check_equivalent(t, graph_of(native, tmp_path, "broken")) > 0
    f = enumerate_faults(n)[0]
    wrong = fm.to_split(Fault(f.node, StuckAt(1 - int(f.stuck_at)), f.branch_to))
    assert check_mapping(n, [f], t, [wrong]) == 1


def test_transfer_verifies_the_target(c17_pair):
    from stage7_build import transfer
    from src.vector_data import build_examples, circuit_tensors
    t, n, fm = c17_pair
    ctt, ctn = circuit_tensors(t), circuit_tensors(n)
    ex = [e for e in build_examples(ctt, enumerate_faults(t)) if e.status == "detected"][0]
    good = transfer(ctn, "c17@native", ex, fm.to_merged(ex.fault))
    assert torch.equal(good.target, ex.target) and torch.equal(good.care, ex.care)
    names = [t.nodes[p].name for p in pi_order(t)]
    bad = None
    for v in itertools.product((0, 1), repeat=len(names)):
        if not detects(t, ex.fault, dict(zip(names, v))):
            bad = dict(zip(names, v))
            break
    ex.cube = bad
    with pytest.raises(AssertionError):
        transfer(ctn, "c17@native", ex, fm.to_merged(ex.fault))


def test_detect_lanes_equals_detects_pair_by_pair(synth):
    """The bit-parallel evaluator (one fault and one vector per lane) agrees with
    simulate.detects on every (fault, vector) pair: c17 exhaustively, and random pairs
    (stem and branch faults, both polarities) on the gates and techmap netlists."""
    from src.simulate import detect_lanes
    for circuit, flow, n in (("c17", "techmap", None), ("c17", "gates", None), ("mux_xor", "techmap", 300),
                             ("mux_xor", "gates", 300)):
        g = synth(circuit, flow)[0]
        faults = enumerate_faults(g)
        k = len(pi_order(g))
        if n is None:
            pairs = [(f, list(v)) for f in faults for v in itertools.product((0, 1), repeat=k)]
        else:
            rng = random.Random(7)
            pairs = [(rng.choice(faults), [rng.getrandbits(1) for _ in range(k)]) for _ in range(n)]
        got, good = detect_lanes(g, [f for f, _ in pairs], [v for _, v in pairs])
        ref = [int(detects(g, f, to_pattern(g, v))) for f, v in pairs]
        assert got == ref, (circuit, flow)
        assert sum(ref) > 0 and sum(ref) < len(ref)


# ---------------------------------------------------------------- generated circuits

def eval_b(b, tmp_path, words, width):
    p = tmp_path / f"{b.name}.bench"
    p.write_text(b.text())
    bench = parse_bench(p)
    v = eval_bench_words(bench, {i: words[i] for i in bench.inputs}, width)
    return [v[o] for o in bench.outputs]


def bitsof(words, names, k):
    return sum(((words[n] >> k) & 1) << i for i, n in enumerate(names))


@pytest.mark.parametrize("make", ["rca4", "cmp5", "alu3", "mux2", "prio6", "mult3"])
def test_composition_variants_compute_the_same_function(make, tmp_path):
    from src import synth_circuits as sc
    from src.synth7 import nandify, norify
    b = {"rca4": sc.rca(4), "cmp5": sc.cmp(5), "alu3": sc.alu(3), "mux2": sc.mux(2), "prio6": sc.prio(6),
         "mult3": sc.mult(3)}[make]
    rng = random.Random(0)
    W = 512
    words = {i: rng.getrandbits(W) for i in b.ins}
    ref = eval_b(b, tmp_path, words, W)
    for rw in (nandify, norify):
        c = rw(b, f"{b.name}_{rw.__name__}")
        assert c.ins == b.ins and c.outs == b.outs
        assert eval_b(c, tmp_path, words, W) == ref
    assert not any(" = AND(" in ln or " = OR(" in ln or " = XOR(" in ln for ln in nandify(b, "x").lines)
    assert not any(" = AND(" in ln or " = NAND(" in ln or " = XOR(" in ln for ln in norify(b, "y").lines)


def test_x7_arithmetic_generators_are_correct(tmp_path):
    from src.synth7 import barrel, cla, ham, ksa, pop, sort, wal
    rng = random.Random(1)
    W = 256
    for n in (5, 8, 13):
        for gen in (cla, ksa):
            b = gen(n)
            words = {i: rng.getrandbits(W) for i in b.ins}
            out = eval_b(b, tmp_path, words, W)
            for k in range(W):
                a = bitsof(words, [f"a{i}" for i in range(n)], k)
                y = bitsof(words, [f"b{i}" for i in range(n)], k)
                c = (words["cin"] >> k) & 1
                assert sum(((o >> k) & 1) << i for i, o in enumerate(out)) == a + y + c, (gen.__name__, n)
    for n in (3, 5):
        b = wal(n)
        words = {i: rng.getrandbits(W) for i in b.ins}
        out = eval_b(b, tmp_path, words, W)
        for k in range(W):
            a = bitsof(words, [f"a{i}" for i in range(n)], k)
            y = bitsof(words, [f"b{i}" for i in range(n)], k)
            assert sum(((o >> k) & 1) << i for i, o in enumerate(out)) == a * y
    b = pop(11)
    words = {i: rng.getrandbits(W) for i in b.ins}
    out = eval_b(b, tmp_path, words, W)
    for k in range(W):
        assert sum(((o >> k) & 1) << i for i, o in enumerate(out)) == sum((words[f"x{i}"] >> k) & 1 for i in range(11))
    b = sort(8)
    words = {i: rng.getrandbits(W) for i in b.ins}
    out = eval_b(b, tmp_path, words, W)
    for k in range(W):
        got = [(o >> k) & 1 for o in out]
        assert got == sorted(got) and sum(got) == sum((words[f"x{i}"] >> k) & 1 for i in range(8))
    b = barrel(8)
    words = {i: rng.getrandbits(W) for i in b.ins}
    out = eval_b(b, tmp_path, words, W)
    for k in range(W):
        x = [(words[f"x{i}"] >> k) & 1 for i in range(8)]
        s = bitsof(words, [f"s{j}" for j in range(3)], k)
        assert [(o >> k) & 1 for o in out] == [x[(i - s) % 8] for i in range(8)]
    b = ham(11)                                     # 15-bit Hamming code: decode corrects one flip
    pos = range(1, 16)
    data_pos = [i for i in pos if i & (i - 1)]
    for trial in range(40):
        data = [rng.getrandbits(1) for _ in data_pos]
        cw = {i: 0 for i in pos}
        cw.update(dict(zip(data_pos, data)))
        for j in range(4):
            cw[1 << j] = sum(cw[i] for i in pos if (i >> j) & 1 and i != 1 << j) & 1
        err = rng.choice([0] + list(pos))
        if err:
            cw[err] ^= 1
        words = {f"y{i}": cw[i] for i in pos}
        out = eval_b(b, tmp_path, words, 1)
        assert out[:-1] == data and out[-1] == (1 if err else 0)


def test_pools_are_disjoint_and_cover_the_eight_families():
    from src.synth7 import V7_FAMILY, V7_VARIANTS, X7_FAMILY, disjointness, v7_catalogue, x7_catalogue
    from src.synth_circuits import VALIDATION, catalogue
    assert all(v == 0 for v in disjointness().values())
    assert set(V7_FAMILY.values()) == {"rca", "mult", "cmp", "mux", "parity", "alu", "prio", "rand"}
    assert len(set(X7_FAMILY.values())) == 8 and not set(X7_FAMILY.values()) & set(V7_FAMILY.values())
    assert all(V7_FAMILY[v] == V7_FAMILY[base] for v, base in V7_VARIANTS.items())
    v7, x7, tr = set(v7_catalogue()), set(x7_catalogue()), set(catalogue())
    assert not (v7 & x7) and not (v7 & tr) and not (x7 & tr) and not (v7 & set(VALIDATION))
    assert len(v7) == 31 and len(x7) == 24
    a, b = v7_catalogue(), v7_catalogue()            # deterministic
    assert all(a[k].text() == b[k].text() for k in a)


@pytest.mark.skipif(not BUILT, reason="Stage 7 datasets not built")
def test_no_v7_or_heldout_circuit_in_any_stage7_training_set():
    import stage6_train as s6
    import stage7_data as d7
    import stage7_train as t7
    from src.synth7 import v7_catalogue
    from src.synth_circuits import VALIDATION
    banned = set(v7_catalogue()) | set(d7.HELDOUT) | set(VALIDATION)
    for data in ("syn", "vocab", "x7"):
        circuits, train, val, test, held, _ = s6.patched_load_data("syn")(list(d7.HELDOUT))
        tr, _ = t7.build_train(data, circuits, train)
        assert not ({d7.split_key(e.circuit)[0] for e in tr} & banned), data
        assert not ({e.key for e in tr} & {e.key for e in test + val})
        if data == "vocab":
            assert len(tr) == len(train)               # same count, half the generated ones re-represented
            assert sum("@native" in e.circuit for e in tr) > 0


# ---------------------------------------------------------------- coverage / aggregation

def test_gap_counts_unseen_types_and_pairs():
    from stage7_coverage import gap
    train = [dict(gate_types={"AND": 3, "NOT": 1}, edge_pairs={"AND<-PI": 6, "NOT<-AND": 1},
                  fanin_values={"2": 3, "1": 1}, fanout_values={"1": 4}, pis=2, depth=3)]
    ev = [dict(gate_types={"AND": 1, "NAND": 3}, edge_pairs={"NAND<-PI": 6, "AND<-NAND": 2},
               fanin_values={"2": 3, "3": 1}, fanout_values={"1": 2, "2": 2}, pis=5, depth=2)]
    g = gap(train, ev)
    assert g["unseen_type_share"] == 0.75 and g["unseen_types"] == {"NAND": 3}
    assert g["unseen_pair_share"] == 1.0
    assert g["fanin_over_train_max"] == 0.25 and g["fanout_over_train_max"] == 0.5
    assert g["pis_over_train_max"] == 1 and g["depth_over_train_max"] == 0
    assert abs(g["type_tv_distance"] - 0.75) < 1e-12


def test_family_metric_is_family_balanced_and_macro():
    import stage7_select as sel
    from src.synth7 import V7_FAMILY
    rca = [c for c in V7_FAMILY if V7_FAMILY[c] == "rca"]
    mux = [c for c in V7_FAMILY if V7_FAMILY[c] == "mux"]
    pc = {**{c: 1.0 for c in rca}, **{c: 0.0 for c in mux}}
    assert sel.family_metric(pc) == 0.5            # two families, equal weight whatever their size
    rec = {"sets": {f"v7:techmap:{rca[0]}": {"det_bits": "1100"}, f"v7:techmap:{rca[1]}": {"det_bits": "10"}}}
    assert sel.v7_per_circuit(rec, "techmap") == {rca[0]: 0.5, rca[1]: 0.5}


# ---------------------------------------------------------------- selection / leakage

def _fake_val(cid, seed, bits):
    from src.synth7 import V7_FAMILY
    sets = {f"v7:{f}:{c}": {"det_bits": bits} for c in V7_FAMILY for f in ("techmap", "aig", "gates")}
    sets.update({"val": {"det_bits": "10"}, "synval:syn_rca12": {"det_bits": "1"},
                 "reflow:aig:c17": {"det_bits": "0"}})
    return {"id": cid, "spec": {"which": "best", "seed": seed}, "sets": sets}


def test_selection_reads_validation_only_and_picks_the_best_M(tmp_path, monkeypatch):
    import stage7_select as sel
    monkeypatch.setattr(sel, "VAL", tmp_path)
    ids = {"CA10k@2500": "s65/independent_care_sur0.1_1c_10000_s{}_enc-topo_data-syn_at2500",
           "CA5k": "s6/independent_care_sur0.1_1c_5000_s{}_enc-topo_data-syn",
           "CA10k": "s65/independent_care_sur0.1_1c_10000_s{}_enc-topo_data-syn"}
    score = {"CA10k@2500": "1100", "CA5k": "1000", "CA10k": "1110"}
    for cfg, pat in ids.items():
        for s in range(3):
            r = _fake_val(pat.format(s), s, score[cfg])
            (tmp_path / f"{cfg}_{s}.json").write_text(json.dumps(r))
    res = sel.phase1(sel.load_val(), None)
    assert res["chosen"] == "CA10k" and res["per_seed_choice"] == {0: "CA10k", 1: "CA10k", 2: "CA10k"}
    bad = _fake_val("s6/x", 0, "1")
    bad["sets"]["test-circuit:c2670"] = {"det_bits": "1"}
    (tmp_path / "bad.json").write_text(json.dumps(bad))
    with pytest.raises(AssertionError):
        sel.load_val()
    src = (ROOT / "scripts" / "stage7_select.py").read_text()
    assert '/ "test"' not in src and "TEST" not in src


def test_stage7_trainer_scores_no_test_set(monkeypatch):
    import stage45_train as s45
    import stage7_train as t7
    called = {}
    for name in ("make_policy", "load_data", "eval_sets", "permutation_check", "failure_report", "OUT", "BUILD"):
        monkeypatch.setattr(s45, name, getattr(s45, name))      # restored after the test
    monkeypatch.setattr(s45, "main", lambda: called.setdefault("argv", list(sys.argv)))
    monkeypatch.setattr(sys, "argv", ["x", "--data", "syn", "--", "--steps", "10", "--seed", "3"])
    t7.main()
    assert s45.eval_sets(["anything"], {"c2670": ["x"]}) == {"test-fault": []}
    assert "skipped" in s45.permutation_check(None, ["x"], None, None)
    assert "_enc-topo_data-syn" in called["argv"][called["argv"].index("--tag") + 1]


def test_test_mode_refuses_without_a_frozen_selection(tmp_path, monkeypatch):
    import stage7_eval as e7
    monkeypatch.setattr(e7, "SELECTION", tmp_path / "selection.json")
    monkeypatch.setattr(e7, "candidates", lambda: {})
    monkeypatch.setattr(sys, "argv", ["x", "--mode", "test"])
    with pytest.raises(SystemExit):
        e7.main()


def test_vocab_half_is_fixed_and_independent_of_the_model_seed():
    from stage7_train import _half
    a, b = _half(400, "syn_rca8"), _half(400, "syn_rca8")
    assert a == b and len(a) == 200 and _half(400, "syn_rca16") != a
    assert _half(7, "x") == _half(7, "x") and len(_half(7, "x")) == 3


def test_policies_are_reproducible_per_seed():
    import stage6_train as s6
    a = s6.make_policy("topo", "independent", 31, 4).state_dict()
    b = s6.make_policy("topo", "independent", 31, 4).state_dict()
    c = s6.make_policy("topo", "independent", 31, 5).state_dict()
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert any(not torch.equal(a[k], c[k]) for k in a)


@pytest.mark.skipif(not (ROOT / "results/stage6_5/ckpt/independent_care_sur0.1_1c_10000_s0_enc-topo_data-syn_at2500.pt").exists(),
                    reason="Stage 6.5 snapshots not present")
def test_snapshot_best_and_current_weights_load_through_the_stage7_loader():
    import stage7_eval as e7
    p = ROOT / "results/stage6_5/ckpt/independent_care_sur0.1_1c_10000_s0_enc-topo_data-syn_at2500.pt"
    ck = torch.load(p, map_location="cpu", weights_only=False)
    for which, key in (("best", "state"), ("current", "current")):
        spec = e7.describe("s65", p, which)
        pol = e7.load_any_policy(spec, 31, torch.device("cpu"))
        assert all(torch.equal(v, ck[key][k]) for k, v in pol.state_dict().items())
        assert spec["point"] == 2500 and spec["encoder"] == "topo" and spec["data"] == "syn"


# ---------------------------------------------------------------- --eval-only

def test_eval_only_reproduces_the_final_evaluation(synth, tmp_path, monkeypatch):
    """Train 4 steps on c17, then rebuild the run JSON with --eval-only from the saved
    checkpoint: every detection bit and summary is identical."""
    import stage45_train as s45
    from src.vector_data import build_examples, circuit_tensors, split_by_site
    g = synth("c17", "techmap")[0]
    ct = circuit_tensors(g)
    ct.name = "c17"
    exs = [e for e in build_examples(ct, enumerate_faults(g)) if e.status == "detected"]
    for e in exs:
        e.circuit = "c17"
    tr, va, te = split_by_site(exs, seed=0)
    monkeypatch.setattr(s45, "load_data", lambda held: ({"c17": ct}, tr, va, te, {}, {}))
    monkeypatch.setattr(s45, "OUT", tmp_path)
    monkeypatch.setattr(s45, "BUILD", tmp_path)
    base = ["x", "--steps", "4", "--eval-every", "2", "--device", "cpu", "--seed", "0", "--tag", "_t"]
    monkeypatch.setattr(sys, "argv", base)
    s45.main()
    run = "independent_care_4_s0_t"
    first = json.loads((tmp_path / f"{run}.json").read_text())
    (tmp_path / f"{run}.json").rename(tmp_path / "first.json")
    monkeypatch.setattr(sys, "argv", base + ["--eval-only", str(tmp_path / "ckpt" / f"{run}.pt")])
    s45.main()
    second = json.loads((tmp_path / f"{run}.json").read_text())
    for k in ("test-fault", "val", "train(sample)"):
        a, b = first["results"][k], second["results"][k]
        assert a.get("det_bits") == b.get("det_bits") and a["detection"] == b["detection"]
    assert second["eval_only"] and second["best_step"] == first["best_step"]
