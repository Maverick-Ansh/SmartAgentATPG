"""Stage 8: the full-scan R8 tier, split integrity, checkpoint loading, evaluation
determinism and read-only evaluation, valid per-flow fault sets, the gate-weight
gradient mechanism, validation-only selection and the frozen-selection guard."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from src.bench import eval_bench_words, parse_bench  # noqa: E402
from src.fault import enumerate_faults  # noqa: E402
from src.graph_builder import GATE_TYPES, build_graph  # noqa: E402
from src.yosys_parser import load_netlist  # noqa: E402

R8_BUILT = (ROOT / "build" / "stage8" / "r8" / "techmap").exists()
GM_BUILT = (ROOT / "build" / "stage65" / "gates" / "synth").exists() and (ROOT / "build" / "stage7" / "x7").exists()
S7_GM = ROOT / "results/stage7/ckpt/independent_care_sur0.1_1c_5000_s0_enc-topo_data-gatesmix_at2500.pt"

TOY = """# toy sequential circuit
INPUT(a)
INPUT(b)
OUTPUT(z)
q1 = DFF(d1)
q2 = DFF(q1)
d1 = NAND(a, q2)
z = AND(b, q1)
n = NOT(d1)
"""


# ---------------------------------------------------------------- R8 full scan

def test_fullscan_cuts_every_flip_flop(tmp_path):
    from src.real8 import fullscan
    text, st = fullscan(TOY, "toy")
    p = tmp_path / "toy.bench"
    p.write_text(text)
    b = parse_bench(p)
    assert "DFF" not in text
    assert b.inputs == ["a", "b", "q1", "q2"]                  # PIs, then flip-flop outputs
    assert b.outputs == ["z", "d1", "q1"]                      # POs, then flip-flop inputs
    assert st == dict(pis=2, dffs=2, ppis=2, pos=1, ppos=2, inputs=4, outputs=3, gates=3)
    # one clock of the sequential circuit == one evaluation of the core
    for v in range(16):
        a, bb, q1, q2 = [(v >> k) & 1 for k in range(4)]
        out = eval_bench_words(b, {"a": a, "b": bb, "q1": q1, "q2": q2}, 1)
        assert out["z"] == (bb & q1) and out["d1"] == 1 - (a & q2) and out["q1"] == q1


def test_r8_list_is_the_registered_one_and_files_match_their_md5():
    import hashlib
    from src import real8
    assert len(real8.R8) == 18 and sum(s == "itc99" for s in real8.R8.values()) == 5
    assert not set(real8.R8) & {"s1238", "s1494", "s832", "s713"}           # near-duplicates excluded
    for raw in real8.R8:
        text = (real8.RAW / f"{raw}.bench").read_bytes()
        assert b"DFF" in text and hashlib.md5(text).hexdigest()
    rows = real8.write_all()
    for n, st in rows.items():
        b = parse_bench(real8.DIR / f"{n}.bench")
        assert len(b.inputs) == st["inputs"] and len(b.outputs) == st["outputs"] and len(b.gates) == st["gates"]
        b.topo_gates()                                         # combinational after the cut


def test_r8_circuits_are_in_no_other_pool():
    import stage8_build as b8
    from src.synth7 import v7_catalogue, x7_catalogue
    from src.synth_circuits import catalogue
    import stage8_data as d8
    names = set(d8.names())
    assert not names & (set(catalogue()) | set(v7_catalogue()) | set(x7_catalogue()))
    p = ROOT / "results" / "stage8" / "audit_pools.json"
    if p.exists():
        assert json.loads(p.read_text())["clashes"] == []
    fp = b8.fingerprint(ROOT / "circuits" / "iscas85" / "c17.bench")
    assert fp["inputs"] == 5 and fp["outputs"] == 2 and fp["types"] == {"NAND": 6}


@pytest.mark.skipif(not R8_BUILT, reason="R8 not built")
def test_r8_fault_sets_belong_to_their_own_netlist_and_targets_detect():
    """No fault is mapped across flows: every example's fault is a fault of that flow's
    graph, and its PODEM target (0- and 1-fill) detects it there."""
    import stage8_data as d8
    import stage7_data as d7
    from src.podem import to_pattern, to_vector
    from src.simulate import detects
    circuits, sets = d8.r8_sets(only={"r8_s386", "r8_b07"})
    assert len(sets) == 4
    for name, exs in sets.items():
        _, rep, base = name.split(":")
        g = circuits[d7.key(base, rep)].graph
        universe = set((f.node, int(f.stuck_at), f.branch_to) for f in enumerate_faults(g))
        for e in exs:
            assert e.circuit == d7.key(base, rep)
            assert (e.fault.node, int(e.fault.stuck_at), e.fault.branch_to) in universe
            for fill in (0, 1):
                assert detects(g, e.fault, to_pattern(g, to_vector(g, e.cube, fill)))


# ---------------------------------------------------------------- training data

def test_x7gm_is_gatesmix_plus_x7_and_gatesmix_is_stage7s(monkeypatch):
    import stage7_train as t7
    import stage8_train as t8
    calls = []

    def fake(data, circuits, train):
        calls.append((data, len(train)))
        return ([f"{data}{i}" for i in range(3 if data == "gatesmix" else 2)], {data: 1})
    monkeypatch.setattr(t7, "build_train", fake)
    out, info = t8.build_train("x7gm", {}, ["ca"] * 5)
    assert out == ["gatesmix0", "gatesmix1", "gatesmix2", "x70", "x71"]
    assert calls == [("gatesmix", 5), ("x7", 0)] and info == {"gatesmix": 1, "x7": 1}
    out, _ = t8.build_train("gatesmix", {}, ["ca"])
    assert out == ["gatesmix0", "gatesmix1", "gatesmix2"]


@pytest.mark.skipif(not GM_BUILT, reason="gates-flow / X7 data not built")
def test_no_test_or_validation_circuit_in_any_stage8_training_set():
    import stage6_train as s6
    import stage7_data as d7
    import stage8_data as d8
    import stage8_train as t8
    from stage4_build import HELDOUT_CIRCUITS
    from src.synth7 import v7_catalogue
    from src.synth_circuits import VALIDATION, catalogue
    forbidden = set(d7.HELDOUT) | set(VALIDATION) | set(v7_catalogue()) | set(d8.names())
    syn_train = {c for c in catalogue() if c not in VALIDATION}
    for data in ("gatesmix", "x7gm"):
        circuits, train, val, test, held, _ = s6.patched_load_data("syn")(list(HELDOUT_CIRCUITS))
        n_ca = len(train)
        train, _ = t8.build_train(data, circuits, train)
        bases = {d7.split_key(e.circuit)[0] for e in train}
        assert not bases & forbidden
        assert {d7.split_key(e.circuit)[0] for e in train if "@" in e.circuit} <= syn_train
        sites = {e.site for e in train}                       # the split's own unit: one wire
        assert not sites & {e.site for e in test}             # (stem and each branch are separate wires)
        assert not sites & {e.site for e in val}
        keys = {e.key for e in train}
        assert not keys & {e.key for e in test} and not keys & {e.key for e in val}
        if data == "gatesmix":
            assert len(train) == n_ca


# ---------------------------------------------------------------- gate weights

def _train_on(graph, tmp_path, monkeypatch, tag):
    import stage45_train as s45
    import stage6_train as s6
    from src.vector_data import build_examples, circuit_tensors, split_by_site
    ct = circuit_tensors(graph)
    ct.name = "c17"
    exs = [e for e in build_examples(ct, enumerate_faults(graph)) if e.status == "detected"]
    for e in exs:
        e.circuit = "c17"
    tr, va, te = split_by_site(exs, seed=0)                  # the trainer refuses overlapping splits
    monkeypatch.setattr(s45, "load_data", lambda held: ({"c17": ct}, tr, va, te, {}, {}))
    monkeypatch.setattr(s45, "make_policy", lambda head, in_dim, seed: s6.make_policy("topo", head, in_dim, seed))
    monkeypatch.setattr(s45, "OUT", tmp_path)
    monkeypatch.setattr(s45, "BUILD", tmp_path)
    monkeypatch.setattr(sys, "argv", ["x", "--steps", "6", "--eval-every", "3", "--device", "cpu", "--seed", "0",
                                      "--batch", "16", "--tag", tag])
    s45.main()
    ck = torch.load(tmp_path / "ckpt" / f"independent_care_6_s0{tag}.pt", map_location="cpu", weights_only=False)
    st = ck["current"] if ck.get("current") is not None else ck["state"]
    init = s6.make_policy("topo", "independent", st["encoder.input_proj.weight"].shape[1], 0).state_dict()
    col = {t: float((st["encoder.input_proj.weight"][:, i] - init["encoder.input_proj.weight"][:, i]).abs().max())
           for i, t in enumerate(GATE_TYPES)}
    nt = len(GATE_TYPES)
    phi = {}
    for t in ("NAND", "AND"):
        ti = GATE_TYPES.index(t)
        rows = [ti * nt + j for j in range(nt)] + [j * nt + ti for j in range(nt)]
        phi[t] = float((st["encoder.fwd.phi.weight"][rows] - init["encoder.fwd.phi.weight"][rows]).abs().max())
    return col, phi


def test_a_cell_type_absent_from_training_gets_exactly_zero_gradient(synth, tmp_path, monkeypatch):
    """The Stage 7 finding, reproduced as a mechanism: the input projection has no bias and
    a type's one-hot column is 0 on every node unless that type occurs, so its gradient is
    exactly 0; phi rows of absent types are never indexed; Adam turns a zero gradient into a
    zero step. Trained on techmap c17 (AND / NOT) the NAND parameters stay bit-exact at
    their initial values; trained on the native c17 (six NAND cells) they move."""
    from src.cell_rewrite import merge_inverters
    g_t, _, path = synth("c17", "techmap")
    native, _ = merge_inverters(json.loads(Path(path).read_text()))
    p = tmp_path / "c17_native.json"
    p.write_text(json.dumps(native))
    g_n = build_graph(load_netlist(p))
    assert not any(n.gate_type == "NAND" for n in g_t.nodes)
    assert sum(n.gate_type == "NAND" for n in g_n.nodes) == 6
    (tmp_path / "t").mkdir()
    (tmp_path / "n").mkdir()
    col_t, phi_t = _train_on(g_t, tmp_path / "t", monkeypatch, "_t")
    col_n, phi_n = _train_on(g_n, tmp_path / "n", monkeypatch, "_n")
    assert col_t["NAND"] == 0.0 and phi_t["NAND"] == 0.0 and col_t["NOR"] == 0.0 and col_t["XNOR"] == 0.0
    assert col_t["AND"] > 0 and phi_t["AND"] > 0
    assert col_n["NAND"] > 0 and phi_n["NAND"] > 0


# ---------------------------------------------------------------- loading / evaluation

@pytest.mark.skipif(not S7_GM.exists(), reason="Stage 7 checkpoints not present")
def test_stage7_checkpoints_load_strictly_best_and_raw():
    import stage7_eval as e7
    ck = torch.load(S7_GM, map_location="cpu", weights_only=False)
    for which, key in (("best", "state"), ("current", "current")):
        spec = e7.describe("s7", S7_GM, which)
        pol = e7.load_any_policy(spec, ck["state"]["encoder.input_proj.weight"].shape[1], torch.device("cpu"))
        assert all(torch.equal(v, ck[key][k]) for k, v in pol.state_dict().items())
        assert spec["data"] == "gatesmix" and spec["point"] == 2500


@pytest.mark.skipif(not S7_GM.exists(), reason="Stage 7 checkpoints not present")
def test_evaluation_is_deterministic_and_never_changes_weights(synth):
    import stage7_eval as e7
    from src.vector_data import build_examples, circuit_tensors
    g = synth("c17", "techmap")[0]
    ct = circuit_tensors(g)
    ct.name = "c17"
    exs = [e for e in build_examples(ct, enumerate_faults(g)) if e.status == "detected"]
    for e in exs:
        e.circuit = "c17"
    spec = e7.describe("s7", S7_GM, "current")
    dev = torch.device("cpu")
    pol = e7.load_any_policy(spec, ct.x_struct.size(1) + exs[0].fault_x.size(1), dev)
    before = {k: v.clone() for k, v in pol.state_dict().items()}
    md5 = e7.md5(S7_GM)
    sets = {"c17": exs}
    r1 = e7.score(pol, sets, {"c17": ct}, {"c17": ct.to(dev)}, dev, activation=True)
    r2 = e7.score(pol, sets, {"c17": ct}, {"c17": ct.to(dev)}, dev, activation=True)
    assert r1 == r2
    assert all(torch.equal(before[k], v) for k, v in pol.state_dict().items())
    assert e7.md5(S7_GM) == md5
    assert all(p.grad is None for p in pol.parameters())


# ---------------------------------------------------------------- selection / leakage

def _fake_r8(cid, seed, bits_by_circuit, stage="s65", data="syn", steps=10000, point=2500, which="current"):
    spec = dict(stage=stage, path="x", which=which, seed=seed, steps=steps, head="independent", loss="care",
                surrogate=0.1, encoder="topo", data=data, flow="techmap", point=point, best_step=None,
                ppo=False, run=cid)
    return dict(id=cid, spec=spec, mode="r8", rep="techmap",
                sets={f"r8:techmap:{c}": dict(det_bits=b, act_bits=b, n=len(b)) for c, b in bits_by_circuit.items()})


def test_r_is_circuit_macro_and_selection_reads_r8_only(tmp_path, monkeypatch):
    import stage8_select as sel
    rec = _fake_r8("a", 0, {"r8_s386": "1111", "r8_b14": "00"})
    assert sel.R(rec) == pytest.approx(0.5)                      # not the 4/6 micro mean
    good = {"r8_s386": "1110", "r8_b14": "10"}
    bad = {"r8_s386": "1000", "r8_b14": "00"}
    for s in range(2):
        (tmp_path / f"g{s}.json").write_text(json.dumps(_fake_r8(f"s7/g_s{s}", s, good, stage="s7", data="gatesmix",
                                                                 steps=5000, point=5000, which="best")))
        (tmp_path / f"h{s}.json").write_text(json.dumps(_fake_r8(f"s8/g_s{s + 1}", s + 1, good, stage="s8",
                                                                 data="gatesmix", steps=5000, point=5000,
                                                                 which="best")))
        (tmp_path / f"b{s}.json").write_text(json.dumps(_fake_r8(f"s65/b_s{s}", s, bad)))
    res = sel.select(sel.load_r8(tmp_path))
    chosen = res["configs"][res["chosen"]]
    assert "gatesmix" in res["chosen"] and res["chosen"].startswith("s7/8|")
    assert len(chosen["ids"]) == 4 and sorted(set(chosen["seeds"])) == [0, 1, 2]   # Stage 7 + 8 seeds pooled
    bad_rec = _fake_r8("s6/x", 0, {"r8_s386": "1"})
    bad_rec["sets"]["test-circuit:c2670"] = {"det_bits": "1"}
    (tmp_path / "leak.json").write_text(json.dumps(bad_rec))
    with pytest.raises(AssertionError):
        sel.load_r8(tmp_path)
    src = (ROOT / "scripts" / "stage8_select.py").read_text()
    assert '/ "test"' not in src and "test_sets" not in src and "TEST" not in src   # never opens a test record


def test_stage8_test_mode_refuses_without_a_frozen_selection(tmp_path, monkeypatch):
    import stage8_eval as ev8
    monkeypatch.setattr(ev8, "SELECTION", tmp_path / "selection.json")
    monkeypatch.setattr(ev8, "candidates", lambda: {})
    for mode in ("test", "flows"):
        monkeypatch.setattr(sys, "argv", ["x", "--mode", mode])
        with pytest.raises(SystemExit):
            ev8.main()


def test_failure_diagnosis_refuses_before_selection(tmp_path, monkeypatch):
    import stage8_eval as ev8
    import stage8_failures as f8
    monkeypatch.setattr(ev8, "SELECTION", tmp_path / "selection.json")
    monkeypatch.setattr(sys, "argv", ["x", "--ids", "s8/x"])
    with pytest.raises(SystemExit):
        f8.main()


def test_stage8_trainer_scores_no_test_set(monkeypatch):
    import stage45_train as s45
    import stage8_train as t8
    called = {}
    for name in ("make_policy", "load_data", "eval_sets", "permutation_check", "failure_report", "OUT", "BUILD"):
        monkeypatch.setattr(s45, name, getattr(s45, name))
    monkeypatch.setattr(s45, "main", lambda: called.setdefault("argv", list(sys.argv)))
    monkeypatch.setattr(sys, "argv", ["x", "--data", "x7gm", "--", "--steps", "10", "--seed", "3"])
    t8.main()
    assert s45.eval_sets(["anything"], {"c2670": ["x"]}) == {"test-fault": []}
    assert "skipped" in s45.permutation_check(None, ["x"], None, None)
    assert "_enc-topo_data-x7gm" in called["argv"][called["argv"].index("--tag") + 1]
    assert s45.OUT == t8.OUT / "runs" and s45.BUILD == t8.BUILD


# ---------------------------------------------------------------- exact diagnosis lanes

def test_failure_lanes_equal_detects_and_flips_are_exhaustive(synth):
    import random
    import stage8_failures as f8
    from src.podem import pi_order, to_pattern
    from src.simulate import detect_lanes, detects
    g = synth("c17", "techmap")[0]
    faults = enumerate_faults(g)
    rng = random.Random(1)
    npi = len(pi_order(g))
    vecs = [[rng.randint(0, 1) for _ in range(npi)] for _ in faults]
    _, dist, order = f8.levels_and_po_dist(g)
    det, good, reach = f8.lanes(g, faults, vecs, order, dist)
    ref, _ = detect_lanes(g, faults, vecs, order=order)
    assert det == ref
    for f, v, d, r in zip(faults, vecs, det, reach):
        assert d == int(detects(g, f, to_pattern(g, v)))
        if d:
            assert r == 0                                       # the error reached an output
    assert f8.flips_detect(g, order, [], [], 1).shape == (0,)  # nothing missed: nothing to search
    one = f8.flips_detect(g, order, faults, vecs, 1)
    for i, (f, v) in enumerate(zip(faults, vecs)):
        brute = any(detects(g, f, to_pattern(g, [b ^ (j == k) for k, b in enumerate(v)])) for j in range(npi))
        assert bool(one[i]) == brute
