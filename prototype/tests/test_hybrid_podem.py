"""Stage 13: SmartPODEM must be PODEM with a different branch ORDER, nothing more.

Guidance may change how fast a vector is found. It may never change whether
one exists, accept an unverified vector, call an aborted search untestable,
or silently run with predictions that are not what the circuit needs.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pytest
import torch

from src.bench import bench_to_verilog, parse_bench
from src.fault import enumerate_faults
from src.graph_builder import build_graph
from src.hybrid_podem import (ABORTED, DETECTED, PROVEN_UNTESTABLE, UNRESOLVED, GuidedPodem,
                              NeuralGuide, neural_candidates, presearch, random_candidates, scoap_cc,
                              solve, validate_probs)
from src.podem import INVERTING, X, Podem, pi_order, to_pattern
from src.refine import relevant_pis
from src.simulate import detects, is_testable
from src.yosys_parser import load_netlist, synthesize
from test_toy_netlists import yosys_json

ROOT = Path(__file__).resolve().parent.parent
CKPT = ROOT / "results" / "stage10" / "ckpt" / "ppo_det_240_s0_at160.pt"


@pytest.fixture
def toy(tmp_path):
    def _toy(inputs, outputs, cells):
        path = tmp_path / "toy.json"
        path.write_text(json.dumps(yosys_json(inputs, outputs, cells)))
        return build_graph(load_netlist(path))
    return _toy


@pytest.fixture
def redundant(toy):
    """Y = A | (A & B) = A: G1 SA0 and both faults on B are redundant."""
    return toy(["A", "B"], {"Y": "G2"}, [
        ("G1", "$_AND_", {"A": "A", "B": "B", "Y": "G1"}),
        ("G2", "$_OR_", {"A": "A", "B": "G1", "Y": "G2"}),
    ])


@pytest.fixture(scope="module")
def c432(tmp_path_factory):
    d = tmp_path_factory.mktemp("c432")
    src, _ = bench_to_verilog(parse_bench(ROOT / "circuits" / "iscas85" / "c432.bench"))
    (d / "c432.v").write_text(src)
    return build_graph(load_netlist(synthesize(d / "c432.v", d / "c432.json", flow="techmap")),
                       flow="techmap")


def _probs(g, kind, seed=0):
    n = len(g.pis)
    if kind == "zeros":
        return np.zeros(n)
    if kind == "ones":
        return np.ones(n)
    return np.random.default_rng(seed).random(n)


CONFIGS = [  # (backtrace kind, guidance kwargs or None)
    ("level", None), ("scoap", None),
    ("level", dict(polarity=True)), ("level", dict(polarity=True, backtrace=True)),
    ("scoap", dict(polarity=True)),
    # Stage 14: neural backtrace with SCOAP tie-break + SCOAP side inputs (Sbs), both hard rules
    ("scoap", dict(polarity=True, backtrace=True, tie_break="scoap")),
    ("scoap", dict(polarity=True, backtrace=True, tie_break="scoap", hard="agree")),
    ("level", dict(polarity=True, backtrace=True, hard="agree")),
]


def _run(g, f, kind, guidance, probs, limit, tau=0.1):
    gp = GuidedPodem(g, kind)
    if guidance:
        gp.set_guidance(probs, tau=tau, **guidance)
    return solve(gp, f, limit)


# -- 1 + 8: a reported detection is always an exactly verified vector ---------------------


@pytest.mark.parametrize("kind,guidance", CONFIGS)
@pytest.mark.parametrize("pk", ["zeros", "ones", "random"])
def test_guided_answers_match_exhaustive(synth, kind, guidance, pk):
    """Every config, every probability pattern (adversarial all-0 / all-1 too):
    DETECTED <=> testable, and the vector detects under the 2-valued simulator."""
    for name in ("c17", "mux_xor"):
        g = synth(name, "techmap")[0]
        for f in enumerate_faults(g):
            r = _run(g, f, kind, guidance, _probs(g, pk), limit=10_000)
            assert r.status in (DETECTED, PROVEN_UNTESTABLE), (name, f.describe(g), r)
            assert (r.status == DETECTED) == is_testable(g, f)
            if r.status == DETECTED:
                assert detects(g, f, to_pattern(g, r.vector))


def test_real_checkpoint_guided_vectors_verify(c17):
    """The real Stage 10 model drives M2 / M3 on c17: every reported vector detects."""
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    import stage6_train as s6
    pol = s6.load_policy(CKPT, in_dim=31, device="cpu")
    guide = NeuralGuide(pol, "cpu")
    guide.add_circuit(c17)
    gp = GuidedPodem(c17, "level")
    for f in enumerate_faults(c17):
        p, t = guide.probs(c17, f)
        assert p.shape == (len(c17.pis),) and np.all((p >= 0) & (p <= 1)) and t["neural_ms"] >= 0
        gp.set_guidance(p, tau=0.1, polarity=True)
        r = solve(gp, f, 200)
        assert r.status == DETECTED and detects(c17, f, to_pattern(c17, r.vector))
        ps = presearch(c17, f, neural_candidates(p, relevant_pis(c17, f), 32))
        if ps["detected"]:
            assert detects(c17, f, to_pattern(c17, ps["vector"]))
    assert guide.forward_passes == len(enumerate_faults(c17))


def test_unverified_cube_is_never_detected(c17, monkeypatch):
    """A PODEM that claims 'detected' with a wrong cube -> UNRESOLVED, not DETECTED."""
    from src import podem as podem_mod
    real = podem_mod.Podem.run

    def corrupt(self, fault, backtrack_limit=1000):
        r = real(self, fault, backtrack_limit)
        if r.detected:
            r.cube = {k: 1 - v for k, v in r.cube.items()}
        return r

    monkeypatch.setattr(podem_mod.Podem, "run", corrupt)
    seen = 0
    for f in enumerate_faults(c17):
        r = solve(GuidedPodem(c17, "level"), f, 200)
        if r.status == DETECTED:      # the flipped cube may still detect: then it really does
            assert detects(c17, f, to_pattern(c17, r.vector))
        else:
            assert r.status == UNRESOLVED and r.reason == "verify_failed" and r.vector is None
            seen += 1
    assert seen > 0


def test_presearch_only_counts_exact_detections(c17):
    for f in enumerate_faults(c17):
        cands = random_candidates(len(c17.pis), 8, seed=f.node)
        ps = presearch(c17, f, cands)
        truth = [detects(c17, f, to_pattern(c17, v)) for v in cands]
        assert ps["detected"] == any(truth)
        if ps["detected"]:
            assert ps["index"] == truth.index(True) and ps["calls"] == ps["index"] + 1
        else:
            assert ps["calls"] == len(cands)


# -- 2: the other branch is still there after the preferred one fails ---------------------


def test_wrong_preference_still_finds_the_test(toy):
    """Y = A & B, Y SA0 needs A = B = 1. A model that says 0 for both is
    overridden by the search: the flip to 1 is taken and the test is found."""
    g = toy(["A", "B"], {"Y": "G1"}, [("G1", "$_AND_", {"A": "A", "B": "B", "Y": "G1"})])
    f = next(f for f in enumerate_faults(g) if f.describe(g) == "G1 SA0 (stem)")
    gp = GuidedPodem(g, "level")
    gp.set_guidance([0.0, 0.0], tau=0.1, polarity=True)
    r = solve(gp, f, 200)
    assert r.status == DETECTED and r.vector == [1, 1]
    assert r.backtracks >= 1 and r.overrides >= 1
    base = solve(GuidedPodem(g, "level"), f, 200)
    assert base.status == DETECTED and base.backtracks == 0      # PODEM alone needs none
    # with a budget too small for the flip, the guided search ABORTS, never "untestable"
    gp.set_guidance([0.0, 0.0], tau=0.1, polarity=True)
    assert solve(gp, f, 0).status == ABORTED


# -- 3: no guidance == the repository's PODEM, bit for bit ----------------------------------


def _same(g, faults, kind, limit):
    pd, gp = Podem(g), GuidedPodem(g, kind)
    for f in faults:
        a = pd.run(f, backtrack_limit=limit)
        r = solve(gp, f, limit)
        want = {"detected": DETECTED, "redundant": PROVEN_UNTESTABLE, "aborted": ABORTED}[a.status]
        assert (r.status, r.decisions, r.backtracks) == (want, a.decisions, a.backtracks), f.describe(g)
        b = gp.run(f, backtrack_limit=limit)
        assert (b.status, b.cube, b.decisions, b.backtracks) == (a.status, a.cube, a.decisions, a.backtracks)


@pytest.mark.parametrize("kind", ["level", "level_walk"])
def test_unguided_is_podem_bit_for_bit(synth, c432, kind):
    """`level` calls the parent; `level_walk` is the re-implemented backtrace
    every guided variant uses, keyed by level: both must equal Podem exactly."""
    for name in ("c17", "mux_xor"):
        g = synth(name, "techmap")[0]
        _same(g, enumerate_faults(g), kind, 200)
    _same(c432, random.Random(0).sample(enumerate_faults(c432), 120), kind, 200)


def test_guidance_off_after_set_none(c17):
    gp = GuidedPodem(c17, "level")
    gp.set_guidance(np.ones(len(c17.pis)), polarity=True, backtrace=True)
    gp.set_guidance(None)
    assert not gp.guided
    _same(c17, enumerate_faults(c17), "level", 200)


# -- 4: invalid predictions raise, never silently guide -----------------------------------


@pytest.mark.parametrize("bad", [
    [0.5, 0.5, 0.5, 0.5],                 # wrong length (c17 has 5 PIs)
    [0.5] * 6,
    [0.5, 0.5, float("nan"), 0.5, 0.5],
    [0.5, float("inf"), 0.5, 0.5, 0.5],
    [0.5, 0.5, 0.5, -0.1, 0.5],
    [0.5, 0.5, 0.5, 1.1, 0.5],
    [[0.5] * 5],                          # 2-D
])
def test_invalid_predictions_raise(c17, bad):
    with pytest.raises(ValueError):
        validate_probs(bad, len(c17.pis))
    gp = GuidedPodem(c17, "level")
    with pytest.raises(ValueError):
        gp.set_guidance(bad, polarity=True)
    assert not gp.guided and gp.probs is None


def test_guidance_needs_probs_and_valid_tau(c17):
    gp = GuidedPodem(c17, "level")
    with pytest.raises(ValueError):
        gp.set_guidance(None, polarity=True)
    with pytest.raises(ValueError):
        gp.set_guidance(np.ones(5), tau=0.5, polarity=True)
    with pytest.raises(ValueError):
        GuidedPodem(c17, "scoap").set_guidance(np.ones(5), backtrace=True)


def test_guide_rejects_nan_model_output(c17):
    class NaNPolicy(torch.nn.Module):
        relations = ("drive", "justify")
        encoder = torch.nn.Module()

        def forward(self, x, node_type, edge_index, is_pi):
            return torch.full((int(is_pi.sum()),), float("nan"))

    guide = NeuralGuide(NaNPolicy(), "cpu")
    guide.add_circuit(c17)
    with pytest.raises(ValueError):
        guide.probs(c17, enumerate_faults(c17)[0])


# -- 5: PI order from model output to simulator input --------------------------------------


def test_pi_order_model_to_simulator(c432):
    """A fake model whose logit for each PI row encodes that row's node id:
    the guide must hand back probabilities in pi_order (ascending node id),
    and the polarity rule must read p for the PI the backtrace reached."""
    ids = torch.arange(c432.num_nodes, dtype=torch.float32)

    class IdPolicy(torch.nn.Module):
        relations = ("drive", "justify")
        encoder = torch.nn.Module()

        def forward(self, x, node_type, edge_index, is_pi):
            return (ids[is_pi] - 160.0) / 40.0          # monotone in node id

    guide = NeuralGuide(IdPolicy(), "cpu")
    guide.add_circuit(c432)
    p, _ = guide.probs(c432, enumerate_faults(c432)[0])
    order = pi_order(c432)
    want = torch.sigmoid((ids[order] - 160.0) / 40.0).double().numpy()
    assert np.allclose(p, want)
    gp = GuidedPodem(c432, "level")
    assert all(gp.pi_pos[nid] == i for i, nid in enumerate(order))
    # one PI says 1, every other says 0: the polarity rule and the simulator
    # pattern must both put the 1 on that PI's NAME
    k = 7
    one = np.zeros(len(order))
    one[k] = 1.0
    gp.set_guidance(one, tau=0.1, polarity=True)
    assert gp._prefer(order[k], 0) == 1 and gp._prefer(order[k + 1], 1) == 0
    vec = neural_candidates(one, list(range(len(order))), 0)[0]
    pat = to_pattern(c432, vec)
    assert {n for n, b in pat.items() if b} == {c432.nodes[order[k]].name}


# -- 6 + 7: budgets abort, only exhaustion proves --------------------------------------------


@pytest.mark.parametrize("kind,guidance", CONFIGS)
@pytest.mark.parametrize("limit", [0, 1])
def test_budget_exhaustion_is_never_untestable(synth, redundant, kind, guidance, limit):
    for g in (synth("c17", "techmap")[0], synth("mux_xor", "techmap")[0], redundant):
        for f in enumerate_faults(g):
            full = _run(g, f, kind, guidance, _probs(g, "random"), limit=10_000)
            r = _run(g, f, kind, guidance, _probs(g, "random"), limit=limit)
            if r.status == PROVEN_UNTESTABLE:
                assert not is_testable(g, f) and full.status == PROVEN_UNTESTABLE
                assert full.backtracks <= limit
            if r.status == ABORTED:
                assert r.backtracks == limit + 1 and r.reason == "backtrack_limit"
            if full.backtracks > limit and full.status == PROVEN_UNTESTABLE:
                assert r.status == ABORTED


def test_c432_small_budget_aborts_not_untestable(c432):
    """At limit 0 and 1 most unresolved c432 faults must come back ABORTED; any
    fault called untestable must not be detectable by unbudgeted-ish PODEM."""
    faults = random.Random(1).sample(enumerate_faults(c432), 150)
    pd = Podem(c432)
    for limit in (0, 1):
        for kind, guidance in CONFIGS:
            st = [_run(c432, f, kind, guidance, _probs(c432, "random"), limit).status for f in faults]
            assert UNRESOLVED not in st
            assert ABORTED in st
            for f, s in zip(faults, st):
                if s == PROVEN_UNTESTABLE:
                    assert pd.run(f, backtrack_limit=2000).status != "detected"


@pytest.mark.parametrize("kind,guidance", CONFIGS)
def test_proven_untestable_on_known_redundant_faults(redundant, kind, guidance):
    names = {"G1 SA0 (stem)", "B SA0 (stem)", "B SA1 (stem)"}
    for pk in ("zeros", "ones", "random"):
        for f in enumerate_faults(redundant):
            r = _run(redundant, f, kind, guidance, _probs(redundant, pk), 10_000)
            if f.describe(redundant) in names:
                assert r.status == PROVEN_UNTESTABLE and r.reason == "exhausted"
            assert (r.status == PROVEN_UNTESTABLE) == (not is_testable(redundant, f))


def test_timeout_is_aborted(c432):
    f = enumerate_faults(c432)[0]
    r = solve(GuidedPodem(c432, "level"), f, 200, timeout_s=0.0)
    assert r.status == ABORTED and r.reason == "timeout"


# -- SCOAP ----------------------------------------------------------------------------------


def test_scoap_textbook_values(toy):
    g = toy(["A", "B", "S"], {"Y": "G1", "Z": "G2", "W": "G3", "V": "G4"}, [
        ("G1", "$_AND_", {"A": "A", "B": "B", "Y": "G1"}),
        ("G2", "$_XOR_", {"A": "A", "B": "B", "Y": "G2"}),
        ("G3", "$_MUX_", {"A": "A", "B": "B", "S": "S", "Y": "G3"}),
        ("G4", "$_NOR_", {"A": "G1", "B": "S", "Y": "G4"}),
    ])
    cc0, cc1 = scoap_cc(g)
    by = {n.name: n.id for n in g.nodes}
    assert (cc0[by["G1"]], cc1[by["G1"]]) == (2, 3)          # AND2
    assert (cc0[by["G2"]], cc1[by["G2"]]) == (3, 3)          # XOR2
    assert (cc0[by["G3"]], cc1[by["G3"]]) == (3, 3)          # MUX: one data pin + select, cube cost
    # NOR(G1, S): CC1 = CC0(G1) + CC0(S) + 1 = 2 + 1 + 1, CC0 = min(CC1(G1), CC1(S)) + 1 = 2
    assert (cc0[by["G4"]], cc1[by["G4"]]) == (2, 4)


# -- Stage 14: SCOAP tie-break / SCOAP side inputs / hard-gate rule under neural guidance -----


class _Stage13Sb(GuidedPodem):
    """Stage 13's neural backtrace exactly as committed in 755e45b (a frozen copy):
    ONE key, (model disagrees, level), under both min and max."""

    def _backtrace(self, nid, v):
        self.n_decisions += 1
        if not self.guide_backtrace:
            return super()._backtrace(nid, v)
        good, bad = self._good, self._bad

        def cost(s, val):
            return (int(self._model_val[s] != val), self.level[s])
        while not self.is_pi[nid]:
            t, fan = self.types[nid], self.fanin[nid]
            xs = [(s, k) for k, (e, s, _) in enumerate(fan) if good[s] == X]
            if not xs:
                xs = [(s, k) for k, (e, s, _) in enumerate(fan) if e not in self._bad_edges and bad[s] == X]
            w = v ^ 1 if t in INVERTING else v
            if t in ("BUF", "PO", "NOT"):
                nid, v = xs[0][0], w
            elif t in ("AND", "NAND"):
                nid, v = (max(xs, key=lambda sk: cost(sk[0], 1))[0], 1) if w == 1 else \
                         (min(xs, key=lambda sk: cost(sk[0], 0))[0], 0)
            elif t in ("OR", "NOR"):
                nid, v = (max(xs, key=lambda sk: cost(sk[0], 0))[0], 0) if w == 0 else \
                         (min(xs, key=lambda sk: cost(sk[0], 1))[0], 1)
            elif t in ("XOR", "XNOR"):
                p = 0
                for e, s, _ in fan:
                    if good[s] != X:
                        p ^= good[s]
                nid, v = min(xs, key=lambda sk: cost(sk[0], w ^ p))[0], w ^ p
            else:
                nid, v = self._generic_step(nid, v, xs)
        return nid, (self._prefer(nid, v) if self.guide_polarity else v)


def _key(r):
    return (r.status, r.vector, r.decisions, r.backtracks, r.overrides)


def _stage14_faults(synth, c432):
    out = [(synth(n, "techmap")[0], None) for n in ("c17", "mux_xor")]
    return out + [(c432, random.Random(3).sample(enumerate_faults(c432), 120))]


def test_stage13_sb_is_unchanged(synth, c432):
    """Default knobs = Stage 13's Sb to the bit (status, vector, decisions, backtracks)."""
    for g, faults in _stage14_faults(synth, c432):
        for seed in (0, 1):
            p = _probs(g, "random", seed)
            new, old = GuidedPodem(g, "level"), _Stage13Sb(g, "level")
            for gp in (new, old):
                gp.set_guidance(p, tau=0.1, polarity=True, backtrace=True)
            for f in faults or enumerate_faults(g):
                assert _key(solve(new, f, 200)) == _key(solve(old, f, 200)), f.describe(g)


def test_sbs_two_code_paths_agree_and_differ_from_sb(c432):
    """Sbs on a scoap PODEM == Sbs on a level PODEM with SCOAP tie-break + SCOAP
    side inputs; and the change is not a no-op (it moves some searches on c432)."""
    faults = random.Random(4).sample(enumerate_faults(c432), 150)
    p = _probs(c432, "random", 5)
    a, b, sb = GuidedPodem(c432, "scoap"), GuidedPodem(c432, "level"), GuidedPodem(c432, "level")
    a.set_guidance(p, polarity=True, backtrace=True, tie_break="scoap")
    b.set_guidance(p, polarity=True, backtrace=True, tie_break="scoap", sensitise="scoap")
    sb.set_guidance(p, polarity=True, backtrace=True)
    moved = 0
    for f in faults:
        ra, rb = solve(a, f, 200), solve(b, f, 200)
        assert _key(ra) == _key(rb), f.describe(c432)
        moved += _key(ra)[2:4] != _key(solve(sb, f, 200))[2:4]
    assert moved > 0


def _fresh(gp):
    n = gp.g.num_nodes
    gp._good, gp._bad, gp._bad_edges = [X] * n, [X] * n, set()


def _bits(g, want):
    """{PI name: model bit} -> probabilities in pi_order."""
    return np.array([float(want[g.nodes[p].name]) for p in pi_order(g)])


def test_hard_rule_repair_vs_agree(toy):
    """Y = A & B, objective Y = 1 (a hard gate: both inputs must be 1). The model
    sets A = 1, B = 0. repair walks to the input the model gets wrong (B) first,
    agree to the one it already gets right (A). Easy gates are not affected."""
    g = toy(["A", "B"], {"Y": "G1"}, [("G1", "$_AND_", {"A": "A", "B": "B", "Y": "G1"})])
    by = {n.name: n.id for n in g.nodes}
    p = _bits(g, {"A": 1, "B": 0})
    for hard, want in (("repair", "B"), ("agree", "A")):
        for kind, tie in (("level", "level"), ("scoap", "scoap")):
            gp = GuidedPodem(g, kind)
            gp.set_guidance(p, backtrace=True, tie_break=tie, hard=hard)
            _fresh(gp)
            assert gp._backtrace(by["G1"], 1) == (by[want], 1)
            # Y = 0 is an easy gate (one 0 is enough): the input the model already has at 0
            assert gp._backtrace(by["G1"], 0) == (by["B"], 0)


def test_scoap_tie_break_is_used(toy):
    """Y = M & N with M = NOT^4(A) (level 4, CC1 5) and N = (B&C)&(D&E) (level 2, CC1 7).
    The model's all-ones vector agrees with Y = 1 on both inputs, so the tie-break
    decides the hard gate: level picks M (deeper), SCOAP picks N (harder to set)."""
    g = toy(["A", "B", "C", "D", "E"], {"Y": "G"}, [
        ("M1", "$_NOT_", {"A": "A", "Y": "M1"}), ("M2", "$_NOT_", {"A": "M1", "Y": "M2"}),
        ("M3", "$_NOT_", {"A": "M2", "Y": "M3"}), ("M4", "$_NOT_", {"A": "M3", "Y": "M4"}),
        ("N1", "$_AND_", {"A": "B", "B": "C", "Y": "N1"}), ("N2", "$_AND_", {"A": "D", "B": "E", "Y": "N2"}),
        ("N", "$_AND_", {"A": "N1", "B": "N2", "Y": "N"}), ("G", "$_AND_", {"A": "M4", "B": "N", "Y": "G"}),
    ])
    by = {n.name: n.id for n in g.nodes}
    cc0, cc1 = scoap_cc(g)
    assert (cc1[by["M4"]], cc1[by["N"]]) == (5, 7)
    p = np.ones(len(g.pis))
    for hard in ("repair", "agree"):
        lv = GuidedPodem(g, "level")
        lv.set_guidance(p, backtrace=True, hard=hard)
        sc = GuidedPodem(g, "scoap")
        sc.set_guidance(p, backtrace=True, tie_break="scoap", hard=hard)
        for gp in (lv, sc):
            _fresh(gp)
        assert lv._backtrace(by["G"], 1) == (by["A"], 1)
        assert sc._backtrace(by["G"], 1)[0] in {by[k] for k in "BCDE"}


def test_stage14_knobs_validate(c17):
    p = np.ones(len(c17.pis))
    gp = GuidedPodem(c17, "level")
    for bad in (dict(tie_break="cc"), dict(sensitise="x"), dict(hard="first")):
        with pytest.raises(ValueError):
            gp.set_guidance(p, backtrace=True, **bad)
    with pytest.raises(ValueError):                 # tie-break / hard without neural backtrace
        gp.set_guidance(p, polarity=True, tie_break="scoap")
    with pytest.raises(ValueError):
        gp.set_guidance(p, polarity=True, hard="agree")
    with pytest.raises(ValueError):                 # scoap PODEM + neural backtrace: must say so
        GuidedPodem(c17, "scoap").set_guidance(p, backtrace=True)
    assert gp.cc0 is None
    gp.set_guidance(None, sensitise="scoap")          # SCOAP side inputs alone need no model
    assert gp.cc0 is not None and not gp.guided
    gp.set_guidance(None)
    assert gp.sensitise_kind == "auto" and gp.tie_break == "level" and gp.hard_rule == "repair"
