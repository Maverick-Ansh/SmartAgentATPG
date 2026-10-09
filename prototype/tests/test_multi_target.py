"""Stage 4.5: multiple verified cubes per fault and the any-of-them loss."""

from __future__ import annotations

import itertools

import pytest
import torch

from src.dataset import DRIVE, JUSTIFY
from src.fault import enumerate_faults
from src.multi_target import (MultiTargets, RandomizedPodem, alternative_cubes, build_multi,
                              collate_multi, cubes_to_multi, multi_target_loss, verify_cube)
from src.podem import pi_order, to_pattern, to_vector
from src.simulate import detects
from src.vector_data import build_examples, circuit_tensors, collate, fault_key
from src.vector_policy import vector_loss

REL = (DRIVE, JUSTIFY)


@pytest.fixture(scope="module")
def c17(request):
    g = request.getfixturevalue("synth")("c17", "techmap")[0]
    ct = circuit_tensors(g)
    exs = build_examples(ct, enumerate_faults(g))
    multi, _ = build_multi(g, exs, k=8, backtrack_limit=200, seed=0)
    return g, ct, exs, multi


def test_randomized_podem_is_deterministic(c17):
    g, ct, exs, _ = c17
    a, b = RandomizedPodem(g), RandomizedPodem(g)
    for e in exs:
        for seed in (0, 1, 7):
            assert a.run(e.fault, 200, seed=seed).cube == b.run(e.fault, 200, seed=seed).cube
        # same object, repeated: state is re-initialised each run
        assert a.run(e.fault, 200, seed=3).cube == a.run(e.fault, 200, seed=3).cube


def test_randomized_podem_finds_different_cubes(c17):
    g, ct, exs, multi = c17
    assert any(m.num >= 2 for m in multi.values())


def test_every_cube_detects_under_several_fills(c17):
    g, ct, exs, _ = c17
    podem = RandomizedPodem(g)
    for e in exs:
        for seed in range(6):
            r = podem.run(e.fault, 200, seed=seed)
            assert r.detected
            for fill in (0, 1):
                assert detects(g, e.fault, to_pattern(g, to_vector(g, r.cube, fill)))
            verify_cube(g, e.fault, r.cube, seed=seed, random_fills=4)


def test_exhaustive_every_completion_detects_on_c17(c17):
    g, ct, exs, multi = c17
    names = [g.nodes[p].name for p in pi_order(g)]
    for e in exs:
        m = multi[e.key]
        for t in range(m.num):
            free = [i for i in range(len(names)) if not m.cares[t, i]]
            for bits in itertools.product((0, 1), repeat=len(free)):
                v = m.targets[t].tolist()
                for i, b in zip(free, bits):
                    v[i] = b
                assert detects(g, e.fault, to_pattern(g, v))


def test_dedup_and_row0(c17):
    g, ct, exs, _ = c17
    e = exs[0]
    cubes = alternative_cubes(g, e.fault, e.cube, k=8, backtrack_limit=200, seed=0)
    assert cubes[0] == e.cube
    keys = [frozenset(c.items()) for c in cubes]
    assert len(set(keys)) == len(keys)
    # asking again with an injected duplicate of the base cube still gives distinct cubes
    again = alternative_cubes(g, e.fault, cubes[0], k=8, backtrack_limit=200, seed=0)
    assert again == cubes
    m = cubes_to_multi(g, [cubes[0], cubes[0]])        # the container does not dedup; the finder does
    assert m.num == 2


def test_dedup_removes_superset_of_kept_cube(c17, monkeypatch):
    g, ct, exs, _ = c17
    e = exs[0]
    base = dict(e.cube)
    free = [g.nodes[p].name for p in pi_order(g) if g.nodes[p].name not in base]
    if not free:
        pytest.skip("base cube assigns every PI")
    bigger = dict(base)
    bigger[free[0]] = 0                                  # a superset: still detects
    from src import multi_target as mt
    seq = iter([mt.PodemResult("detected", dict(base)), mt.PodemResult("detected", bigger)])
    monkeypatch.setattr(mt.RandomizedPodem, "run", lambda self, *a, **k: next(seq))
    out = alternative_cubes(g, e.fault, base, k=2, backtrack_limit=10, seed=0)
    assert out == [base]                                 # exact dup and superset both gone


def test_corrupted_cube_raises(c17):
    g, ct, exs, _ = c17
    for e in exs:
        for i in range(2 ** len(pi_order(g))):
            names = [g.nodes[p].name for p in pi_order(g)]
            cube = {n: (i >> j) & 1 for j, n in enumerate(names)}
            if not detects(g, e.fault, to_pattern(g, to_vector(g, cube, 0))):
                with pytest.raises(AssertionError):
                    verify_cube(g, e.fault, cube)
                with pytest.raises(AssertionError):
                    alternative_cubes(g, e.fault, cube, k=2)
                return
    pytest.fail("no non-detecting vector found")


def test_row0_columns_and_keys(c17):
    g, ct, exs, multi = c17
    names = [g.nodes[p].name for p in pi_order(g)]
    assert names == ct.pi_names
    assert set(multi) == {fault_key(g.name, e.fault) for e in exs if e.status == "detected"}
    for e in exs:
        m = multi[fault_key(g.name, e.fault)]
        assert e.key == fault_key(g.name, e.fault)
        assert torch.equal(m.targets[0], e.target) and torch.equal(m.cares[0], e.care)
        assert m.targets.shape == m.cares.shape and m.targets.size(1) == len(names)
        # the cares are exactly the assigned bits, in pi_order columns
        assert not (m.targets.bool() & ~m.cares).any()      # don't-cares filled with 0


def test_columns_follow_pi_order_not_cube_order(c17):
    g, ct, exs, _ = c17
    names = [g.nodes[p].name for p in pi_order(g)]
    cube = {names[-1]: 1, names[0]: 0}                       # inserted in reverse column order
    m = cubes_to_multi(g, [cube])
    assert m.targets[0].tolist() == [0] + [0] * (len(names) - 2) + [1]
    assert m.cares[0].tolist() == [True] + [False] * (len(names) - 2) + [True]


def _toy3(tmp_path):
    import json
    from src.graph_builder import build_graph
    from src.yosys_parser import load_netlist
    from test_toy_netlists import yosys_json
    toy = tmp_path / "toy3.json"
    toy.write_text(json.dumps(yosys_json(["A", "B", "C"], {"Y": "G2"}, [
        ("G1", "$_AND_", {"A": "A", "B": "B", "Y": "G1"}),
        ("G2", "$_XOR_", {"A": "G1", "B": "C", "Y": "G2"})], name="toy3")))
    return build_graph(load_netlist(toy))


def _two_circuit(synth, tmp_path):
    g1, g2 = synth("c17", "techmap")[0], _toy3(tmp_path)
    cts = {g.name: circuit_tensors(g) for g in (g1, g2)}
    exs = {g.name: build_examples(cts[g.name], enumerate_faults(g)[:6]) for g in (g1, g2)}
    multi = {}
    for g in (g1, g2):
        multi.update(build_multi(g, exs[g.name], k=6)[0])
    return cts, exs, multi


def test_collate_multi_indices(synth, tmp_path):
    cts, exs, multi = _two_circuit(synth, tmp_path)
    assert len({ct.num_pis for ct in cts.values()}) == 2
    items = [exs["c17"][0], exs["toy3"][1], exs["c17"][3], exs["toy3"][0]]
    b = collate_multi(items, cts, REL, multi)
    base = collate(items, cts, REL)
    assert torch.equal(b["x"], base["x"]) and torch.equal(b["pi_graph"], base["pi_graph"])
    n_cand = b["cand_graph"].numel()
    assert n_cand == sum(multi[e.key].num for e in items)
    logits = torch.arange(b["pi_graph"].numel(), dtype=torch.float)
    # every candidate bit points at a logit belonging to its own example
    assert torch.equal(b["pi_graph"][b["mt_pi_index"]], b["cand_graph"][b["mt_cand"]])
    for c in range(n_cand):
        sel = b["mt_cand"] == c
        gi = int(b["cand_graph"][c])
        assert int(sel.sum()) == cts[items[gi].circuit].num_pis
        assert logits[b["mt_pi_index"][sel]].tolist() == \
            torch.nonzero(b["pi_graph"] == gi).flatten().float().tolist()
    # first candidate of each example is its Stage 4 target
    first = {}
    for c in range(n_cand):
        first.setdefault(int(b["cand_graph"][c]), c)
    for gi, c in first.items():
        sel = b["mt_cand"] == c
        assert torch.equal(b["mt_target"][sel], items[gi].target)
        assert torch.equal(b["mt_care"][sel], items[gi].care)


def test_missing_from_multi_falls_back(synth, tmp_path):
    cts, exs, multi = _two_circuit(synth, tmp_path)
    items = [exs["c17"][0], exs["toy3"][0]]
    b = collate_multi(items, cts, REL, {})
    assert b["cand_graph"].tolist() == [0, 1]
    assert torch.equal(b["mt_target"], collate(items, cts, REL)["target"])
    logits = torch.randn(b["pi_graph"].numel(), requires_grad=True)
    ref = vector_loss(logits, b["target"], b["pi_graph"], 2, care=b["care"])
    assert torch.allclose(multi_target_loss(logits, b), ref, atol=1e-6)


@pytest.mark.parametrize("mode", ["min", "softmin"])
def test_single_candidate_equals_vector_loss(synth, tmp_path, mode):
    cts, exs, _ = _two_circuit(synth, tmp_path)
    items = exs["c17"][:5] + exs["toy3"][:4]
    b = collate_multi(items, cts, REL, {})
    torch.manual_seed(0)
    logits = torch.randn(b["pi_graph"].numel())
    ref = vector_loss(logits, b["target"], b["pi_graph"], b["num_graphs"], care=b["care"])
    assert torch.allclose(multi_target_loss(logits, b, mode=mode, tau=0.3), ref, atol=1e-6)


def test_min_picks_the_best_candidate():
    # one example, 4 PIs, two candidates that disagree on every bit
    t = torch.tensor([[1, 1, 0, 0], [0, 0, 1, 1]])
    c = torch.ones(2, 4, dtype=torch.bool)
    multi = {("x", 0, 0, -1): MultiTargets(t, c)}

    class Ct:
        num_pis = 4
    # build a batch by hand (collate_multi's tensors), avoiding a full circuit
    batch = dict(num_graphs=1, cand_graph=torch.tensor([0, 0]),
                 mt_pi_index=torch.arange(4).repeat(2), mt_cand=torch.arange(2).repeat_interleave(4),
                 mt_target=t.flatten(), mt_care=c.flatten())
    logits = torch.tensor([-20., -20., 20., 20.])            # matches candidate 2 exactly
    assert multi_target_loss(logits, batch) < 1e-6
    only_first = dict(batch, cand_graph=torch.tensor([0]), mt_pi_index=torch.arange(4),
                      mt_cand=torch.zeros(4, dtype=torch.long), mt_target=t[0], mt_care=c[0])
    assert multi_target_loss(logits, only_first) > 10
    soft = multi_target_loss(logits, batch, mode="softmin", tau=0.5)
    assert soft <= multi_target_loss(logits, batch) + 1e-6   # soft-min never exceeds min


def test_gradients_flow_and_are_finite(c17):
    g, ct, exs, multi = c17
    items = exs[:10]
    b = collate_multi(items, {g.name: ct}, REL, multi)
    for mode in ("min", "softmin"):
        logits = torch.randn(b["pi_graph"].numel(), requires_grad=True)
        loss = multi_target_loss(logits, b, mode=mode, tau=0.5)
        loss.backward()
        assert torch.isfinite(loss) and torch.isfinite(logits.grad).all()
        assert logits.grad.abs().sum() > 0


def test_empty_care_candidates_are_skipped():
    t = torch.zeros(2, 3, dtype=torch.long)
    c = torch.tensor([[False] * 3, [True, True, False]])
    batch = dict(num_graphs=2, cand_graph=torch.tensor([0, 1]),
                 mt_pi_index=torch.tensor([0, 1, 2, 3, 4, 5]),
                 mt_cand=torch.tensor([0, 0, 0, 1, 1, 1]),
                 mt_target=torch.zeros(6, dtype=torch.long),
                 mt_care=c.flatten())
    logits = torch.zeros(6, requires_grad=True)
    loss = multi_target_loss(logits, batch)               # example 0 has no usable candidate
    loss.backward()
    assert torch.isfinite(loss) and abs(float(loss.detach()) - 0.6931472) < 1e-5
