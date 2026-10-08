"""Stage 4: the direct vector policy (HGAT K=32 + shared per-PI head)."""

from __future__ import annotations

import random
import sys
from pathlib import Path

import pytest
import torch
from torch_geometric.data import Batch

from src.dataset import DRIVE, JUSTIFY, NODE, to_heterodata
from src.fault import enumerate_faults
from src.hgat import HGATEncoder
from src.podem import pi_order, to_pattern
from src.simulate import detects
from src.vector_data import (Example, build_examples, circuit_tensors, classify_failure,
                             collate, detected_by, permute_nodes, random_detect_prob,
                             split_by_site)
from src.vector_policy import (EMBED_DIM, NO_GRAPH, VectorHead, VectorPolicy, decode,
                               pi_embeddings, stage35_encoder, vector_loss)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))


def policy(in_dim, relations=(DRIVE, JUSTIFY), seed=0):
    torch.manual_seed(seed)
    return VectorPolicy(stage35_encoder(in_dim, relations))


@pytest.fixture(scope="module")
def c17_set(request):
    synth = request.getfixturevalue("synth")
    g = synth("c17", "techmap")[0]
    ct = circuit_tensors(g)
    return g, ct, build_examples(ct, enumerate_faults(g))


def in_dim_of(ct, exs):
    return ct.x_struct.size(1) + exs[0].fault_x.size(1)


def run(model, items, circuits):
    b = collate(items, circuits, model.relations)
    return model(b["x"], b["node_type"], b["edge_index"], b["is_pi"]), b


# -- architecture ------------------------------------------------------------


@pytest.mark.parametrize("rels", [(DRIVE, JUSTIFY), (DRIVE,), (JUSTIFY,), (NO_GRAPH,)])
def test_encoder_is_the_stage35_architecture(rels):
    enc = stage35_encoder(30, rels)
    assert enc.shared_weights and enc.input_injection and enc.num_steps == 32
    assert len(enc.layers) == 1 and enc.output_dim == EMBED_DIM
    if rels == (DRIVE, JUSTIFY):
        ref = HGATEncoder(30, hidden=32, num_steps=32, shared_weights=True, input_injection=True)
        assert sum(p.numel() for p in enc.parameters()) == sum(p.numel() for p in ref.parameters())


def test_head_is_shared_across_pis():
    head = VectorHead()
    h = torch.randn(7, EMBED_DIM)
    full = head(h)
    assert full.shape == (7,)
    for i in range(7):                   # row i alone gives the same logit
        assert torch.allclose(head(h[i:i + 1]), full[i:i + 1], atol=1e-6)


# -- shapes, PI extraction, decode -------------------------------------------


def test_dynamic_number_of_pis(synth, tmp_path):
    import json
    from src.graph_builder import build_graph
    from src.yosys_parser import load_netlist
    from test_toy_netlists import yosys_json
    toy = tmp_path / "toy3.json"
    toy.write_text(json.dumps(yosys_json(["A", "B", "C"], {"Y": "G2"}, [
        ("G1", "$_AND_", {"A": "A", "B": "B", "Y": "G1"}),
        ("G2", "$_XOR_", {"A": "G1", "B": "C", "Y": "G2"})], name="toy3")))
    graphs = [synth("c17", "techmap")[0], build_graph(load_netlist(toy))]
    cts = {g.name: circuit_tensors(g) for g in graphs}
    exs = {g.name: build_examples(cts[g.name], enumerate_faults(g)[:4]) for g in graphs}
    dims = {in_dim_of(cts[n], exs[n]) for n in cts}
    assert len(dims) == 1
    model = policy(dims.pop())
    for g in graphs:
        logits, _ = run(model, exs[g.name][:1], cts)
        assert logits.shape == (len(g.pis),)
    assert len({len(g.pis) for g in graphs}) == 2


def test_pi_embedding_extraction(c17_set):
    g, ct, exs = c17_set
    h = torch.randn(ct.num_nodes, EMBED_DIM)
    e = pi_embeddings(h, ct.is_pi)
    assert torch.equal(e, h[sorted(g.pis)])
    with pytest.raises(ValueError):
        pi_embeddings(h, ct.is_pi.long())


def test_output_shape_and_binary_decode(c17_set):
    g, ct, exs = c17_set
    model = policy(in_dim_of(ct, exs))
    logits, _ = run(model, exs[:1], {g.name: ct})
    v = decode(logits)
    assert v.shape == (5,) and v.dtype == torch.long and set(v.tolist()) <= {0, 1}
    assert torch.equal(v, (torch.sigmoid(logits) >= 0.5).long())


def test_forward_data_matches_raw_tensors(c17_set):
    g, ct, exs = c17_set
    model = policy(in_dim_of(ct, exs))
    data = to_heterodata(g, exs[3].fault)
    raw, _ = run(model, exs[3:4], {g.name: ct})
    assert torch.allclose(model.forward_data(data), raw, atol=1e-6)
    assert torch.equal(model.act(data), decode(raw))


# -- gradients, finiteness ---------------------------------------------------


def test_gradient_reaches_head_and_every_encoder_weight(c17_set):
    g, ct, exs = c17_set
    model = policy(in_dim_of(ct, exs))
    logits, b = run(model, exs[:8], {g.name: ct})
    vector_loss(logits, b["target"], b["pi_graph"], b["num_graphs"]).backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
        assert p.grad.abs().sum() > 0, f"no gradient reaches {name}"
    enc = dict(model.encoder.named_parameters())
    assert any(k.startswith("layers.0.W.drive") for k in enc)
    assert any(k.startswith("layers.0.W.justify") for k in enc)


def test_frozen_encoder_gets_no_gradient(c17_set):
    g, ct, exs = c17_set
    model = policy(in_dim_of(ct, exs))
    model.encoder.requires_grad_(False)
    logits, b = run(model, exs[:4], {g.name: ct})
    vector_loss(logits, b["target"], b["pi_graph"], b["num_graphs"]).backward()
    assert all(p.grad is None for p in model.encoder.parameters())
    assert all(p.grad is not None for p in model.head.parameters())


def test_no_nan_or_inf(c17_set):
    g, ct, exs = c17_set
    for rels in [(DRIVE, JUSTIFY), (NO_GRAPH,)]:
        model = policy(in_dim_of(ct, exs), rels)
        logits, b = run(model, exs, {g.name: ct})
        assert torch.isfinite(logits).all()
        for care in (None, b["care"]):
            assert torch.isfinite(vector_loss(logits, b["target"], b["pi_graph"],
                                              b["num_graphs"], care=care))


def test_care_loss_ignores_dont_cares():
    logits = torch.randn(6)
    target = torch.tensor([1, 0, 1, 0, 0, 1])
    care = torch.tensor([True, True, False, True, False, True])
    pg = torch.tensor([0, 0, 0, 1, 1, 1])
    flipped = target.clone()
    flipped[~care] = 1 - flipped[~care]
    assert torch.allclose(vector_loss(logits, target, pg, 2, care),
                          vector_loss(logits, flipped, pg, 2, care))
    assert not torch.allclose(vector_loss(logits, target, pg, 2),
                              vector_loss(logits, flipped, pg, 2))


# -- conditioning, batching, ordering -----------------------------------------


def test_different_faults_condition_the_policy(c17_set):
    g, ct, exs = c17_set
    model = policy(in_dim_of(ct, exs))
    with torch.no_grad():
        outs = [run(model, [e], {g.name: ct})[0] for e in exs]
        blind = []
        for e in exs:
            b = collate([e], {g.name: ct}, model.relations)
            b["x"][:, ct.x_struct.size(1):] = 0
            blind.append(model(b["x"], b["node_type"], b["edge_index"], b["is_pi"]))
    # the fault columns are the only thing that differs between examples
    assert len({tuple(o.round(decimals=5).tolist()) for o in outs}) > len(exs) // 2
    assert all(torch.allclose(b, blind[0]) for b in blind)


def test_batching_equals_one_at_a_time(c17_set, synth):
    g, ct, exs = c17_set
    g2 = synth("mux_xor", "techmap")[0]
    ct2 = circuit_tensors(g2)
    exs2 = build_examples(ct2, enumerate_faults(g2)[:3])
    circuits = {g.name: ct, g2.name: ct2}
    items = [exs[0], exs2[0], exs[5], exs2[2], exs[9]]
    model = policy(in_dim_of(ct, exs))
    with torch.no_grad():
        batched, b = run(model, items, circuits)
        single = torch.cat([run(model, [e], circuits)[0] for e in items])
        assert torch.allclose(batched, single, atol=1e-5)
        assert torch.equal(b["pi_graph"], torch.cat(
            [torch.full((circuits[e.circuit].num_pis,), i) for i, e in enumerate(items)]))
        # PyG's own HeteroData batching gives the same logits
        pyg = Batch.from_data_list([to_heterodata(circuits[e.circuit].graph, e.fault) for e in items])
        assert torch.allclose(model.forward_data(pyg), batched, atol=1e-5)


def test_pi_order_is_deterministic(c17_set, synth):
    g, ct, exs = c17_set
    again = circuit_tensors(synth("c17", "techmap")[0])
    assert again.pi_names == ct.pi_names == [g.nodes[p].name for p in pi_order(g)]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_pi_permutation_equivariance(c17_set, seed):
    """Relabel every node: the bit of each PI (by identity) and the detection
    result are unchanged, so nothing depends on PyG's node order."""
    g, ct, exs = c17_set
    model = policy(in_dim_of(ct, exs))
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for e in exs[::5]:
            p0, b = run(model, [e], {g.name: ct})
            perm = torch.randperm(ct.num_nodes, generator=gen)
            x, t, ei, is_pi, old_pi = permute_nodes(b["x"], b["node_type"], b["edge_index"],
                                                     b["is_pi"], perm)
            p1 = model(x, t, ei, is_pi)
            old_rows = torch.nonzero(b["is_pi"]).flatten().tolist()
            back = torch.empty_like(p1)
            back[[old_rows.index(int(o)) for o in old_pi]] = p1
            assert torch.allclose(p0, back, atol=1e-5)
            v0, v1 = decode(p0).tolist(), decode(back).tolist()
            assert v0 == v1
            assert detected_by(ct, e.fault, v0) == detected_by(ct, e.fault, v1)


# -- evaluation by simulation --------------------------------------------------


def test_generated_vector_is_scored_by_the_stage2_simulator(c17_set):
    g, ct, exs = c17_set
    model = policy(in_dim_of(ct, exs))
    with torch.no_grad():
        for e in exs:
            v = decode(run(model, [e], {g.name: ct})[0]).tolist()
            assert detected_by(ct, e.fault, v) == detects(g, e.fault, to_pattern(g, v))


def test_random_detect_prob_is_a_probability(c17_set):
    g, ct, exs = c17_set
    p = random_detect_prob(g, [e.fault for e in exs], width=256)
    assert ((p > 0) & (p <= 1)).all()          # every c17 fault is testable


def test_failure_classification(c17_set):
    g, ct, exs = c17_set
    for e in exs:
        bad = [1 - b for b in e.target.tolist()]
        if detected_by(ct, e.fault, bad):
            continue
        info = classify_failure(ct, e, bad, [0.9 if b else 0.1 for b in bad], k=32)
        assert info["symptom"].startswith(("1", "2"))
        assert info["cause"].startswith("3")          # confident, in reach, wrong
        assert info["wrong_care_bits"] == info["care_bits"]
        info = classify_failure(ct, e, bad, [0.55] * len(bad), k=32)
        assert info["cause"].startswith("4")
        info = classify_failure(ct, e, bad, [0.9 if b else 0.1 for b in bad], k=0)
        if any(h > 0 for h in [info["max_care_hops"]]):
            assert info["cause"].startswith("5")


# -- splits ----------------------------------------------------------------------


def test_fault_split_has_no_leak(c17_set):
    g, ct, exs = c17_set
    tr, va, te = split_by_site(exs, seed=0)
    assert len(tr) + len(va) + len(te) == len(exs)
    keys = [{e.key for e in s} for s in (tr, va, te)]
    sites = [{e.site for e in s} for s in (tr, va, te)]
    for i in range(3):
        for j in range(i + 1, 3):
            assert not keys[i] & keys[j] and not sites[i] & sites[j]
    assert split_by_site(exs, seed=0)[2] == te          # fixed, reproducible


def test_circuit_split_is_disjoint():
    from stage4_build import HELDOUT_CIRCUITS, TRAIN_CIRCUITS
    assert not set(TRAIN_CIRCUITS) & set(HELDOUT_CIRCUITS)
    assert len(HELDOUT_CIRCUITS) >= 1


# -- it can learn ------------------------------------------------------------------


def test_training_on_c17_reaches_full_detection(c17_set):
    """Behavioural: 300 Adam steps on c17's 46 faults. The loss must fall and
    the policy must detect (by simulation) clearly more than guessing does."""
    g, ct, exs = c17_set
    torch.manual_seed(0)
    model = policy(in_dim_of(ct, exs))
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    rng = random.Random(0)
    losses = []
    for step in range(300):
        batch = [exs[rng.randrange(len(exs))] for _ in range(16)]
        logits, b = run(model, batch, {g.name: ct})
        loss = vector_loss(logits, b["target"], b["pi_graph"], b["num_graphs"])
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss))
    with torch.no_grad():
        det = [detected_by(ct, e.fault, decode(run(model, [e], {g.name: ct})[0]).tolist())
               for e in exs]
    guess = random_detect_prob(g, [e.fault for e in exs], width=1024).mean()
    assert sum(losses[-20:]) < 0.5 * sum(losses[:20])
    assert sum(det) / len(det) > max(0.9, guess + 0.2)
