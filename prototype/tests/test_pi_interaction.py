"""Stage 4.5: the PI-interaction head."""

from __future__ import annotations

import random
from pathlib import Path

import pytest
import torch
from torch_geometric.data import Batch

from src.dataset import DRIVE, JUSTIFY, to_heterodata
from src.fault import enumerate_faults
from src.pi_interaction import (InteractionVectorPolicy, PIInteractionHead,
                                make_policy, matched_independent_head_hidden)
from src.vector_data import (build_examples, circuit_tensors, collate, detected_by,
                             permute_nodes, random_detect_prob)
from src.vector_policy import (VectorHead, VectorPolicy, decode, stage35_encoder,
                               vector_loss)

ROOT = Path(__file__).resolve().parent.parent
REL = (DRIVE, JUSTIFY)


def nparams(m):
    return sum(p.numel() for p in m.parameters())


def policy(in_dim, seed=0, **kw):
    torch.manual_seed(seed)
    return InteractionVectorPolicy(stage35_encoder(in_dim, REL), **kw).eval()


def run(model, items, circuits):
    b = collate(items, circuits, model.relations)
    return model(b["x"], b["node_type"], b["edge_index"], b["is_pi"], pi_graph=b["pi_graph"]), b


@pytest.fixture(scope="module")
def c17_set(request):
    synth = request.getfixturevalue("synth")
    g = synth("c17", "techmap")[0]
    ct = circuit_tensors(g)
    return g, ct, build_examples(ct, enumerate_faults(g))


@pytest.fixture(scope="module")
def two(request, c17_set, tmp_path_factory):
    """c17 (5 PIs) and a 3-PI toy circuit."""
    import json
    from src.graph_builder import build_graph
    from src.yosys_parser import load_netlist
    from test_toy_netlists import yosys_json
    g, ct, exs = c17_set
    toy = tmp_path_factory.mktemp("toy") / "toy3.json"
    toy.write_text(json.dumps(yosys_json(["A", "B", "C"], {"Y": "G2"}, [
        ("G1", "$_AND_", {"A": "A", "B": "B", "Y": "G1"}),
        ("G2", "$_XOR_", {"A": "G1", "B": "C", "Y": "G2"})], name="toy3")))
    g2 = build_graph(load_netlist(toy))
    ct2 = circuit_tensors(g2)
    exs2 = build_examples(ct2, enumerate_faults(g2)[:4])
    return {g.name: ct, g2.name: ct2}, exs, exs2


def dim(ct, exs):
    return ct.x_struct.size(1) + exs[0].fault_x.size(1)


def test_param_counts():
    enc = stage35_encoder(30, REL)
    head = PIInteractionHead()
    h = matched_independent_head_hidden(nparams(head))
    print("encoder", nparams(enc), "indep", nparams(VectorHead()), "inter", nparams(head),
          "matched hidden", h, nparams(VectorHead(64, h)))
    assert nparams(VectorHead()) == 4225
    assert abs(nparams(VectorHead(64, h)) - nparams(head)) < 66


def test_variable_pi_counts_shape_and_decode(two):
    cts, exs, exs2 = two
    names = list(cts)
    model = policy(dim(cts[names[0]], exs))
    for nm, e in zip(names, (exs[0], exs2[0])):
        logits, _ = run(model, [e], cts)
        assert logits.shape == (cts[nm].num_pis,)
        assert set(decode(logits).tolist()) <= {0, 1}
    assert cts[names[0]].num_pis != cts[names[1]].num_pis


def test_batching_equals_single_and_no_cross_graph_leak(two):
    cts, exs, exs2 = two
    items = [exs[0], exs2[0], exs[5], exs2[2], exs[9]]
    model = policy(dim(cts[exs[0].circuit], exs))
    with torch.no_grad():
        batched, b = run(model, items, cts)
        single = torch.cat([run(model, [e], cts)[0] for e in items])
        assert torch.allclose(batched, single, atol=1e-5)
        # perturb graph 1 (the 3-PI toy): every other graph's logits are unchanged
        x = b["x"].clone()
        node_graph = torch.cat([torch.full((cts[e.circuit].num_nodes,), i)
                                for i, e in enumerate(items)])
        x[node_graph == 1] += torch.randn_like(x[node_graph == 1])
        again = model(x, b["node_type"], b["edge_index"], b["is_pi"], pi_graph=b["pi_graph"])
        same = b["pi_graph"] != 1
        assert torch.allclose(again[same], batched[same], atol=1e-6)
        assert not torch.allclose(again[~same], batched[~same], atol=1e-4)
        pyg = Batch.from_data_list([to_heterodata(cts[e.circuit].graph, e.fault) for e in items])
        assert torch.allclose(model.forward_data(pyg), batched, atol=1e-5)
        e = items[0]
        alone = model.forward_data(to_heterodata(cts[e.circuit].graph, e.fault))
        assert torch.allclose(alone, single[:cts[e.circuit].num_pis], atol=1e-5)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_pi_permutation_equivariance(c17_set, seed):
    g, ct, exs = c17_set
    model = policy(dim(ct, exs))
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for e in exs[::7]:
            p0, b = run(model, [e], {g.name: ct})
            perm = torch.randperm(ct.num_nodes, generator=gen)
            x, t, ei, is_pi, old_pi = permute_nodes(b["x"], b["node_type"], b["edge_index"],
                                                     b["is_pi"], perm)
            p1 = model(x, t, ei, is_pi)
            old_rows = torch.nonzero(b["is_pi"]).flatten().tolist()
            back = torch.empty_like(p1)
            back[[old_rows.index(int(o)) for o in old_pi]] = p1
            assert torch.allclose(p0, back, atol=1e-5)


def test_head_is_equivariant_to_row_order():
    head = PIInteractionHead().eval()
    h = torch.randn(6, 64)
    pg = torch.tensor([0, 0, 0, 1, 1, 1])
    perm = torch.tensor([2, 0, 1, 5, 3, 4])           # shuffles inside each graph
    with torch.no_grad():
        assert torch.allclose(head(h, pg)[perm], head(h[perm], pg), atol=1e-5)


def test_deterministic_eval(c17_set):
    g, ct, exs = c17_set
    model = policy(dim(ct, exs))
    a = run(model, exs[:3], {g.name: ct})[0]
    assert torch.equal(a, run(model, exs[:3], {g.name: ct})[0])


def test_fault_conditioning(c17_set):
    g, ct, exs = c17_set
    model = policy(dim(ct, exs))
    with torch.no_grad():
        outs = [run(model, [e], {g.name: ct})[0] for e in exs]
        blind = []
        for e in exs:
            b = collate([e], {g.name: ct}, model.relations)
            b["x"][:, ct.x_struct.size(1):] = 0
            blind.append(model(b["x"], b["node_type"], b["edge_index"], b["is_pi"]))
    assert len({tuple(o.round(decimals=5).tolist()) for o in outs}) > len(exs) // 2
    assert all(torch.allclose(b, blind[0]) for b in blind)


def test_gradients_everywhere_and_single_pi(c17_set):
    g, ct, exs = c17_set
    model = policy(dim(ct, exs)).train()
    logits, b = run(model, exs[:8], {g.name: ct})
    vector_loss(logits, b["target"], b["pi_graph"], b["num_graphs"]).backward()
    for n, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), n
        assert p.grad.abs().sum() > 0, n
    head = PIInteractionHead()          # one-PI graphs, and a graph id (1) with no PI
    h = torch.randn(3, 64, requires_grad=True)
    out = head(h, torch.tensor([0, 2, 2]))
    assert out.shape == (3,) and torch.isfinite(out).all()
    out.sum().backward()
    assert torch.isfinite(h.grad).all()
    assert torch.isfinite(head(torch.randn(1, 64))).all()


def test_factory(c17_set):
    g, ct, exs = c17_set
    d = dim(ct, exs)
    torch.manual_seed(0)
    ref = VectorPolicy(stage35_encoder(d, REL))
    ind = make_policy("independent", d, REL)
    assert type(ind) is VectorPolicy
    assert list(ind.state_dict()) == list(ref.state_dict()) and nparams(ind) == nparams(ref)
    wide = make_policy("independent-wide", d, REL)
    inter = make_policy("interaction", d, REL)
    assert abs(nparams(wide) - nparams(inter)) < 66
    with pytest.raises(ValueError):
        make_policy("nope", d)
    # same seed -> the "independent" factory model IS the Stage 4 model, weight for weight
    torch.manual_seed(0)
    again = make_policy("independent", d, REL)
    assert all(torch.equal(a, b) for a, b in zip(again.state_dict().values(),
                                                ref.state_dict().values()))
    # and every head gets the identical encoder initialisation for a given seed
    for head in ("independent-wide", "interaction"):
        torch.manual_seed(0)
        other = make_policy(head, d, REL)
        assert all(torch.equal(a, b) for a, b in zip(other.encoder.state_dict().values(),
                                                    ref.encoder.state_dict().values()))
    # the preserved Stage 4 checkpoints load strictly into the "independent" head
    ck = ROOT / "results" / "stage4" / "ckpt" / "hgat_care_s0.pt"
    if not ck.exists():
        pytest.skip("no Stage 4 checkpoint")
    sd = torch.load(ck, map_location="cpu", weights_only=False)["state"]
    ind.load_state_dict(sd, strict=True)


def test_overfit_c17(c17_set):
    g, ct, exs = c17_set
    torch.manual_seed(0)
    model = make_policy("interaction", dim(ct, exs), REL)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    rng = random.Random(0)
    for _ in range(200):
        batch = [exs[rng.randrange(len(exs))] for _ in range(16)]
        logits, b = run(model, batch, {g.name: ct})
        loss = vector_loss(logits, b["target"], b["pi_graph"], b["num_graphs"])
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        det = [detected_by(ct, e.fault, decode(run(model, [e], {g.name: ct})[0]).tolist())
               for e in exs]
    guess = random_detect_prob(g, [e.fault for e in exs], width=1024).mean()
    assert sum(det) / len(det) > max(0.8, guess + 0.15)
