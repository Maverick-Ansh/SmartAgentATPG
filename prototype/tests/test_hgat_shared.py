"""Stage 3.5: the shared-weight (recurrent) HGAT encoder.

One block (HGATLayer + skip + LayerNorm), applied K times after an input
projection P. What has to hold, and what it is checked against:

* K = 1 works, and every K is the hand-written loop
      H_0 = P x,  H_k = LN(H_{k-1} + layer(H_{k-1}))
* the default encoder is still the Stage 3 stack, parameter for parameter
* a shared encoder IS a stack whose layers all hold the same weights: same
  output, and its gradient is the sum of that stack's per-layer gradients
  (backpropagation through the repeated block)
* the parameter count and state_dict do not depend on K
* K sets the receptive field exactly: the changed rows are the K-hop ball
  (both directions), the K-hop forward ball (drive-only) or the K-hop
  backward ball (justify-only), checked against BFS
* gradients flow through all K steps and no further
* batching variable-size graphs, permutation of edges, no NaN/Inf at K = 64
* input injection (off by default) is H_k = LN(H_{k-1} + layer(H_{k-1}) + H_0),
  adds no parameters and no hops
"""

from __future__ import annotations

import copy
from collections import deque
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch_geometric.data import Batch

from src.bench import bench_to_verilog, parse_bench
from src.dataset import DRIVE, JUSTIFY, NODE, to_heterodata
from src.fault import Fault, enumerate_faults
from src.graph_builder import build_graph
from src.hgat import NUM_TYPES, RELATIONS, HGATEncoder, HGATLayer, unpack_heterodata
from src.yosys_parser import load_netlist, synthesize

ROOT = Path(__file__).resolve().parent.parent
ATOL = 1e-5


@pytest.fixture(scope="module")
def c432(tmp_path_factory):
    out = tmp_path_factory.mktemp("shared_iscas")
    src, _ = bench_to_verilog(parse_bench(ROOT / "circuits" / "iscas85" / "c432.bench"))
    v = out / "c432.v"
    v.write_text(src)
    return build_graph(load_netlist(synthesize(v, out / "c432.json", flow="techmap")),
                       "techmap")


def _shared(data, k, seed=0, **kw):
    torch.manual_seed(seed)
    return HGATEncoder.for_data(data, num_steps=k, shared_weights=True, **kw).eval()


def _ball(g, k, hops, step):
    seen, frontier = {k}, deque([(k, 0)])
    while frontier:
        n, d = frontier.popleft()
        if d == hops:
            continue
        for m in step(n):
            if m not in seen:
                seen.add(m)
                frontier.append((m, d + 1))
    return seen


def _changed(a, b):
    """Rows that differ AT ALL. Rows outside the receptive field are computed
    from bit-identical inputs in the same order, so they are bit-identical."""
    return {int(i) for i in torch.nonzero((a - b).abs().amax(-1) > 0).flatten()}


def _loop(enc, x, t, ei, steps):
    """The shared encoder written out by hand from its parts."""
    layer, norm = enc.layers[0], enc.norms[0]
    h = enc.input_proj(x)
    for _ in range(steps):
        h = norm(h + layer(h, t, ei)[0])
    return h


# --------------------------------------------------------------------------
# K = 1, the hand-written loop, and the Stage 3 default
# --------------------------------------------------------------------------


def test_one_step_works(c17_gates):
    d = to_heterodata(c17_gates, Fault.on(c17_gates, "G16", "SA0"))
    enc = _shared(d, 1)
    h, att, hidden = enc(d, return_attention=True, return_hidden=True)
    x, t, ei, _ = unpack_heterodata(d)
    assert h.shape == (13, 64) and torch.isfinite(h).all()
    assert len(att) == 1 and len(hidden) == 2
    assert torch.allclose(hidden[0], enc.input_proj(x), atol=0)
    assert torch.allclose(h, _loop(enc, x, t, ei, 1), atol=ATOL)


@pytest.mark.parametrize("k", [2, 4, 9])
def test_every_k_is_the_hand_written_loop(c17_gates, k):
    d = to_heterodata(c17_gates, Fault.on(c17_gates, "G11", "SA1"))
    enc = _shared(d, k)
    x, t, ei, _ = unpack_heterodata(d)
    h, hidden = enc(d, return_hidden=True)
    assert torch.allclose(h, _loop(enc, x, t, ei, k), atol=ATOL)
    assert len(hidden) == k + 1 and torch.equal(hidden[-1], h)


STAGE3_KEYS = [f"layers.{k}.{p}" for k in range(4)
               for p in ("W.drive.weight", "W.justify.weight", "a.drive", "a.justify",
                         "phi.weight")]
STAGE3_KEYS += ["skips.0.weight"] + [f"norms.{k}.{p}" for k in range(4) for p in ("weight", "bias")]


def test_k4_default_is_still_the_stage3_stack(c17_gates):
    """No new argument: four independent layers, the first with a linear skip,
    no input projection, and the Stage 3 forward pass."""
    d = to_heterodata(c17_gates, Fault.on(c17_gates, "G16", "SA0"))
    torch.manual_seed(0)
    enc = HGATEncoder.for_data(d).eval()
    assert sorted(enc.state_dict()) == sorted(STAGE3_KEYS)
    assert enc.num_steps == enc.num_layers == 4 and not enc.shared_weights
    assert enc.input_proj is None and len(enc.layers) == 4
    assert sum(p.numel() for p in enc.parameters()) == 32832      # Stage 3's count
    for kw in (dict(num_layers=4), dict(num_steps=4), dict(num_steps=4, shared_weights=False)):
        torch.manual_seed(0)
        assert torch.equal(HGATEncoder.for_data(d, **kw).eval()(d), enc(d))
    x, t, ei, _ = unpack_heterodata(d)
    h = x
    for k in range(4):                      # the Stage 3 loop, verbatim
        h = enc.norms[k](enc.skips[k](h) + enc.layers[k](h, t, ei)[0])
    assert torch.equal(enc(d), h)


def test_shared_k4_is_a_stack_of_four_copies_of_one_block(c17_gates):
    """Copy the shared block into all four layers of a stacked encoder (with
    the same input projection): identical output. Sharing is the only
    difference between the two architectures."""
    d = to_heterodata(c17_gates, Fault.on(c17_gates, "G11", "SA0", "G16"))
    shared = _shared(d, 4)
    stacked = HGATEncoder.for_data(d, num_steps=4, input_proj=True).eval()
    with torch.no_grad():
        stacked.input_proj.weight.copy_(shared.input_proj.weight)
        for k in range(4):
            stacked.layers[k].load_state_dict(shared.layers[0].state_dict())
            stacked.norms[k].load_state_dict(shared.norms[0].state_dict())
    assert torch.allclose(stacked(d), shared(d), atol=1e-6)


def test_depth_arguments_are_checked():
    with pytest.raises(ValueError, match="disagree"):
        HGATEncoder(31, num_layers=4, num_steps=8)
    with pytest.raises(ValueError, match="input_proj"):
        HGATEncoder(31, shared_weights=True, input_proj=False)
    with pytest.raises(ValueError, match=">= 1"):
        HGATEncoder(31, num_steps=0, shared_weights=True)


def test_only_a_shared_encoder_can_change_k_at_run_time(c17_gates):
    d = to_heterodata(c17_gates)
    torch.manual_seed(0)
    with pytest.raises(ValueError, match="stacked"):
        HGATEncoder.for_data(d).eval()(d, num_steps=8)
    enc4 = _shared(d, 4)
    enc8 = _shared(d, 8)
    enc8.load_state_dict(enc4.state_dict())
    assert torch.equal(enc4(d, num_steps=8), enc8(d))
    assert not torch.allclose(enc4(d), enc8(d), atol=1e-3)


# --------------------------------------------------------------------------
# The weights are shared
# --------------------------------------------------------------------------


@pytest.mark.parametrize("k", [1, 2, 4, 16, 32])
def test_parameter_count_does_not_depend_on_k(c17_gates, k):
    d = to_heterodata(c17_gates)
    ref = _shared(d, 1)
    enc = _shared(d, k)
    assert len(enc.layers) == len(enc.norms) == 1
    assert sum(p.numel() for p in enc.parameters()) == \
        sum(p.numel() for p in ref.parameters()) ==         31 * 64 + 2 * (64 * 32 + 2 * 32 + 8) + 8 * NUM_TYPES ** 2 + 2 * 64
    assert list(enc.state_dict()) == list(ref.state_dict())
    enc.load_state_dict(ref.state_dict(), strict=True)


def test_shared_parameters_are_reused_at_every_step(c17_gates):
    """The gradient of a shared weight is the SUM of the gradients the same
    weight would get at each step of an unrolled copy: the block is reused,
    not re-created, and every step contributes."""
    g = c17_gates
    d = to_heterodata(g, Fault.on(g, "G16", "SA0"))
    k = 5
    shared = _shared(d, k).train()
    unrolled = HGATEncoder.for_data(d, num_steps=k, input_proj=True).train()
    with torch.no_grad():
        unrolled.input_proj.weight.copy_(shared.input_proj.weight)
        for i in range(k):
            unrolled.layers[i].load_state_dict(shared.layers[0].state_dict())
            unrolled.norms[i].load_state_dict(shared.norms[0].state_dict())
    torch.manual_seed(1)
    target = torch.randn(g.num_nodes, 64)
    F.mse_loss(shared(d), target).backward()
    F.mse_loss(unrolled(d), target).backward()
    for r in RELATIONS:
        want = sum(unrolled.layers[i].W[r].weight.grad for i in range(k))
        assert torch.allclose(shared.layers[0].W[r].weight.grad, want, atol=1e-6), r
        want = sum(unrolled.layers[i].a[r].grad for i in range(k))
        assert torch.allclose(shared.layers[0].a[r].grad, want, atol=1e-6), r
    want = sum(unrolled.layers[i].phi.weight.grad for i in range(k))
    assert torch.allclose(shared.layers[0].phi.weight.grad, want, atol=1e-6)
    want = sum(unrolled.norms[i].weight.grad for i in range(k))
    assert torch.allclose(shared.norms[0].weight.grad, want, atol=1e-6)
    # and every step really contributes: no single step's gradient is the total
    for i in range(k):
        assert not torch.allclose(unrolled.layers[i].W[DRIVE].weight.grad,
                                  shared.layers[0].W[DRIVE].weight.grad, atol=1e-6)


def test_editing_the_block_changes_every_step(c17_gates):
    d = to_heterodata(c17_gates)
    enc = _shared(d, 3)
    _, att = enc(d, return_attention=True)
    with torch.no_grad():
        enc.layers[0].a[DRIVE].add_(1.0)
    _, att2 = enc(d, return_attention=True)
    for s in range(3):
        assert not torch.allclose(att[s][DRIVE][1], att2[s][DRIVE][1], atol=1e-4)
        assert torch.equal(att[s][JUSTIFY][0], att2[s][JUSTIFY][0])


def test_drive_and_justify_stay_separate_inside_the_block(c17_gates):
    d = to_heterodata(c17_gates)
    enc = _shared(d, 6)
    lay = enc.layers[0]
    assert lay.W[DRIVE].weight.data_ptr() != lay.W[JUSTIFY].weight.data_ptr()
    assert lay.a[DRIVE].data_ptr() != lay.a[JUSTIFY].data_ptr()
    assert not torch.equal(lay.W[DRIVE].weight, lay.W[JUSTIFY].weight)


@pytest.mark.parametrize("k", [1, 3, 6])
def test_attention_is_a_distribution_at_every_step(c17_gates, k):
    d = to_heterodata(c17_gates, Fault.on(c17_gates, "G19", "SA1"))
    _, att = _shared(d, k, heads=2)(d, return_attention=True)
    assert len(att) == k
    n = c17_gates.num_nodes
    for step in att:
        for r, (ei, alpha) in step.items():
            sums = torch.zeros(n, 2).index_add_(0, ei[1], alpha)
            has = torch.zeros(n, dtype=torch.bool)
            has[ei[1]] = True
            assert torch.allclose(sums[has], torch.ones_like(sums[has]), atol=1e-6)
            assert (sums[~has] == 0).all()


# --------------------------------------------------------------------------
# Receptive field and direction
# --------------------------------------------------------------------------


def _perturbed(g, d, site):
    k = g.id_of(site) if isinstance(site, str) else site
    d2 = d.clone()
    torch.manual_seed(hash(site) % 1000)
    d2[NODE].x = d2[NODE].x.double()
    d2[NODE].x[k] += torch.randn(d.x_dict[NODE].size(1), dtype=torch.double)
    return k, d2


def _c432_sites(g):
    return [n.id for n in g.nodes if n.kind == "GATE"][::60]


@pytest.mark.parametrize("k", [1, 2, 3, 5, 8])
def test_k_sets_the_receptive_field_exactly(c432, k):
    """ONE set of weights, run for K steps: the rows that change when node v's
    input changes are exactly the K-hop ball around v in DRIVE u JUSTIFY. In
    float64, so a long path's tiny change is not rounded away."""
    g = c432
    d = to_heterodata(g)
    d[NODE].x = d[NODE].x.double()
    enc = _shared(d, 8).double()
    both = lambda n: g.predecessors(n) + g.successors(n)  # noqa: E731
    for v in _c432_sites(g):
        _, d2 = _perturbed(g, d, v)
        changed = _changed(enc(d, num_steps=k), enc(d2, num_steps=k))
        assert changed == _ball(g, v, k, both), (v, k)


@pytest.mark.parametrize("relation,step_name", [(DRIVE, "successors"), (JUSTIFY, "predecessors")])
@pytest.mark.parametrize("k", [2, 5])
def test_one_relation_stays_one_directional_at_every_k(c432, relation, step_name, k):
    """drive-only: a change reaches exactly the K-hop FORWARD ball (descendants).
    justify-only: exactly the K-hop BACKWARD ball (ancestors)."""
    g = c432
    d = to_heterodata(g)
    d[NODE].x = d[NODE].x.double()
    enc = _shared(d, k, relations=(relation,)).double()
    step = getattr(g, step_name)
    for v in _c432_sites(g):
        _, d2 = _perturbed(g, d, v)
        assert _changed(enc(d), enc(d2)) == _ball(g, v, k, step), (v, relation)


def test_full_model_combines_both_directions(c432):
    """The two-relation encoder reaches nodes that are neither ancestors nor
    descendants (a sibling: down one edge, back up another), so its ball is
    strictly larger than forward u backward."""
    g = c432
    d = to_heterodata(g)
    d[NODE].x = d[NODE].x.double()
    enc = _shared(d, 3).double()
    strictly = 0
    for v in _c432_sites(g):
        _, d2 = _perturbed(g, d, v)
        changed = _changed(enc(d), enc(d2))
        fwd, bwd = _ball(g, v, 3, g.successors), _ball(g, v, 3, g.predecessors)
        assert fwd | bwd <= changed
        strictly += bool(changed - (fwd | bwd))
    assert strictly > 0


def test_shared_one_direction_is_still_provably_blind(c17_gates):
    """The Stage 3 blindness pairs (G1/G6 for drive-only, G10/G19 for
    justify-only) stay blind at any K, and the two-relation encoder separates
    both."""
    g = c17_gates
    d = to_heterodata(g)
    G1, G6, G10, G19 = (g.id_of(n) for n in ("G1", "G6", "G10", "G19"))
    for k in (2, 8):
        drive = _shared(d, k, relations=(DRIVE,))(d)
        justify = _shared(d, k, relations=(JUSTIFY,))(d)
        both = _shared(d, k)(d)
        assert torch.allclose(drive[G1], drive[G6], atol=1e-6)
        assert torch.allclose(justify[G10], justify[G19], atol=1e-6)
        assert not torch.allclose(both[G1], both[G6], atol=1e-3)
        assert not torch.allclose(both[G10], both[G19], atol=1e-3)


def test_gradient_flows_through_all_k_steps_and_no_further(c432):
    """d(output of node v) / d(input x_u) is non-zero exactly for u in the
    K-hop ball of v: the gradient crosses every one of the K repeated steps."""
    g = c432
    d = to_heterodata(g)
    d[NODE].x = d[NODE].x.double().requires_grad_(True)
    k = 6
    enc = _shared(d, k).double().train()
    v = _c432_sites(g)[2]
    enc(d)[v].sum().backward()
    reached = {int(i) for i in torch.nonzero(d[NODE].x.grad.abs().amax(-1) > 0).flatten()}
    assert reached == _ball(g, v, k, lambda n: g.predecessors(n) + g.successors(n))
    for name, p in enc.named_parameters():
        assert p.grad is not None and p.grad.abs().sum() > 0, name


# --------------------------------------------------------------------------
# Batches, symmetry, numerics
# --------------------------------------------------------------------------


def test_a_batch_of_variable_size_graphs_is_its_graphs_side_by_side(synth, c432):
    graphs = [synth("c17_gates")[0], synth("mux_xor")[0], c432]
    items = [to_heterodata(g, enumerate_faults(g)[i]) for g, i in zip(graphs, (0, 7, 99))]
    enc = _shared(items[0], 8)
    together = enc(Batch.from_data_list(items))
    alone = torch.cat([enc(it) for it in items])
    assert together.shape[0] == sum(g.num_nodes for g in graphs)
    assert torch.allclose(together, alone, atol=ATOL)


def test_edge_order_does_not_matter(c432):
    d = to_heterodata(c432, enumerate_faults(c432)[321])
    enc = _shared(d, 12, heads=2)
    shuffled = d.clone()
    torch.manual_seed(9)
    for r in RELATIONS:
        p = torch.randperm(d[NODE, r, NODE].edge_index.size(1))
        shuffled[NODE, r, NODE].edge_index = d[NODE, r, NODE].edge_index[:, p]
    assert torch.allclose(enc(shuffled), enc(d), atol=ATOL)


@pytest.mark.parametrize("scale", [1.0, 100.0])
def test_no_nan_or_inf_at_k64(c432, scale):
    d = to_heterodata(c432, enumerate_faults(c432)[5])
    d[NODE].x = d[NODE].x * scale
    enc = _shared(d, 64).train()
    h = enc(d)
    assert torch.isfinite(h).all()
    h.pow(2).mean().backward()
    for name, p in enc.named_parameters():
        assert torch.isfinite(p.grad).all(), name


def test_fault_conditioning_reaches_the_output(c17_gates):
    """Every c17 fault still gets its own embedding through the shared stack."""
    g = c17_gates
    enc = _shared(to_heterodata(g), 8)
    seen = {enc(to_heterodata(g, f)).detach().numpy().tobytes() for f in enumerate_faults(g)}
    assert len(seen) == 34


def test_stage2_input_is_not_mutated(c17_gates):
    d = to_heterodata(c17_gates, Fault.on(c17_gates, "G16", "SA0"))
    before = copy.deepcopy(d)
    _shared(d, 8)(d)
    assert torch.equal(d[NODE].x, before[NODE].x)
    for r in RELATIONS:
        assert torch.equal(d[NODE, r, NODE].edge_index, before[NODE, r, NODE].edge_index)


def test_unshared_layer_still_used_for_the_block():
    """The block is an ordinary HGATLayer: everything test_hgat.py proves about
    the layer (it IS the equation) applies to the shared encoder's block."""
    enc = HGATEncoder(31, num_steps=16, shared_weights=True)
    assert type(enc.layers[0]) is HGATLayer
    assert enc.layers[0].in_dim == enc.layers[0].output_dim == 64


# --------------------------------------------------------------------------
# Input injection (the oversmoothing mitigation tested in the depth probe)
# --------------------------------------------------------------------------


@pytest.mark.parametrize("k", [1, 3, 7])
def test_input_injection_is_the_hand_written_loop(c17_gates, k):
    """H_k = LN(H_{k-1} + layer(H_{k-1}) + H_0), the same block every step."""
    d = to_heterodata(c17_gates, Fault.on(c17_gates, "G11", "SA1"))
    enc = _shared(d, k, input_injection=True)
    x, t, ei, _ = unpack_heterodata(d)
    layer, norm = enc.layers[0], enc.norms[0]
    h0 = h = enc.input_proj(x)
    for _ in range(k):
        h = norm(h + layer(h, t, ei)[0] + h0)
    assert torch.allclose(enc(d), h, atol=ATOL)


def test_input_injection_is_off_by_default_and_adds_no_parameters(c17_gates):
    d = to_heterodata(c17_gates, Fault.on(c17_gates, "G16", "SA0"))
    plain, inj = _shared(d, 6), _shared(d, 6, input_injection=True)
    assert plain.input_injection is False
    assert plain.state_dict().keys() == inj.state_dict().keys()
    assert all(torch.equal(plain.state_dict()[n], v) for n, v in inj.state_dict().items())
    # same weights, so the only difference is the injection, and it is a real one
    assert not torch.allclose(plain(d), inj(d), atol=1e-3)
    assert torch.equal(plain(d), _shared(d, 6, input_injection=False)(d))


def test_injection_adds_the_input_not_the_state(c17_gates):
    """What is injected must be H_0, new information, not the current state.
    LayerNorm is scale-invariant, LN(2h) = LN(h), so adding the state to
    itself is (up to eps) no change at all. With a silent block (zero W, so
    every message is sigma(0) = 0) and a non-trivial LayerNorm, injecting H_0
    must still move the output, while injecting H_{k-1} would not."""
    d = to_heterodata(c17_gates, Fault.on(c17_gates, "G11", "SA1"))
    plain, inj = _shared(d, 3), _shared(d, 3, input_injection=True)
    torch.manual_seed(2)
    gamma, beta = torch.rand(64) + 0.5, torch.randn(64)
    with torch.no_grad():
        for enc in (plain, inj):
            for r in RELATIONS:
                enc.layers[0].W[r].weight.zero_()
            enc.norms[0].weight.copy_(gamma)
            enc.norms[0].bias.copy_(beta)
    # the premise: adding the state to itself is invisible to LayerNorm
    h = plain(d, num_steps=1)
    assert torch.allclose(plain.norms[0](2 * h), plain.norms[0](h), atol=1e-4)
    # so only a genuinely new term, H_0, can move a silent block's output
    assert (inj(d) - plain(d)).abs().max() > 0.1


def test_input_injection_needs_the_projection():
    with pytest.raises(ValueError, match="input_proj"):
        HGATEncoder(31, num_steps=4, input_injection=True)
    # a stacked encoder with a projection may inject too
    enc = HGATEncoder(31, num_steps=4, input_proj=True, input_injection=True)
    assert len(enc.layers) == 4


@pytest.mark.parametrize("k", [2, 5])
def test_input_injection_keeps_the_receptive_field(c432, k):
    """H_0 is the node's own row, so injecting it adds no hops."""
    g = c432
    d = to_heterodata(g)
    d[NODE].x = d[NODE].x.double()
    enc = _shared(d, k, input_injection=True).double()
    both = lambda n: g.predecessors(n) + g.successors(n)  # noqa: E731
    for v in _c432_sites(g):
        _, d2 = _perturbed(g, d, v)
        assert _changed(enc(d), enc(d2)) == _ball(g, v, k, both), (v, k)
