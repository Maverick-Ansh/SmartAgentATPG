"""The HGAT encoder: HeteroData(G, fault) -> node embeddings.

What has to be true before an ATPG policy may sit on top of this encoder, and
the test that holds each claim against something other than hgat.py itself:

* the layer IS the paper's equation      a node-by-node loop over the
                                          CircuitGraph's own edge list
* softmax normalises per (relation, target)   torch_geometric.utils.softmax
* attention depends on the attending node; sigma is applied per block; and
  every slice of a_r and every row of phi means what the docs say
* DRIVE and JUSTIFY have separate parameters and separate output blocks,
  and gradient respects the blocks
* DRIVE carries information forward, JUSTIFY backward, and nothing travels
  further than num_layers hops           BFS on the CircuitGraph
* some things are provably invisible to a one-direction encoder (G1 vs G6 in
  c17), and the two-relation encoder sees them
* permuting nodes, reordering edges and batching graphs change nothing they
  should not
* every fault in the list gets its own embedding
* it runs on the Stage 2 output directly, every flow, real ISCAS-85
"""

from __future__ import annotations

import math
from collections import deque
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch_geometric.data import Batch, HeteroData
from torch_geometric.utils import softmax as pyg_softmax

from src.bench import bench_to_verilog, parse_bench
from src.dataset import DRIVE, JUSTIFY, NODE, to_heterodata
from src.fault import Fault, enumerate_faults
from src.graph_builder import build_graph
from src.hgat import (
    EDGE_DIM,
    NUM_TYPES,
    RELATIONS,
    HGATEncoder,
    HGATLayer,
    segment_softmax,
    unpack_heterodata,
)
from src.normalize import GATE_TYPE_INDEX
from src.pipeline import fault_conditioned_graph
from src.yosys_parser import load_netlist, synthesize

ROOT = Path(__file__).resolve().parent.parent
ATOL = 1e-5


def _seed(s=0):
    torch.manual_seed(s)


def _enc(data, **kw):
    _seed(kw.pop("seed", 0))
    return HGATEncoder.for_data(data, **kw).eval()


def _changed_rows(a, b, tol=1e-6):
    return {int(i) for i in torch.nonzero((a - b).abs().amax(-1) > tol).flatten()}


def _ball(g, k, hops, step):
    """Nodes within `hops` steps of k, moving by `step(node) -> neighbours`."""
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


@pytest.fixture(scope="module")
def c432(tmp_path_factory):
    out = tmp_path_factory.mktemp("hgat_iscas")
    src, _ = bench_to_verilog(parse_bench(ROOT / "circuits" / "iscas85" / "c432.bench"))
    v = out / "c432.v"
    v.write_text(src)
    return build_graph(load_netlist(synthesize(v, out / "c432.json", flow="techmap")),
                       "techmap")


# --------------------------------------------------------------------------
# Softmax
# --------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(5))
def test_segment_softmax_matches_pyg(seed):
    _seed(seed)
    e = torch.randn(200, 3) * 5
    idx = torch.randint(0, 40, (200,))
    assert torch.allclose(segment_softmax(e, idx, 50), pyg_softmax(e, idx, num_nodes=50),
                          atol=1e-6)


def test_segment_softmax_sums_to_one_and_survives_huge_logits():
    e = torch.tensor([[1e4], [1e4 - 1], [-1e4], [3.0]])
    idx = torch.tensor([0, 0, 1, 1])
    a = segment_softmax(e, idx, 3)            # node 2 has no edges at all
    assert torch.isfinite(a).all()
    assert torch.allclose(a[:2].sum(), torch.tensor(1.0))
    assert torch.allclose(a[2:].sum(), torch.tensor(1.0))
    assert a[0] > a[1] and a[3] > 0.99


# --------------------------------------------------------------------------
# The layer is the equation
# --------------------------------------------------------------------------


def _reference_layer(layer, g, x, node_type, edge_attr=None):
    """Eq. (att-logit), (att), (hgat), one node at a time.

    Neighbourhoods come from the CircuitGraph's own edge list, not from the
    HeteroData's edge_index, and the softmax is torch.softmax over a Python
    list, so nothing here shares code with HGATLayer.forward.
    """
    H, C, T = layer.heads, layer.out_dim, layer.num_types
    act = {"elu": F.elu, "relu": F.relu, "tanh": torch.tanh}[layer.activation]
    blocks = []
    for r in layer.relations:
        W, a = layer.W[r].weight, layer.a[r]
        rows = []
        for i in range(g.num_nodes):
            if r == DRIVE:      # i hears from its drivers
                nbrs = [(e.src, k) for k, e in enumerate(g.edges) if e.dst == i]
            else:               # i hears from its readers
                nbrs = [(e.dst, k) for k, e in enumerate(g.edges) if e.src == i]
            heads = []
            for hh in range(H):
                Wh = W[hh * C:(hh + 1) * C]
                zi = Wh @ x[i]
                logits, msgs = [], []
                for j, k in nbrs:
                    zj = Wh @ x[j]
                    parts = [zi, zj]
                    if layer.type_dim:
                        parts.append(layer.phi.weight[int(node_type[i]) * T + int(node_type[j])])
                    m = zj
                    if layer.edge_dim:
                        parts.append(edge_attr[k])
                        m = zj + layer.U[r].weight[hh * C:(hh + 1) * C] @ edge_attr[k]
                    logits.append(F.leaky_relu(a[hh] @ torch.cat(parts), layer.negative_slope))
                    msgs.append(m)
                if nbrs:
                    alpha = torch.softmax(torch.stack(logits), 0)
                    agg = sum(al * m for al, m in zip(alpha, msgs))
                else:
                    agg = torch.zeros(C)
                heads.append(act(agg))
            rows.append(torch.cat(heads))
        blocks.append(torch.stack(rows))
    return torch.cat(blocks, dim=-1)


@pytest.mark.parametrize("heads,type_dim,edge_dim,activation", [
    (1, 8, 0, "elu"),          # the paper's equation, the default
    (1, 0, 0, "elu"),          # no phi
    (3, 4, 0, "relu"),         # several heads
    (2, 8, EDGE_DIM, "tanh"),  # edge features in logit and message
])
@pytest.mark.parametrize("fault", [None, ("G11", "SA1", None), ("G11", "SA0", "G16")])
def test_layer_is_the_equation(synth, heads, type_dim, edge_dim, activation, fault):
    g = synth("c17_gates")[0]
    f = None if fault is None else Fault.on(g, *fault)
    d = to_heterodata(g, f)
    x, t, ei, ea = unpack_heterodata(d, with_edge_attr=True)
    _seed(1)
    layer = HGATLayer(x.size(1), 5, heads=heads, type_dim=type_dim, edge_dim=edge_dim,
                      activation=activation)
    got, _ = layer(x, t, ei, ea)
    want = _reference_layer(layer, g, x, t, ea[DRIVE])
    assert got.shape == (g.num_nodes, 2 * heads * 5)
    assert torch.allclose(got, want, atol=ATOL)


def test_the_equation_holds_on_a_flow_with_wide_gates(synth):
    # nand flow: abc writes a single NAND per ISCAS gate, so pins and
    # neighbourhood sizes differ from techmap's 2-input chains
    g = synth("c17", "nand")[0]
    d = to_heterodata(g, enumerate_faults(g)[5])
    x, t, ei, ea = unpack_heterodata(d, with_edge_attr=True)
    _seed(2)
    layer = HGATLayer(x.size(1), 4, heads=2, edge_dim=EDGE_DIM)
    assert torch.allclose(layer(x, t, ei, ea)[0],
                          _reference_layer(layer, g, x, t, ea[DRIVE]), atol=ATOL)


def test_attention_is_a_distribution_per_relation_and_target(c17_gates):
    d = to_heterodata(c17_gates, Fault.on(c17_gates, "G16", "SA0"))
    _, att = _enc(d, heads=2)(d, return_attention=True)
    n = c17_gates.num_nodes
    for layer_att in att:
        for r, (ei, alpha) in layer_att.items():
            assert alpha.shape == (ei.size(1), 2)
            assert (alpha > 0).all()
            sums = torch.zeros(n, 2).index_add_(0, ei[1], alpha)
            has = torch.zeros(n, dtype=torch.bool)
            has[ei[1]] = True
            assert torch.allclose(sums[has], torch.ones_like(sums[has]), atol=1e-6)
            assert (sums[~has] == 0).all()


def test_drive_hears_the_fanin_and_justify_hears_the_fanout(c17_gates):
    d = to_heterodata(c17_gates)
    _, att = _enc(d)(d, return_attention=True)
    for i in range(c17_gates.num_nodes):
        drive_ei = att[0][DRIVE][0]
        justify_ei = att[0][JUSTIFY][0]
        assert sorted(drive_ei[0][drive_ei[1] == i].tolist()) == \
            sorted(c17_gates.predecessors(i))
        assert sorted(justify_ei[0][justify_ei[1] == i].tolist()) == \
            sorted(c17_gates.successors(i))


def test_empty_neighbourhood_is_an_exact_zero_block(c17_gates):
    """A PI has no drivers, a PO no readers: sigma(0) = 0, not garbage."""
    d = to_heterodata(c17_gates)
    x, t, ei, _ = unpack_heterodata(d)
    _seed(3)
    layer = HGATLayer(x.size(1), 6)
    out, _ = layer(x, t, ei)
    drive, justify = out[:, :6], out[:, 6:]
    for n in c17_gates.nodes:
        if n.is_primary_input:
            assert (drive[n.id] == 0).all()
        if n.kind == "PO":
            assert (justify[n.id] == 0).all()
    gates = c17_gates.gates()
    assert (drive[gates] != 0).any() and (justify[gates] != 0).any()


def test_attention_depends_on_the_target_not_only_its_neighbours(c17_gates):
    """LeakyReLU is what lets the attending node's own score reshape its attention.

    Without it, softmax_j(s_i + s_j) = softmax_j(s_j): the target's score
    cancels, and every node would weigh its neighbours the same way whatever
    state it is in. Push G16's own score far positive, then far negative:
    LeakyReLU's two slopes give two different distributions over the same two
    drivers (G2, G11).
    """
    g = c17_gates
    x, t, ei, _ = unpack_heterodata(to_heterodata(g))
    _seed(11)
    layer = HGATLayer(x.size(1), 6, type_dim=0)
    k = g.id_of("G16")

    def alpha_into_k(scale):
        x2 = x.clone()
        x2[k] = x[k] * scale            # only s_k moves; the drivers' scores do not
        e, a = layer(x2, t, ei)[1][DRIVE]
        return a[e[1] == k]

    assert not torch.allclose(alpha_into_k(100.0), alpha_into_k(-100.0), atol=1e-4)


@pytest.mark.parametrize("activation,lo,hi", [
    ("elu", -1.0, math.inf), ("relu", 0.0, math.inf), ("tanh", -1.0, 1.0)])
def test_each_relation_block_lies_in_the_range_of_sigma(c17_gates, activation, lo, hi):
    """sigma is applied per relation block. Large inputs would push a linear
    block far outside sigma's range, so this fails if sigma is skipped."""
    x, t, ei, _ = unpack_heterodata(to_heterodata(c17_gates))
    _seed(12)
    layer = HGATLayer(x.size(1), 8, activation=activation)
    out, _ = layer(x * 50, t, ei)
    assert out.min() >= lo and out.max() <= hi


def test_a_r_is_laid_out_target_then_neighbour(c17_gates):
    """a_r = [target | neighbour | phi | edge], the order of the concatenation.

    Keep only the target half: every logit into node i is the same number, so
    attention is uniform over each neighbourhood. Keep only the neighbour half:
    it is not. If the halves were swapped, the docs (and anyone reading a
    learned a_r) would have them backwards.
    """
    g = c17_gates
    x, t, ei, _ = unpack_heterodata(to_heterodata(g))
    c = 6

    def attention_keeping(cols):
        _seed(13)
        layer = HGATLayer(x.size(1), c, type_dim=0)
        with torch.no_grad():
            for r in RELATIONS:
                keep = torch.zeros_like(layer.a[r])
                keep[:, cols] = 1
                layer.a[r].mul_(keep)
        return layer(x, t, ei)[1]

    target_only = attention_keeping(slice(0, c))
    neighbour_only = attention_keeping(slice(c, 2 * c))
    for r in RELATIONS:
        e, a = target_only[r]
        deg = torch.zeros(g.num_nodes).index_add_(0, e[1], torch.ones(e.size(1)))
        uniform = 1.0 / deg[e[1]]
        assert torch.allclose(a[:, 0], uniform, atol=1e-6)
        e, a = neighbour_only[r]
        assert not torch.allclose(a[:, 0], uniform, atol=1e-3)


def test_phi_row_is_receiver_type_then_sender_type(c17_gates):
    """Row t_i * T + t_j of phi is (type of the attending node, type of the
    neighbour). G16 is a NAND driven by G2 (a PI) and G11 (a NAND). Light up
    only the row (NAND attending, PI sending), with every other part of a_r
    zeroed, and G16's DRIVE attention must move onto G2."""
    g = c17_gates
    x, t, ei, _ = unpack_heterodata(to_heterodata(g))
    _seed(14)
    layer = HGATLayer(x.size(1), 6, type_dim=4)
    with torch.no_grad():
        for r in RELATIONS:
            layer.a[r].zero_()
            layer.a[r][:, 12:16] = 1.0                  # the phi slice of a_r
        layer.phi.weight.zero_()
        layer.phi.weight[GATE_TYPE_INDEX["NAND"] * NUM_TYPES + GATE_TYPE_INDEX["PI"]] = 2.0
    e, a = layer(x, t, ei)[1][DRIVE]
    G16, G2, G11 = (g.id_of(n) for n in ("G16", "G2", "G11"))
    into = e[1] == G16
    w = dict(zip(e[0][into].tolist(), a[into, 0].tolist()))
    assert w[G2] > 0.99 and w[G11] < 0.01


# --------------------------------------------------------------------------
# DRIVE and JUSTIFY are separate
# --------------------------------------------------------------------------


def test_relations_own_separate_parameters(c17_gates):
    d = to_heterodata(c17_gates)
    enc = _enc(d)
    for layer in enc.layers:
        wd, wj = layer.W[DRIVE].weight, layer.W[JUSTIFY].weight
        ad, aj = layer.a[DRIVE], layer.a[JUSTIFY]
        assert wd.data_ptr() != wj.data_ptr() and ad.data_ptr() != aj.data_ptr()
        assert not torch.equal(wd, wj) and not torch.equal(ad, aj)
    names = {n for n, _ in enc.named_parameters()}
    assert any(".W.drive." in n for n in names) and any(".W.justify." in n for n in names)


def test_tied_ablation_really_shares(c17_gates):
    d = to_heterodata(c17_gates)
    enc = _enc(d, tie_relations=True)
    for layer in enc.layers:
        assert layer.W[DRIVE].weight is layer.W[JUSTIFY].weight
        assert layer.a[DRIVE] is layer.a[JUSTIFY]
    untied = _enc(d)
    assert sum(p.numel() for p in enc.parameters()) < \
        sum(p.numel() for p in untied.parameters())


def test_gradient_respects_the_relation_blocks(c17_gates):
    d = to_heterodata(c17_gates, Fault.on(c17_gates, "G11", "SA1"))
    x, t, ei, _ = unpack_heterodata(d)
    _seed(4)
    layer = HGATLayer(x.size(1), 6)
    out, _ = layer(x, t, ei)
    out[:, :6].pow(2).sum().backward()            # loss on the DRIVE block only
    assert layer.W[DRIVE].weight.grad.abs().sum() > 0
    assert layer.a[DRIVE].grad.abs().sum() > 0
    for p in (layer.W[JUSTIFY].weight, layer.a[JUSTIFY]):
        assert p.grad is None or (p.grad == 0).all()


def test_full_loss_trains_both_relations_in_every_layer(c17_gates):
    d = to_heterodata(c17_gates, Fault.on(c17_gates, "G16", "SA0"))
    enc = _enc(d).train()
    enc(d).pow(2).mean().backward()
    for layer in enc.layers:
        for r in RELATIONS:
            assert layer.W[r].weight.grad.abs().sum() > 0, r
            assert layer.a[r].grad.abs().sum() > 0, r
        assert layer.phi.weight.grad.abs().sum() > 0


def test_perturbing_justify_weights_leaves_the_drive_block_alone(c17_gates):
    d = to_heterodata(c17_gates)
    x, t, ei, _ = unpack_heterodata(d)
    _seed(5)
    layer = HGATLayer(x.size(1), 6)
    before, _ = layer(x, t, ei)
    with torch.no_grad():
        layer.W[JUSTIFY].weight.add_(torch.randn_like(layer.W[JUSTIFY].weight))
    after, _ = layer(x, t, ei)
    assert torch.equal(before[:, :6], after[:, :6])
    assert not torch.allclose(before[:, 6:], after[:, 6:])


def test_direction_is_semantics(c17_gates):
    """Swap the two edge sets.

    Tied parameters: the output is exactly the input with its two blocks
    swapped, because the model cannot tell which relation is which. Separate
    parameters: it is something else entirely. That difference is what the
    separate W_r and a_r buy.
    """
    d = to_heterodata(c17_gates, Fault.on(c17_gates, "G11", "SA0"))
    x, t, ei, _ = unpack_heterodata(d)
    swapped = {DRIVE: ei[JUSTIFY], JUSTIFY: ei[DRIVE]}
    for tie in (True, False):
        _seed(6)
        layer = HGATLayer(x.size(1), 6, tie_relations=tie)
        out, _ = layer(x, t, ei)
        out_sw, _ = layer(x, t, swapped)
        block_swapped = torch.cat([out[:, 6:], out[:, :6]], -1)
        if tie:
            assert torch.allclose(out_sw, block_swapped, atol=1e-6)
        else:
            assert not torch.allclose(out_sw, block_swapped, atol=1e-3)
            assert not torch.allclose(out_sw, out, atol=1e-3)


# --------------------------------------------------------------------------
# Where information can travel
# --------------------------------------------------------------------------


@pytest.mark.parametrize("layers", [1, 2, 3])
@pytest.mark.parametrize("site", ["G3", "G11", "G16", "G23"])
def test_receptive_field_is_exactly_num_layers_hops(c17_gates, layers, site):
    g = c17_gates
    d = to_heterodata(g, Fault.on(g, "G16", "SA0"))
    enc = _enc(d, num_layers=layers)
    k = g.id_of(site)
    base = enc(d)
    d2 = d.clone()
    d2[NODE].x[k] += torch.randn(d.x_dict[NODE].size(1))
    ball = _ball(g, k, layers, lambda n: g.predecessors(n) + g.successors(n))
    assert _changed_rows(base, enc(d2)) == ball


@pytest.mark.parametrize("relation,direction", [(DRIVE, "forward"), (JUSTIFY, "backward")])
@pytest.mark.parametrize("site", ["G1", "G3", "G11", "G16"])
def test_drive_moves_information_forward_and_justify_backward(c17_gates, relation,
                                                              direction, site):
    g = c17_gates
    d = to_heterodata(g)
    enc = _enc(d, num_layers=3, relations=(relation,))
    k = g.id_of(site)
    d2 = d.clone()
    d2[NODE].x[k] += torch.randn(d.x_dict[NODE].size(1))
    step = g.successors if direction == "forward" else g.predecessors
    assert _changed_rows(enc(d), enc(d2)) == _ball(g, k, 3, step)


def test_the_bare_equation_forgets_the_node_itself(c17_gates):
    """No residual, one layer: a node's own input does not reach its output.

    This is why the encoder adds the skip path. Without it, the fault site's
    own fault bits leave it after one layer.
    """
    g = c17_gates
    d = to_heterodata(g)
    enc = _enc(d, num_layers=1, residual=False, norm=False)
    k = g.id_of("G11")
    d2 = d.clone()
    d2[NODE].x[k] += 1.0
    changed = _changed_rows(enc(d), enc(d2))
    assert k not in changed
    assert changed == set(g.predecessors(k)) | set(g.successors(k))


def test_one_direction_is_provably_blind_where_two_are_not(c17_gates):
    """c17 has node pairs a one-relation encoder cannot separate, for ANY weights.

    G1 and G6 are PIs with one reader each: same features, no drivers. A
    drive-only encoder only ever sees a node's ancestors, so it gives them the
    same embedding. But G1 is 3 gates from an output and G6 is 4
    (G6 -> G11 -> G16 -> G23 -> PO).

    G10 and G19 are NANDs with two drivers and one reader each, and each
    reader is a NAND feeding a PO, so a justify-only encoder (descendants
    only) cannot separate them. But G10 sits at level 1 and G19 at level 2
    (G3 -> G11 -> G19).

    So "how far to an output" is invisible to DRIVE alone and "how deep from
    the inputs" to JUSTIFY alone. The two-relation encoder separates both.
    """
    g = c17_gates
    d = to_heterodata(g)
    G1, G6, G10, G19 = (g.id_of(n) for n in ("G1", "G6", "G10", "G19"))
    assert torch.equal(d[NODE].x[G1], d[NODE].x[G6])
    assert torch.equal(d[NODE].x[G10], d[NODE].x[G19])
    for seed in range(3):
        drive_only = _enc(d, relations=(DRIVE,), seed=seed)(d)
        justify_only = _enc(d, relations=(JUSTIFY,), seed=seed)(d)
        both = _enc(d, seed=seed)(d)
        assert torch.allclose(drive_only[G1], drive_only[G6], atol=1e-6)
        assert torch.allclose(justify_only[G10], justify_only[G19], atol=1e-6)
        assert not torch.allclose(both[G1], both[G6], atol=1e-3)
        assert not torch.allclose(both[G10], both[G19], atol=1e-3)


def _levels(g):
    """(longest path from any PI, longest path to any PO), per node."""
    fwd = {n: 0 for n in range(g.num_nodes)}
    for n in g.topo_order():
        for m in g.successors(n):
            fwd[m] = max(fwd[m], fwd[n] + 1)
    rev = {n: 0 for n in range(g.num_nodes)}
    for n in reversed(g.topo_order()):
        for m in g.successors(n):
            rev[n] = max(rev[n], rev[m] + 1)
    return fwd, rev


def test_encoder_can_learn_depth_in_both_directions(c17_gates):
    """Training sanity: encoder + linear head fits forward AND reverse level.

    Neither target is in the features; each needs messages along one relation.
    """
    g = c17_gates
    d = to_heterodata(g)
    fwd, rev = _levels(g)
    y = torch.tensor([[fwd[n], rev[n]] for n in range(g.num_nodes)], dtype=torch.float)
    _seed(7)
    enc = HGATEncoder.for_data(d, hidden=16, num_layers=4)
    head = torch.nn.Linear(enc.output_dim, 2)
    opt = torch.optim.Adam(list(enc.parameters()) + list(head.parameters()), lr=1e-2)
    first = None
    for _ in range(300):
        opt.zero_grad()
        loss = F.mse_loss(head(enc(d)), y)
        loss.backward()
        opt.step()
        first = first if first is not None else loss.item()
    assert loss.item() < 0.01 * first
    pred = head(enc(d)).round()
    assert torch.equal(pred, y)


# --------------------------------------------------------------------------
# Symmetries
# --------------------------------------------------------------------------


def _permuted(d, perm):
    """The same circuit with node old=perm[new]."""
    inv = torch.empty_like(perm)
    inv[perm] = torch.arange(perm.numel())
    out = HeteroData()
    out[NODE].x = d[NODE].x[perm]
    out[NODE].node_type = d[NODE].node_type[perm]
    for r in RELATIONS:
        out[NODE, r, NODE].edge_index = inv[d[NODE, r, NODE].edge_index]
        out[NODE, r, NODE].edge_attr = d[NODE, r, NODE].edge_attr
    out.schema = "unified"
    return out


@pytest.mark.parametrize("seed", range(3))
def test_permutation_equivariance(c17_gates, seed):
    d = to_heterodata(c17_gates, Fault.on(c17_gates, "G11", "SA1", "G16"))
    _seed(100 + seed)
    perm = torch.randperm(c17_gates.num_nodes)
    enc = _enc(d, edge_dim=EDGE_DIM)
    assert torch.allclose(enc(_permuted(d, perm)), enc(d)[perm], atol=ATOL)


def test_edge_order_does_not_matter(c432):
    d = to_heterodata(c432, enumerate_faults(c432)[123])
    enc = _enc(d, edge_dim=EDGE_DIM, heads=2)
    shuffled = d.clone()
    _seed(9)
    for r in RELATIONS:
        p = torch.randperm(d[NODE, r, NODE].edge_index.size(1))
        shuffled[NODE, r, NODE].edge_index = d[NODE, r, NODE].edge_index[:, p]
        shuffled[NODE, r, NODE].edge_attr = d[NODE, r, NODE].edge_attr[p]
    assert torch.allclose(enc(shuffled), enc(d), atol=ATOL)


def test_a_batch_is_its_graphs_side_by_side(synth, c432):
    graphs = [synth("c17_gates")[0], synth("mux_xor")[0], c432]
    items = [to_heterodata(g, enumerate_faults(g)[i]) for g, i in zip(graphs, (0, 7, 99))]
    enc = _enc(items[0])
    batch = Batch.from_data_list(items)
    together = enc(batch)
    alone = torch.cat([enc(it) for it in items])
    assert torch.allclose(together, alone, atol=ATOL)


def test_eval_is_deterministic_and_dropout_only_acts_in_training(c17_gates):
    d1 = to_heterodata(c17_gates, Fault.on(c17_gates, "G16", "SA0"))
    d2 = to_heterodata(c17_gates, Fault.on(c17_gates, "G16", "SA0"))
    enc = _enc(d1, dropout=0.3, attn_dropout=0.3)
    assert torch.equal(enc(d1), enc(d2))
    enc.train()
    assert not torch.equal(enc(d1), enc(d1))


# --------------------------------------------------------------------------
# Fault information
# --------------------------------------------------------------------------


def _assert_all_faults_distinct(g, enc):
    seen = {}
    for f in enumerate_faults(g):
        h = enc(to_heterodata(g, f))
        key = h.detach().numpy().tobytes()
        assert key not in seen, f"{f.describe(g)} encodes like {seen[key]}"
        seen[key] = f.describe(g)
    return len(seen)


def test_every_c17_fault_gets_its_own_embedding(c17_gates):
    d = to_heterodata(c17_gates)
    assert _assert_all_faults_distinct(c17_gates, _enc(d)) == 34


def test_every_c432_fault_gets_its_own_embedding(c432):
    d = to_heterodata(c432)
    assert _assert_all_faults_distinct(c432, _enc(d, num_layers=2)) == 1100


def test_a_fault_changes_embeddings_only_near_it(c17_gates):
    """Fault-free vs faulty graph: rows that differ are within L hops of a
    node whose fault features changed (the site and its two cones)."""
    g = c17_gates
    clean = to_heterodata(g)
    f = Fault.on(g, "G19", "SA1")
    faulty = to_heterodata(g, f)
    enc = _enc(clean, num_layers=1)
    touched = _changed_rows(clean[NODE].x, faulty[NODE].x, tol=0)
    near = set().union(*(_ball(g, k, 1, lambda n: g.predecessors(n) + g.successors(n))
                         for k in touched))
    assert f.node in touched
    assert _changed_rows(enc(clean), enc(faulty)) == near


def test_edge_features_reach_a_single_input_gate_only_when_enabled(c17):
    """techmap c17 has NOT gates: one driver, so attention over it is always
    1.0. A faulted-wire flag on that edge must still reach the NOT, which is
    why edge features also go into the message."""
    g = c17
    d = to_heterodata(g)
    k = next(k for k, e in enumerate(g.edges)
             if g.nodes[e.dst].gate_type == "NOT")
    e = g.edges[k]
    d2 = d.clone()
    for r in RELATIONS:
        d2[NODE, r, NODE].edge_attr[k, 1] = 1.0
    off = _enc(d)
    assert torch.equal(off(d), off(d2))
    on = _enc(d, edge_dim=EDGE_DIM, num_layers=1)
    assert _changed_rows(on(d), on(d2)) == {e.src, e.dst}


# --------------------------------------------------------------------------
# Input contract
# --------------------------------------------------------------------------


def test_consumes_the_stage2_deliverable_unchanged():
    d = fault_conditioned_graph(ROOT / "build" / "c17_gates_techmap.json", "G16", "SA0")
    before = {k: v.clone() for k, v in d[NODE].items() if torch.is_tensor(v)}
    ei_before = d[NODE, DRIVE, NODE].edge_index.clone()
    enc = _enc(d)
    h = enc(d)
    assert enc.in_dim == len(d.feature_names) == 31
    assert h.shape == (13, enc.output_dim) == (13, 64)
    assert torch.isfinite(h).all()
    for k, v in before.items():
        assert torch.equal(d[NODE][k], v), k
    assert torch.equal(d[NODE, DRIVE, NODE].edge_index, ei_before)


def test_refuses_what_it_cannot_read(c17_gates):
    with pytest.raises(ValueError, match="unified"):
        _enc(to_heterodata(c17_gates))(to_heterodata(c17_gates, schema="typed"))
    d = to_heterodata(c17_gates)
    del d[NODE, JUSTIFY, NODE]
    with pytest.raises(ValueError, match="justify"):
        _enc(to_heterodata(c17_gates))(d)
    with pytest.raises(ValueError, match="features"):
        HGATEncoder(in_dim=7).eval()(to_heterodata(c17_gates))
    with pytest.raises(ValueError, match="duplicate"):
        HGATLayer(4, 4, relations=(DRIVE, DRIVE))
    with pytest.raises(ValueError, match="at least one"):
        HGATLayer(4, 4, relations=())


def test_relation_block_slices_the_raw_layer_output(c17_gates):
    d = to_heterodata(c17_gates)
    enc = _enc(d, heads=2, hidden=3)
    x, t, ei, _ = unpack_heterodata(d)
    out, _ = enc.layers[0](x, t, ei)
    assert torch.equal(enc.relation_block(out, DRIVE, 0), out[:, :6])
    assert torch.equal(enc.relation_block(out, JUSTIFY, 0), out[:, 6:])


def test_runs_on_every_flow_and_circuit(synth, circuit, flow):
    g = synth(circuit, flow)[0]
    for f in [None] + enumerate_faults(g)[::7]:
        d = to_heterodata(g, f)
        h = _enc(d, edge_dim=EDGE_DIM)(d)
        assert h.shape == (g.num_nodes, 64)
        assert torch.isfinite(h).all()


def test_phi_table_covers_every_type_pair():
    layer = HGATLayer(4, 4)
    assert layer.phi.num_embeddings == NUM_TYPES ** 2
