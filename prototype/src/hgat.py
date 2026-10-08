"""HeteroData(G, fault) -> node embeddings: the relation-aware HGAT encoder.

This is the paper's Stage 02 (ENCODE), Ansh's build-plan Stage 3. It consumes
the Stage 2 graph unchanged and returns one embedding per node. Nothing here
acts, samples, or is rewarded: no PPO, no adversary, no generator.

THE EQUATIONS (paper, Eq. att-logit, att, hgat)
===============================================

    e^r_ij     = LeakyReLU( a_r^T [ W_r h_i || W_r h_j || phi(t_i, t_j) ] )

    alpha^r_ij = exp(e^r_ij) / sum_{k in N_r(i)} exp(e^r_ik)

    h'_i       = ||_{r in R}  sigma( sum_{j in N_r(i)} alpha^r_ij W_r h_j )

`HGATLayer` is exactly these three lines. `HGATEncoder` stacks layers and adds
the few things a deep stack needs (see "What the encoder adds" below).

WHO IS i, WHO IS j
==================
PyG stores `edge_index` as (source, target), and a message flows source ->
target. Here i is the node being updated (the target) and j a neighbour that
sends it a message (the source):

    N_r(i) = { j : (j, i) is an edge of relation r }

    DRIVE    edge  driver -> reader.   N_drive(i)   = the fan-in of i.
             Information moves forward, PI -> PO. This is the direction a fault
             effect travels to reach an output.
    JUSTIFY  edge  reader -> driver.   N_justify(i) = the fan-out of i.
             Information moves backward, PO -> PI. This is the direction a
             requirement travels ("my reader needs me at 1").

A net that feeds two pins of the same gate is two edges, so that neighbour
appears twice in the softmax. That is the netlist, not a bug: two pins.

WHY EACH RELATION HAS ITS OWN W_r AND a_r
=========================================
Flaw 2 of the paper: a mean over an undirected neighbourhood mixes "what my
drivers are doing" with "what my readers need", and those are different
questions. So `drive` and `justify` get separate projections and separate
attention vectors, and their outputs land in separate blocks of h'_i (the
concatenation over r). Block 0 of h'_i is computed only from W_drive and a_drive,
block 1 only from W_justify and a_justify. The tests check this block structure
directly, including that a gradient on the drive block never reaches W_justify.

`tie_relations=True` makes both relations share one W and one a. It exists
only so the ablation in scripts/hgat_probe.py can measure what separate
parameters buy. It is never the default.

phi(t_i, t_j): THE GATE-TYPE PAIR
=================================
phi is a learned table with one row per ordered pair (type of i, type of j),
so "a NAND reading a PI" and "a PI read by a NAND" are different rows. It
enters only the attention logit, never the node state, so the input
representation stays the fixed Stage 2 features. There is one phi per layer,
shared by the relations of that layer, and each relation reads it through its
own slice of a_r. `type_dim=0` removes it.

The softmax over a single neighbour is always 1.0, whatever the logit. So on a
NOT gate (one driver) neither a_drive nor phi can change anything. That is a
property of attention, and the reason the type information also has to be in
the node features, which Stage 2 already does with the type one-hot.

EDGE FEATURES (off by default)
==============================
Stage 2 puts `[dst_pin_index, is_faulted_wire]` on every edge. The paper's
equation does not use them, and node features alone already separate every
fault in the fault list (0 collisions over c17-c1355 x 5 flows). So the default
is the paper's equation. With `edge_dim > 0` the edge vector e_ij is appended
inside the attention logit, `a_r^T [ ... || e_ij ]`, and also added to the
message, `W_r h_j + U_r e_ij`. It has to be in the message too, because of the
single-neighbour softmax above: in the logit alone, a faulted wire into a NOT
gate would be invisible.

WHAT THE ENCODER ADDS ON TOP OF THE EQUATION
============================================
1. A residual path, h <- skip(h) + layer(h). The equation has no self term:
   node i's new state is built only from its neighbours. Without one, the
   fault site loses its own `fault_present` bit after one layer, a PI's drive
   block is always sigma(0) = 0 (no drivers), and so is a PO's justify block
   (no readers). The skip is a linear map when the width changes, else the
   identity. `residual=False` gives the bare equation stacked.
2. LayerNorm after each layer, for depth. `norm=False` removes it.
3. Dropout on features and on attention coefficients, both 0 by default.

The receptive field is the number of layers. A node's embedding can only
depend on nodes within `num_layers` hops in DRIVE u JUSTIFY, and in a
drive-only encoder only on its ancestors within that many hops. The tests
check both statements exactly. Graph construction found that the name
preserving flows inflate depth (c432: 51 levels under techmap), so the number
of layers is a per-flow choice, not a constant.

STACKED OR SHARED (Stage 3.5)
=============================
Stage 3 stacks `num_layers` independent layers, so reaching K hops costs K
parameter sets. With `shared_weights=True` the encoder owns ONE block (one
HGATLayer, its skip and its LayerNorm) and applies it `num_steps` times:

    H_0 = P x                                    input projection, no messages
    H_k = LayerNorm( H_{k-1} + HGAT(H_{k-1}) )   k = 1 .. K, same block each step

The block maps width d to width d, so it needs H_0 to have width d already.
That is the job of P, a bias-free Linear from the Stage 2 features. P passes
no messages, so the receptive field is still exactly K hops. Everything inside
the block is the Stage 3 layer unchanged: separate W_r and a_r per relation,
phi in the logit, softmax per (relation, target), sigma per relation block.
The parameter count does not depend on K, and a trained shared encoder can be
run for a different K at inference (`encode(..., num_steps=K')`).

`input_injection=True` (off by default) adds H_0 back at every step,

    H_k = LayerNorm( H_{k-1} + HGAT(H_{k-1}) + H_0 )

so a node's own features are restated after every step, not only at step 0.
It adds no parameters and no hops: H_0 is the node's own row.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch_geometric.data import HeteroData

from .dataset import DRIVE, EDGE_FEATURE_NAMES, JUSTIFY, NODE
from .graph_builder import GATE_TYPES

RELATIONS: Tuple[str, ...] = (DRIVE, JUSTIFY)
NUM_TYPES = len(GATE_TYPES)
EDGE_DIM = len(EDGE_FEATURE_NAMES)

ACTIVATIONS = {"elu": F.elu, "relu": F.relu, "tanh": torch.tanh}

# per-relation attention: relation -> (edge_index [2, E], alpha [E, heads])
Attention = Dict[str, Tuple[Tensor, Tensor]]


def segment_softmax(logits: Tensor, index: Tensor, num_nodes: int) -> Tensor:
    """Softmax of `logits` [E, H] over the edges that share a target.

    alpha_e = exp(l_e - m_t) / sum_{e' -> t} exp(l_e' - m_t), with m_t the
    largest logit into target t. Subtracting m_t changes nothing mathematically
    and keeps exp() from overflowing. It is detached because it is a constant
    shift: letting gradient flow into a max would only add noise at ties.
    A node with no incoming edge is never indexed, so it gets no row and
    no 0/0.
    """
    h = logits.size(1)
    idx = index.unsqueeze(-1).expand(-1, h)
    m = logits.new_full((num_nodes, h), float("-inf"))
    m = m.scatter_reduce(0, idx, logits, reduce="amax", include_self=True)
    ex = (logits - m.detach()[index]).exp()
    den = logits.new_zeros((num_nodes, h)).index_add_(0, index, ex)
    return ex / den[index]


class HGATLayer(nn.Module):
    """One heterogeneous graph attention layer: Eq. (att-logit), (att), (hgat).

    Output width is len(relations) * heads * out_dim: per relation, the heads
    are concatenated, then the relations are concatenated in `relations`
    order. So with the default relations, columns [0, heads*out_dim) are the
    DRIVE block and the rest the JUSTIFY block.

    Parameters, per relation r:
      W[r]  Linear(in_dim, heads*out_dim), no bias        the projection W_r
      a[r]  [heads, 2*out_dim + type_dim + edge_dim]      the attention a_r,
            laid out as [ target | neighbour | phi | edge ] to match the
            concatenation [ W_r h_i || W_r h_j || phi(t_i,t_j) || e_ij ]
      U[r]  Linear(edge_dim, heads*out_dim), only if edge_dim > 0
    and per layer: phi  Embedding(num_types**2, type_dim), if type_dim > 0.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        heads: int = 1,
        relations: Sequence[str] = RELATIONS,
        num_types: int = NUM_TYPES,
        type_dim: int = 8,
        edge_dim: int = 0,
        negative_slope: float = 0.2,
        attn_dropout: float = 0.0,
        activation: str = "elu",
        tie_relations: bool = False,
    ):
        super().__init__()
        if not relations:
            raise ValueError("an HGAT layer needs at least one relation")
        if len(set(relations)) != len(relations):
            raise ValueError(f"duplicate relation in {relations}")
        if activation not in ACTIVATIONS:
            raise ValueError(f"activation {activation!r} not in {sorted(ACTIVATIONS)}")
        self.in_dim, self.out_dim, self.heads = in_dim, out_dim, heads
        self.relations = tuple(relations)
        self.num_types, self.type_dim, self.edge_dim = num_types, type_dim, edge_dim
        self.negative_slope = negative_slope
        self.attn_dropout = attn_dropout
        self.activation = activation
        self.tie_relations = tie_relations

        att_len = 2 * out_dim + type_dim + edge_dim
        self.W = nn.ModuleDict()
        self.a = nn.ParameterDict()
        self.U = nn.ModuleDict()
        shared = None
        for r in self.relations:
            if tie_relations and shared is not None:
                # same Python objects, so the same storage and the same grads
                self.W[r], self.a[r] = shared[0], shared[1]
                if edge_dim:
                    self.U[r] = shared[2]
                continue
            self.W[r] = nn.Linear(in_dim, heads * out_dim, bias=False)
            self.a[r] = nn.Parameter(torch.empty(heads, att_len))
            if edge_dim:
                self.U[r] = nn.Linear(edge_dim, heads * out_dim, bias=False)
            shared = (self.W[r], self.a[r], self.U[r] if edge_dim else None)
        self.phi = nn.Embedding(num_types * num_types, type_dim) if type_dim else None
        self.reset_parameters()

    @property
    def output_dim(self) -> int:
        return len(self.relations) * self.heads * self.out_dim

    def reset_parameters(self) -> None:
        seen = set()
        for r in self.relations:
            for p in (self.W[r].weight, self.a[r]):
                if id(p) not in seen:
                    nn.init.xavier_uniform_(p)
                    seen.add(id(p))
            if self.edge_dim and id(self.U[r].weight) not in seen:
                nn.init.xavier_uniform_(self.U[r].weight)
                seen.add(id(self.U[r].weight))
        if self.phi is not None:
            nn.init.xavier_uniform_(self.phi.weight)

    def _split_a(self, r: str) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        """a_r -> (target part, neighbour part, phi part, edge part)."""
        c, t = self.out_dim, self.type_dim
        a = self.a[r]
        return a[:, :c], a[:, c:2 * c], a[:, 2 * c:2 * c + t], a[:, 2 * c + t:]

    def forward(
        self,
        h: Tensor,
        node_type: Tensor,
        edge_index: Dict[str, Tensor],
        edge_attr: Optional[Dict[str, Tensor]] = None,
    ) -> Tuple[Tensor, Attention]:
        """h [N, in_dim] -> (h' [N, output_dim], {relation: (edge_index, alpha)})."""
        n = h.size(0)
        hd, c = self.heads, self.out_dim
        act = ACTIVATIONS[self.activation]
        blocks: List[Tensor] = []
        attention: Attention = {}
        for r in self.relations:
            ei = edge_index[r]
            j, i = ei[0], ei[1]                    # message j -> i
            a_tgt, a_nbr, a_phi, a_edge = self._split_a(r)
            z = self.W[r](h).view(n, hd, c)        # W_r h, every node, every head

            # a_r^T [W_r h_i || W_r h_j || ...] splits into a sum of dot
            # products, so each node's two scores are computed once, not
            # once per edge.
            s_tgt = (z * a_tgt).sum(-1)            # [N, H]
            s_nbr = (z * a_nbr).sum(-1)
            logit = s_tgt[i] + s_nbr[j]            # [E, H]
            if self.phi is not None:
                pair = node_type[i] * self.num_types + node_type[j]
                logit = logit + self.phi(pair) @ a_phi.t()
            msg = z[j]                             # [E, H, C]
            if self.edge_dim:
                ea = edge_attr[r]
                logit = logit + ea @ a_edge.t()
                msg = msg + self.U[r](ea).view(-1, hd, c)
            logit = F.leaky_relu(logit, self.negative_slope)

            alpha = segment_softmax(logit, i, n)   # normalised within (r, target)
            attention[r] = (ei, alpha)
            alpha = F.dropout(alpha, self.attn_dropout, self.training)

            out = h.new_zeros((n, hd, c)).index_add_(0, i, msg * alpha.unsqueeze(-1))
            blocks.append(act(out.reshape(n, hd * c)))
        return torch.cat(blocks, dim=-1), attention


def unpack_heterodata(
    data: HeteroData, relations: Sequence[str] = RELATIONS, with_edge_attr: bool = False
) -> Tuple[Tensor, Tensor, Dict[str, Tensor], Optional[Dict[str, Tensor]]]:
    """Stage 2 HeteroData (or a PyG batch of them) -> encoder tensors."""
    schema = getattr(data, "schema", "unified")
    schemas = schema if isinstance(schema, (list, tuple)) else [schema]
    if any(s != "unified" for s in schemas):
        raise ValueError(
            f"the HGAT consumes the unified schema (one node type, relations "
            f"{RELATIONS}); got schema={schema!r}. Build the graph with "
            f"to_heterodata(..., schema='unified')."
        )
    if NODE not in data.node_types:
        raise ValueError(f"no {NODE!r} node store in {data.node_types}")
    store = data[NODE]
    edge_index: Dict[str, Tensor] = {}
    edge_attr: Optional[Dict[str, Tensor]] = {} if with_edge_attr else None
    for r in relations:
        key = (NODE, r, NODE)
        if key not in data.edge_types:
            raise ValueError(f"relation {key} missing; graph has {data.edge_types}")
        edge_index[r] = data[key].edge_index
        if with_edge_attr:
            edge_attr[r] = data[key].edge_attr
    return store.x, store.node_type, edge_index, edge_attr


class HGATEncoder(nn.Module):
    """HGAT propagation steps: HeteroData -> node embeddings [N, output_dim].

        enc = HGATEncoder.for_data(data, hidden=32, num_layers=4)
        H = enc(data)                       # [num nodes, 2 * hidden]
        H, att = enc(data, return_attention=True)
        # att[step][relation] = (edge_index, alpha [E, heads])

        enc = HGATEncoder.for_data(data, num_steps=16, shared_weights=True)
        H = enc(data)                       # one block, applied 16 times
        H = enc(data, num_steps=32)         # the same weights, 32 steps

    `hidden` is the width of one head of one relation, so every step outputs
    len(relations) * heads * hidden columns.

    `num_steps` (K) is the number of propagation steps, so the receptive field
    is K hops. `num_layers` is the Stage 3 name for the same number. Give
    either one (they must agree if both are given); the default is 4.

    `shared_weights=False` (the default, Stage 3): K independent layers.
    `shared_weights=True`: one block reused K times, see the module docstring.
    `self.layers`, `self.skips` and `self.norms` hold the DISTINCT blocks (K of
    them, or 1), so `parameters()` never counts a shared weight twice.
    `input_proj` adds the projection P in front; it defaults to on exactly when
    the weights are shared, which is the only case that needs it.
    `input_injection` adds H_0 to every step's update (needs input_proj, so
    that H_0 has the block's width).
    """

    def __init__(
        self,
        in_dim: int,
        hidden: int = 32,
        num_layers: Optional[int] = None,
        heads: int = 1,
        relations: Sequence[str] = RELATIONS,
        num_types: int = NUM_TYPES,
        type_dim: int = 8,
        edge_dim: int = 0,
        residual: bool = True,
        norm: bool = True,
        dropout: float = 0.0,
        attn_dropout: float = 0.0,
        negative_slope: float = 0.2,
        activation: str = "elu",
        tie_relations: bool = False,
        num_steps: Optional[int] = None,
        shared_weights: bool = False,
        input_proj: Optional[bool] = None,
        input_injection: bool = False,
    ):
        super().__init__()
        if num_layers is not None and num_steps is not None and num_layers != num_steps:
            raise ValueError(f"num_layers={num_layers} and num_steps={num_steps} disagree; "
                             "they are the same number, give one")
        steps = num_steps if num_steps is not None else num_layers
        steps = 4 if steps is None else steps
        if steps < 1:
            raise ValueError("num_layers / num_steps must be >= 1")
        if input_proj is None:
            input_proj = shared_weights
        if shared_weights and not input_proj:
            raise ValueError("shared_weights needs input_proj: the block maps width d to d, "
                             f"and the {in_dim} input features must first be lifted to d")
        if input_injection and not input_proj:
            raise ValueError("input_injection needs input_proj: H_0 is added to width-d states")
        self.input_injection = input_injection
        self.relations = tuple(relations)
        self.in_dim, self.edge_dim = in_dim, edge_dim
        self.residual, self.dropout = residual, dropout
        self.num_steps, self.shared_weights = steps, shared_weights
        width = len(self.relations) * heads * hidden
        self.input_proj = nn.Linear(in_dim, width, bias=False) if input_proj else None
        self.layers = nn.ModuleList()
        self.skips = nn.ModuleList()
        self.norms = nn.ModuleList()
        d = width if input_proj else in_dim
        for _ in range(1 if shared_weights else steps):
            layer = HGATLayer(
                d, hidden, heads=heads, relations=self.relations,
                num_types=num_types, type_dim=type_dim, edge_dim=edge_dim,
                negative_slope=negative_slope, attn_dropout=attn_dropout,
                activation=activation, tie_relations=tie_relations,
            )
            d_out = layer.output_dim
            self.layers.append(layer)
            if residual:
                self.skips.append(
                    nn.Identity() if d == d_out else nn.Linear(d, d_out, bias=False))
            self.norms.append(nn.LayerNorm(d_out) if norm else nn.Identity())
            d = d_out
        self.output_dim = d

    @property
    def num_layers(self) -> int:
        """Stage 3 name for the number of propagation steps."""
        return self.num_steps

    def block_of_step(self, k: int) -> int:
        """Index into self.layers / skips / norms of the block run at step k."""
        return 0 if self.shared_weights else k

    @classmethod
    def for_data(cls, data: HeteroData, **kw) -> "HGATEncoder":
        """Size the input layer from a Stage 2 graph."""
        return cls(in_dim=data[NODE].x.size(1), **kw)

    def encode(
        self,
        x: Tensor,
        node_type: Tensor,
        edge_index: Dict[str, Tensor],
        edge_attr: Optional[Dict[str, Tensor]] = None,
        return_attention: bool = False,
        return_hidden: bool = False,
        num_steps: Optional[int] = None,
    ):
        """The encoder on raw tensors; `forward` unpacks a HeteroData into this.

        Returns h, plus the per-step attention and/or the per-step states
        [H_0, H_1, ..., H_K] when asked, in that order. H_0 is the input after
        the projection P (or x itself without one). `num_steps` runs a shared
        encoder for a different K; a stacked encoder has exactly its layers.
        """
        if x.size(1) != self.in_dim:
            raise ValueError(f"x has {x.size(1)} features, encoder expects {self.in_dim}")
        if self.edge_dim and edge_attr is None:
            raise ValueError("encoder built with edge_dim > 0 needs edge_attr")
        steps = self.num_steps if num_steps is None else num_steps
        if steps < 1:
            raise ValueError("num_steps must be >= 1")
        if steps != self.num_steps and not self.shared_weights:
            raise ValueError(f"a stacked encoder has {self.num_steps} layers and cannot run "
                             f"{steps} steps; build it with shared_weights=True")
        h = x if self.input_proj is None else self.input_proj(x)
        hidden: List[Tensor] = [h]
        attention: List[Attention] = []
        for k in range(steps):
            b = self.block_of_step(k)
            m, att = self.layers[b](h, node_type, edge_index, edge_attr)
            m = F.dropout(m, self.dropout, self.training)
            if self.input_injection:
                m = m + hidden[0]
            h = self.norms[b](self.skips[b](h) + m if self.residual else m)
            attention.append(att)
            hidden.append(h)
        out = (h,)
        if return_attention:
            out += (attention,)
        if return_hidden:
            out += (hidden,)
        return out if len(out) > 1 else h

    def forward(self, data: HeteroData, return_attention: bool = False,
                return_hidden: bool = False, num_steps: Optional[int] = None):
        x, t, ei, ea = unpack_heterodata(data, self.relations, bool(self.edge_dim))
        return self.encode(x, t, ei, ea, return_attention=return_attention,
                           return_hidden=return_hidden, num_steps=num_steps)

    def relation_block(self, h_layer: Tensor, relation: str, layer: int = -1) -> Tensor:
        """The columns of one layer's raw output that belong to `relation`."""
        lay = self.layers[layer]
        w = lay.heads * lay.out_dim
        k = lay.relations.index(relation)
        return h_layer[..., k * w:(k + 1) * w]
