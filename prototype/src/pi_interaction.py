"""Stage 4.5: a PI-interaction head, so the primary inputs can coordinate.

The Stage 4 head reads each PI embedding on its own. Detecting a fault needs
all the care bits right at the same time, and an independent head cannot make
two PIs agree. This head lets the PIs of one graph look at each other:

    H[is_pi]  [P, 64]
        |  Linear 64 -> d
    pre-LayerNorm self-attention block(s), each PI attends to the PIs of its
    OWN graph only (a padding mask hides every other graph), plus a small FFN
        |  readout  d -> d -> 1
    logits [P]

There are no positional encodings. A PI is told apart from the others only by
its embedding, so permuting the PIs of a graph permutes the logits the same
way. Padded slots are masked as keys, and rows of graph ids that have no PI
are dropped before attention, so no attention row is fully masked (no NaN).

Parameter counts (EMBED_DIM = 64): encoder 10,224, VectorHead 4,225,
PIInteractionHead(d=32, layers=1, heads=4, ffn=64) 11,777. A plain
VectorHead of hidden width 178 has 11,749 parameters (within 0.3%), which is the "independent-wide" control: it separates
"interaction" from "more parameters".

Using it in a training loop: pass `pi_graph` (the collated batch already has
it) to `forward`; `forward_data` finds it itself from `data[NODE].batch`.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
from torch import Tensor, nn
from torch_geometric.data import HeteroData
from torch_geometric.utils import to_dense_batch

from .dataset import DRIVE, NODE
from .hgat import RELATIONS, HGATEncoder, unpack_heterodata
from .vector_policy import (EMBED_DIM, NO_GRAPH, VectorPolicy, pi_embeddings,
                            stage35_encoder)


class _Block(nn.Module):
    """Pre-LayerNorm self-attention + FFN, both with residuals."""

    def __init__(self, d: int, heads: int, ffn: int):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ffn = nn.Sequential(nn.Linear(d, ffn), nn.GELU(), nn.Linear(ffn, d))

    def forward(self, h: Tensor, pad: Tensor) -> Tensor:
        z = self.n1(h)
        h = h + self.attn(z, z, z, key_padding_mask=pad, need_weights=False)[0]
        return h + self.ffn(self.n2(h))


class PIInteractionHead(nn.Module):
    def __init__(self, in_dim: int = EMBED_DIM, d: int = 32, layers: int = 1,
                 heads: int = 4, ffn: int = 64):
        super().__init__()
        self.proj = nn.Linear(in_dim, d)
        self.blocks = nn.ModuleList(_Block(d, heads, ffn) for _ in range(layers))
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))

    def forward(self, h_pi: Tensor, pi_graph: Optional[Tensor] = None) -> Tensor:
        """[P, in_dim] PI embeddings (+ graph id per row) -> [P] logits, same order."""
        if pi_graph is None:
            pi_graph = torch.zeros(h_pi.size(0), dtype=torch.long, device=h_pi.device)
        h, mask = to_dense_batch(self.proj(h_pi), pi_graph)       # [B, Pmax, d], True = real
        live = mask.any(1)                                         # drop graph ids with no PI
        h, mask = h[live], mask[live]
        for blk in self.blocks:
            h = blk(h, ~mask)
        return self.out(h[mask]).squeeze(-1)       # row-major select = original order


def matched_independent_head_hidden(target_params: int, in_dim: int = EMBED_DIM) -> int:
    """Hidden width of a VectorHead (in*h + h + h + 1 parameters) closest to target_params."""
    return max(1, round((target_params - 1) / (in_dim + 2)))


class InteractionVectorPolicy(VectorPolicy):
    """Same encoder as Stage 4, head = PIInteractionHead."""

    def __init__(self, encoder: HGATEncoder, **head_kw):
        super().__init__(encoder)
        self.head = PIInteractionHead(encoder.output_dim, **head_kw)

    def forward(self, x: Tensor, node_type: Tensor, edge_index: Dict[str, Tensor],
                is_pi: Tensor, edge_attr: Optional[Dict[str, Tensor]] = None,
                pi_graph: Optional[Tensor] = None) -> Tensor:
        """pi_graph=None means every PI belongs to one graph."""
        h = self.encoder.encode(x, node_type, edge_index, edge_attr)
        return self.head(pi_embeddings(h, is_pi), pi_graph)

    def forward_data(self, data: HeteroData) -> Tensor:
        rels = [r for r in self.relations if r != NO_GRAPH]
        x, t, ei, ea = unpack_heterodata(data, rels, bool(self.encoder.edge_dim))
        if NO_GRAPH in self.relations:
            ei[NO_GRAPH] = data[NODE, DRIVE, NODE].edge_index[:, :0]
        is_pi = data[NODE].is_pi
        batch = getattr(data[NODE], "batch", None)
        return self(x, t, ei, is_pi, ea, None if batch is None else batch[is_pi])


def make_policy(head: str, in_dim: int, relations=RELATIONS, **kw) -> VectorPolicy:
    """head: independent (exactly Stage 4), independent-wide (parameter-matched
    to the interaction head), or interaction. kw goes to the interaction head."""
    enc = stage35_encoder(in_dim, relations)
    if head == "independent":
        return VectorPolicy(enc)
    if head == "interaction":
        return InteractionVectorPolicy(enc, **kw)
    if head == "independent-wide":
        target = sum(p.numel() for p in PIInteractionHead(enc.output_dim, **kw).parameters())
        return VectorPolicy(enc, matched_independent_head_hidden(target, enc.output_dim))
    raise ValueError(f"unknown head {head!r}")
