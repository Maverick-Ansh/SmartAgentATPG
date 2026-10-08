"""Stage 4: (circuit, fault) -> one primary-input test vector, directly.

    HeteroData(G, fault)            Stage 2, unchanged
          |
    HGATEncoder, K = 32             Stage 3.5, shared block + input injection
          |
    H [N, 64]                        one embedding per node
          |
    H[is_pi]  [num_PI, 64]           rows in ascending node id = `podem.pi_order`
          |
    shared MLP  64 -> 64 -> 1        the SAME weights for every PI
          |
    logits [num_PI]  -> sigmoid -> >= 0.5 -> bits

The head never sees how many PIs there are: it is applied row by row, so one
model serves c17 (5 PIs) and c2670 (233 PIs). A PI's bit can only depend on
what its own embedding carries, which is everything within K hops of it in
DRIVE u JUSTIFY, including the fault bits at the site when the site is in reach.

Training uses the logits (BCE against a PODEM vector, gradients flow through
the head into every encoder weight). Evaluation thresholds them. Nothing is
sampled, there is no search and no classical fallback.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch_geometric.data import HeteroData

from .dataset import DRIVE, JUSTIFY, NODE
from .hgat import RELATIONS, HGATEncoder, unpack_heterodata

NO_GRAPH = "none"          # a relation with no edges: the encoder sees no graph

# Stage 3.5's frozen architecture: one shared block, 32 steps, input injection,
# 64 output columns. A two-relation encoder gets 32 per relation (the Stage 3.5
# setting); a one-relation ablation gets all 64 in its one relation, so the PI
# embedding the head reads is 64 wide in every variant.
EMBED_DIM = 64
STAGE35 = dict(num_steps=32, shared_weights=True, input_injection=True)


def stage35_encoder(in_dim: int, relations: Sequence[str] = RELATIONS,
                    num_steps: int = 32, **kw) -> HGATEncoder:
    if EMBED_DIM % len(relations):
        raise ValueError(f"{EMBED_DIM} columns do not split over {len(relations)} relations")
    cfg = dict(STAGE35, num_steps=num_steps)
    cfg.update(kw)
    return HGATEncoder(in_dim, hidden=EMBED_DIM // len(relations),
                       relations=tuple(relations), **cfg)


def pi_embeddings(h: Tensor, is_pi: Tensor) -> Tensor:
    """The PI rows of H, in ascending node order (boolean masking keeps order)."""
    if is_pi.dtype != torch.bool or is_pi.shape != h.shape[:1]:
        raise ValueError("is_pi must be a bool mask with one entry per node")
    return h[is_pi]


class VectorHead(nn.Module):
    """Linear(d -> hidden), GELU, Linear(hidden -> 1), shared across PIs."""

    def __init__(self, in_dim: int = EMBED_DIM, hidden: int = 64):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Linear(hidden, 1))

    def forward(self, h_pi: Tensor) -> Tensor:
        return self.mlp(h_pi).squeeze(-1)


def decode(logits: Tensor) -> Tensor:
    """Evaluation mode: sigmoid(logit) >= 0.5, as 0/1 integers."""
    return (torch.sigmoid(logits) >= 0.5).long()


class VectorPolicy(nn.Module):
    """HGAT encoder + shared vector head, trained jointly end to end."""

    def __init__(self, encoder: HGATEncoder, head_hidden: int = 64):
        super().__init__()
        self.encoder = encoder
        self.head = VectorHead(encoder.output_dim, head_hidden)

    @property
    def relations(self) -> Tuple[str, ...]:
        return self.encoder.relations

    def forward(self, x: Tensor, node_type: Tensor, edge_index: Dict[str, Tensor],
                is_pi: Tensor, edge_attr: Optional[Dict[str, Tensor]] = None) -> Tensor:
        """Raw tensors (one graph or a collated batch) -> PI logits [num PIs]."""
        h = self.encoder.encode(x, node_type, edge_index, edge_attr)
        return self.head(pi_embeddings(h, is_pi))

    def forward_data(self, data: HeteroData) -> Tensor:
        """A Stage 2 HeteroData (or a PyG Batch of them) -> PI logits."""
        rels = [r for r in self.relations if r != NO_GRAPH]
        x, t, ei, ea = unpack_heterodata(data, rels, bool(self.encoder.edge_dim))
        if NO_GRAPH in self.relations:
            ei[NO_GRAPH] = data[NODE, DRIVE, NODE].edge_index[:, :0]
        return self(x, t, ei, data[NODE].is_pi, ea)

    @torch.no_grad()
    def act(self, data: HeteroData) -> Tensor:
        """Evaluation mode on a HeteroData: the 0/1 vector in PI order."""
        return decode(self.forward_data(data))


def vector_loss(logits: Tensor, target: Tensor, pi_graph: Tensor, num_graphs: int,
                care: Optional[Tensor] = None) -> Tensor:
    """BCE per PI bit, averaged within each graph, then over graphs.

    Every (circuit, fault) example weighs the same whatever its PI count.
    `care` (bool, one per PI) restricts the loss to the bits PODEM actually
    assigned, leaving the don't-cares free; None trains on the full vector.
    """
    bce = F.binary_cross_entropy_with_logits(logits, target.float(), reduction="none")
    w = torch.ones_like(bce) if care is None else care.float()
    num = torch.zeros(num_graphs, device=bce.device).index_add_(0, pi_graph, bce * w)
    den = torch.zeros(num_graphs, device=bce.device).index_add_(0, pi_graph, w)
    keep = den > 0
    return (num[keep] / den[keep]).mean()
