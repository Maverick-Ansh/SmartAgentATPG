"""Stage 6: a topological-order propagation encoder.

An explicit ALTERNATIVE to the Stage 3.5 recurrent HGAT. The baseline
(`hgat.HGATEncoder`, K = 32 shared steps) is untouched, and this module
consumes the same graph: the same node features, the same DRIVE and JUSTIFY
edge sets, the same node types. It returns one embedding per node with the
same width (64), so the Stage 4 `VectorPolicy` head reads it unchanged.

WHY
===
The recurrent HGAT moves information one edge per step. After K steps a node
has heard from nodes at most K hops away, and Stage 3.5 measured that the
fault cones of deep circuits do not fit inside K = 32 (c6288 techmap has 240
levels). A combinational netlist is a DAG, so the classic alternative is to
visit the nodes in topological order: when a node is updated, every one of
its drivers has already been updated in the same sweep, so information from
any primary input reaches any primary output in ONE sweep, whatever the depth.

THE COMPUTATION
===============
    H0 = P x                                    input projection, width d

    forward sweep  (DRIVE edges, driver -> reader)
        level_f(v) = 0 for nodes with no DRIVE fan-in (PIs, constants),
                     1 + max level_f(driver) otherwise   (longest path)
        for l = 1 .. max level_f:
            for every v with level_f(v) = l, all drivers u already final:
                e_uv  = LeakyReLU( a_t . W h_v + a_n . W h_u + a_p . phi(t_v, t_u) )
                alpha = softmax of e_uv over the drivers u of v
                m_v   = ELU( sum_u alpha_uv W h_u )
                h_v  <- LayerNorm( h_v + m_v + H0_v )

    backward sweep (JUSTIFY edges, reader -> driver): the same update with its
        own W, a, phi, LayerNorm, over level_b(v) = longest path from v to a
        node with no JUSTIFY fan-in (a PO or a dangling net), so every reader
        of v is final before v is updated.

    rounds > 1 repeats (forward, backward) with the same weights.

The update h <- LayerNorm(h + ELU(attention aggregate) + H0) is exactly the
Stage 3.5 block's (residual, input injection, LayerNorm), and the attention
logit is the Stage 3 Eq. (per relation W_r, a_r, ordered phi(t_i, t_j)). What
changes is the schedule: a node is updated once per sweep, when its inputs
are final, instead of K times in lock-step with every other node.

What each node sees after one round:
  * forward: everything in its fan-in cone (incl. the fault-site bits if the
    site is in that cone): a reader on the fault's forward path learns it.
  * backward: everything in its fan-out cone AS SEEN BY THE FORWARD SWEEP:
    a PI learns about every gate it feeds, including whether that gate sits
    on the fault's activation or propagation path. So the PI head can depend
    on the whole circuit, not only on a K-hop ball.
A PI is level 0 in the forward sweep (keeps H0) and is updated in the
backward sweep. A PO is updated last in the forward sweep and is a source
(level 0, not updated) of the backward sweep. A stem with several readers
attends over all of them; a reader with several identical drivers (a gate
whose two pins share a net) gets one message per edge, as in the HGAT.

COST
====
Each sweep is (number of levels) sequential steps; one step touches only the
nodes of its level and their in-edges, so a sweep costs O(N + E) arithmetic
but (depth) kernel launches: about 54 levels per sweep on the training
circuits, 240 on c6288. The levels are computed on the CPU (numpy) once per
batch from the batch's edge_index, so variable-size circuits and PyG-style
disjoint batches need nothing special: the levels of a disjoint union are the
levels of its parts.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .dataset import DRIVE, JUSTIFY
from .hgat import NUM_TYPES, segment_softmax

Schedule = List[Tuple[Tensor, Tensor, Tensor, Tensor]]   # per level: nodes, src, dst, dst_local


def longest_path_levels(src: np.ndarray, dst: np.ndarray, n: int) -> np.ndarray:
    """Kahn peeling on edges src -> dst: level 0 for nodes without in-edges,
    else 1 + the largest level of a predecessor. Raises on a cycle."""
    src = np.asarray(src, dtype=np.int64)
    dst = np.asarray(dst, dtype=np.int64)
    remaining = np.bincount(dst, minlength=n).astype(np.int64)
    level = np.full(n, -1, dtype=np.int64)
    frontier = remaining == 0
    level[frontier] = 0
    lvl = 0
    while True:
        e = frontier[src]
        if not e.any():
            break
        lvl += 1
        remaining -= np.bincount(dst[e], minlength=n)
        frontier = (remaining == 0) & (level < 0)
        level[frontier] = lvl
    if (level < 0).any():
        raise ValueError(f"{int((level < 0).sum())} nodes are on a cycle: the graph is not a DAG")
    return level


def build_schedule(edge_index: Tensor, n: int) -> Tuple[Schedule, np.ndarray]:
    """Group the in-edges of every node by the node's longest-path level.

    Returns, for each level l >= 1 in increasing order, (nodes at level l,
    edge sources, edge targets, target position within `nodes`), all on
    edge_index's device; and the per-node levels (numpy)."""
    dev = edge_index.device
    ei = edge_index.detach().cpu().numpy()
    src, dst = ei[0], ei[1]
    level = longest_path_levels(src, dst, n)
    top = int(level.max()) if n else 0
    node_order = np.argsort(level, kind="stable")
    node_counts = np.bincount(level, minlength=top + 1)
    pos = np.empty(n, dtype=np.int64)                      # rank of a node within its level
    starts = np.concatenate([[0], np.cumsum(node_counts)[:-1]])
    pos[node_order] = np.arange(n) - np.repeat(starts, node_counts)
    elev = level[dst]
    e_order = np.argsort(elev, kind="stable")
    e_counts = np.bincount(elev, minlength=top + 1)
    packed = torch.from_numpy(np.concatenate([node_order, src[e_order], dst[e_order],
                                              pos[dst[e_order]]])).to(dev, non_blocking=True)
    nodes_all, rest = packed[:n], packed[n:]
    m = len(src)
    src_all, dst_all, loc_all = rest[:m], rest[m:2 * m], rest[2 * m:]
    nodes_l = torch.split(nodes_all, node_counts.tolist())
    src_l = torch.split(src_all, e_counts.tolist())
    dst_l = torch.split(dst_all, e_counts.tolist())
    loc_l = torch.split(loc_all, e_counts.tolist())
    sched = [(nodes_l[k], src_l[k], dst_l[k], loc_l[k]) for k in range(1, top + 1)]
    return sched, level


class TopoSweep(nn.Module):
    """One relation's sweep: attention over the in-edges of each level's nodes."""

    def __init__(self, width: int, num_types: int = NUM_TYPES, type_dim: int = 8,
                 negative_slope: float = 0.2):
        super().__init__()
        self.width, self.num_types, self.type_dim = width, num_types, type_dim
        self.negative_slope = negative_slope
        self.W = nn.Linear(width, width, bias=False)
        self.a = nn.Parameter(torch.empty(1, 2 * width + type_dim))   # [ target | neighbour | phi ]
        self.phi = nn.Embedding(num_types * num_types, type_dim) if type_dim else None
        self.norm = nn.LayerNorm(width)
        nn.init.xavier_uniform_(self.W.weight)
        nn.init.xavier_uniform_(self.a)
        if self.phi is not None:
            nn.init.xavier_uniform_(self.phi.weight)

    def forward(self, h: Tensor, h0: Tensor, node_type: Tensor, sched: Schedule) -> Tensor:
        d = self.width
        a_t, a_n, a_p = self.a[0, :d], self.a[0, d:2 * d], self.a[0, 2 * d:]
        for nodes, src, dst, loc in sched:
            if src.numel() == 0:          # cannot happen for level >= 1, kept for safety
                continue
            zs = self.W(h[src])                                    # [E_l, d]
            zt = self.W(h[nodes])                                  # [n_l, d]
            logit = (zt @ a_t)[loc] + zs @ a_n                     # [E_l]
            if self.phi is not None:
                pair = node_type[dst] * self.num_types + node_type[src]
                logit = logit + self.phi(pair) @ a_p
            logit = F.leaky_relu(logit, self.negative_slope).unsqueeze(-1)
            alpha = segment_softmax(logit, loc, nodes.numel())     # over the in-edges of each target
            m = zs.new_zeros((nodes.numel(), d)).index_add_(0, loc, zs * alpha)
            new = self.norm(h[nodes] + F.elu(m) + h0[nodes])
            h = h.index_copy(0, nodes, new)
        return h


class TopoHGATEncoder(nn.Module):
    """Forward (DRIVE) then backward (JUSTIFY) topological sweeps, `rounds` times.

    Interface-compatible with `HGATEncoder.encode` and `.output_dim` /
    `.relations` / `.edge_dim`, so `VectorPolicy(TopoHGATEncoder(...))` works.
    """

    def __init__(self, in_dim: int, width: int = 64, rounds: int = 1,
                 relations: Sequence[str] = (DRIVE, JUSTIFY), num_types: int = NUM_TYPES,
                 type_dim: int = 8, negative_slope: float = 0.2):
        super().__init__()
        if tuple(relations) != (DRIVE, JUSTIFY):
            raise ValueError("the topological encoder needs exactly (DRIVE, JUSTIFY): "
                             "DRIVE orders the forward sweep, JUSTIFY the backward one")
        if rounds < 1:
            raise ValueError("rounds must be >= 1")
        self.relations = tuple(relations)
        self.in_dim, self.edge_dim, self.rounds = in_dim, 0, rounds
        self.input_proj = nn.Linear(in_dim, width, bias=False)
        self.fwd = TopoSweep(width, num_types, type_dim, negative_slope)
        self.bwd = TopoSweep(width, num_types, type_dim, negative_slope)
        self.output_dim = width

    def schedules(self, edge_index: Dict[str, Tensor], n: int) -> Tuple[Schedule, Schedule]:
        return build_schedule(edge_index[DRIVE], n)[0], build_schedule(edge_index[JUSTIFY], n)[0]

    def encode(self, x: Tensor, node_type: Tensor, edge_index: Dict[str, Tensor],
               edge_attr: Optional[Dict[str, Tensor]] = None, rounds: Optional[int] = None,
               return_hidden: bool = False):
        if x.size(1) != self.in_dim:
            raise ValueError(f"x has {x.size(1)} features, encoder expects {self.in_dim}")
        n = x.size(0)
        fs, bs = self.schedules(edge_index, n)
        h0 = self.input_proj(x)
        h, hidden = h0, [h0]
        for _ in range(self.rounds if rounds is None else rounds):
            h = self.fwd(h, h0, node_type, fs)
            hidden.append(h)
            h = self.bwd(h, h0, node_type, bs)
            hidden.append(h)
        return (h, hidden) if return_hidden else h


def topo_encoder(in_dim: int, relations: Sequence[str] = (DRIVE, JUSTIFY), rounds: int = 1,
                 **kw) -> TopoHGATEncoder:
    """The Stage 6 candidate at the Stage 4 head width (64)."""
    return TopoHGATEncoder(in_dim, width=64, rounds=rounds, relations=relations, **kw)
