"""Is a deep message-passing stack making its node embeddings indistinguishable?

Oversmoothing is the failure where every propagation step averages a node with
its neighbours, until after enough steps all nodes of a connected graph carry
nearly the same vector. An encoder that has oversmoothed has nothing left for
a per-node head to read, however much it "saw".

Every function takes an embedding matrix H [N, d] (one row per node), or two
consecutive ones, and returns a float. `diagnostics(hidden)` applies them to
the per-step states an encoder returns with `return_hidden=True`.

    mean_pairwise_cosine   mean of cos(h_i, h_j) over node pairs i != j.
                           1 when every row points the same way.
    node_variance          mean over feature columns of the variance across
                           nodes. 0 when every row is the same vector.
    varying_fraction       node_variance / mean squared entry: the share of the
                           embedding's energy that differs between nodes. It
                           is scale-free, in [0, 1], and 0 means full collapse.
                           It is the number to compare across steps, because
                           LayerNorm fixes each row's scale but not this.
    effective_rank         exp(entropy of the normalised singular values),
                           between 1 and min(N, d). Collapse onto one vector
                           (or one direction) drives it to 1.
    step_cosine            mean over nodes of cos(H_k[i], H_{k-1}[i]): how much
                           one more step still changes each node. Near 1 means
                           the iteration has (locally) stopped moving.
    relative_step_change   ||H_k - H_{k-1}||_F / ||H_{k-1}||_F, the same
                           question as a magnitude.

Rows with zero norm count as cosine 0 against everything.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

import torch
from torch import Tensor

EPS = 1e-12


def _unit(h: Tensor) -> Tensor:
    n = h.norm(dim=-1, keepdim=True)
    return torch.where(n > EPS, h / n.clamp_min(EPS), torch.zeros_like(h))


@torch.no_grad()
def mean_pairwise_cosine(h: Tensor) -> float:
    """Exact mean of cos(h_i, h_j) over ordered pairs i != j, in O(N d).

    With unit rows u_i: sum_{i,j} u_i . u_j = ||sum_i u_i||^2, and the N
    diagonal terms are each 1 (0 for a zero row), so subtract them.
    """
    n = h.size(0)
    if n < 2:
        raise ValueError("mean pairwise cosine needs at least two rows")
    u = _unit(h.double())
    diag = (u.norm(dim=-1) ** 2).sum()
    return float(((u.sum(0).norm() ** 2) - diag) / (n * (n - 1)))


@torch.no_grad()
def node_variance(h: Tensor) -> float:
    return float(h.double().var(dim=0, unbiased=False).mean())


@torch.no_grad()
def varying_fraction(h: Tensor) -> float:
    h = h.double()
    energy = (h ** 2).mean()
    if energy <= EPS:
        return 0.0
    return float(h.var(dim=0, unbiased=False).mean() / energy)


@torch.no_grad()
def effective_rank(h: Tensor) -> float:
    s = torch.linalg.svdvals(h.double())
    if s.sum() <= EPS:
        return 0.0
    p = s / s.sum()
    p = p[p > 0]
    return float(torch.exp(-(p * p.log()).sum()))


@torch.no_grad()
def step_cosine(h_prev: Tensor, h_next: Tensor) -> float:
    if h_prev.shape != h_next.shape:
        raise ValueError(f"shapes differ: {tuple(h_prev.shape)} vs {tuple(h_next.shape)}")
    return float((_unit(h_prev.double()) * _unit(h_next.double())).sum(-1).mean())


@torch.no_grad()
def relative_step_change(h_prev: Tensor, h_next: Tensor) -> float:
    if h_prev.shape != h_next.shape:
        raise ValueError(f"shapes differ: {tuple(h_prev.shape)} vs {tuple(h_next.shape)}")
    den = h_prev.double().norm()
    return float((h_next.double() - h_prev.double()).norm() / den) if den > EPS else 0.0


PER_STEP = {
    "cosine": mean_pairwise_cosine,
    "variance": node_variance,
    "varying_fraction": varying_fraction,
    "effective_rank": effective_rank,
}
BETWEEN_STEPS = {
    "step_cosine": step_cosine,
    "step_change": relative_step_change,
}


def diagnostics(hidden: Sequence[Tensor]) -> Dict[str, List[float]]:
    """Per-step curves from [H_0, H_1, ..., H_K].

    The PER_STEP entries have K + 1 values (H_0 included). The BETWEEN_STEPS
    entries have K values, comparing H_k with H_{k-1} for k = 1..K, and skip
    any pair whose widths differ (a stacked encoder's H_0 is the raw input),
    reporting nan there.
    """
    out: Dict[str, List[float]] = {k: [f(h) for h in hidden] for k, f in PER_STEP.items()}
    for k, f in BETWEEN_STEPS.items():
        out[k] = [f(a, b) if a.shape == b.shape else float("nan")
                  for a, b in zip(hidden[:-1], hidden[1:])]
    return out
