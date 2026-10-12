"""Stage 5: exact-reward PPO fine-tuning of the direct vector policy.

    (circuit, fault) --HGAT + head (model F)--> logits z [P]       one per PI
                     p_i = sigmoid(z_i),  a_i ~ Bernoulli(p_i)       one whole vector
                     r = 1 if simulate says the fault is detected, else 0

This is a ONE-STEP contextual bandit: the context is the (circuit, fault)
pair, the action is one complete PI vector, the episode ends after one
simulation. There is no trajectory, so there is nothing to bootstrap and no
GAE: the advantage is the reward minus a learned baseline,

    A = r - V(circuit, fault),     V ~ E_{a ~ pi}[r] = P(a sampled vector detects)

and PPO is the clipped surrogate on the probability ratio of the WHOLE
vector,

    log pi(a) = sum_i [ a_i log p_i + (1 - a_i) log(1 - p_i) ]     (this example's PIs only)
    ratio     = exp(log pi_new(a) - log pi_old(a))
    L_clip    = -E[ min(ratio A, clip(ratio, 1 - eps, 1 + eps) A) ]

THE REWARD IS EXACT. It comes from `simulate.simulate_words`, the bit-parallel
form of the Stage 2 two-valued simulator (the same evaluator the failure
analysis uses), packing many sampled vectors of one fault into one pass:
column k of every word is sample k. Tests check it against `simulate.detects`
vector by vector. Nothing here is differentiable through the simulator and
nothing pretends to be; the gradient reaches the policy only through log pi.

NUMERICS. Probabilities are never logged: log p = logsigmoid(z) and
log(1 - p) = logsigmoid(-z), finite for every finite logit, so a saturated
output can neither produce log(0) nor a NaN gradient. Logits are clamped to
+-LOGIT_CLAMP (p within 2e-9 of 0 or 1) only for the distribution used in
PPO, which keeps the ratio of a near-deterministic bit finite.

THE CRITIC never changes what the policy does. It reads the encoder's node
embeddings DETACHED (pooled: the fault site, the PIs, the whole graph) and is
trained on the observed rewards, so its loss sends no gradient into the
encoder or the head. Deterministic evaluation is untouched: threshold
sigmoid(z) at 0.5, exactly `vector_policy.decode`.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .podem import pi_order
from .simulate import simulate_words
from .vector_policy import VectorPolicy, decode, pi_embeddings

LOGIT_CLAMP = 20.0          # sigmoid(20) = 1 - 2.1e-9


# --------------------------------------------------------------------------
# The Bernoulli policy over a whole vector
# --------------------------------------------------------------------------


def clamp_logits(z: Tensor) -> Tensor:
    return z.clamp(-LOGIT_CLAMP, LOGIT_CLAMP)


def per_pi_logprob(z: Tensor, a: Tensor) -> Tensor:
    """log pi(a_i) for every PI bit, stable at saturated logits.
    z [P] (or broadcastable), a [..., P] in {0, 1}."""
    z = clamp_logits(z)
    a = a.to(z.dtype)
    return a * F.logsigmoid(z) + (1 - a) * F.logsigmoid(-z)


def per_pi_entropy(z: Tensor) -> Tensor:
    """H(Bernoulli(sigmoid z)) in nats = softplus(z) - z sigmoid(z), stable."""
    z = clamp_logits(z)
    return F.softplus(z) - z * torch.sigmoid(z)


def per_pi_kl(z: Tensor, z_ref: Tensor) -> Tensor:
    """KL(Bernoulli(sigmoid z) || Bernoulli(sigmoid z_ref)) per PI, stable."""
    z, z_ref = clamp_logits(z), clamp_logits(z_ref)
    p = torch.sigmoid(z)
    return (p * (F.logsigmoid(z) - F.logsigmoid(z_ref))
            + (1 - p) * (F.logsigmoid(-z) - F.logsigmoid(-z_ref)))


def per_example(v: Tensor, pi_graph: Tensor, num_graphs: int) -> Tensor:
    """Sum a per-PI quantity [..., P] over each example's OWN PIs -> [..., B].
    `pi_graph[i]` is the example PI i belongs to (collate's index), so two
    circuits in one batch can never share a sum."""
    out = v.new_zeros(v.shape[:-1] + (num_graphs,))
    return out.index_add_(-1, pi_graph, v)


def sample_actions(z: Tensor, k: int, generator: Optional[torch.Generator] = None) -> Tensor:
    """k independent whole vectors: [k, P] of 0/1 (float), a_i ~ Bernoulli(sigmoid z_i)."""
    p = torch.sigmoid(clamp_logits(z.detach())).expand(k, -1)
    return torch.bernoulli(p, generator=generator)


def action_logprob(z: Tensor, a: Tensor, pi_graph: Tensor, num_graphs: int) -> Tensor:
    """log pi(a) of each complete vector: [k, P] actions -> [k, B]."""
    return per_example(per_pi_logprob(z, a), pi_graph, num_graphs)


# --------------------------------------------------------------------------
# Exact reward
# --------------------------------------------------------------------------


class ExactReward:
    """r = 1 iff the target fault is detected at some primary output.

    Bit-parallel over the vectors of one fault: one good-circuit pass for all
    vectors of all faults of a circuit, one faulty pass per fault. Faults with
    no detecting vector at all (PODEM 'redundant') are never handed to it by
    the trainer; if one is, every reward is simply 0, which is the truth."""

    def __init__(self, circuits: Dict[str, "CircuitTensors"]):
        self.g = {c: ct.graph for c, ct in circuits.items()}
        self.topo = {c: g.topo_order() for c, g in self.g.items()}
        self.pis = {c: [g.nodes[p].name for p in pi_order(g)] for c, g in self.g.items()}
        self.calls = 0
        self.vectors = 0

    def _words(self, circuit: str, cols: Sequence[Sequence[int]]) -> Dict[str, int]:
        words = {}
        for i, name in enumerate(self.pis[circuit]):
            w = 0
            for k, v in enumerate(cols):
                if v[i]:
                    w |= 1 << k
            words[name] = w
        return words

    def circuit_rewards(self, circuit: str, faults: Sequence, vectors: Sequence[Sequence[Sequence[int]]]
                        ) -> List[List[int]]:
        """faults[j] with its own list of vectors[j] (each a 0/1 list in PI
        order) -> rewards[j][k]. All faults must belong to `circuit`."""
        g, topo = self.g[circuit], self.topo[circuit]
        flat = [v for vs in vectors for v in vs]
        if not flat:
            return [[] for _ in faults]
        width = len(flat)
        good = simulate_words(g, self._words(circuit, flat), width, order=topo)
        out, off = [], 0
        for f, vs in zip(faults, vectors):
            n = len(vs)
            if n == 0:
                out.append([])
                continue
            mask = (1 << n) - 1
            bad = simulate_words(g, self._words(circuit, vs), n, fault=f, order=topo)
            diff = 0
            for o in g.pos:
                diff |= ((good[o] >> off) & mask) ^ bad[o]
            out.append([(diff >> k) & 1 for k in range(n)])
            off += n
        self.calls += len(faults)
        self.vectors += width
        return out

    def __call__(self, items: Sequence, vectors: Sequence[Sequence[Sequence[int]]]) -> List[List[int]]:
        """items[j] (an Example) with vectors[j] -> rewards[j][k], any mix of circuits."""
        by_c: Dict[str, List[int]] = {}
        for j, ex in enumerate(items):
            by_c.setdefault(ex.circuit, []).append(j)
        out: List[Optional[List[int]]] = [None] * len(items)
        for c, js in by_c.items():
            r = self.circuit_rewards(c, [items[j].fault for j in js], [vectors[j] for j in js])
            for j, rj in zip(js, r):
                out[j] = rj
        return out  # type: ignore[return-value]


def split_vectors(a: Tensor, pi_graph: Tensor, num_graphs: int) -> List[List[List[int]]]:
    """[k, P] actions of a collated batch -> per example, k vectors in PI order."""
    counts = torch.bincount(pi_graph.cpu(), minlength=num_graphs).tolist()
    parts = torch.split(a.detach().to("cpu", torch.long), counts, dim=1)
    return [p.tolist() for p in parts]


# --------------------------------------------------------------------------
# Policy + critic
# --------------------------------------------------------------------------


class ValueHead(nn.Module):
    """V(circuit, fault) as a logit of P(sampled vector detects).

    Input (all DETACHED from the encoder): the fault-site embedding, the mean
    and max of the PI embeddings, and the mean over all nodes of the graph."""

    def __init__(self, d: int = 64, hidden: int = 64):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(4 * d, hidden), nn.GELU(), nn.Linear(hidden, 1))

    def forward(self, h: Tensor, is_pi: Tensor, site: Tensor, node_graph: Tensor,
                pi_graph: Tensor, num_graphs: int) -> Tensor:
        h = h.detach()
        d = h.size(1)

        def mean_pool(v, idx):
            s = v.new_zeros(num_graphs, d).index_add_(0, idx, v)
            n = v.new_zeros(num_graphs).index_add_(0, idx, torch.ones_like(idx, dtype=v.dtype))
            return s / n.clamp_min(1).unsqueeze(1)

        hp = h[is_pi]
        mx = hp.new_full((num_graphs, d), -1e9).scatter_reduce(
            0, pi_graph.unsqueeze(1).expand(-1, d), hp, reduce="amax", include_self=True)
        feats = torch.cat([mean_pool(h[site], node_graph[site]), mean_pool(hp, pi_graph), mx,
                           mean_pool(h, node_graph)], 1)
        return self.mlp(feats).squeeze(-1)


class PPOPolicy(nn.Module):
    """Model F's VectorPolicy (unchanged) + a detached critic."""

    def __init__(self, policy: VectorPolicy, site_col: int, critic_hidden: int = 64):
        super().__init__()
        self.policy = policy
        self.critic = ValueHead(policy.encoder.output_dim, critic_hidden)
        self.site_col = site_col          # column of x that marks the fault site

    @property
    def relations(self):
        return self.policy.relations

    def forward(self, b: Dict) -> Tuple[Tensor, Tensor]:
        """collated batch -> (PI logits [P], value logits [B]). The logits are
        exactly VectorPolicy.forward's (same encoder call, same head)."""
        h = self.policy.encoder.encode(b["x"], b["node_type"], b["edge_index"])
        z = self.policy.head(pi_embeddings(h, b["is_pi"]))
        v = self.critic(h, b["is_pi"], b["x"][:, self.site_col] > 0.5, node_graph(b),
                        b["pi_graph"], b["num_graphs"])
        return z, v

    @torch.no_grad()
    def act_deterministic(self, b: Dict) -> Tensor:
        return decode(self(b)[0])


def node_graph(b: Dict) -> Tensor:
    """Example index of every node of a collated batch (collate stacks each
    example's nodes contiguously, PIs included, in example order)."""
    if "node_graph" not in b:
        raise KeyError("batch has no node_graph; build it with collate_ppo")
    return b["node_graph"]


def collate_ppo(items, circuits, relations, device="cpu") -> Dict:
    """`vector_data.collate` + the node -> example index the critic pools with."""
    from .vector_data import collate
    b = collate(items, circuits, relations, device)
    counts = torch.tensor([circuits[ex.circuit].num_nodes for ex in items])
    b["node_graph"] = torch.repeat_interleave(torch.arange(len(items)), counts).to(device)
    return b


# --------------------------------------------------------------------------
# PPO pieces
# --------------------------------------------------------------------------


def advantages(rewards: Tensor, values: Tensor, normalize: bool = True, eps: float = 1e-8) -> Tensor:
    """One-step advantage r - V. rewards [k, B], values [B] (probabilities,
    from the critic at rollout time). No bootstrapping: the episode is one
    action long. Optionally standardised over the whole batch."""
    a = rewards - values.unsqueeze(0)
    if normalize and a.numel() > 1:
        sd = a.std()
        a = (a - a.mean()) / (sd + eps) if float(sd) > 1e-6 else a - a.mean()
    return a


def ppo_clip_loss(logp_new: Tensor, logp_old: Tensor, adv: Tensor, clip: float = 0.2
                  ) -> Tuple[Tensor, Dict[str, float]]:
    """-E[min(ratio A, clip(ratio) A)] over every (sample, example) pair."""
    log_ratio = logp_new - logp_old
    ratio = torch.exp(log_ratio)
    s1 = ratio * adv
    s2 = ratio.clamp(1 - clip, 1 + clip) * adv
    loss = -torch.min(s1, s2).mean()
    with torch.no_grad():
        stats = dict(approx_kl=float(((ratio - 1) - log_ratio).mean()),
                     clip_frac=float(((ratio - 1).abs() > clip).float().mean()),
                     ratio_max=float(ratio.max()))
    return loss, stats


def value_loss(v_logit: Tensor, mean_reward: Tensor) -> Tensor:
    """Critic: BCE against the fraction of this fault's samples that detected
    (an unbiased estimate of P(detect) under the rollout policy)."""
    return F.binary_cross_entropy_with_logits(v_logit, mean_reward)


@dataclass
class CollapseRule:
    min_entropy: float = 0.02          # mean per-PI entropy (nats) on validation
    max_saturated: float = 0.98        # share of PI probs outside [1e-3, 1 - 1e-3]
    max_det_drop: float = 0.10         # deterministic val detection below the start

    def check(self, stats: Dict[str, float], start: Dict[str, float]) -> List[str]:
        why = []
        if stats["entropy_per_pi"] < self.min_entropy:
            why.append(f"entropy {stats['entropy_per_pi']:.4f} < {self.min_entropy}")
        if stats["saturated"] > self.max_saturated:
            why.append(f"saturated {stats['saturated']:.3f} > {self.max_saturated}")
        if stats["det"] < start["det"] - self.max_det_drop:
            why.append(f"val det {stats['det']:.3f} fell > {self.max_det_drop} below {start['det']:.3f}")
        return why


def select_best(history: Sequence[Dict], key: str = "val_det", tie: str = "val_sample_det") -> Dict:
    """The checkpoint to keep: highest VALIDATION `key`, ties by `tie`, then
    the earlier step. Refuses a history that carries test-set numbers, so a
    test result can never leak into selection."""
    for h in history:
        bad = [k for k in h if k.startswith("test") or "held" in k]
        if bad:
            raise ValueError(f"selection history contains non-validation keys {bad}")
    return max(history, key=lambda h: (h[key], h.get(tie, 0.0), -h["iter"]))


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
