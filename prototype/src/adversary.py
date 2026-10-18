"""Stage 11: the fault-selection adversary and its heuristic control.

THE GAME (one iteration, `slots` training slots, each holding a GROUP of `group` faults
drawn uniformly from the training pool):

    slot k < n_uni      : the first fault of the group, i.e. a uniform draw     (anchor)
    slot k >= n_uni     : the SELECTOR picks one fault of the group             (the game)
    generator           : one PPO update on all `slots` chosen faults, exact reward
                          r = 1 iff the sampled vector detects the fault
    adversary reward    : R_k = 1 - mean_j r_kj over the K sampled vectors of its pick

The adversary maximises E[1 - r] on its picks and the generator maximises E[r] on the same
picks, so on the selected slots the game is zero-sum. The uniform slots are not part of the
game; they keep half of every batch on the training distribution.

WHY THIS IS STABLE ENOUGH FOR A FIRST EXPERIMENT
  * Valid actions only. The pool is the PODEM-detected training list (`FaultPool` asserts
    every example has status "detected" and a target, and can re-simulate every target
    exactly), so every fault the adversary can pick has a verified detecting vector. It
    cannot pick an untestable, aborted, validation or test fault: those are not in the pool.
  * Bounded concentration. A fault can be picked only when it is in a group, so its
    selection rate is at most `group` times the uniform rate however the adversary scores
    it. With group 4 and half the batch uniform, no fault is ever drawn more than
    (1/2 + 4/2) = 2.5 times as often as under uniform sampling.
  * Bandit feedback, no extra simulation. The adversary's reward is computed from the
    generator's own rollouts of the picked faults; unpicked candidates are never simulated.
  * Exact REINFORCE. Each selected slot is one categorical choice among `group` faults, with
    an exact log-probability and its own reward; the baseline is the leave-one-out mean of
    the other selected slots, so the gradient estimate is unbiased.
  * Separate parameters. The adversary is a small net over STATIC fault features (no
    generator activations, no difficulty labels) with its own optimiser. Neither agent's
    loss reaches the other's parameters.

THE HEURISTIC CONTROL (`RecentMissSelector`) is not learned. It keeps, per pool fault, the
most recent observed sample-detection rate (initialised from a census of the start
generator on the training pool) and picks the group member with the LOWEST rate, ties to the
earlier member. It isolates hard-example mining from learning an adversarial policy.
"""

from __future__ import annotations

import hashlib
import math
import random
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch import Tensor, nn

N_STATIC = 9          # per-fault features beyond the site's structural columns


# --------------------------------------------------------------------------
# The pool of valid training faults and their static features
# --------------------------------------------------------------------------


def base_circuit(name: str) -> str:
    """'c432@gates' -> 'c432': the circuit a representation was made from."""
    return name.split("@")[0]


def fault_features(ex, ct) -> Tensor:
    """Static features of one (circuit, fault): the site's structural columns, polarity,
    stem/branch, cone sizes and circuit size. Nothing here depends on any policy."""
    fx = ex.fault_x
    site = ex.fault.node
    n, p = ct.num_nodes, ct.num_pis
    n_po = len(ct.graph.pos)
    fin = fx[:, 3] if fx.size(1) > 4 else torch.zeros(n, dtype=torch.bool)
    fout = fx[:, 4] if fx.size(1) > 4 else torch.zeros(n, dtype=torch.bool)
    is_po = torch.zeros(n, dtype=torch.bool)
    is_po[list(ct.graph.pos)] = True
    extra = torch.tensor([
        float(ex.fault.stuck_at),
        0.0 if ex.fault.branch_to is None else 1.0,
        float(fin.sum()) / n,
        float(fout.sum()) / n,
        float((fin & ct.is_pi.cpu()).sum()) / max(1, p),
        float((fout & is_po).sum()) / max(1, n_po),
        math.log1p(n), math.log1p(p), math.log1p(n_po)], dtype=torch.float32)
    return torch.cat([ct.x_struct[site].detach().cpu().float(), extra])


class FaultPool:
    """The adversary's action space: the training list, valid faults only."""

    def __init__(self, items: Sequence, circuits: Dict, forbid_keys=(), forbid_circuits=()):
        bad = [e.key for e in items if e.status != "detected" or e.target is None]
        if bad:
            raise AssertionError(f"{len(bad)} pool faults are not PODEM-detected, e.g. {bad[:3]}")
        keys = [e.key for e in items]
        if len(set(keys)) != len(keys):
            raise AssertionError("duplicate fault in the pool")
        leak = set(keys) & set(forbid_keys)
        if leak:
            raise AssertionError(f"{len(leak)} validation / test faults in the pool, e.g. {sorted(leak)[:3]}")
        forbid_c = {base_circuit(c) for c in forbid_circuits}
        leak_c = sorted({e.circuit for e in items if base_circuit(e.circuit) in forbid_c})
        if leak_c:
            raise AssertionError(f"pool holds faults of held-out / validation circuits {leak_c}")
        self.items = list(items)
        self.keys = keys
        self.circuit_names = sorted({e.circuit for e in items})
        cid = {c: i for i, c in enumerate(self.circuit_names)}
        self.circuit_id = torch.tensor([cid[e.circuit] for e in items], dtype=torch.long)
        raw = torch.stack([fault_features(e, circuits[e.circuit]) for e in items])
        self.mu, self.sd = raw.mean(0), raw.std(0).clamp_min(1e-6)
        self.features = ((raw - self.mu) / self.sd).clamp(-5, 5)

    def __len__(self) -> int:
        return len(self.items)

    def sha256(self) -> str:
        h = hashlib.sha256()
        for k in self.keys:
            h.update(repr(k).encode())
        return h.hexdigest()

    def verify_targets(self, reward) -> int:
        """Exact simulation of every pool fault under its PODEM target vector. Returns the
        number verified; raises if any target fails to detect its fault."""
        vecs = [[e.target.tolist()] for e in self.items]
        r = reward(self.items, vecs)
        bad = [self.keys[j] for j, rj in enumerate(r) if rj != [1]]
        if bad:
            raise AssertionError(f"{len(bad)} pool targets do not detect their fault, e.g. {bad[:3]}")
        return len(r)


def draw_groups(rng: random.Random, n_pool: int, slots: int, group: int) -> List[List[int]]:
    """`slots` groups of `group` distinct pool indices, uniform. Member 0 of every group is
    an ordinary uniform draw, so taking it reproduces uniform sampling exactly."""
    return [rng.sample(range(n_pool), group) for _ in range(slots)]


# --------------------------------------------------------------------------
# The learned adversary
# --------------------------------------------------------------------------


class AdversaryNet(nn.Module):
    """score(fault) = MLP(static features) + a per-circuit bias. The output layer and the
    circuit bias start at exactly zero, so the untrained adversary picks uniformly."""

    def __init__(self, d_in: int, n_circuits: int, hidden: int = 32):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(d_in, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        self.circuit = nn.Embedding(n_circuits, 1)
        nn.init.zeros_(self.mlp[2].weight)
        nn.init.zeros_(self.mlp[2].bias)
        nn.init.zeros_(self.circuit.weight)

    def forward(self, feats: Tensor, circuit_id: Tensor) -> Tensor:
        return self.mlp(feats).squeeze(-1) + self.circuit(circuit_id).squeeze(-1)


class LearnedAdversary:
    """Softmax policy over each group's members; REINFORCE with a leave-one-out baseline."""

    def __init__(self, pool: FaultPool, seed: int, lr: float = 1e-2, ent: float = 0.01,
                 hidden: int = 32):
        self.pool = pool
        with torch.random.fork_rng(devices=[]):        # init from the seed only; global RNG untouched
            torch.manual_seed(40_000 + seed)
            self.net = AdversaryNet(pool.features.size(1), len(pool.circuit_names), hidden)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.gen = torch.Generator().manual_seed(4000 + seed)
        self.ent = ent
        self._pending = None

    def scores(self, idx: Tensor) -> Tensor:
        return self.net(self.pool.features[idx], self.pool.circuit_id[idx])

    def select(self, groups: List[List[int]]) -> Tuple[List[int], Dict]:
        """One categorical draw per group. Keeps the graph for `update`."""
        idx = torch.tensor(groups, dtype=torch.long)                 # [S, G]
        s = self.scores(idx.flatten()).view(idx.shape)
        logq = torch.log_softmax(s, 1)
        with torch.no_grad():
            pos = torch.multinomial(logq.exp(), 1, generator=self.gen).squeeze(1)
        chosen = idx.gather(1, pos.unsqueeze(1)).squeeze(1)
        ent = -(logq.exp() * logq).sum(1)
        self._pending = (logq.gather(1, pos.unsqueeze(1)).squeeze(1), ent)
        return chosen.tolist(), dict(pos=pos.tolist(), entropy=float(ent.mean()),
                                     score_sd=float(s.detach().std()) if s.numel() > 1 else 0.0)

    def update(self, rewards: Sequence[float]) -> Dict:
        """rewards[k] = 1 - sample detection rate of the k-th selected fault."""
        logq, ent = self._pending
        self._pending = None
        R = torch.tensor(rewards, dtype=torch.float32)
        n = R.numel()
        base = (R.sum() - R) / (n - 1) if n > 1 else torch.zeros_like(R)
        loss = -((R - base) * logq).mean() - self.ent * ent.mean()
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0))
        self.opt.step()
        return dict(adv_loss=float(loss), adv_grad_norm=gn, adv_reward=float(R.mean()))

    def state(self) -> Dict:
        return {k: v.detach().clone() for k, v in self.net.state_dict().items()}

    def pool_scores(self) -> Tensor:
        with torch.no_grad():
            return self.scores(torch.arange(len(self.pool)))


# --------------------------------------------------------------------------
# The heuristic control: lowest recent detection rate wins
# --------------------------------------------------------------------------


class RecentMissSelector:
    """Not learned. rate[i] = the most recent observed sample-detection rate of pool fault i
    (from the census of the start generator until the fault is rolled out again)."""

    def __init__(self, init_rate: Sequence[float]):
        self.rate = [float(r) for r in init_rate]
        self.observed = [0] * len(self.rate)

    def select(self, groups: List[List[int]]) -> Tuple[List[int], Dict]:
        pos = [min(range(len(g)), key=lambda j: (self.rate[g[j]], j)) for g in groups]
        return [g[p] for g, p in zip(groups, pos)], dict(pos=pos, entropy=0.0, score_sd=0.0)

    def observe(self, idx: Sequence[int], rates: Sequence[float]):
        for i, r in zip(idx, rates):
            self.rate[i] = float(r)
            self.observed[i] += 1

    def sha256(self) -> str:
        return hashlib.sha256(repr(self.rate).encode()).hexdigest()
