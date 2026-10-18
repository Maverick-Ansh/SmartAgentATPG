"""Stage 12: the circuit-selection game, its learned adversary and its two controls.

THE GAME (one iteration, `slots` training slots; Stage 11's batch layout with circuits as actions):

    slot k < n_uni   : a fault drawn uniformly from the whole training pool            (anchor)
    slot k >= n_uni  : the SELECTOR picks a training CIRCUIT c_k, and the slot takes the
                       pool fault members[c_k][floor(u_k * n_{c_k})], u_k a uniform draw that
                       every arm shares                                                (the game)
    generator        : one PPO update on all slots, exact reward r = 1 iff the sampled vector
                       detects the fault (Stage 10's update, unchanged)
    adversary reward : R_k = 1 - p_k if p_k > 0, else 0, with p_k the share of the K sampled
                       vectors that detect slot k's fault (learned arm only)

The adversary is paid the generator's misses, exactly as in Stage 11, but only on faults the
generator solves at least once in K tries: on those the game is zero-sum, and a fault the
generator cannot solve at all pays nothing. In expectation R = (1 - p) - (1 - p)^K, which is 0 at
p = 0 and p = 1 and peaks near p = 0.25 for K = 8: hard, but not hopeless. This is the difficulty
window written into the objective (Task 4: no reward for an unproductive curriculum).

THE THREE SELECTORS share one sampler: every selected slot is an independent draw from a
distribution q over circuits (`torch.multinomial` with the selector's own generator), so the
REINFORCE estimator below is exact.

  uniform    (arm A) q = 1 / N over all N pool circuits. No safeguard can bind.
  heuristic  (arm B) NOT learned: logits m_c / tau, m_c the circuit's recent miss rate.
  learned    (arm C) logits = MLP(features of c); REINFORCE on R with a leave-one-out baseline,
                     plus `ent` x the entropy of q, with its own optimiser.

SAFEGUARDS (arms B and C; `shape`):
  window     a circuit whose recent detection rate is below `w_lo` is not eligible (it stays in
             the uniform half). If fewer than ceil(1 / qmax) circuits are eligible, all are.
  floor      q = (1 - eps) softmax(logits over eligible) + eps / N_eligible: every eligible
             circuit, hence every family and size, keeps at least eps / N_eligible of the picks.
  cap        no circuit's probability exceeds qmax (water-filling: the excess is spread over the
             others in proportion to q). A circuit gets qmax x n_sel picks per iteration in
             expectation at most.

WHAT THE SELECTORS SEE (training information only): each circuit's static structure (size,
depth, PIs, POs, gate mix, fan-in / fan-out, flow, family, number of pool faults), its recent miss
rate on the generator's own training rollouts (`m`, initialised from the start generator's census
of the TRAINING pool) and its recent selection share (`s`). No validation or test circuit is in the
pool (`FaultPool` refuses them), so none can be scored, featurised or rewarded.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch import Tensor, nn

from .adversary import FaultPool, base_circuit
from .circuit_stats import circuit_summary

ISCAS_TRAIN = ("c17", "c432", "c499", "c880", "c1355", "c1908")
STATIC_COLS = ("log_nodes", "log_gates", "log_pis", "log_pos", "log_depth", "xor_share", "nand_nor_share",
               "and_or_share", "not_buf_share", "fanin_mean", "stem_share", "log_pool_faults")


def family_of(name: str) -> str:
    """'syn_mult6@gates' -> 'syn_mult', 'x7_randg24_250_s41' -> 'x7_randg', 'c432' -> 'iscas85'."""
    from .synth7 import X7_FAMILY
    base = base_circuit(name)
    if base in X7_FAMILY:
        return "x7_" + X7_FAMILY[base]
    if base in ISCAS_TRAIN:
        return "iscas85"
    m = re.fullmatch(r"syn_([a-z]+)\d.*", base)
    if m:
        return "syn_" + m.group(1)
    raise ValueError(f"no family for circuit {name!r}")


def flow_of(name: str) -> str:
    return name.split("@")[1] if "@" in name else "techmap"


def circuit_static(ct, n_pool_faults: int) -> Dict[str, float]:
    """Static structure of one circuit (Stage 6's circuit_summary), nothing policy-dependent."""
    s = circuit_summary(ct.graph)
    gt = s["gate_types"]
    n_g = max(1, s["gates"])
    share = lambda *ks: sum(c for t, c in gt.items() if t.upper() in ks) / n_g  # noqa: E731
    return dict(log_nodes=math.log1p(s["nodes"]), log_gates=math.log1p(s["gates"]), log_pis=math.log1p(s["pis"]),
                log_pos=math.log1p(s["pos"]), log_depth=math.log1p(s["depth"]), xor_share=s["xor_share"],
                nand_nor_share=share("NAND", "NOR"), and_or_share=share("AND", "OR"),
                not_buf_share=share("NOT", "BUF"), fanin_mean=float(s["fanin"].get("mean", 0.0)),
                stem_share=s["fanout_stems"] / max(1, s["nodes"]), log_pool_faults=math.log1p(n_pool_faults),
                nodes=s["nodes"], depth=s["depth"], pis=s["pis"], pos=s["pos"], gates=s["gates"],
                gate_types=gt)


class CircuitPool:
    """The circuit adversary's action space: the circuits of a FaultPool (valid training faults
    only), each with its members (pool indices), family, flow, size bucket and static features."""

    def __init__(self, pool: FaultPool, circuits: Dict):
        self.pool = pool
        self.names = list(pool.circuit_names)
        n = len(self.names)
        cid = pool.circuit_id.tolist()
        self.members: List[List[int]] = [[] for _ in range(n)]
        for i, c in enumerate(cid):
            self.members[c].append(i)
        if any(not m for m in self.members):
            raise AssertionError("a pool circuit has no pool fault")
        self.family = [family_of(c) for c in self.names]
        self.flow = [flow_of(c) for c in self.names]
        self.families = sorted(set(self.family))
        self.meta = [circuit_static(circuits[c], len(self.members[i])) for i, c in enumerate(self.names)]
        nodes = sorted(m["nodes"] for m in self.meta)
        t1, t2 = nodes[n // 3], nodes[(2 * n) // 3]
        self.size = ["small" if m["nodes"] < t1 else "medium" if m["nodes"] < t2 else "large" for m in self.meta]
        self.size_edges = (t1, t2)
        raw = torch.tensor([[m[k] for k in STATIC_COLS] for m in self.meta], dtype=torch.float32)
        mu, sd = raw.mean(0), raw.std(0).clamp_min(1e-6)
        z = ((raw - mu) / sd).clamp(-5, 5)
        fam = torch.zeros(n, len(self.families))
        for i, f in enumerate(self.family):
            fam[i, self.families.index(f)] = 1.0
        gates = torch.tensor([[1.0 if f == "gates" else 0.0] for f in self.flow])
        self.static = torch.cat([z, gates, fam], 1)                     # [N, D_static]

    def __len__(self) -> int:
        return len(self.names)

    def pick(self, circ: Sequence[int], u: Sequence[float]) -> List[int]:
        """Pool index of the fault each selected slot takes: a uniform member of its circuit."""
        out = []
        for c, x in zip(circ, u):
            m = self.members[c]
            out.append(m[min(int(x * len(m)), len(m) - 1)])
        return out

    def census_miss(self, sample_rate: Sequence[float]) -> Tensor:
        """Per-circuit miss rate of the start generator: 1 - mean sample rate over its pool faults."""
        r = torch.tensor(sample_rate, dtype=torch.float32)
        return torch.stack([1.0 - r[m].mean() for m in self.members])

    def sha256(self) -> str:
        return hashlib.sha256(repr((self.names, self.family, self.flow, self.size,
                                    [len(m) for m in self.members])).encode()).hexdigest()


# --------------------------------------------------------------------------
# The shared sampler and its safeguards
# --------------------------------------------------------------------------


def cap_probs(q: Tensor, qmax: float, mask: Tensor) -> Tensor:
    """Water-filling: the distribution closest in ratio to q (sum 1 over `mask`) with no entry above
    qmax. Capped entries are set to qmax and the rest rescaled in proportion to q. Differentiable."""
    n = int(mask.sum())
    if qmax * n < 1 - 1e-9:
        raise ValueError(f"cap {qmax} infeasible over {n} eligible circuits")
    capped = torch.zeros_like(mask)
    out = q
    for _ in range(n):
        free = mask & ~capped
        scale = (1.0 - qmax * float(capped.sum())) / q[free].sum()
        out = torch.where(capped, torch.full_like(q, qmax), torch.where(free, q * scale, torch.zeros_like(q)))
        over = free & (out > qmax + 1e-9)
        if not bool(over.any()):
            break
        capped = capped | over
    return out


def shape(logits: Tensor, eligible: Tensor, eps: float, qmax: float) -> Tensor:
    """q = cap((1 - eps) softmax(logits | eligible) + eps / N_eligible, qmax), zero off `eligible`."""
    neg = torch.full_like(logits, float("-inf"))
    pi = torch.softmax(torch.where(eligible, logits, neg), 0)
    u = eligible.float() / eligible.float().sum()
    q = (1.0 - eps) * pi + eps * u
    if qmax < 1.0:
        q = cap_probs(q, qmax, eligible)
    return torch.where(eligible, q, torch.zeros_like(q))


def entropy(q: Tensor) -> Tensor:
    nz = q > 0
    return -(q[nz] * q[nz].log()).sum()


class AdversaryNet(nn.Module):
    """score(c) = MLP(features of c). The output layer starts at exactly zero, so the untrained
    adversary's distribution is uniform over the eligible circuits."""

    def __init__(self, d_in: int, hidden: int = 32):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(d_in, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        nn.init.zeros_(self.mlp[2].weight)
        nn.init.zeros_(self.mlp[2].bias)

    def forward(self, feats: Tensor) -> Tensor:
        return self.mlp(feats).squeeze(-1)


def window_reward(p: float) -> float:
    """The adversary's pay for one slot: the generator's miss rate, if it solved the fault at least once."""
    return 1.0 - p if p > 0 else 0.0


class CircuitSelector:
    """One class for the three arms (`mode` = uniform | heuristic | learned).

    State: m[c] = recent miss rate (EMA over the circuit's slots, both halves, rate `alpha`),
    s[c] = recent selection share (EMA over iterations, rate `beta`). Both are training statistics."""

    def __init__(self, cpool: CircuitPool, mode: str, seed: int, init_miss: Tensor, *, eps: float = 0.25,
                 qmax: float = 0.125, w_lo: float = 0.05, tau: float = 0.1, alpha: float = 0.1,
                 beta: float = 0.1, lr: float = 3e-3, ent: float = 0.01, hidden: int = 32,
                 safeguards: bool = True):
        if mode not in ("uniform", "heuristic", "learned"):
            raise ValueError(mode)
        self.cpool, self.mode = cpool, mode
        n = len(cpool)
        self.safe = safeguards and mode != "uniform"
        self.eps = eps if self.safe else 0.0
        self.qmax = qmax if self.safe else 1.0
        self.w_lo = w_lo if self.safe else 0.0
        self.tau, self.alpha, self.beta, self.ent = tau, alpha, beta, ent
        self.m = init_miss.detach().clone().float()
        self.s = torch.full((n,), 1.0 / n)
        self.gen = torch.Generator().manual_seed(4000 + seed)
        self.net = self.opt = None
        if mode == "learned":
            with torch.random.fork_rng(devices=[]):     # init from the seed only; global RNG untouched
                torch.manual_seed(40_000 + seed)
                self.net = AdversaryNet(self.features().size(1), hidden)
            self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        self._pending = None

    # ---- what the selector sees -------------------------------------------------
    def features(self) -> Tensor:
        n = len(self.cpool)
        dyn = torch.stack([self.m - self.m.mean(), torch.log(self.s * n)], 1)
        return torch.cat([self.cpool.static, dyn], 1)

    def eligible(self) -> Tensor:
        n = len(self.cpool)
        ok = (1.0 - self.m) >= self.w_lo
        need = math.ceil(1.0 / self.qmax - 1e-9)
        if int(ok.sum()) < need:
            ok = torch.ones(n, dtype=torch.bool)
        return ok

    def logits(self) -> Tensor:
        if self.mode == "uniform":
            return torch.zeros(len(self.cpool))
        if self.mode == "heuristic":
            return self.m / self.tau
        return self.net(self.features())

    def distribution(self) -> Tuple[Tensor, Tensor]:
        el = self.eligible() if self.safe else torch.ones(len(self.cpool), dtype=torch.bool)
        return shape(self.logits(), el, self.eps, self.qmax), el

    # ---- one iteration ------------------------------------------------------------
    def select(self, n_sel: int) -> Tuple[List[int], Dict]:
        q, el = self.distribution()
        with torch.no_grad():
            draws = torch.multinomial(q.detach(), n_sel, replacement=True, generator=self.gen)
        if self.mode == "learned":
            self._pending = (q.log()[draws], entropy(q))
        qd = q.detach()
        h = float(entropy(qd))
        u = el.float() / el.float().sum()
        kl = float((qd[el] * (qd[el] / u[el]).log()).sum())
        fam = Counter(self.cpool.family[c] for c in draws.tolist())
        return draws.tolist(), dict(q_entropy=h, q_eff=math.exp(h), q_max=float(qd.max()), q_kl_uniform=kl,
                                    n_eligible=int(el.sum()), n_capped=int((qd >= self.qmax - 1e-9).sum())
                                    if self.qmax < 1 else 0, families=dict(sorted(fam.items())))

    def update(self, rewards: Sequence[float]) -> Dict:
        """Learned arm: REINFORCE on the window reward of each selected slot (leave-one-out baseline)."""
        logq, ent = self._pending
        self._pending = None
        R = torch.tensor(rewards, dtype=torch.float32)
        n = R.numel()
        base = (R.sum() - R) / (n - 1) if n > 1 else torch.zeros_like(R)
        loss = -((R - base) * logq).mean() - self.ent * ent
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0))
        self.opt.step()
        return dict(adv_loss=float(loss), adv_grad_norm=gn, adv_entropy=float(ent))

    def observe(self, circ: Sequence[int], miss: Sequence[float], selected: Sequence[int]):
        """After the rollouts: every slot's miss updates its circuit's EMA (slot order); the
        selected slots' circuits update the selection share."""
        for c, x in zip(circ, miss):
            self.m[c] += self.alpha * (float(x) - self.m[c])
        cnt = torch.bincount(torch.tensor(list(selected), dtype=torch.long), minlength=len(self.cpool)).float()
        self.s = (1 - self.beta) * self.s + self.beta * cnt / max(1, len(selected))

    # ---- records --------------------------------------------------------------------
    def state(self) -> Dict:
        out = dict(m=self.m.clone(), s=self.s.clone())
        if self.net is not None:
            out["net"] = {k: v.detach().clone() for k, v in self.net.state_dict().items()}
        return out

    def sha256(self) -> str:
        h = hashlib.sha256()
        for k, v in sorted(self.state().items()):
            for t in (v.values() if isinstance(v, dict) else [v]):
                h.update(t.detach().cpu().numpy().tobytes())
        return h.hexdigest()

    def snapshot(self) -> Dict:
        """Per-circuit q, recent miss and share (for the run record)."""
        with torch.no_grad():
            q, el = self.distribution()
        return dict(q=[round(float(x), 6) for x in q], m=[round(float(x), 5) for x in self.m],
                    s=[round(float(x), 6) for x in self.s], eligible=el.tolist())
