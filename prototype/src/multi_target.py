"""Stage 4.5: several VERIFIED detecting cubes per fault, and a loss that
accepts any of them.

THE PROBLEM
===========
A stuck-at fault usually has many detecting vectors, but Stage 4 supervises the
policy with ONE PODEM cube. A policy that outputs a perfectly good, different
vector is punished as if it were wrong. Here we collect more cubes per fault
and score the policy against the best-matching one (a multiple-choice loss).

WHERE THE EXTRA CUBES COME FROM
===============================
`RandomizedPodem` is PODEM with its heuristic choices drawn from a seeded
random generator: which D-frontier gate to push the error through, which gate
input to sensitise, which unassigned input to backtrace into. The two pruning
rules and the backtracking are the parent's code, untouched, so a "detected"
answer is still backed by the same three-valued proof (every completion of the
cube detects). Heuristics change which cube is found, never whether it is valid.
The first value tried at a decision is NOT randomised: that value is chosen
inside `Podem.run`, and randomising it would mean copying the search loop.

EVERY CUBE IS RE-CHECKED
========================
`alternative_cubes` simulates each cube with `simulate.detects` under the
0-fill, the 1-fill and seeded random fills. A cube that fails raises. Nothing
is dropped silently and nothing unverified is kept.

DEDUPLICATION
=============
Exact duplicates (same set of (pi, value) pairs) are removed. A randomized cube
that is a strict superset of another cube (same values on the shared bits, more
assigned bits) is also dropped: it is a stricter, redundant way to say the same
thing, and under a mean-over-care-bits loss it would only dilute. The PODEM
base cube is always kept as row 0, even if it is such a superset, because row 0
must equal the Stage 4 target exactly.

THE LOSS
========
Per candidate: mean BCE over that candidate's care bits (as `vector_loss`).
Per example: the minimum over its candidates (`min`, the oracle loss), or the
soft-min `-tau * logsumexp(-L / tau)`. Then the mean over examples, so every
example weighs the same. A candidate with no care bits has no loss and is
skipped, and an example with no usable candidate is skipped, exactly as
`vector_loss` skips it.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor

from .fault import Fault
from .graph_builder import CircuitGraph
from .podem import INVERTING, Podem, PodemResult, eval3, pi_order, to_pattern, to_vector, X
from .simulate import detects
from .vector_data import CircuitTensors, Example, FaultKey, collate, fault_key

Cube = Dict[str, int]


# --------------------------------------------------------------------------
# Randomised PODEM
# --------------------------------------------------------------------------


class RandomizedPodem(Podem):
    """PODEM whose heuristic choices come from a seeded `random.Random`.

    `run(fault, limit, seed=s)` is deterministic in (circuit, fault, s): the
    generator is re-seeded from a string of the fault and the seed on every run.
    """

    def run(self, fault: Fault, backtrack_limit: int = 1000, seed: int = 0) -> PodemResult:
        self._rng = random.Random(f"{self.g.name}|{fault_key(self.g.name, fault)}|{seed}")
        return super().run(fault, backtrack_limit)

    def _objective(self) -> Optional[Tuple[int, int]]:
        site, stuck, good = self._site, self._stuck, self._good
        if good[site] == stuck:
            return None
        if good[site] == X:
            return site, 1 - stuck
        memo: Dict[int, bool] = {}
        frontier = [n for n in self._d_frontier() if self._x_path(n, memo)]
        if not frontier:
            return None
        return self._sensitise(self._rng.choice(frontier))

    def _sensitise(self, gate: int) -> Tuple[int, int]:
        t, ports = self.types[gate], self.ports[gate]
        pins = [self._pin(e, s) for e, s, _ in self.fanin[gate]]
        cands = [k for k, (gv, _) in enumerate(pins) if gv == X] or \
                [k for k, (_, bv) in enumerate(pins) if bv == X]
        self._rng.shuffle(cands)
        fallback = None
        for k in cands:
            vals = [0, 1]
            self._rng.shuffle(vals)
            for v in vals:
                gv = [p[0] for p in pins]
                bv = [p[1] for p in pins]
                gv[k] = v
                if bv[k] == X:
                    bv[k] = v
                og, ob = eval3(t, gv, ports), eval3(t, bv, ports)
                if og != X and ob != X and og != ob:
                    return self.fanin[gate][k][1], v
                if not (og != X and og == ob) and fallback is None:
                    fallback = (self.fanin[gate][k][1], v)
        if fallback is not None:
            return fallback
        return self.fanin[gate][cands[0]][1], 0

    def _backtrace(self, nid: int, v: int) -> Tuple[int, int]:
        good, bad = self._good, self._bad
        while not self.is_pi[nid]:
            t = self.types[nid]
            fan = self.fanin[nid]
            xs = [(s, k) for k, (e, s, _) in enumerate(fan) if good[s] == X]
            if not xs:
                xs = [(s, k) for k, (e, s, _) in enumerate(fan)
                      if e not in self._bad_edges and bad[s] == X]
            if not xs:
                raise RuntimeError(f"backtrace stuck at {self.g.nodes[nid].name}: no X input")
            pick = self._rng.choice(xs)
            w = v ^ 1 if t in INVERTING else v
            if t in ("BUF", "PO", "NOT"):
                nid, v = xs[0][0], w
            elif t in ("AND", "NAND"):
                nid, v = pick[0], (1 if w == 1 else 0)
            elif t in ("OR", "NOR"):
                nid, v = pick[0], (0 if w == 0 else 1)
            elif t in ("XOR", "XNOR"):
                p = 0
                for e, s, _ in fan:
                    if good[s] != X:
                        p ^= good[s]
                nid, v = pick[0], w ^ p
            else:
                nid, v = self._generic_step(nid, v, self._rng.sample(xs, len(xs)))
        return nid, v


# --------------------------------------------------------------------------
# Verified alternative cubes
# --------------------------------------------------------------------------


def verify_cube(g: CircuitGraph, fault: Fault, cube: Cube, seed: int = 0,
                random_fills: int = 2) -> None:
    """Raise AssertionError unless the cube detects under 0-fill, 1-fill and
    `random_fills` seeded random fills of its don't-cares."""
    rng = random.Random(f"verify|{seed}|{sorted(cube.items())}")
    names = [g.nodes[p].name for p in pi_order(g)]
    fills = [to_vector(g, cube, 0), to_vector(g, cube, 1)]
    for _ in range(random_fills):
        fills.append([int(cube[n]) if n in cube else rng.getrandbits(1) for n in names])
    for vec in fills:
        if not detects(g, fault, to_pattern(g, vec)):
            raise AssertionError(f"{g.name} {fault.describe(g)}: cube {cube} fails "
                                 f"verification on fill {vec}")


def _is_strict_superset(a: Cube, b: Cube) -> bool:
    """a assigns everything b does, to the same values, and more."""
    return len(a) > len(b) and all(n in a and a[n] == v for n, v in b.items())


def alternative_cubes(g: CircuitGraph, fault: Fault, base_cube: Cube, k: int,
                      backtrack_limit: int = 200, seed: int = 0,
                      podem: Optional[RandomizedPodem] = None,
                      stats: Optional[Dict[str, int]] = None) -> List[Cube]:
    """The PODEM cube first, then up to `k` distinct randomized-PODEM cubes.

    Every returned cube is verified (raises on failure). `stats["aborted"]`,
    if given, counts randomized runs that hit the backtrack limit."""
    podem = podem or RandomizedPodem(g)
    verify_cube(g, fault, base_cube, seed)
    out: List[Cube] = [dict(base_cube)]
    seen = {frozenset(base_cube.items())}
    for i in range(k):
        r = podem.run(fault, backtrack_limit=backtrack_limit, seed=seed * 100003 + i)
        if r.status == "aborted" and stats is not None:
            stats["aborted"] = stats.get("aborted", 0) + 1
        if not r.detected:
            continue
        key = frozenset(r.cube.items())
        if key in seen:
            continue
        verify_cube(g, fault, r.cube, seed)
        seen.add(key)
        out.append(dict(r.cube))
    base, rest = out[0], out[1:]
    rest = [c for c in rest if not any(_is_strict_superset(c, o) for o in out if o is not c)]
    return [base] + rest


# --------------------------------------------------------------------------
# Data structure
# --------------------------------------------------------------------------


@dataclass
class MultiTargets:
    """All verified cubes of one fault. Row 0 is the Stage 4 target."""
    targets: Tensor      # [T, P] long, don't-cares filled 0, columns in pi_order
    cares: Tensor        # [T, P] bool

    @property
    def num(self) -> int:
        return self.targets.size(0)


def cubes_to_multi(g: CircuitGraph, cubes: Sequence[Cube]) -> MultiTargets:
    names = [g.nodes[p].name for p in pi_order(g)]
    t = torch.tensor([to_vector(g, c, 0) for c in cubes], dtype=torch.long)
    c = torch.tensor([[n in cube for n in names] for cube in cubes], dtype=torch.bool)
    return MultiTargets(t, c)


def build_multi(g: CircuitGraph, examples: Sequence[Example], k: int = 8,
                backtrack_limit: int = 200, seed: int = 0
                ) -> Tuple[Dict[FaultKey, MultiTargets], Dict[str, int]]:
    """Alternative cubes for each detected example, keyed by `Example.key`."""
    podem = RandomizedPodem(g)
    stats: Dict[str, int] = {}
    out: Dict[FaultKey, MultiTargets] = {}
    for ex in examples:
        if ex.status != "detected":
            continue
        cubes = alternative_cubes(g, ex.fault, ex.cube, k, backtrack_limit, seed, podem, stats)
        m = cubes_to_multi(g, cubes)
        if not (torch.equal(m.targets[0], ex.target) and torch.equal(m.cares[0], ex.care)):
            raise AssertionError(f"{g.name}: row 0 differs from the Stage 4 target")
        out[ex.key] = m
    return out, stats


# --------------------------------------------------------------------------
# Batching and loss
# --------------------------------------------------------------------------


def collate_multi(items: Sequence[Example], circuits: Dict[str, CircuitTensors],
                  relations: Sequence[str], multi: Dict[FaultKey, MultiTargets],
                  device="cpu") -> Dict:
    """`vector_data.collate` plus flattened candidates.

    mt_target / mt_care  [M]  one entry per (candidate, PI) bit
    mt_pi_index          [M]  index into the batch's PI logits vector
    mt_cand              [M]  global candidate id (0..C-1, grouped by example)
    cand_graph           [C]  which example each candidate belongs to
    An example missing from `multi` gets one candidate: its Stage 4 target."""
    batch = collate(items, circuits, relations, device)
    if "target" not in batch:
        raise ValueError("collate_multi needs examples that all have a target")
    tg, cr, pi_idx, cand, cg = [], [], [], [], []
    pi_off = c = 0
    for gi, ex in enumerate(items):
        n_pi = circuits[ex.circuit].num_pis
        m = multi.get(ex.key)
        if m is None:
            ts, cs = ex.target.unsqueeze(0), ex.care.unsqueeze(0)
        else:
            if m.targets.size(1) != n_pi:
                raise ValueError(f"{ex.circuit}: {m.targets.size(1)} columns, {n_pi} PIs")
            ts, cs = m.targets, m.cares
        for t in range(ts.size(0)):
            tg.append(ts[t])
            cr.append(cs[t])
            pi_idx.append(torch.arange(n_pi) + pi_off)
            cand.append(torch.full((n_pi,), c, dtype=torch.long))
            cg.append(gi)
            c += 1
        pi_off += n_pi
    batch.update(mt_target=torch.cat(tg).to(device), mt_care=torch.cat(cr).to(device),
                 mt_pi_index=torch.cat(pi_idx).to(device), mt_cand=torch.cat(cand).to(device),
                 cand_graph=torch.tensor(cg, dtype=torch.long, device=device))
    return batch


def multi_target_loss(logits: Tensor, batch: Dict, mode: str = "min", tau: float = 1.0) -> Tensor:
    """Best-candidate care loss, averaged over examples (see module docstring)."""
    if mode not in ("min", "softmin"):
        raise ValueError(f"mode must be 'min' or 'softmin', got {mode!r}")
    cg, n_graphs = batch["cand_graph"], batch["num_graphs"]
    n_cand = cg.numel()
    bce = F.binary_cross_entropy_with_logits(
        logits[batch["mt_pi_index"]], batch["mt_target"].float(), reduction="none")
    w = batch["mt_care"].float()
    num = torch.zeros(n_cand, device=bce.device).index_add_(0, batch["mt_cand"], bce * w)
    den = torch.zeros(n_cand, device=bce.device).index_add_(0, batch["mt_cand"], w)
    cand_loss = torch.where(den > 0, num / den.clamp(min=1), torch.full_like(num, float("inf")))
    # dense [G, Cmax] table, +inf where there is no usable candidate
    counts = torch.bincount(cg, minlength=n_graphs)
    start = torch.cumsum(counts, 0) - counts
    pos = torch.arange(n_cand, device=cg.device) - start[cg]
    dense = torch.full((n_graphs, int(counts.max())), float("inf"), device=bce.device)
    dense = dense.index_put((cg, pos), cand_loss)
    dense = dense[torch.isfinite(dense).any(1)]
    if mode == "min":
        per = dense.min(1).values
    else:
        per = -tau * torch.logsumexp(-dense / tau, 1)
    return per.mean()
