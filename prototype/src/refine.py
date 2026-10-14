"""Stage 6.5: cheap search on top of a policy's vector, counted in simulator calls.

The neural policy emits one deterministic vector per fault (threshold 0.5).
Everything here is an explicit, separately reported search baseline that uses
the exact two-valued simulator (`ppo_atpg.ExactReward`, bit-parallel). None of
it changes the policy, and a vector found by search is never credited to the
policy alone.

Accounting. One "simulator call" = one candidate vector judged by the exact
fault simulator for one fault (a good + faulty evaluation). The procedures are
defined as sequential searches that stop at the first detecting candidate, so
their cost is the number of candidates a sequential implementation would
judge. The implementation judges a whole budget at once, bit-parallel, which
gives exactly the same answer and the same count; wall time is measured
separately.

  deterministic       1 call: the policy's vector.
  flip refinement     1 + up to B calls: the vector, then single-PI flips of it
                      in a documented order, stop at the first that detects.
  best-of-M samples   up to M calls: a_i ~ Bernoulli(sigmoid z_i) independently
                      (the policy's own output distribution, Stage 5's sampler
                      and seed), stop at the first that detects.
  random vectors      up to M calls: uniform random vectors, same stopping rule.

Flip orders (all over PI positions in `podem.pi_order`, the policy's output order):
  confidence     least confident bit first: ascending |p_i - 0.5|, ties by index
  relevant       `confidence`, restricted to the PIs that can change whether this
                 fault is detected at all (the structural support of FO(s), see
                 `relevant_pis`); exact pruning, never loses a detecting flip
  random         a fixed pseudo-random permutation of all PIs per fault
"""

from __future__ import annotations

import random
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from .fault import Fault, fault_cone
from .graph_builder import CircuitGraph
from .podem import pi_order

FLIP_ORDERS = ("confidence", "relevant", "random")


# --------------------------------------------------------------------------
# candidates
# --------------------------------------------------------------------------


def flip(vec: Sequence[int], i: int) -> List[int]:
    """`vec` with PI position i inverted (a new list; `vec` is not touched)."""
    out = [int(b) for b in vec]
    out[i] ^= 1
    return out


def single_flip_candidates(vec: Sequence[int], positions: Sequence[int]) -> List[List[int]]:
    """One candidate per position, in the given order."""
    return [flip(vec, i) for i in positions]


def relevant_pis(g: CircuitGraph, f: Fault) -> List[int]:
    """PI positions (indices into pi_order) whose value can affect detection.

    Good and faulty circuits differ only inside FO(s), the fan-out cone of the
    faulted wire, and a PO not in FO(s) never differs. Whether some PO in FO(s)
    differs depends only on the value the faulted net would carry (activation:
    the fault node itself, which for a BRANCH fault is the driver and is NOT
    in FO(s)) and on the values of the nodes of FO(s) and their side inputs.
    So it depends only on the PIs in the transitive fan-in of FO(s) plus the
    fault node. A PI outside that set cannot change detection, so flipping it
    is a wasted call. (tests/test_stage65.py checks this exhaustively on c17;
    without the fault node it is wrong for branch faults.)"""
    fo = set(fault_cone(g, f).fanout) | {f.node}
    seen, stack = set(fo), list(fo)
    while stack:
        v = stack.pop()
        for u in g.predecessors(v):
            if u not in seen:
                seen.add(u)
                stack.append(u)
    return [i for i, p in enumerate(pi_order(g)) if p in seen]


def flip_order(kind: str, probs: Sequence[float], relevant: Optional[Sequence[int]] = None,
               seed: int = 0) -> List[int]:
    """PI positions in the order a flip search tries them."""
    n = len(probs)
    if kind == "confidence":
        return sorted(range(n), key=lambda i: (abs(float(probs[i]) - 0.5), i))
    if kind == "relevant":
        if relevant is None:
            raise ValueError("relevant order needs the relevant PI positions")
        keep = set(relevant)
        return [i for i in flip_order("confidence", probs) if i in keep]
    if kind == "random":
        order = list(range(n))
        random.Random(seed).shuffle(order)
        return order
    raise ValueError(f"unknown flip order {kind!r}")


# --------------------------------------------------------------------------
# exact outcomes
# --------------------------------------------------------------------------


def flip_outcomes(reward, ex, vec: Sequence[int]) -> List[int]:
    """outcome[i] = 1 iff `vec` with PI i flipped detects ex.fault (exact,
    one bit-parallel call for all P single flips)."""
    cands = single_flip_candidates(vec, range(len(vec)))
    return reward([ex], [cands])[0]


def first_success(outcomes_in_order: Sequence[int], budget: Optional[int] = None) -> int:
    """Index of the first 1 within the first `budget` entries, else -1."""
    lim = len(outcomes_in_order) if budget is None else min(budget, len(outcomes_in_order))
    for k in range(lim):
        if outcomes_in_order[k]:
            return k
    return -1


def refine_accounting(det: bool, outcome: Sequence[int], order: Sequence[int],
                      budget: Optional[int]) -> Tuple[bool, int]:
    """Flip refinement from precomputed exact outcomes -> (detected, calls).

    det      does the policy's own vector detect (1 call either way)
    outcome  flip_outcomes() of that vector (only read if det is False)
    order    the flip order; budget = max flips tried (None = all in `order`)"""
    if det:
        return True, 1
    k = first_success([outcome[i] for i in order], budget)
    tried = (len(order) if budget is None else min(budget, len(order))) if k < 0 else k + 1
    return k >= 0, 1 + tried


def first_of_m_accounting(first: int, m: int) -> Tuple[bool, int]:
    """best-of-M from the index of the first detecting candidate (-1 = none in
    the stream) -> (detected within M, calls used)."""
    if 0 <= first < m:
        return True, first + 1
    return False, m


def refine(reward, ex, vec: Sequence[int], order: Sequence[int], budget: Optional[int]
           ) -> Dict:
    """The refinement procedure itself (used for wall-time and as the reference
    the accounting is tested against): judge the vector, then up to `budget`
    single flips in `order`, all bit-parallel in one call, keep the first
    detecting one. Returns the vector actually emitted and the call count."""
    if reward([ex], [[list(vec)]])[0][0]:
        return dict(vector=list(vec), detected=True, calls=1, flipped=None)
    todo = list(order) if budget is None else list(order)[:budget]
    if not todo:
        return dict(vector=list(vec), detected=False, calls=1, flipped=None)
    r = reward([ex], [single_flip_candidates(vec, todo)])[0]
    k = first_success(r)
    if k < 0:
        return dict(vector=list(vec), detected=False, calls=1 + len(todo), flipped=None)
    return dict(vector=flip(vec, todo[k]), detected=True, calls=2 + k, flipped=todo[k])


# --------------------------------------------------------------------------
# streams of candidates: samples from the policy, uniform random vectors
# --------------------------------------------------------------------------


def sample_stream(logits: torch.Tensor, m: int, generator: torch.Generator) -> torch.Tensor:
    """[m, P] vectors a ~ Bernoulli(sigmoid z), independently per PI and per
    sample: Stage 5's `sample_actions` (same clamp), for one collated batch."""
    from .ppo_atpg import sample_actions
    return sample_actions(logits, m, generator)


def random_stream(num_pis: int, m: int, seed: int) -> List[List[int]]:
    """m uniform random vectors, a fixed stream per seed."""
    rng = random.Random(seed)
    return [[rng.randint(0, 1) for _ in range(num_pis)] for _ in range(m)]


def stream_first(reward, ex, vectors: Sequence[Sequence[int]]) -> Tuple[int, int]:
    """-> (index of the first detecting vector or -1, number that detect)."""
    r = reward([ex], [list(map(list, vectors))])[0]
    return first_success(r), int(sum(r))
