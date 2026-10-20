"""Stage 13: SmartPODEM, classical PODEM with branch-ordering guidance.

The search is `podem.Podem.run`, untouched. Guidance enters through exactly
one place, the decision PODEM makes at every iteration: which unassigned
primary input to assign, and which value to try first. Both come out of
`_backtrace(objective)`. This module subclasses `Podem` and overrides
`_backtrace` (and, for the SCOAP baseline only, `_sensitise`), so

  * five-valued implication (`_assign`, `eval3`), the D-frontier, the X-path
    check, conflict detection and the backtracking loop are the SAME code;
  * after a preferred value fails, `run` still flips the decision to the other
    value (`stack[-1] = [pi, 1 - val, 1, mark]`), so no branch is removed;
  * guidance can never prune, never declare a fault untestable, never accept a
    vector: "redundant" still needs the whole PI decision tree exhausted under
    the two sound pruning rules, and every "detected" cube is re-checked by the
    exact bit-parallel simulator (`simulate.detect_lanes`) before it counts.

Why reordering is safe. PODEM decides only on PIs. Any rule that picks SOME
unassigned PI and tries both of its values (in either order) enumerates the
same tree of complete PI assignments, cut only where implication alone proves
the objective impossible. So the answer (detected / redundant) is unchanged
by the order; only the time to reach it, or whether it is reached within the
backtrack budget, moves.

OUTCOMES (never mixed):
  DETECTED           a vector passed exact fault simulation (0-fill AND 1-fill)
  PROVEN_UNTESTABLE  `run` returned "redundant": the tree was exhausted with
                     the budget never hit (`run` returns "aborted" the moment
                     backtracks exceed the limit, so an exhausted budget can
                     never reach the "redundant" return)
  ABORTED            backtrack budget or wall-clock timeout hit
  UNRESOLVED         anything else (a backtrace error, a cube that fails
                     verification); counted and reported, never hidden

GUIDANCE KNOBS (independent, so they ablate cleanly):
  backtrace="level"  PODEM's own choice of X input (logic level), default
  backtrace="scoap"  the non-neural baseline: SCOAP CC0/CC1 replace the level
                     in backtrace and in the side-input order of `_sensitise`
  polarity           the PI the backtrace reached keeps its identity; only the
                     first value tried changes: p >= 0.5 + tau -> 1 first,
                     p <= 0.5 - tau -> 0 first, else PODEM's backtraced value
  guide_backtrace    among the X inputs of a gate, prefer the one whose value
                     under the model's own vector (p >= 0.5, simulated exactly
                     in the good circuit, no independence assumption) already
                     equals the value the backtrace needs; ties by level
 Stage 14 (each defaults to the Stage 13 behaviour, so Sb is unchanged):
  tie_break          "level" | "scoap": what breaks ties between X inputs the
                     model scores the same (Stage 13 used the level even when
                     SCOAP was available). Neural guidance on a scoap PODEM
                     must name tie_break="scoap" explicitly.
  sensitise          "auto" (the backtrace kind's rule) | "level" | "scoap":
                     the side-input order of `_sensitise`
  hard               the key max() sees on the hard gates (AND w=1, OR w=0,
                     every input must be set): "repair" = inputs the model
                     sets WRONG first (Stage 13's key under max, fail first),
                     "agree" = inputs the model already sets right first
"""

from __future__ import annotations

import itertools
import math
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .fault import Fault
from .graph_builder import PI, CircuitGraph
from .podem import INVERTING, X, Podem, eval3, pi_order, to_vector
from .simulate import detect_lanes, simulate_words

DETECTED = "DETECTED"
PROVEN_UNTESTABLE = "PROVEN_UNTESTABLE"
ABORTED = "ABORTED"
UNRESOLVED = "UNRESOLVED"
OUTCOMES = (DETECTED, PROVEN_UNTESTABLE, ABORTED, UNRESOLVED)

BIG = 10 ** 9


class SearchTimeout(Exception):
    pass


# --------------------------------------------------------------------------
# SCOAP combinational controllability (the non-neural baseline)
# --------------------------------------------------------------------------


def scoap_cc(g: CircuitGraph) -> Tuple[List[int], List[int]]:
    """CC0[n], CC1[n]: Goldstein's combinational controllability, one
    topological pass. PI = 1. AND: CC1 = sum CC1 + 1, CC0 = min CC0 + 1 (OR
    dual, inverting gates swap). XOR: cheapest input assignment of each output
    parity + 1. Any other cell: the cheapest CUBE (partial input assignment)
    that forces the output, so don't-care pins are not charged. Unreachable
    values are BIG."""
    n = g.num_nodes
    cc0, cc1 = [BIG] * n, [BIG] * n
    for nid in g.topo_order():
        node = g.nodes[nid]
        if node.kind == PI:
            cc0[nid] = cc1[nid] = 1
            continue
        t = node.gate_type
        fan = sorted((g.edges[e].dst_port, g.edges[e].src) for e in g.fanin[nid])
        ports = [p for p, _ in fan]
        a0 = [cc0[s] for _, s in fan]
        a1 = [cc1[s] for _, s in fan]
        if t == "CONST0":
            c0, c1 = 0, BIG
        elif t == "CONST1":
            c0, c1 = BIG, 0
        elif t == "CONSTX":
            c0, c1 = BIG, BIG
        elif t == "PO":
            c0, c1 = a0[0], a1[0]
        elif t == "BUF":
            c0, c1 = a0[0] + 1, a1[0] + 1
        elif t == "NOT":
            c0, c1 = a1[0] + 1, a0[0] + 1
        elif t in ("AND", "NAND"):
            c0, c1 = min(a0) + 1, sum(a1) + 1
            if t == "NAND":
                c0, c1 = c1, c0
        elif t in ("OR", "NOR"):
            c0, c1 = sum(a0) + 1, min(a1) + 1
            if t == "NOR":
                c0, c1 = c1, c0
        elif t in ("XOR", "XNOR"):
            par = [0, BIG]                      # cheapest cost of parity 0 / 1 so far
            for x0, x1 in zip(a0, a1):
                par = [min(par[0] + x0, par[1] + x1), min(par[1] + x0, par[0] + x1)]
            c0, c1 = par[0] + 1, par[1] + 1
            if t == "XNOR":
                c0, c1 = c1, c0
        else:
            c0 = c1 = BIG
            for cube in itertools.product((0, 1, X), repeat=len(ports)):
                out = eval3(t, list(cube), ports)
                if out == X:
                    continue
                cost = 1 + sum(a0[k] if v == 0 else a1[k] for k, v in enumerate(cube) if v != X)
                if out == 0:
                    c0 = min(c0, cost)
                else:
                    c1 = min(c1, cost)
        cc0[nid], cc1[nid] = min(c0, BIG), min(c1, BIG)
    return cc0, cc1


# --------------------------------------------------------------------------
# neural predictions: validation
# --------------------------------------------------------------------------


def validate_probs(probs, num_pis: int) -> np.ndarray:
    """-> float64 array of P probabilities, or ValueError. Never repairs."""
    p = np.asarray(probs, dtype=np.float64)
    if p.ndim != 1:
        raise ValueError(f"guidance must be a 1-D vector, got shape {p.shape}")
    if p.shape[0] != num_pis:
        raise ValueError(f"guidance has {p.shape[0]} entries, circuit has {num_pis} PIs")
    if not np.all(np.isfinite(p)):
        raise ValueError("guidance contains NaN or inf")
    if p.size and (p.min() < 0.0 or p.max() > 1.0):
        raise ValueError(f"guidance outside [0, 1]: min {p.min()}, max {p.max()}")
    return p


# --------------------------------------------------------------------------
# guided PODEM
# --------------------------------------------------------------------------


class GuidedPodem(Podem):
    """`Podem` with optional branch-ordering guidance. With backtrace="level"
    and no guidance it calls the parent's methods unchanged, so it is PODEM to
    the bit (tests/test_hybrid_podem.py checks status, cube, decisions and
    backtracks fault by fault)."""

    BACKTRACES = ("level", "scoap", "level_walk")   # level_walk: test hook, == level
    TIE_BREAKS = ("level", "scoap")
    SENSITISE = ("auto", "level", "scoap")
    HARD_RULES = ("repair", "agree")

    def __init__(self, g: CircuitGraph, backtrace: str = "level"):
        super().__init__(g)
        if backtrace not in self.BACKTRACES:
            raise ValueError(f"unknown backtrace {backtrace!r}")
        self.backtrace_kind = backtrace
        self.pi_order = pi_order(g)
        self.pi_pos = {nid: i for i, nid in enumerate(self.pi_order)}
        self.cc0, self.cc1 = scoap_cc(g) if backtrace == "scoap" else (None, None)
        self._deadline: Optional[float] = None
        self.set_guidance(None)
        self.reset_counters()

    # -- configuration -------------------------------------------------------
    def set_guidance(self, probs=None, tau: float = 0.1, polarity: bool = False,
                     backtrace: bool = False, tie_break: str = "level", sensitise: str = "auto",
                     hard: str = "repair") -> None:
        if (polarity or backtrace) and probs is None:
            raise ValueError("polarity / backtrace guidance needs probabilities")
        if tie_break not in self.TIE_BREAKS or sensitise not in self.SENSITISE or hard not in self.HARD_RULES:
            raise ValueError(f"bad knob: tie_break={tie_break!r} sensitise={sensitise!r} hard={hard!r}")
        if not backtrace and (tie_break != "level" or hard != "repair"):
            raise ValueError("tie_break / hard only shape the neural backtrace (backtrace=True)")
        if backtrace and not (self.backtrace_kind == "level" or
                              (self.backtrace_kind == "scoap" and tie_break == "scoap")):
            raise ValueError("guide_backtrace replaces the level backtrace; on "
                             f"backtrace={self.backtrace_kind!r} it needs tie_break='scoap'")
        if not (0.0 <= tau < 0.5):
            raise ValueError(f"tau must be in [0, 0.5), got {tau}")
        self.probs = None if probs is None else validate_probs(probs, len(self.pi_order))
        self.tau, self.guide_polarity, self.guide_backtrace = tau, polarity, backtrace
        self.tie_break, self.sensitise_kind, self.hard_rule = tie_break, sensitise, hard
        if (tie_break == "scoap" or sensitise == "scoap") and self.cc0 is None:
            self.cc0, self.cc1 = scoap_cc(self.g)
        self._model_val: Optional[List[int]] = None
        if backtrace:
            vec = [int(p >= 0.5) for p in self.probs]
            words = {self.g.nodes[p].name: b for p, b in zip(self.pi_order, vec)}
            vals = simulate_words(self.g, words, 1, order=self.order)
            self._model_val = [vals[n] & 1 for n in range(self.g.num_nodes)]

    @property
    def guided(self) -> bool:
        return self.guide_polarity or self.guide_backtrace

    def reset_counters(self) -> None:
        self.n_decisions = 0      # _backtrace calls == decisions (one per new PI assignment)
        self.n_assign = 0         # _assign calls == decisions + flips (implication runs)
        self.n_gate_evals = 0     # gate evaluations (implication work, incl. the setup pass)
        self.n_override = 0       # decisions where the neural value differs from the backtrace's
        self.n_deadzone = 0       # decisions left to PODEM because |p - 0.5| < tau

    # -- counters + timeout ---------------------------------------------------
    def _eval_node(self, nid: int):
        self.n_gate_evals += 1
        return super()._eval_node(nid)

    def _assign(self, pi: int, v: int) -> None:
        self.n_assign += 1
        if self._deadline is not None and time.perf_counter() > self._deadline:
            raise SearchTimeout()
        super()._assign(pi, v)

    # -- the decision ----------------------------------------------------------
    def _backtrace(self, nid: int, v: int) -> Tuple[int, int]:
        self.n_decisions += 1
        if self.guide_backtrace:            # first: on a scoap PODEM it carries the SCOAP tie-break
            pi, val = self._walk(nid, v, self._cost_agree, self._cost_agree_hard)
        elif self.backtrace_kind == "scoap":
            pi, val = self._walk(nid, v, self._cost_scoap)
        elif self.backtrace_kind == "level_walk":
            pi, val = self._walk(nid, v, self._cost_level)
        else:
            pi, val = super()._backtrace(nid, v)
        if self.guide_polarity:
            val = self._prefer(pi, val)
        return pi, val

    def _prefer(self, pi: int, v_bt: int) -> int:
        p = self.probs[self.pi_pos[pi]]
        if p >= 0.5 + self.tau:
            want = 1
        elif p <= 0.5 - self.tau:
            want = 0
        else:
            self.n_deadzone += 1
            return v_bt
        if want != v_bt:
            self.n_override += 1
        return want

    def _cost_level(self, s: int, val: int):
        return self.level[s]

    def _cost_scoap(self, s: int, val: int):
        return self.cc1[s] if val else self.cc0[s]

    def _tie(self, s: int, val: int):
        return self._cost_scoap(s, val) if self.tie_break == "scoap" else self.level[s]

    def _cost_agree(self, s: int, val: int):
        """min() over this = agreeing input first, then the easiest. Under max()
        (hard gates) the same key puts DISagreeing inputs first, then the
        hardest: Stage 13's rule, kept as hard="repair"."""
        return (int(self._model_val[s] != val), self._tie(s, val))

    def _cost_agree_hard(self, s: int, val: int):
        if self.hard_rule == "agree":
            return (int(self._model_val[s] == val), self._tie(s, val))
        return self._cost_agree(s, val)

    def _walk(self, nid: int, v: int, cost: Callable[[int, int], object],
              hard_cost: Optional[Callable[[int, int], object]] = None) -> Tuple[int, int]:
        """`Podem._backtrace` with the X-input choice keyed by `cost(node, value
        needed)` instead of the logic level: easiest = min, hardest = max, first
        in pin order on ties (what min/max over the level do in the parent).
        `hard_cost` (default `cost`) is the key of the max() on AND w=1 / OR w=0.
        With `_cost_level` it reproduces the parent exactly (tested)."""
        hard_cost = hard_cost or cost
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
            w = v ^ 1 if t in INVERTING else v
            if t in ("BUF", "PO", "NOT"):
                nid, v = xs[0][0], w
            elif t in ("AND", "NAND"):
                if w == 1:
                    nid, v = max(xs, key=lambda sk: hard_cost(sk[0], 1))[0], 1
                else:
                    nid, v = min(xs, key=lambda sk: cost(sk[0], 0))[0], 0
            elif t in ("OR", "NOR"):
                if w == 0:
                    nid, v = max(xs, key=lambda sk: hard_cost(sk[0], 0))[0], 0
                else:
                    nid, v = min(xs, key=lambda sk: cost(sk[0], 1))[0], 1
            elif t in ("XOR", "XNOR"):
                p = 0
                for e, s, _ in fan:
                    if good[s] != X:
                        p ^= good[s]
                need = w ^ p
                nid, v = min(xs, key=lambda sk: cost(sk[0], need))[0], need
            else:
                nid, v = self._generic_step(nid, v, xs)
        return nid, v

    def _sensitise(self, gate: int) -> Tuple[int, int]:
        kind = self.backtrace_kind if self.sensitise_kind == "auto" else self.sensitise_kind
        if kind != "scoap":
            return super()._sensitise(gate)
        # the parent's rule with SCOAP replacing the level as the input order:
        # cheapest-to-set-non-controlling side input first
        t, ports = self.types[gate], self.ports[gate]
        pins = [self._pin(e, s) for e, s, _ in self.fanin[gate]]
        cands = [k for k, (gv, _) in enumerate(pins) if gv == X] or \
                [k for k, (_, bv) in enumerate(pins) if bv == X]
        nc = 1 if t in ("AND", "NAND") else 0 if t in ("OR", "NOR") else None

        def key(k):
            s = self.fanin[gate][k][1]
            return self._cost_scoap(s, nc) if nc is not None else min(self.cc0[s], self.cc1[s])
        fallback = None
        for k in sorted(cands, key=key):
            for v in (1, 0) if t in ("AND", "NAND") else (0, 1):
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
        k = cands[0]
        return self.fanin[gate][k][1], 0


# --------------------------------------------------------------------------
# one search, classified and verified
# --------------------------------------------------------------------------


@dataclass
class SolveResult:
    status: str                    # one of OUTCOMES
    reason: str                    # found | exhausted | backtrack_limit | timeout | error:... | verify_failed
    vector: Optional[List[int]]    # PI-ordered, verified (DETECTED only)
    cube_size: int
    decisions: int
    backtracks: int
    implications: int              # _assign calls
    gate_evals: int
    overrides: int
    deadzone: int
    podem_ms: float
    verify_ms: float
    # Stage 15: the cube's care mask, one char per PI in `pi_order` ("1" = PODEM assigned
    # it), DETECTED only. The search produced it anyway; Stage 14 dropped it and had to
    # re-run PODEM to rebuild adaptation targets.
    care: Optional[str] = None

    def as_dict(self) -> Dict:
        d = dict(self.__dict__)
        d["vector"] = None if self.vector is None else "".join(map(str, self.vector))
        return d


def verify_vector(g: CircuitGraph, fault: Fault, vectors: Sequence[Sequence[int]],
                  order: Optional[Sequence[int]] = None) -> List[int]:
    """Exact single-fault detection of each vector (bit-parallel, one pass)."""
    det, _ = detect_lanes(g, [fault] * len(vectors), [list(v) for v in vectors], order=order)
    return det


def solve(gp: GuidedPodem, fault: Fault, limit: int, timeout_s: Optional[float] = None) -> SolveResult:
    """Run PODEM (with whatever guidance `gp` carries) and classify. A cube is
    accepted only if both its 0-fill and 1-fill detect under exact simulation."""
    gp.reset_counters()
    t0 = time.perf_counter()
    gp._deadline = None if timeout_s is None else t0 + timeout_s
    cube, reason, raw = {}, "", None
    # run's own counts when it returns (its last backtrack, the one that
    # exceeds the limit, makes no _assign); the hook counts after a timeout
    decisions = backtracks = None
    try:
        r = gp.run(fault, backtrack_limit=limit)
        raw, cube, decisions, backtracks = r.status, r.cube, r.decisions, r.backtracks
    except SearchTimeout:
        raw, reason = "timeout", "timeout"
    except RuntimeError as e:
        raw, reason = "error", f"error:{str(e)[:80]}"
    finally:
        gp._deadline = None
    t1 = time.perf_counter()
    vector, verify_ms, care = None, 0.0, None
    if raw == "detected":
        v0, v1 = to_vector(gp.g, cube, 0), to_vector(gp.g, cube, 1)
        ok = verify_vector(gp.g, fault, [v0, v1], order=gp.order)
        verify_ms = (time.perf_counter() - t1) * 1e3
        if ok == [1, 1]:
            status, reason, vector = DETECTED, "found", v0
            care = "".join("1" if gp.g.nodes[p].name in cube else "0" for p in pi_order(gp.g))
        else:
            status, reason = UNRESOLVED, "verify_failed"
    elif raw == "redundant":
        status, reason = PROVEN_UNTESTABLE, "exhausted"
    elif raw in ("aborted", "timeout"):
        status, reason = ABORTED, reason or "backtrack_limit"
    else:
        status = UNRESOLVED
    if decisions is None:
        decisions, backtracks = gp.n_decisions, gp.n_assign - gp.n_decisions
    return SolveResult(status, reason, vector, len(cube), decisions,
                       backtracks, gp.n_assign, gp.n_gate_evals,
                       gp.n_override, gp.n_deadzone, (t1 - t0) * 1e3, verify_ms, care)


# --------------------------------------------------------------------------
# pre-search: a few exact simulations before PODEM
# --------------------------------------------------------------------------


def presearch(g: CircuitGraph, fault: Fault, candidates: Sequence[Sequence[int]],
              order: Optional[Sequence[int]] = None) -> Dict:
    """Judge candidates in the given order with the exact simulator (one
    bit-parallel pass), stop at the first that detects. `calls` is what a
    sequential implementation would have simulated; `lanes` what was actually
    simulated in parallel."""
    t0 = time.perf_counter()
    det = verify_vector(g, fault, candidates, order=order) if candidates else []
    k = next((i for i, d in enumerate(det) if d), -1)
    return dict(detected=k >= 0, index=k, vector=list(candidates[k]) if k >= 0 else None,
                calls=(k + 1) if k >= 0 else len(det), lanes=len(det),
                shot_detected=bool(det and det[0]), sim_ms=(time.perf_counter() - t0) * 1e3)


def neural_candidates(probs: Sequence[float], relevant: Sequence[int], budget: int) -> List[List[int]]:
    """The model's vector (p >= 0.5), then single flips of it over the PIs
    that can affect detection, least confident first (refine.py's `relevant`
    order), at most `budget` flips."""
    from .refine import flip, flip_order
    vec = [int(p >= 0.5) for p in probs]
    pos = flip_order("relevant", list(probs), relevant)[:budget]
    return [vec] + [flip(vec, i) for i in pos]


def random_candidates(num_pis: int, m: int, seed: int) -> List[List[int]]:
    from .refine import random_stream
    return random_stream(num_pis, m, seed)


# --------------------------------------------------------------------------
# the neural guide: one forward pass per target fault, cached circuit data
# --------------------------------------------------------------------------


class NeuralGuide:
    """policy + per-circuit cache -> p[i] = P(PI i = 1), i in `pi_order`.

    Circuit level (once): `vector_data.circuit_tensors` (structural features,
    edges, PI mask; asserts the PI rows are in `pi_order`), moved to the
    device; for the topological encoder its level schedules are memoised.
    Fault level (every fault): the 5 fault columns from `IndicatorFaultEncoder`
    (the exact encoder `dataset.to_heterodata` uses; checked against it on the
    first fault of every circuit), one forward pass, sigmoid, validation."""

    def __init__(self, policy, device="cpu"):
        import torch
        self.torch = torch
        self.policy = policy.eval()
        self.device = torch.device(device)
        self.ct: Dict[str, object] = {}
        self.forward_passes = 0
        self._checked = set()
        enc = policy.encoder
        if hasattr(enc, "schedules"):
            orig, memo = enc.schedules, {}

            def cached(edge_index, n, _orig=orig, _memo=memo):
                from .dataset import DRIVE
                key = (edge_index[DRIVE].data_ptr(), n)
                if key not in _memo:
                    _memo[key] = _orig(edge_index, n)
                return _memo[key]
            enc.schedules = cached

    def add_circuit(self, g: CircuitGraph) -> float:
        """-> circuit-level prep ms (tensors + one warm-up forward)."""
        from .fault import IndicatorFaultEncoder
        from .vector_data import circuit_tensors
        t0 = time.perf_counter()
        ct = circuit_tensors(g)
        self.ct[g.name] = (ct, ct.to(self.device))
        self.fault_encoder = IndicatorFaultEncoder()
        with self.torch.no_grad():
            dev = self.ct[g.name][1]
            x = self.torch.cat([dev.x_struct, self.torch.zeros(
                dev.num_nodes, len(self.fault_encoder.feature_names), device=self.device)], 1)
            self._forward(dev, x)
        self._sync()
        return (time.perf_counter() - t0) * 1e3

    def _sync(self):
        if self.device.type == "cuda":
            self.torch.cuda.synchronize(self.device)

    def _forward(self, dev, x):
        rels = self.policy.relations
        return self.policy(x, dev.node_type, {r: dev.edge_index[r] for r in rels}, dev.is_pi)

    def probs(self, g: CircuitGraph, fault: Fault) -> Tuple[np.ndarray, Dict[str, float]]:
        torch = self.torch
        ct, dev = self.ct[g.name]
        t0 = time.perf_counter()
        fx = torch.from_numpy(self.fault_encoder(g, fault))
        if g.name not in self._checked:
            from .dataset import NODE, to_heterodata
            ref = to_heterodata(g, fault)[NODE].x[:, ct.x_struct.size(1):]
            if not torch.equal(ref, fx):
                raise AssertionError(f"{g.name}: fault columns differ from to_heterodata")
            self._checked.add(g.name)
        x = torch.cat([dev.x_struct, fx.to(self.device, torch.float32)], 1)
        self._sync()
        t1 = time.perf_counter()
        with torch.no_grad():
            logits = self._forward(dev, x)
            p = torch.sigmoid(logits.float()).cpu().numpy().astype(np.float64)
        self._sync()
        t2 = time.perf_counter()
        self.forward_passes += 1
        return validate_probs(p, ct.num_pis), dict(prep_ms=(t1 - t0) * 1e3, neural_ms=(t2 - t1) * 1e3)
