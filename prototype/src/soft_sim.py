"""A differentiable surrogate for "this vector detects this fault".

`simulate.detects` is exact but made of Boolean operations, so no gradient
flows through it. This module is a separate path that answers the same
question with probabilities.

Every node carries a distribution over the four joint states (good value,
faulty value) in {00, 01, 10, 11}, index = 2*good + faulty. This is the
probabilistic version of the D-calculus: state 01 or 10 means the fault is
visible at that node. A primary input has p = P(PI = 1) and its good and faulty
values are the same, so its state is 00 with probability 1-p and 11 with
probability p.

A gate output is computed exactly *if its input pairs are independent*: for a
two-input gate, P(out = o) = sum over (a, b) of P(a) P(b) [op(a, b) = o], done
on the joint (good, faulty) state so the good and faulty halves stay coupled.
That assumption is exact on fanout-free logic and an approximation under
reconvergent fanout (two inputs of one gate that share an ancestor are
correlated, and we ignore it). Wider gates are folded two inputs at a time.

A fault is injected exactly like `simulate`: on each poisoned edge the faulty
half of that pin is the stuck value, the good half is the driver's good value,
so P(good = v, faulty = stuck) = P(driver good = v). The site's own value is
untouched.

Activation (Stage 9): a_b = P(good value on the faulted net != stuck value), read
from the good half of the fault node's own state in the same pass (the fault is
injected on its out-edges, so the node itself is never poisoned). With every p in
{0, 1} it equals exact activation (`simulate`'s good value differs from the stuck
value). `detect_and_activation` returns (s, a) from one simulation.

Detection surrogate: per PO, d_o = P(good != faulty) = P(01) + P(10). The
fault-level score is s = 1 - prod_o (1 - d_o), which treats POs as independent
(also returned: max_o d_o). With every p in {0, 1} nothing is random, every
distribution is a one-hot state, and s equals exact detection (1.0 or 0.0).
For fractional p it is a smooth estimate of the detection probability, not an
exact one.

`SoftCircuit(g)` precompiles the circuit once (levels, gates grouped by level
and type, edge index tensors) and then evaluates a batch of faults on the same
circuit at once. Nothing here touches `simulate.detects`.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Sequence, Tuple

import torch
from torch import Tensor

from .fault import Fault, faulted_edges
from .graph_builder import CircuitGraph
from .podem import pi_order

EPS = 1e-6

# joint state index = 2*good + faulty
_GF = [(0, 0), (0, 1), (1, 0), (1, 1)]

# gate type -> (base fold op, invert output)
_FOLD = {
    "AND": ("AND", False), "NAND": ("AND", True),
    "OR": ("OR", False), "NOR": ("OR", True),
    "XOR": ("XOR", False), "XNOR": ("XOR", True),
}
_UNARY = {"BUF": False, "PO": False, "NOT": True}
_CONST = {"CONST0": 0, "CONST1": 1}
_BIN = {"AND": lambda a, b: a & b, "OR": lambda a, b: a | b, "XOR": lambda a, b: a ^ b}


class UnsupportedGate(ValueError):
    pass


def _table(op: str) -> Tensor:
    """T[a, b, o] = 1 when joint state a combined with b gives joint state o."""
    f = _BIN[op]
    t = torch.zeros(4, 4, 4)
    for a, (ag, af) in enumerate(_GF):
        for b, (bg, bf) in enumerate(_GF):
            t[a, b, 2 * f(ag, bg) + f(af, bf)] = 1.0
    return t


_TABLES = {op: _table(op) for op in _BIN}
_NOT_PERM = [3, 2, 1, 0]


class SoftCircuit:
    """A circuit compiled for batched probabilistic (good, faulty) simulation."""

    def __init__(self, g: CircuitGraph):
        self.g = g
        self.pi_ids: List[int] = pi_order(g)
        self.po_ids: List[int] = list(g.pos)
        self.num_nodes = len(g.nodes)
        self.num_edges = len(g.edges)

        level: Dict[int, int] = {}
        for nid in g.topo_order():
            ins = g.fanin[nid]
            level[nid] = 0 if not ins else 1 + max(level[g.edges[e].src] for e in ins)
        by_level: Dict[int, Dict[tuple, List[int]]] = defaultdict(lambda: defaultdict(list))
        self.const_ids: Dict[int, List[int]] = {0: [], 1: []}
        for n in g.nodes:
            if n.kind == "PI":
                continue
            gt = n.gate_type
            if gt in _CONST:
                self.const_ids[_CONST[gt]].append(n.id)
                continue
            if gt not in _FOLD and gt not in _UNARY:
                raise UnsupportedGate(f"soft_sim has no rule for gate type {gt!r}")
            ins = g.fanin[n.id]
            if gt in _UNARY and len(ins) != 1:
                raise UnsupportedGate(f"{gt} node {n.name} has {len(ins)} inputs")
            if gt in _FOLD and len(ins) < 1:
                raise UnsupportedGate(f"{gt} node {n.name} has no inputs")
            by_level[level[n.id]][(gt, len(ins))].append(n.id)

        # steps: (gate_type, k, out_ids, [src ids per pin], [edge ids per pin])
        self.steps: List[Tuple[str, int, Tensor, List[Tensor], List[Tensor]]] = []
        for lv in sorted(by_level):
            for (gt, k), ids in sorted(by_level[lv].items()):
                srcs = [[] for _ in range(k)]
                eids = [[] for _ in range(k)]
                for nid in ids:
                    fi = sorted(g.fanin[nid], key=lambda e: g.edges[e].dst_port)
                    for j, e in enumerate(fi):
                        srcs[j].append(g.edges[e].src)
                        eids[j].append(e)
                self.steps.append((
                    gt, k, torch.tensor(ids),
                    [torch.tensor(s) for s in srcs], [torch.tensor(e) for e in eids]))
        self.depth = len(by_level)
        self._pi_t = torch.tensor(self.pi_ids)
        self._po_t = torch.tensor(self.po_ids)
        self._edge_cache: Dict[Fault, List[int]] = {}
        self._dev_steps: Dict[str, list] = {}

    def _steps_on(self, dev):
        """The compiled steps with their index tensors on `dev`, copied once per device."""
        key = str(dev)
        if key not in self._dev_steps:
            self._dev_steps[key] = [(gt, k, ids.to(dev), [x.to(dev) for x in srcs],
                                     [x.to(dev) for x in eids])
                                    for gt, k, ids, srcs, eids in self.steps]
        return self._dev_steps[key]

    # -- fault batch -> poison masks -----------------------------------------
    def _poison(self, faults: Sequence[Fault], device) -> Tuple[Tensor, Tensor]:
        mask = torch.zeros(len(faults), self.num_edges, dtype=torch.bool)
        for b, f in enumerate(faults):
            if f not in self._edge_cache:
                self._edge_cache[f] = sorted(faulted_edges(self.g, f))
            es = self._edge_cache[f]
            if es:
                mask[b, es] = True
        stuck = torch.tensor([int(f.stuck_at) for f in faults])
        return mask.to(device), stuck.to(device)

    # -- core ----------------------------------------------------------------
    def po_diff(self, p: Tensor, faults: Sequence[Fault]) -> Tensor:
        """d[b, o] = P(good != faulty) at PO o for fault b under PI probs p[b]."""
        return self._run(p, self._poison(faults, p.device))

    def fault_free_diff(self, p: Tensor) -> Tensor:
        """d with no fault injected (must be exactly 0 at every PO)."""
        return self._run(p, None)

    def _run(self, p: Tensor, poison, sites=None):
        if p.dim() != 2 or p.size(1) != len(self.pi_ids):
            raise ValueError(f"p must be [B, {len(self.pi_ids)}], got {tuple(p.shape)}")
        B = p.size(0)
        p = p.clamp(0.0, 1.0)
        dt, dev = p.dtype, p.device
        S = torch.zeros(B, self.num_nodes, 4, dtype=dt, device=dev)
        zero = torch.zeros_like(p)
        S[:, self._pi_t.to(dev)] = torch.stack([1 - p, zero, zero, p], dim=-1)
        for v, ids in self.const_ids.items():
            if ids:
                S[:, torch.tensor(ids, device=dev), 3 * v] = 1.0
        mask = stuck = None
        if poison is not None:
            mask, stuck = poison
        tables = {k: t.to(device=dev, dtype=dt) for k, t in _TABLES.items()}
        perm = torch.tensor(_NOT_PERM, device=dev)

        for gt, k, ids, srcs, eids in self._steps_on(dev):
            pins = []
            for j in range(k):
                x = S[:, srcs[j]]                              # [B, G, 4]
                if mask is not None:
                    m = mask[:, eids[j]]                       # [B, G]
                    if bool(m.any()):
                        pg0 = x[..., 0] + x[..., 1]
                        pg1 = x[..., 2] + x[..., 3]
                        z = torch.zeros_like(pg0)
                        s1 = (stuck == 1).view(B, 1, 1)
                        forced = torch.where(
                            s1, torch.stack([z, pg0, z, pg1], -1),
                            torch.stack([pg0, z, pg1, z], -1))
                        x = torch.where(m.unsqueeze(-1), forced, x)
                pins.append(x)
            if gt in _UNARY:
                out = pins[0][..., perm] if _UNARY[gt] else pins[0]
            else:
                op, inv = _FOLD[gt]
                T = tables[op]
                out = pins[0]
                for x in pins[1:]:
                    out = torch.einsum("bga,bgc,aco->bgo", out, x, T)
                if inv:
                    out = out[..., perm]
            S[:, ids] = out.clamp(0.0, 1.0)
        po = S[:, self._po_t.to(dev)]                          # [B, O, 4]
        d = (po[..., 1] + po[..., 2]).clamp(0.0, 1.0)
        if sites is None:
            return d
        node_ids, site_stuck = sites                           # [B], [B]
        st = S[torch.arange(B, device=dev), node_ids]          # [B, 4] the fault node's state
        good0, good1 = st[:, 0] + st[:, 1], st[:, 2] + st[:, 3]
        return d, torch.where(site_stuck == 1, good0, good1).clamp(0.0, 1.0)

    # -- public --------------------------------------------------------------
    def detect_parts(self, p: Tensor, faults: Sequence[Fault]) -> Tuple[Tensor, Tensor, Tensor]:
        """(s, dmax, d): independence-across-POs score, max over POs, per-PO d."""
        if len(faults) != p.size(0):
            raise ValueError("need one fault per row of p")
        d = self.po_diff(p, faults)
        s = 1.0 - torch.prod(1.0 - d, dim=1)
        return s.clamp(0.0, 1.0), d.max(dim=1).values, d

    def detect_and_activation(self, p: Tensor, faults: Sequence[Fault]) -> Tuple[Tensor, Tensor]:
        """(s, a) from one pass: s as `detect_prob`, a[b] = P(good value on fault b's net
        != its stuck value)."""
        if len(faults) != p.size(0):
            raise ValueError("need one fault per row of p")
        poison = self._poison(faults, p.device)
        nodes = torch.tensor([f.node for f in faults], device=p.device)
        d, a = self._run(p, poison, sites=(nodes, poison[1]))
        s = 1.0 - torch.prod(1.0 - d, dim=1)
        return s.clamp(0.0, 1.0), a

    def detect_prob(self, p: Tensor, faults: Sequence[Fault]) -> Tensor:
        """s[b] = 1 - prod_o (1 - d_o) for fault b under PI probabilities p[b]."""
        return self.detect_parts(p, faults)[0]


def soft_loss(s: Tensor, eps: float = EPS) -> Tensor:
    """-log(s + eps), per fault."""
    return -torch.log(s + eps)
