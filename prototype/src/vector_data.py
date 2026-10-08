"""Stage 4 data: examples, splits, batching, and detection-first evaluation.

AN EXAMPLE
==========
    circuit     which CircuitGraph
    fault       the Stage 2 `Fault` (site, polarity, stem or branch)
    PI order    `podem.pi_order(g)`: ascending node id, the HeteroData row order
    target      PODEM's test cube with don't-cares filled with 0, one bit per PI
    care        which bits PODEM actually assigned (the rest are don't-cares)

The node features are taken from `dataset.to_heterodata(g, fault)` itself, the
Stage 2 path, for every example. What is stored is only the part that changes
with the fault (the five fault columns, as bools); the structural columns and
the edges are stored once per circuit and the builder asserts, example by
example, that they are what Stage 2 produced.

Every target is re-simulated with `simulate.detects` (the Stage 2 two-valued
simulator) under BOTH the 0-fill and the 1-fill before it is accepted. A
target that fails raises; nothing is dropped silently. Faults PODEM proves
redundant or gives up on (aborted) carry no target and are counted, not used.

DETECTION IS THE METRIC
=======================
A fault has many detecting vectors; PODEM gives one cube. So the model is
scored by simulation: a generated vector counts when `simulate.detects` says
the faulty circuit differs from the good one at some primary output. Matching
PODEM's vector exactly is reported, but only as a diagnostic.
"""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import Tensor

from .dataset import DRIVE, JUSTIFY, NODE, to_heterodata
from .fault import Fault, enumerate_faults
from .graph_builder import CircuitGraph
from .podem import Podem, pi_order, to_pattern, to_vector
from .simulate import detects, simulate, simulate_words
from .vector_policy import NO_GRAPH

FaultKey = Tuple[str, int, int, int]          # (circuit, node, stuck_at, branch_to or -1)


def fault_key(circuit: str, f: Fault) -> FaultKey:
    return (circuit, f.node, int(f.stuck_at), -1 if f.branch_to is None else f.branch_to)


@dataclass
class CircuitTensors:
    """Everything about a circuit that does not depend on the fault."""
    name: str
    graph: CircuitGraph
    x_struct: Tensor                 # [N, S] structural node features
    node_type: Tensor                # [N]
    edge_index: Dict[str, Tensor]    # drive, justify, none (empty)
    is_pi: Tensor                    # [N] bool
    pi_names: List[str]              # PI order: ascending node id

    @property
    def num_nodes(self) -> int:
        return self.x_struct.size(0)

    @property
    def num_pis(self) -> int:
        return len(self.pi_names)

    def to(self, device) -> "CircuitTensors":
        return CircuitTensors(self.name, self.graph, self.x_struct.to(device),
                              self.node_type.to(device),
                              {r: e.to(device) for r, e in self.edge_index.items()},
                              self.is_pi.to(device), self.pi_names)


@dataclass
class Example:
    circuit: str
    fault: Fault
    fault_x: Tensor                  # [N, F] bool: the fault columns of Stage 2's x
    status: str                      # detected | redundant | aborted (PODEM)
    cube: Dict[str, int] = field(default_factory=dict)
    target: Optional[Tensor] = None  # [P] long, 0-filled PODEM vector
    care: Optional[Tensor] = None    # [P] bool

    @property
    def key(self) -> FaultKey:
        return (self.circuit, self.fault.node, int(self.fault.stuck_at),
                -1 if self.fault.branch_to is None else self.fault.branch_to)

    @property
    def site(self) -> Tuple[str, int, int]:
        """The wire: both polarities of one site always share a split."""
        return self.key[0], self.key[1], self.key[3]


def circuit_tensors(g: CircuitGraph) -> CircuitTensors:
    data = to_heterodata(g, None)
    s = data.num_structural_features
    store = data[NODE]
    names = list(store.name)
    is_pi = store.is_pi.clone()
    pi_names = [names[i] for i in torch.nonzero(is_pi).flatten().tolist()]
    if pi_names != [g.nodes[p].name for p in pi_order(g)]:
        raise AssertionError(f"{g.name}: HeteroData PI rows are not in pi_order")
    ei = data[NODE, DRIVE, NODE].edge_index
    return CircuitTensors(
        g.name, g, store.x[:, :s].clone(), store.node_type.clone(),
        {DRIVE: ei.clone(), JUSTIFY: data[NODE, JUSTIFY, NODE].edge_index.clone(),
         NO_GRAPH: ei[:, :0].clone()},
        is_pi, pi_names)


def build_examples(ct: CircuitTensors, faults: Sequence[Fault],
                   backtrack_limit: int = 2000) -> List[Example]:
    """Run the PODEM teacher on each fault and validate every target."""
    g = ct.graph
    podem = Podem(g)
    s = ct.x_struct.size(1)
    out: List[Example] = []
    for f in faults:
        data = to_heterodata(g, f)
        x = data[NODE].x
        if not torch.equal(x[:, :s], ct.x_struct):
            raise AssertionError(f"{g.name} {f.describe(g)}: structural features changed")
        if not torch.equal(data[NODE, DRIVE, NODE].edge_index, ct.edge_index[DRIVE]):
            raise AssertionError(f"{g.name}: edge_index depends on the fault")
        fx = x[:, s:]
        if not torch.all((fx == 0) | (fx == 1)):
            raise AssertionError("fault columns are not binary")
        r = podem.run(f, backtrack_limit=backtrack_limit)
        ex = Example(g.name, f, fx.bool(), r.status, r.cube)
        if r.detected:
            for fill in (0, 1):
                if not detects(g, f, to_pattern(g, to_vector(g, r.cube, fill))):
                    raise AssertionError(
                        f"PODEM target for {g.name} {f.describe(g)} does not detect "
                        f"the fault with fill={fill}: {r.cube}")
            ex.target = torch.tensor(to_vector(g, r.cube, 0), dtype=torch.long)
            ex.care = torch.tensor([n in r.cube for n in ct.pi_names], dtype=torch.bool)
        out.append(ex)
    return out


def split_by_site(examples: Sequence[Example], fractions=(0.8, 0.1, 0.1),
                  seed: int = 0) -> Tuple[List[Example], ...]:
    """Fault-level split inside each circuit, by fault SITE: SA0 and SA1 of one
    wire land in the same split, so a test fault's wire was never trained on."""
    rng = random.Random(seed)
    by_circuit: Dict[str, List[Tuple[str, int, int]]] = {}
    for ex in examples:
        sites = by_circuit.setdefault(ex.circuit, [])
        if ex.site not in sites:
            sites.append(ex.site)
    which: Dict[Tuple[str, int, int], int] = {}
    for c, sites in by_circuit.items():
        sites = sorted(sites)
        rng.shuffle(sites)
        n = len(sites)
        cut1 = int(round(fractions[0] * n))
        cut2 = cut1 + int(round(fractions[1] * n))
        for i, st in enumerate(sites):
            which[st] = 0 if i < cut1 else (1 if i < cut2 else 2)
    parts: Tuple[List[Example], ...] = ([], [], [])
    for ex in examples:
        parts[which[ex.site]].append(ex)
    return parts


def collate(items: Sequence[Example], circuits: Dict[str, CircuitTensors],
            relations: Sequence[str], device="cpu") -> Dict[str, Tensor]:
    """Concatenate examples into one disjoint graph, PyG style (node offsets)."""
    xs, ts, pis, pig, tgt, care = [], [], [], [], [], []
    eis: Dict[str, List[Tensor]] = {r: [] for r in relations}
    off = 0
    for gi, ex in enumerate(items):
        ct = circuits[ex.circuit]
        xs.append(torch.cat([ct.x_struct, ex.fault_x.to(ct.x_struct.device, torch.float32)], 1))
        ts.append(ct.node_type)
        pis.append(ct.is_pi)
        pig.append(torch.full((ct.num_pis,), gi, dtype=torch.long, device=ct.is_pi.device))
        for r in relations:
            eis[r].append(ct.edge_index[r] + off)
        if ex.target is not None:
            tgt.append(ex.target.to(ct.is_pi.device))
            care.append(ex.care.to(ct.is_pi.device))
        off += ct.num_nodes
    batch = dict(
        x=torch.cat(xs).to(device), node_type=torch.cat(ts).to(device),
        edge_index={r: torch.cat(e, 1).to(device) for r, e in eis.items()},
        is_pi=torch.cat(pis).to(device), pi_graph=torch.cat(pig).to(device),
        num_graphs=len(items))
    if len(tgt) == len(items):
        batch["target"] = torch.cat(tgt).to(device)
        batch["care"] = torch.cat(care).to(device)
    return batch


# --------------------------------------------------------------------------
# Detection-first evaluation, with the Stage 2 simulator
# --------------------------------------------------------------------------


def detected_by(ct: CircuitTensors, f: Fault, vector: Sequence[int]) -> bool:
    return detects(ct.graph, f, to_pattern(ct.graph, vector))


def random_detect_prob(g: CircuitGraph, faults: Sequence[Fault], width: int = 1024,
                       seed: int = 0) -> np.ndarray:
    """Per fault, the fraction of `width` uniform random vectors that detect it
    (bit-parallel `simulate_words`): the detection rate of guessing."""
    rng = random.Random(seed)
    words = {g.nodes[p].name: rng.getrandbits(width) for p in g.pis}
    order = g.topo_order()
    good = simulate_words(g, words, width, order=order)
    out = np.zeros(len(faults))
    for i, f in enumerate(faults):
        bad = simulate_words(g, words, width, fault=f, order=order)
        diff = 0
        for o in g.pos:
            diff |= good[o] ^ bad[o]
        out[i] = bin(diff).count("1") / width
    return out


def pi_hops_from(g: CircuitGraph, site: int) -> Dict[int, int]:
    """Undirected hop distance (DRIVE u JUSTIFY) from the fault site to each node:
    a node's K-step embedding can depend on the site only if this is <= K."""
    dist, q = {site: 0}, deque([site])
    while q:
        n = q.popleft()
        for m in g.successors(n) + g.predecessors(n):
            if m not in dist:
                dist[m] = dist[n] + 1
                q.append(m)
    return dist


FAILURE_SYMPTOMS = ("1 does not excite the fault", "2 excites but does not propagate")
FAILURE_CAUSES = ("3 wrong PI assignment", "4 multiple-valid-vector ambiguity",
                  "5 encoder limitation (care PI beyond K hops of the site)", "6 other")


def classify_failure(ct: CircuitTensors, ex: Example, vector: Sequence[int],
                     probs: Sequence[float], k: int = 32, unsure: float = 0.2) -> Dict:
    """Two axes for a vector that failed to detect.

    Symptom (exact, by simulation): the good value at the site equals the stuck
    value (1, not excited), or it does not (2, excited but blocked).

    Cause (a heuristic, against PODEM's cube, in this priority):
      5  some wrongly set care bit sits on a PI more than K hops from the
         site: that PI's embedding provably cannot depend on the fault bits
      4  most wrongly set care bits were near-coin-flips (|p - 0.5| < unsure):
         the model is torn between alternatives
      3  otherwise the model confidently set some care bits wrong
      6  no care bit is wrong (cannot happen: matching the cube detects)
    """
    g, f = ct.graph, ex.fault
    vals = simulate(g, to_pattern(g, vector))
    excited = vals[f.node] != int(f.stuck_at)
    symptom = FAILURE_SYMPTOMS[1] if excited else FAILURE_SYMPTOMS[0]
    order = pi_order(g)
    wrong = [i for i in range(len(order))
             if ex.care is not None and bool(ex.care[i]) and int(vector[i]) != int(ex.target[i])]
    hops = pi_hops_from(g, f.node)
    far = [i for i in wrong if hops.get(order[i], 10 ** 9) > k]
    unsure_wrong = [i for i in wrong if abs(float(probs[i]) - 0.5) < unsure]
    if far:
        cause = FAILURE_CAUSES[2]
    elif wrong and len(unsure_wrong) * 2 > len(wrong):
        cause = FAILURE_CAUSES[1]
    elif wrong:
        cause = FAILURE_CAUSES[0]
    else:
        cause = FAILURE_CAUSES[3]
    return dict(symptom=symptom, cause=cause, wrong_care_bits=len(wrong),
                care_bits=int(ex.care.sum()) if ex.care is not None else 0,
                far_wrong=len(far), unsure_wrong=len(unsure_wrong),
                max_care_hops=max((hops.get(order[i], 10 ** 9) for i in range(len(order))
                                   if ex.care is not None and bool(ex.care[i])), default=0))


def permute_nodes(x: Tensor, node_type: Tensor, edge_index: Dict[str, Tensor],
                  is_pi: Tensor, perm: Tensor):
    """Relabel nodes: new node i is old node perm[i]. Returns the permuted
    tensors and `old_of_new_pi`, the old node id behind each new PI row."""
    inv = torch.empty_like(perm)
    inv[perm] = torch.arange(perm.numel(), device=perm.device)
    ei = {r: inv[e] for r, e in edge_index.items()}
    new_is_pi = is_pi[perm]
    old_of_new_pi = perm[new_is_pi]
    return x[perm], node_type[perm], ei, new_is_pi, old_of_new_pi
