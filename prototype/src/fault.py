"""Stuck-at faults, fault cones, and the seam where fault information enters
the node features.

A stuck-at fault lives on a *wire*, not on a gate. That distinction is not
pedantry: net G11 in c17 fans out to two gates, and G11 stuck-at-1 at the stem
is a different fault from the G11 branch into G16 stuck-at-1. Classical ATPG
fault lists count both. So a `Fault` names a driver node plus, optionally, the
one successor whose branch is affected.

Counting sites this way gives 34 stuck-at faults on the canonical 6-NAND c17,
which is the number the ISCAS-85 literature reports.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Dict, List, Optional, Sequence, Set, Tuple, Union

import numpy as np

from .graph_builder import PO, CircuitGraph


class StuckAt(IntEnum):
    SA0 = 0
    SA1 = 1

    def __str__(self) -> str:      # pragma: no cover - cosmetic
        return self.name

    @classmethod
    def parse(cls, value: Union["StuckAt", str, int]) -> "StuckAt":
        """Accept StuckAt.SA0, "SA0", "sa0", "0" or 0."""
        if isinstance(value, StuckAt):
            return value
        if isinstance(value, str):
            key = value.strip().upper()
            if key in cls.__members__:
                return cls[key]
            if key in ("0", "1"):
                return cls(int(key))
        elif isinstance(value, int) and value in (0, 1):
            return cls(value)
        raise ValueError(f"fault type must be SA0 or SA1, got {value!r}")


@dataclass(frozen=True)
class Fault:
    """A single stuck-at fault.

    node       the node whose output net carries the fault
    stuck_at   SA0 or SA1
    branch_to  None for a stem fault (the whole net is faulty); otherwise the
               successor node whose incoming branch alone is faulty
    """

    node: int
    stuck_at: StuckAt
    branch_to: Optional[int] = None

    @classmethod
    def on(cls, g: CircuitGraph, target_node, fault_type,
           branch_to=None) -> "Fault":
        """Build and validate a fault by name or id.

            Fault.on(g, target_node="G16", fault_type="SA0")
            Fault.on(g, "G11", "SA1", branch_to="G16")     # one branch only

        Names resolve through `CircuitGraph.id_of`, so a gate can be named by
        the net it drives (`G16`) or by its Yosys instance name.
        """
        def nid(ref):
            return int(ref) if isinstance(ref, (int, np.integer)) else g.id_of(ref)

        return cls(nid(target_node), StuckAt.parse(fault_type),
                   None if branch_to is None else nid(branch_to)).validate(g)

    # The names the Stage 02 spec uses, as read-only aliases.
    @property
    def target_node(self) -> int:
        return self.node

    @property
    def fault_type(self) -> StuckAt:
        return self.stuck_at

    @property
    def is_branch(self) -> bool:
        return self.branch_to is not None

    def validate(self, g: CircuitGraph) -> "Fault":
        if not 0 <= self.node < g.num_nodes:
            raise ValueError(f"fault node {self.node} out of range")
        if g.nodes[self.node].kind == PO:
            raise ValueError(
                f"node {g.nodes[self.node].name!r} is a primary output and drives "
                "no net; fault the branch into it instead "
                f"(branch_to={self.node} from its driver)"
            )
        if self.branch_to is not None:
            if self.branch_to not in g.successors(self.node):
                raise ValueError(
                    f"{g.nodes[self.node].name!r} does not drive "
                    f"{g.nodes[self.branch_to].name!r}, so that branch does not exist"
                )
        return self

    def site_name(self, g: CircuitGraph) -> str:
        base = g.nodes[self.node].name
        if self.branch_to is None:
            return base
        return f"{base}->{g.nodes[self.branch_to].name}"

    def describe(self, g: CircuitGraph) -> str:
        kind = "branch" if self.is_branch else "stem"
        return f"{self.site_name(g)} {self.stuck_at.name} ({kind})"


def enumerate_faults(
    g: CircuitGraph, include_branches: bool = True
) -> List[Fault]:
    """The uncollapsed stuck-at fault list.

    One site per driven net, plus one site per fanout branch when the net has
    more than one destination (for fanout of one, stem and branch are the same
    wire, so it is counted once). Two faults per site.
    """
    faults: List[Fault] = []
    for n in g.nodes:
        if n.kind == PO:
            continue                      # no output net of its own
        sites: List[Optional[int]] = [None]
        succs = g.successors(n.id)
        if include_branches and len(succs) > 1:
            sites += sorted(set(succs))
        for branch in sites:
            for sa in (StuckAt.SA0, StuckAt.SA1):
                faults.append(Fault(n.id, sa, branch))
    return faults


# --------------------------------------------------------------------------
# Fault cones
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class FaultCone:
    """FI(s) and FO(s) for a fault site s.

    fanin   everything that can influence the site: needed to *excite* the
            fault, because excitation is a backward justification problem.
    fanout  everything the site can influence: needed to *propagate* the
            error to an observable output.

    Their union is the only part of the circuit that matters for this fault.
    Everything else is irrelevant by construction, which is why the truncation
    is exact rather than a learned approximation.
    """

    fault: Fault
    fanin: frozenset
    fanout: frozenset

    @property
    def union(self) -> frozenset:
        return self.fanin | self.fanout

    @property
    def sizes(self) -> Dict[str, int]:
        return {
            "fanin": len(self.fanin),
            "fanout": len(self.fanout),
            "union": len(self.union),
        }

    def observable_outputs(self, g: CircuitGraph) -> List[int]:
        """Primary outputs reachable from the site. Empty means the fault can
        never be seen, so it is structurally redundant."""
        return sorted(set(self.fanout) & set(g.pos))

    def mask(self, g: CircuitGraph) -> np.ndarray:
        m = np.zeros(g.num_nodes, dtype=bool)
        m[list(self.union)] = True
        return m


def fault_cone(g: CircuitGraph, fault: Fault) -> FaultCone:
    """Fan-in and fan-out cones of a fault site."""
    fault.validate(g)
    fanin = g.fanin_cone(fault.node, inclusive=True)
    if fault.branch_to is None:
        fanout = g.fanout_cone(fault.node, inclusive=True)
    else:
        # The faulty wire sits between the driver and one successor, so the
        # error starts at that successor. The driver stays in FI, not FO.
        fanout = g.fanout_cone(fault.branch_to, inclusive=True)
    return FaultCone(fault, frozenset(fanin), frozenset(fanout))


# --------------------------------------------------------------------------
# Fault conditioning of node features
# --------------------------------------------------------------------------
#
# The encoder is a swappable object, not a hard-coded column layout. The
# indicator encoding below is deliberately the dumbest thing that is correct:
# a one-hot of "this is the site" plus the fault polarity plus cone membership.
# Richer schemes (learned fault embeddings, distance-to-site, D-frontier hints,
# SCOAP-weighted cone masks) plug in by implementing the same two members.


class FaultEncoder:
    """Interface: `feature_names`, and `__call__(graph, fault) -> (N, D)`."""

    feature_names: Tuple[str, ...] = ()

    def __call__(self, g: CircuitGraph, fault: Optional[Fault]) -> np.ndarray:
        raise NotImplementedError


class IndicatorFaultEncoder(FaultEncoder):
    """Mark the site, its polarity, and cone membership.

    A stem fault and a branch fault at the same driver share every site column:
    same node, same polarity. They separate in two places. The fan-out cone
    columns differ, because a branch fault starts propagating one gate further
    downstream. And the faulty wire itself is marked on the *edges*, in
    `dataset.py`, which is where a wire-level property belongs: a stem fault
    poisons every branch of the net, a branch fault poisons exactly one.

    With `include_cones=False` the two become indistinguishable at node level
    and only the edge marking tells them apart.
    """

    def __init__(self, include_cones: bool = True):
        self.include_cones = include_cones
        names = ["fault_present", "fault_sa0", "fault_sa1"]
        if include_cones:
            names += ["in_fanin_cone", "in_fanout_cone"]
        self.feature_names = tuple(names)

    def __call__(self, g: CircuitGraph, fault: Optional[Fault]) -> np.ndarray:
        x = np.zeros((g.num_nodes, len(self.feature_names)), dtype=np.float32)
        if fault is None:
            return x
        fault.validate(g)
        x[fault.node, 0] = 1.0
        x[fault.node, 1 + int(fault.stuck_at)] = 1.0
        if self.include_cones:
            cone = fault_cone(g, fault)
            x[list(cone.fanin), 3] = 1.0
            x[list(cone.fanout), 4] = 1.0
        return x


def faulted_edges(g: CircuitGraph, fault: Optional[Fault]) -> Set[int]:
    """Edge ids carrying the faulty wire.

    A stem fault poisons every branch of the net; a branch fault poisons one.
    """
    if fault is None:
        return set()
    fault.validate(g)
    out = g.fanout[fault.node]
    if fault.branch_to is None:
        return set(out)
    return {e for e in out if g.edges[e].dst == fault.branch_to}
