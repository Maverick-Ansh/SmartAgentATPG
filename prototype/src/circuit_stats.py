"""Stage 6: structural statistics of circuits and faults (audit, failure analysis).

Depth is measured in DRIVE levels on the Stage 2 graph (PO nodes included,
so a gate feeding a PO is one level below it):

    flevel(v)  longest path from a node with no fan-in (PI / constant) to v
    blevel(v)  longest path from v to a node with no fan-out (PO / dangling)
    depth      max flevel over the graph

For a fault on wire w (stem: the driver's output net; branch: the edge into
`branch_to`), with s the node whose value is faulted:

    site_level        flevel(s): how deep the activation condition sits
    cone_depth        flevel(s) + longest path from the faulted wire to a PO
    po_hops           fewest DRIVE edges from the faulted wire to any PO
    fanin_cone        |FI(s)|, fanout_cone |FO|, cone = |FI u FO|
"""

from __future__ import annotations

from collections import Counter, deque
from typing import Dict, List, Sequence

import numpy as np

from .fault import Fault, fault_cone
from .graph_builder import GATE, CircuitGraph


def levels(g: CircuitGraph):
    order = g.topo_order()
    f = {v: 0 for v in order}
    for v in order:
        for u in g.predecessors(v):
            f[v] = max(f[v], f[u] + 1)
    b = {v: 0 for v in order}
    for v in reversed(order):
        for w in g.successors(v):
            b[v] = max(b[v], b[w] + 1)
    return f, b


def po_hops(g: CircuitGraph, start: int) -> int:
    """Fewest DRIVE edges from `start` to a PO (start itself counts 0)."""
    pos = set(g.pos)
    dist, q = {start: 0}, deque([start])
    while q:
        v = q.popleft()
        if v in pos:
            return dist[v]
        for w in g.successors(v):
            if w not in dist:
                dist[w] = dist[v] + 1
                q.append(w)
    return -1                                  # unobservable (dangling)


def dist_summary(xs: Sequence[float]) -> Dict:
    a = np.asarray(xs, dtype=float)
    if not a.size:
        return dict(n=0)
    return dict(n=int(a.size), mean=float(a.mean()), median=float(np.median(a)),
                p90=float(np.percentile(a, 90)), max=float(a.max()))


def circuit_summary(g: CircuitGraph) -> Dict:
    f, b = levels(g)
    gates = [n.id for n in g.nodes if n.kind == GATE]
    types = Counter(g.nodes[v].gate_type for v in gates)
    return dict(nodes=g.num_nodes, gates=len(gates), edges=g.num_edges, pis=len(g.pis),
                pos=len(g.pos), depth=max(f.values()) if f else 0,
                gate_types=dict(sorted(types.items())),
                xor_share=sum(c for t, c in types.items() if "XOR" in t.upper() or "XNOR" in t.upper())
                / max(1, len(gates)),
                fanin=dist_summary([g.fanin_count(v) for v in gates]),
                fanout=dist_summary([g.fanout_count(v) for v in range(g.num_nodes)
                                     if g.fanout_count(v) > 0]),
                fanout_stems=sum(1 for v in range(g.num_nodes) if g.fanout_count(v) > 1))


def fault_features(g: CircuitGraph, f: Fault, flev: Dict[int, int], blev: Dict[int, int]) -> Dict:
    s = f.node
    head = f.branch_to if f.branch_to is not None else s
    down = blev[head] + (1 if f.branch_to is not None else 0)
    cone = fault_cone(g, f)
    return dict(site_level=flev[s], cone_depth=flev[s] + down,
                po_hops=po_hops(g, head) + (1 if f.branch_to is not None else 0),
                fanin_cone=len(cone.fanin), fanout_cone=len(cone.fanout),
                cone=len(cone.fanin | cone.fanout), stuck_at=int(f.stuck_at),
                branch=f.branch_to is not None, site_type=g.nodes[s].gate_type,
                site_kind=g.nodes[s].kind)


def all_fault_features(g: CircuitGraph, faults: Sequence[Fault]) -> List[Dict]:
    flev, blev = levels(g)
    return [fault_features(g, f, flev, blev) for f in faults]
