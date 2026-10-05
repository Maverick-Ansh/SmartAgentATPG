"""CircuitGraph + Fault -> PyTorch Geometric HeteroData.

WHICH HETEROGENEITY DO WE ACTUALLY WANT?
========================================
PyG lets a graph be heterogeneous in two independent ways: many node types, and
many relation types. The paper needs one of them and only one.

Option A, "typed": one node type per gate type. `data["NAND"].x`, and relations
like `("INPUT", "drive", "NAND")`.

Option B, "unified" (the default here): a single node type carrying the gate
type as a feature, with the heterogeneity entirely in the relations,
`("node", "drive", "node")` and `("node", "justify", "node")`.

Option B wins for this prototype, for four reasons.

1. It is what the architecture equation asks for. The attention logit is
   LeakyReLU(a_r^T [W_r h_i || W_r h_j || phi(t_i, t_j)]). The projection W_r
   and the attention vector a_r are indexed by the *relation* r. Gate type
   enters through phi(t_i, t_j), a learned embedding of the type pair, which is
   a feature of the message, not a separate parameter block. Option B is a
   literal transcription of that. Option A silently gives every (src type,
   relation, dst type) triple its own weights, which is a different and much
   larger model than the one the paper specifies.

2. Parameter count and sample efficiency. With T gate types and 2 relations,
   option A creates up to 2*T^2 weight blocks. On c17 under the techmap flow
   there are 4 distinct types and 9 populated triples; on a real library with
   40 cell types it is thousands, most of them seen a handful of times. Worse,
   attention normalises over a neighbourhood *within one relation triple*, so a
   node whose only AND-typed predecessor is a lone neighbour gets a softmax
   over a set of size one, which is a constant 1.0 and carries no information.

3. Generalisation across libraries. The whole point of the encoder is to move
   from c17 to c7552 to an industrial netlist. A new cell type under option B
   widens a one-hot; under option A it changes the model's architecture and
   invalidates the checkpoint.

4. The agents need a flat node index. The adversary in Stage 03 is a pointer
   network emitting a distribution over |V| x 2 actions, and the fault site it
   picks has to be looked up in the circuit. Under option B node i is row i.
   Under option A it is a (type, local index) pair that has to be threaded
   through every head, the replay buffer and the fault simulator.

What we keep from option A is the part that matters: DRIVE and JUSTIFY stay
genuinely separate relations with separate parameters. That is the anisotropy
the paper argues for, and it is orthogonal to how nodes are typed.

Option A is still implemented, as `schema="typed"`, so the choice can be
ablated rather than asserted.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch_geometric.data import HeteroData

from .fault import Fault, FaultEncoder, IndicatorFaultEncoder, faulted_edges
from .graph_builder import (
    CircuitGraph,
    FeatureBlock,
    GATE_TYPES,
    node_features,
)

NODE = "node"
DRIVE = "drive"
JUSTIFY = "justify"

EDGE_FEATURE_NAMES = ("dst_pin_index", "is_faulted_wire")

SCHEMAS = ("unified", "typed")


def _edge_arrays(
    g: CircuitGraph, fault: Optional[Fault]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(src, dst) index arrays and the per-edge feature matrix, in edge order."""
    bad = faulted_edges(g, fault)
    src = np.array([e.src for e in g.edges], dtype=np.int64)
    dst = np.array([e.dst for e in g.edges], dtype=np.int64)
    attr = np.zeros((g.num_edges, len(EDGE_FEATURE_NAMES)), dtype=np.float32)
    for i, e in enumerate(g.edges):
        attr[i, 0] = float(e.pin)
        attr[i, 1] = 1.0 if i in bad else 0.0
    return src, dst, attr


def build_node_matrix(
    g: CircuitGraph,
    fault: Optional[Fault] = None,
    fault_encoder: Optional[FaultEncoder] = None,
    structural_blocks: Optional[Sequence[FeatureBlock]] = None,
) -> Tuple[np.ndarray, List[str], int]:
    """Concatenate [structural | fault] features. Returns (X, names, n_struct)."""
    encoder = fault_encoder or IndicatorFaultEncoder()
    struct, struct_names = node_features(g, structural_blocks)
    fault_x = encoder(g, fault)
    x = np.concatenate([struct, fault_x], axis=1)
    names = struct_names + list(encoder.feature_names)
    return x, names, struct.shape[1]


def to_heterodata(
    g: CircuitGraph,
    fault: Optional[Fault] = None,
    schema: str = "unified",
    fault_encoder: Optional[FaultEncoder] = None,
    structural_blocks: Optional[Sequence[FeatureBlock]] = None,
) -> HeteroData:
    """Build HeteroData(G, fault).

    DRIVE carries signal forward, src -> dst. JUSTIFY is its exact reversal,
    dst -> src, and carries the backward requirement. They are separate
    relations with separate parameters, never one undirected edge.
    """
    if schema not in SCHEMAS:
        raise ValueError(f"unknown schema {schema!r}; choose from {SCHEMAS}")
    if fault is not None:
        fault.validate(g)

    x, names, n_struct = build_node_matrix(g, fault, fault_encoder, structural_blocks)
    src, dst, eattr = _edge_arrays(g, fault)

    X = torch.from_numpy(x)
    EA = torch.from_numpy(eattr)
    type_idx = torch.tensor([n.type_index for n in g.nodes], dtype=torch.long)
    is_pi = torch.zeros(g.num_nodes, dtype=torch.bool)
    is_pi[g.pis] = True
    is_po = torch.zeros(g.num_nodes, dtype=torch.bool)
    is_po[g.pos] = True
    # exact integer degrees; the feature matrix only carries them log-scaled
    fanin = torch.tensor([g.fanin_count(n.id) for n in g.nodes], dtype=torch.long)
    fanout = torch.tensor([g.fanout_count(n.id) for n in g.nodes], dtype=torch.long)

    data = HeteroData()

    if schema == "unified":
        store = data[NODE]
        store.x = X
        store.node_type = type_idx
        store.global_id = torch.arange(g.num_nodes, dtype=torch.long)
        store.is_pi = is_pi
        store.is_po = is_po
        store.fanin = fanin
        store.fanout = fanout
        store.name = [n.name for n in g.nodes]

        ei = torch.from_numpy(np.stack([src, dst]))
        data[NODE, DRIVE, NODE].edge_index = ei
        data[NODE, DRIVE, NODE].edge_attr = EA
        # JUSTIFY is the exact reversal of DRIVE, edge for edge, same order.
        data[NODE, JUSTIFY, NODE].edge_index = ei.flip(0)
        data[NODE, JUSTIFY, NODE].edge_attr = EA
    else:
        types = [n.gate_type for n in g.nodes]
        local: Dict[int, int] = {}
        for t in sorted(set(types)):
            members = [n.id for n in g.nodes if n.gate_type == t]
            for i, nid in enumerate(members):
                local[nid] = i
            store = data[t]
            store.x = X[members]
            store.node_type = type_idx[members]
            store.global_id = torch.tensor(members, dtype=torch.long)
            store.is_pi = is_pi[members]
            store.is_po = is_po[members]
            store.fanin = fanin[members]
            store.fanout = fanout[members]
            store.name = [g.nodes[i].name for i in members]

        buckets: Dict[Tuple[str, str], List[int]] = {}
        for i, e in enumerate(g.edges):
            buckets.setdefault((types[e.src], types[e.dst]), []).append(i)
        for (ts, td), eids in buckets.items():
            s = torch.tensor([local[g.edges[i].src] for i in eids], dtype=torch.long)
            d = torch.tensor([local[g.edges[i].dst] for i in eids], dtype=torch.long)
            a = EA[torch.tensor(eids, dtype=torch.long)]
            data[ts, DRIVE, td].edge_index = torch.stack([s, d])
            data[ts, DRIVE, td].edge_attr = a
            data[td, JUSTIFY, ts].edge_index = torch.stack([d, s])
            data[td, JUSTIFY, ts].edge_attr = a

    # Graph-level bookkeeping, so a HeteroData is self-describing.
    data.circuit = g.name
    data.flow = g.flow or ""          # "" not None: PyG drops None attributes
    data.schema = schema
    data.gate_types = list(GATE_TYPES)
    data.feature_names = names
    data.num_structural_features = n_struct
    data.edge_feature_names = list(EDGE_FEATURE_NAMES)
    data.num_circuit_nodes = g.num_nodes
    data.num_circuit_edges = g.num_edges
    data.fault_node = torch.tensor(-1 if fault is None else fault.node)
    data.fault_type = torch.tensor(-1 if fault is None else int(fault.stuck_at))
    data.fault_branch_to = torch.tensor(
        -1 if fault is None or fault.branch_to is None else fault.branch_to
    )
    # PyG silently drops a None attribute, so the empty string is the
    # "no fault" marker and the field is always present.
    data.fault_site = "" if fault is None else fault.describe(g)
    return data


def check_heterodata(data: HeteroData) -> HeteroData:
    """PyG's own structural validation plus the invariants we care about."""
    data.validate(raise_on_error=True)
    rels = data.edge_types
    drive = [r for r in rels if r[1] == DRIVE]
    justify = [r for r in rels if r[1] == JUSTIFY]
    if not drive or not justify:
        raise ValueError(f"expected both DRIVE and JUSTIFY relations, got {rels}")
    if len(drive) != len(justify):
        raise ValueError(
            f"{len(drive)} drive relations but {len(justify)} justify relations"
        )
    for ts, _, td in drive:
        mirror = (td, JUSTIFY, ts)
        if mirror not in rels:
            raise ValueError(f"drive relation ({ts},{td}) has no justify mirror")
        fwd = data[ts, DRIVE, td].edge_index
        rev = data[mirror].edge_index
        if not torch.equal(fwd.flip(0), rev):
            raise ValueError(f"justify {mirror} is not the reversal of its drive")
    return data


@dataclass
class CircuitFaultDataset:
    """(circuit, fault) pairs as HeteroData, one per fault in the list.

    Deliberately materialises nothing until asked. Stage 02 onward will want a
    sampler over this; for now it is enough that indexing gives a valid graph.
    """

    graph: CircuitGraph
    faults: List[Fault]
    schema: str = "unified"
    fault_encoder: Optional[FaultEncoder] = None

    def __len__(self) -> int:
        return len(self.faults)

    def __getitem__(self, i: int) -> HeteroData:
        return to_heterodata(
            self.graph, self.faults[i], schema=self.schema,
            fault_encoder=self.fault_encoder,
        )

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]

    @classmethod
    def from_verilog(
        cls,
        verilog: Union[str, Path],
        json_out: Union[str, Path],
        top: Optional[str] = None,
        flow: Optional[str] = None,
        include_branches: bool = True,
        schema: str = "unified",
    ) -> "CircuitFaultDataset":
        from .fault import enumerate_faults
        from .graph_builder import circuit_from_verilog

        g = circuit_from_verilog(verilog, json_out, top=top, flow=flow)
        return cls(g, enumerate_faults(g, include_branches), schema=schema)
