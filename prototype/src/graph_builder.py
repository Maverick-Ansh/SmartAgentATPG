"""Netlist -> directed circuit graph, with node typing and structural features.

The graph is a DAG of *signal flow*. One node per primary input, one per cell,
one per primary output, plus constant nodes when the netlist ties something to
0 or 1. An edge `u -> v` means "the output of u is connected to an input pin of
v", and it carries the name of that pin, because for an asymmetric cell (MUX,
AOI) which pin you land on is the whole meaning of the connection.

Nothing here is c17-specific and nothing here knows about faults or PyTorch.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from .yosys_parser import Bit, Netlist

# The gate vocabulary and the Yosys-to-vocabulary mapping live in
# normalize.py. They are re-exported here because this is where callers have
# always imported them from.
from .normalize import (  # noqa: E402,F401
    CORE_GATE_TYPES,
    GATE_TYPE_INDEX,
    GATE_TYPES,
    YOSYS_TYPE_MAP,
    lower_coarse_cells,
    normalise_cell,
    normalise_gate_type,
    original_cell_name,
)


# --------------------------------------------------------------------------
# Graph objects
# --------------------------------------------------------------------------

PI, PO, GATE, CONST = "PI", "PO", "GATE", "CONST"


@dataclass
class Node:
    """One circuit object: a primary input, a gate, a primary output or a tied
    constant. `kind` is the node category, `gate_type` the normalised cell type.
    """

    id: int
    name: str                      # display name, unique within the graph
    gate_type: str                 # entry of GATE_TYPES
    kind: str                      # category: PI | PO | GATE | CONST
    yosys_name: Optional[str] = None   # original Yosys cell or port name
    out_bit: Optional[Bit] = None      # net this node drives (None for PO)
    yosys_type: Optional[str] = None   # raw cell type, e.g. "$_NAND_", "$and"
    yosys_bit: Optional[int] = None    # bit index, when cut from a wide cell
    fanin_count: int = 0           # filled in by build_graph
    fanout_count: int = 0

    @property
    def type_index(self) -> int:
        return GATE_TYPE_INDEX[self.gate_type]

    @property
    def is_primary_input(self) -> bool:
        return self.kind == PI

    @property
    def is_primary_output(self) -> bool:
        return self.kind == PO


@dataclass
class Edge:
    src: int
    dst: int
    dst_port: str                  # pin name on the destination cell, e.g. "B"
    pin: int                       # index of that pin in sorted port order


@dataclass
class CircuitGraph:
    name: str
    nodes: List[Node] = field(default_factory=list)
    edges: List[Edge] = field(default_factory=list)
    fanin: Dict[int, List[int]] = field(default_factory=dict)   # node -> edge ids
    fanout: Dict[int, List[int]] = field(default_factory=dict)  # node -> edge ids
    pis: List[int] = field(default_factory=list)
    pos: List[int] = field(default_factory=list)
    flow: Optional[str] = None     # synthesis flow that produced this netlist

    # -- basic views -------------------------------------------------------
    @property
    def num_nodes(self) -> int:
        return len(self.nodes)

    @property
    def num_edges(self) -> int:
        return len(self.edges)

    def node(self, ref) -> Node:
        """Look a node up by integer id or by display name."""
        if isinstance(ref, (int, np.integer)):
            return self.nodes[int(ref)]
        return self.nodes[self.id_of(ref)]

    def id_of(self, name: str) -> int:
        """Display name first; failing that, a unique original Yosys name, so
        a gate can be found by its instance name (`g10`) or by the net it
        drives (`G10`)."""
        for n in self.nodes:
            if n.name == name:
                return n.id
        hits = [n.id for n in self.nodes if n.yosys_name == name]
        if len(hits) == 1:
            return hits[0]
        if len(hits) > 1:
            raise KeyError(
                f"{name!r} names {len(hits)} nodes in {self.name} (a word-level "
                "cell split per bit); use the display name of the bit you mean"
            )
        raise KeyError(f"no node named {name!r} in {self.name}")

    def predecessors(self, nid: int) -> List[int]:
        return [self.edges[e].src for e in self.fanin[nid]]

    def successors(self, nid: int) -> List[int]:
        return [self.edges[e].dst for e in self.fanout[nid]]

    def fanin_count(self, nid: int) -> int:
        return len(self.fanin[nid])

    def fanout_count(self, nid: int) -> int:
        return len(self.fanout[nid])

    def input_pins(self, nid: int) -> Dict[str, int]:
        """Destination pin name -> driving node id, for one cell."""
        return {self.edges[e].dst_port: self.edges[e].src for e in self.fanin[nid]}

    def gates(self) -> List[int]:
        return [n.id for n in self.nodes if n.kind == GATE]

    # -- ordering ----------------------------------------------------------
    def topo_order(self) -> List[int]:
        """Kahn's algorithm. Raises if the netlist has a combinational loop."""
        remaining = {n.id: self.fanin_count(n.id) for n in self.nodes}
        queue = deque(sorted(nid for nid, d in remaining.items() if d == 0))
        order: List[int] = []
        while queue:
            nid = queue.popleft()
            order.append(nid)
            for succ in sorted(set(self.successors(nid))):
                remaining[succ] -= len(
                    [e for e in self.fanin[succ] if self.edges[e].src == nid]
                )
                if remaining[succ] == 0:
                    queue.append(succ)
        if len(order) != self.num_nodes:
            stuck = sorted(set(range(self.num_nodes)) - set(order))
            raise ValueError(
                f"combinational loop in {self.name}: {len(stuck)} nodes never "
                f"became ready, e.g. {[self.nodes[i].name for i in stuck[:5]]}"
            )
        return order

    # -- cones -------------------------------------------------------------
    def fanin_cone(self, seeds, inclusive: bool = True) -> Set[int]:
        """Every node that can influence `seeds` (transitive predecessors)."""
        return self._reachable(seeds, self.predecessors, inclusive)

    def fanout_cone(self, seeds, inclusive: bool = True) -> Set[int]:
        """Every node `seeds` can influence (transitive successors)."""
        return self._reachable(seeds, self.successors, inclusive)

    def _reachable(self, seeds, step: Callable[[int], List[int]],
                   inclusive: bool) -> Set[int]:
        if isinstance(seeds, (int, np.integer)):
            seeds = [int(seeds)]
        frontier = deque(int(s) for s in seeds)
        seen: Set[int] = set(frontier)
        while frontier:
            for nxt in step(frontier.popleft()):
                if nxt not in seen:
                    seen.add(nxt)
                    frontier.append(nxt)
        if not inclusive:
            seen -= {int(s) for s in seeds}
        return seen

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (f"CircuitGraph({self.name!r}, flow={self.flow!r}, "
                f"nodes={self.num_nodes}, edges={self.num_edges}, "
                f"PI={len(self.pis)}, PO={len(self.pos)})")


# --------------------------------------------------------------------------
# Construction
# --------------------------------------------------------------------------

_CONST_TYPE = {"0": "CONST0", "1": "CONST1", "x": "CONSTX", "z": "CONSTX"}


class NetlistStructureError(ValueError):
    """The netlist is not a well-formed single-output combinational DAG."""


def build_graph(netlist: Netlist, flow: Optional[str] = None) -> CircuitGraph:
    """Turn a parsed `Netlist` into a `CircuitGraph`.

    Connectivity is resolved through net *bits*, never through cells that
    happen to share a wire: each bit has exactly one driver, and every pin
    that reads the bit gets one edge from that driver. Two consumers of the
    same net are therefore siblings, never connected to each other.
    """
    netlist = lower_coarse_cells(netlist)
    g = CircuitGraph(name=netlist.name, flow=flow)
    bit_names = netlist.bit_names()
    driver: Dict[Bit, int] = {}          # net bit -> node that drives it
    used_names: Set[str] = set()

    def add_node(name: str, gate_type: str, kind: str,
                 yosys_name: Optional[str] = None,
                 out_bit: Optional[Bit] = None, **extra) -> int:
        unique, k = name, 2
        while unique in used_names:
            unique, k = f"{name}#{k}", k + 1
        used_names.add(unique)
        nid = len(g.nodes)
        g.nodes.append(Node(nid, unique, gate_type, kind, yosys_name, out_bit,
                            **extra))
        g.fanin[nid] = []
        g.fanout[nid] = []
        return nid

    def claim(bit: Bit, nid: int, who: str) -> None:
        if bit in driver:
            prev = g.nodes[driver[bit]].name
            raise NetlistStructureError(
                f"net {bit!r} is driven by both {prev!r} and {who!r}"
            )
        driver[bit] = nid

    # 1. Primary inputs, in port declaration order.
    for port in netlist.input_ports():
        for i, bit in enumerate(port.bits):
            name = port.name if len(port.bits) == 1 else f"{port.name}[{i}]"
            nid = add_node(name, "PI", PI, yosys_name=port.name, out_bit=bit)
            g.pis.append(nid)
            if isinstance(bit, str):
                continue           # an input tied to a constant: nothing to claim
            claim(bit, nid, name)

    # 2. Cells, in netlist order.
    cell_nodes: Dict[str, int] = {}
    for cname, cell in netlist.cells.items():
        outs = cell.output_bits()
        if len(outs) != 1:
            raise NetlistStructureError(
                f"cell {cname!r} ({cell.type}) has {len(outs)} output bits; "
                "Stage 01 supports single-output combinational cells only"
            )
        out_bit = outs[0]
        gate_type = normalise_cell(cell)
        display = bit_names.get(out_bit) or f"n{out_bit}"
        nid = add_node(display, gate_type, GATE,
                       yosys_name=original_cell_name(cell), out_bit=out_bit,
                       yosys_type=cell.type, yosys_bit=cell.bit)
        cell_nodes[cname] = nid
        claim(out_bit, nid, display)

    # 3. Constant nodes, created on demand for whatever the netlist ties off.
    def const_node(bit: str) -> int:
        if bit not in driver:
            gate_type = _CONST_TYPE[bit]
            driver[bit] = add_node(f"<{gate_type.lower()}>", gate_type, CONST,
                                   out_bit=bit)
        return driver[bit]

    def resolve(bit: Bit, consumer: str, pin: str) -> int:
        if isinstance(bit, str):
            if bit not in _CONST_TYPE:
                raise NetlistStructureError(f"unhandled constant bit {bit!r}")
            return const_node(bit)
        if bit not in driver:
            raise NetlistStructureError(
                f"net {bit!r} drives pin {pin} of {consumer!r} but nothing drives "
                "it (floating net); re-run yosys with `clean` or fix the source"
            )
        return driver[bit]

    def add_edge(src: int, dst: int, port: str, pin: int) -> None:
        eid = len(g.edges)
        g.edges.append(Edge(src, dst, port, pin))
        g.fanout[src].append(eid)
        g.fanin[dst].append(eid)

    # 4. Cell input edges. Pin index follows sorted port order so it is stable
    #    across runs and independent of dict insertion order.
    for cname, cell in netlist.cells.items():
        dst = cell_nodes[cname]
        for pin, port in enumerate(sorted(cell.input_ports)):
            for i, bit in enumerate(cell.connections.get(port, [])):
                label = port if len(cell.connections[port]) == 1 else f"{port}[{i}]"
                add_edge(resolve(bit, cname, label), dst, label, pin)

    # 5. Primary outputs. A PO is its own node so that "observable point" is a
    #    first-class object: the fault-propagation target of Stage 03.
    for port in netlist.output_ports():
        for i, bit in enumerate(port.bits):
            base = port.name if len(port.bits) == 1 else f"{port.name}[{i}]"
            src = resolve(bit, port.name, base)
            # A PO node is an observation point on a net the driver already
            # named, so mark it rather than collide with the driver's name.
            nid = add_node(f"{base}.PO", "PO", PO, yosys_name=port.name,
                           out_bit=None)
            g.pos.append(nid)
            add_edge(src, nid, "PO", 0)

    g.topo_order()   # fail here, loudly, if the netlist is not a DAG
    for n in g.nodes:
        n.fanin_count = g.fanin_count(n.id)
        n.fanout_count = g.fanout_count(n.id)
    return g


def _node_id(g: CircuitGraph, ref) -> int:
    if isinstance(ref, (int, np.integer)):
        if not 0 <= int(ref) < g.num_nodes:
            raise KeyError(f"node id {int(ref)} out of range")
        return int(ref)
    return g.id_of(ref)


def get_fanin_cone(g: CircuitGraph, target_node, inclusive: bool = True) -> Set[int]:
    """FI(s): every node that can influence `target_node` (id or name)."""
    return g.fanin_cone(_node_id(g, target_node), inclusive)


def get_fanout_cone(g: CircuitGraph, target_node, inclusive: bool = True) -> Set[int]:
    """FO(s): every node `target_node` can influence, down to the outputs."""
    return g.fanout_cone(_node_id(g, target_node), inclusive)


def circuit_from_verilog(verilog, json_out, top=None, flow=None) -> CircuitGraph:
    """Convenience: Verilog file -> synthesised -> parsed -> CircuitGraph."""
    from .yosys_parser import DEFAULT_FLOW, load_netlist, synthesize

    flow = flow or DEFAULT_FLOW
    path = synthesize(verilog, json_out, top=top, flow=flow)
    return build_graph(load_netlist(path, top=top), flow=flow)


# --------------------------------------------------------------------------
# Structural node features
# --------------------------------------------------------------------------
#
# A feature block is (names, function). Adding logic depth, SCOAP
# controllability or observability later means appending one FeatureBlock here
# and nothing else changes: the HeteroData builder reads whatever list it is
# given and records the column names alongside the tensor.


@dataclass(frozen=True)
class FeatureBlock:
    names: Tuple[str, ...]
    fn: Callable[[CircuitGraph], np.ndarray]

    def __call__(self, g: CircuitGraph) -> np.ndarray:
        out = np.asarray(self.fn(g), dtype=np.float32)
        if out.shape != (g.num_nodes, len(self.names)):
            raise ValueError(
                f"feature block {self.names} returned {out.shape}, expected "
                f"{(g.num_nodes, len(self.names))}"
            )
        return out


def _type_one_hot(g: CircuitGraph) -> np.ndarray:
    x = np.zeros((g.num_nodes, len(GATE_TYPES)), dtype=np.float32)
    for n in g.nodes:
        x[n.id, n.type_index] = 1.0
    return x


def _role(g: CircuitGraph) -> np.ndarray:
    x = np.zeros((g.num_nodes, 2), dtype=np.float32)
    for nid in g.pis:
        x[nid, 0] = 1.0
    for nid in g.pos:
        x[nid, 1] = 1.0
    return x


def _degree(g: CircuitGraph) -> np.ndarray:
    """log(1 + degree). Fan-in sits in 0..4 after techmap but fan-out is
    heavy-tailed (a stem in c7552 feeds dozens of gates), and raw counts would
    let one column dominate a dot product. Dividing by the graph's maximum
    would make the same gate look different in two circuits, so the scaling
    is a fixed function instead. Raw integers stay on the HeteroData as
    `fanin` / `fanout` for anything that needs exact counts."""
    x = np.zeros((g.num_nodes, 2), dtype=np.float32)
    for n in g.nodes:
        x[n.id] = (g.fanin_count(n.id), g.fanout_count(n.id))
    return np.log1p(x)


STRUCTURAL_FEATURES: List[FeatureBlock] = [
    FeatureBlock(tuple(f"type={t}" for t in GATE_TYPES), _type_one_hot),
    FeatureBlock(("is_primary_input", "is_primary_output"), _role),
    FeatureBlock(("fanin_log1p", "fanout_log1p"), _degree),
]


def node_features(
    g: CircuitGraph, blocks: Optional[Sequence[FeatureBlock]] = None
) -> Tuple[np.ndarray, List[str]]:
    """Return (N, F) float32 features and the F column names."""
    blocks = list(STRUCTURAL_FEATURES if blocks is None else blocks)
    mats = [b(g) for b in blocks]
    names = [n for b in blocks for n in b.names]
    return np.concatenate(mats, axis=1), names
