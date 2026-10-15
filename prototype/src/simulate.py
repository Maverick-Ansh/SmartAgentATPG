"""A two-valued combinational simulator over `CircuitGraph`.

This is a *validation oracle*, not part of the model and not a test generator.
It exists so the tests can prove something stronger than "the parser produced
some nodes": that the graph we built computes the same Boolean function as the
Verilog we started from, for every input pattern, under every synthesis flow.
If port order, pin naming, edge direction or gate typing were wrong anywhere,
this catches it.

It also evaluates a faulty circuit, which lets the tests check the fault-cone
code against ground truth: a fault whose fan-out cone reaches no primary output
can never change an output value.
"""

from __future__ import annotations

import itertools
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

from .fault import Fault, faulted_edges
from .graph_builder import CONST, GATE, PI, PO, CircuitGraph

Pattern = Dict[str, int]


class UnsimulatableGate(ValueError):
    pass


def _parity(vals: Sequence[int]) -> int:
    p = 0
    for v in vals:
        p ^= v
    return p


def _eval(gate_type: str, pins: Dict[str, int]) -> int:
    """Evaluate one cell. `pins` maps pin name -> value."""
    vals = [pins[k] for k in sorted(pins)]
    if gate_type == "CONST0":
        return 0
    if gate_type == "CONST1":
        return 1
    if gate_type in ("BUF", "PO"):
        return vals[0]
    if gate_type == "NOT":
        return 1 - vals[0]
    if gate_type == "AND":
        return int(all(vals))
    if gate_type == "NAND":
        return int(not all(vals))
    if gate_type == "OR":
        return int(any(vals))
    if gate_type == "NOR":
        return int(not any(vals))
    if gate_type == "XOR":
        return _parity(vals)
    if gate_type == "XNOR":
        return 1 - _parity(vals)
    if gate_type == "ANDNOT":
        return int(pins["A"] and not pins["B"])
    if gate_type == "ORNOT":
        return int(pins["A"] or not pins["B"])
    if gate_type == "MUX":
        return pins["B"] if pins["S"] else pins["A"]
    if gate_type == "NMUX":
        return 1 - (pins["B"] if pins["S"] else pins["A"])
    if gate_type == "AOI3":
        return int(not ((pins["A"] and pins["B"]) or pins["C"]))
    if gate_type == "OAI3":
        return int(not ((pins["A"] or pins["B"]) and pins["C"]))
    if gate_type == "AOI4":
        return int(not ((pins["A"] and pins["B"]) or (pins["C"] and pins["D"])))
    if gate_type == "OAI4":
        return int(not ((pins["A"] or pins["B"]) and (pins["C"] or pins["D"])))
    raise UnsimulatableGate(
        f"no evaluation rule for gate type {gate_type!r}; add one to _eval()"
    )


def simulate(
    g: CircuitGraph,
    pattern: Pattern,
    fault: Optional[Fault] = None,
) -> Dict[int, int]:
    """Return every node's value under `pattern`, optionally with `fault`.

    A fault is injected on wires: the stuck value replaces the driver's value
    on every poisoned edge. A stem fault poisons all branches of the net, a
    branch fault poisons one, which is exactly the classical distinction.
    """
    pi_names = {g.nodes[i].name for i in g.pis}
    missing = pi_names - set(pattern)
    if missing:
        raise ValueError(f"pattern is missing primary inputs: {sorted(missing)}")

    bad_edges = faulted_edges(g, fault)
    stuck = None if fault is None else int(fault.stuck_at)

    values: Dict[int, int] = {}
    for nid in g.topo_order():
        node = g.nodes[nid]
        if node.kind == PI:
            values[nid] = int(pattern[node.name])
            continue
        pins: Dict[str, int] = {}
        for eid in g.fanin[nid]:
            e = g.edges[eid]
            pins[e.dst_port] = stuck if eid in bad_edges else values[e.src]
        values[nid] = _eval(node.gate_type, pins)
    return values


def outputs(
    g: CircuitGraph, pattern: Pattern, fault: Optional[Fault] = None
) -> Dict[str, int]:
    values = simulate(g, pattern, fault)
    return {g.nodes[i].name: values[i] for i in g.pos}


def all_patterns(g: CircuitGraph, max_inputs: int = 20) -> Iterable[Pattern]:
    names = [g.nodes[i].name for i in g.pis]
    if len(names) > max_inputs:
        raise ValueError(
            f"{g.name} has {len(names)} primary inputs; exhaustive simulation "
            f"is capped at {max_inputs}. Raise max_inputs deliberately."
        )
    for bits in itertools.product((0, 1), repeat=len(names)):
        yield dict(zip(names, bits))


def truth_table(
    g: CircuitGraph, fault: Optional[Fault] = None, max_inputs: int = 20
) -> Dict[Tuple[int, ...], Tuple[int, ...]]:
    """Full input->output map, keyed by PI values in sorted PI-name order."""
    pi_names = sorted(g.nodes[i].name for i in g.pis)
    po_names = sorted(g.nodes[i].name for i in g.pos)
    table = {}
    for pat in all_patterns(g, max_inputs):
        out = outputs(g, pat, fault)
        table[tuple(pat[n] for n in pi_names)] = tuple(out[n] for n in po_names)
    return table


def detects(g: CircuitGraph, fault: Fault, pattern: Pattern) -> bool:
    """True when `pattern` makes the faulty circuit differ at some output."""
    return outputs(g, pattern) != outputs(g, pattern, fault)


def is_testable(g: CircuitGraph, fault: Fault, max_inputs: int = 20) -> bool:
    """Exhaustive answer to 'does any pattern detect this fault?'.

    Only usable on tiny circuits. It is the ground truth the learned agent will
    eventually be scored against, and here it is the oracle the cone tests use.
    """
    return any(detects(g, fault, p) for p in all_patterns(g, max_inputs))


# --------------------------------------------------------------------------
# Bit-parallel simulation
# --------------------------------------------------------------------------
#
# Same semantics as `simulate`, but every value is a Python int whose bit k is
# the node's value under pattern k, so one pass evaluates `width` patterns.
# This is what makes random-pattern checks of c7552-sized graphs cheap; it is
# still a validation oracle, not part of the model.


def _eval_words(gate_type: str, pins: Dict[str, int], mask: int) -> int:
    vals = [pins[k] for k in sorted(pins)]
    if gate_type == "CONST0":
        return 0
    if gate_type == "CONST1":
        return mask
    if gate_type in ("BUF", "PO"):
        return vals[0]
    if gate_type == "NOT":
        return ~vals[0] & mask
    if gate_type in ("AND", "NAND"):
        r = mask
        for v in vals:
            r &= v
        return r if gate_type == "AND" else ~r & mask
    if gate_type in ("OR", "NOR"):
        r = 0
        for v in vals:
            r |= v
        return r if gate_type == "OR" else ~r & mask
    if gate_type in ("XOR", "XNOR"):
        r = 0
        for v in vals:
            r ^= v
        return r if gate_type == "XOR" else ~r & mask
    a, b = pins.get("A", 0), pins.get("B", 0)
    if gate_type == "ANDNOT":
        return a & ~b & mask
    if gate_type == "ORNOT":
        return (a | ~b) & mask
    if gate_type in ("MUX", "NMUX"):
        s = pins["S"]
        r = (s & b) | (~s & a)
        return r & mask if gate_type == "MUX" else ~r & mask
    c, d = pins.get("C", 0), pins.get("D", 0)
    if gate_type == "AOI3":
        return ~((a & b) | c) & mask
    if gate_type == "OAI3":
        return ~((a | b) & c) & mask
    if gate_type == "AOI4":
        return ~((a & b) | (c & d)) & mask
    if gate_type == "OAI4":
        return ~((a | b) & (c | d)) & mask
    raise UnsimulatableGate(
        f"no evaluation rule for gate type {gate_type!r}; add one to _eval_words()"
    )


def simulate_words(
    g: CircuitGraph,
    pi_words: Dict[str, int],
    width: int,
    fault: Optional[Fault] = None,
    order: Optional[Sequence[int]] = None,
) -> Dict[int, int]:
    """Every node's value under `width` patterns at once.

    `pi_words` maps primary-input name -> int (bit k = that input in pattern
    k). Pass a precomputed `order` (g.topo_order()) when simulating many
    faults on one graph.
    """
    mask = (1 << width) - 1
    bad_edges = faulted_edges(g, fault)
    stuck = 0 if fault is None or int(fault.stuck_at) == 0 else mask
    values: Dict[int, int] = {}
    for nid in (order if order is not None else g.topo_order()):
        node = g.nodes[nid]
        if node.kind == PI:
            values[nid] = pi_words[node.name] & mask
            continue
        pins: Dict[str, int] = {}
        for eid in g.fanin[nid]:
            e = g.edges[eid]
            pins[e.dst_port] = stuck if eid in bad_edges else values[e.src]
        values[nid] = _eval_words(node.gate_type, pins, mask)
    return values


def detect_lanes(
    g: CircuitGraph,
    faults: Sequence[Fault],
    vectors: Sequence[Sequence[int]],
    order: Optional[Sequence[int]] = None,
) -> Tuple[List[int], Dict[int, int]]:
    """Exact single-fault detection of MANY (fault, vector) pairs in one pass.

    Lane i of every word carries pair i: PI words are packed from vectors[i]
    (PI order = `pi_order`, the HeteroData row order), and fault i is injected
    on its faulted edges in lane i ONLY (forced-0 and forced-1 masks per edge).
    Lanes never interact, because every gate is evaluated bit by bit, so lane i
    computes exactly the faulty circuit of fault i under vector i, which is what
    `detects(g, faults[i], vectors[i])` computes one pair at a time. Returns
    (one 0/1 per pair, the good-circuit words: lane i = vector i).
    """
    from .podem import pi_order
    n = len(faults)
    if n == 0:
        return [], {}
    mask = (1 << n) - 1
    pis = pi_order(g)
    words = {}
    for j, p in enumerate(pis):
        w = 0
        for i, v in enumerate(vectors):
            if v[j]:
                w |= 1 << i
        words[g.nodes[p].name] = w
    order = order if order is not None else g.topo_order()
    good = simulate_words(g, words, n, order=order)
    f0: Dict[int, int] = {}
    f1: Dict[int, int] = {}
    for i, f in enumerate(faults):
        tgt = f1 if int(f.stuck_at) else f0
        for eid in faulted_edges(g, f):
            tgt[eid] = tgt.get(eid, 0) | (1 << i)
    bad: Dict[int, int] = {}
    for nid in order:
        node = g.nodes[nid]
        if node.kind == PI:
            bad[nid] = good[nid]
            continue
        pins: Dict[str, int] = {}
        for eid in g.fanin[nid]:
            e = g.edges[eid]
            v = bad[e.src]
            if eid in f0:
                v &= ~f0[eid] & mask
            if eid in f1:
                v |= f1[eid]
            pins[e.dst_port] = v
        bad[nid] = _eval_words(node.gate_type, pins, mask)
    diff = 0
    for o in g.pos:
        diff |= good[o] ^ bad[o]
    return [(diff >> i) & 1 for i in range(n)], good


def exhaustive_words(g: CircuitGraph, max_inputs: int = 20) -> Tuple[Dict[str, int], int]:
    """All 2^n patterns packed into one word per input, in `all_patterns` order."""
    names = [g.nodes[i].name for i in g.pis]
    if len(names) > max_inputs:
        raise ValueError(f"{g.name} has {len(names)} primary inputs; capped at {max_inputs}")
    width = 1 << len(names)
    words = {n: 0 for n in names}
    for k, bits in enumerate(itertools.product((0, 1), repeat=len(names))):
        for n, b in zip(names, bits):
            words[n] |= b << k
    return words, width
