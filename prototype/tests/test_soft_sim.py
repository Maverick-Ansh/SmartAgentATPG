"""Stage 4.5: the soft (probabilistic good/faulty) detection surrogate."""

from __future__ import annotations

import itertools
import random
import sys
from pathlib import Path

import pytest
import torch

from src.fault import Fault, StuckAt, enumerate_faults
from src.graph_builder import Edge, CircuitGraph, Node
from src.podem import pi_order, to_pattern
from src.simulate import detects, outputs
from src.soft_sim import SoftCircuit, soft_loss

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))


def iscas(name):
    from hgat_sweep import load
    return load(name, "techmap", ROOT / "build" / "iscas85")


@pytest.fixture(scope="module")
def c17():
    g = iscas("c17")
    return g, SoftCircuit(g), enumerate_faults(g)


@pytest.fixture(scope="module")
def c432():
    g = iscas("c432")
    return g, SoftCircuit(g), enumerate_faults(g)


def toy():
    """Fanout-free toy: o = (a AND b) XOR (NOT c)."""
    g = CircuitGraph(name="toy")
    spec = [("a", "PI", "PI"), ("b", "PI", "PI"), ("c", "PI", "PI"),
            ("g1", "AND", "GATE"), ("n1", "NOT", "GATE"), ("x1", "XOR", "GATE"),
            ("o", "PO", "PO")]
    for i, (nm, gt, kind) in enumerate(spec):
        g.nodes.append(Node(id=i, name=nm, gate_type=gt, kind=kind))
        g.fanin[i] = []
        g.fanout[i] = []
    for src, dst, port in [(0, 3, "A"), (1, 3, "B"), (2, 4, "A"), (3, 5, "A"), (4, 5, "B"), (5, 6, "A")]:
        e = len(g.edges)
        g.edges.append(Edge(src=src, dst=dst, dst_port=port, pin=0 if port == "A" else 1))
        g.fanin[dst].append(e)
        g.fanout[src].append(e)
    g.pis = [0, 1, 2]
    g.pos = [6]
    return g


def test_binary_exact_c17_exhaustive(c17):
    g, sc, fs = c17
    P = len(sc.pi_ids)
    for bits in itertools.product((0, 1), repeat=P):
        p = torch.tensor([bits], dtype=torch.float32).expand(len(fs), -1).contiguous()
        s = sc.detect_prob(p, fs)
        pat = to_pattern(g, bits)
        for f, x in zip(fs, s.tolist()):
            assert x == pytest.approx(float(detects(g, f, pat)), abs=1e-6)


def test_binary_exact_c432_sample(c432):
    g, sc, fs = c432
    rng = random.Random(1)
    sel = rng.sample(fs, 150)
    for _ in range(2):
        v = [rng.randint(0, 1) for _ in sc.pi_ids]
        p = torch.tensor([v], dtype=torch.float32).expand(len(sel), -1).contiguous()
        s = sc.detect_prob(p, sel)
        pat = to_pattern(g, v)
        for f, x in zip(sel, s.tolist()):
            assert x == pytest.approx(float(detects(g, f, pat)), abs=1e-6)


def test_fault_free_zero_difference(c17):
    g, sc, _ = c17
    p = torch.rand(5, len(sc.pi_ids))
    assert torch.all(sc.fault_free_diff(p) == 0)


def test_probabilities_in_unit_interval(c17):
    g, sc, fs = c17
    p = torch.rand(len(fs), len(sc.pi_ids))
    s, dmax, d = sc.detect_parts(p, fs)
    for t in (s, dmax, d):
        assert t.min() >= 0 and t.max() <= 1


def test_exact_on_fanout_free_toy_fractional_p():
    g = toy()
    sc = SoftCircuit(g)
    torch.manual_seed(0)
    p = torch.rand(1, 3)
    for f in enumerate_faults(g):
        want = 0.0
        for bits in itertools.product((0, 1), repeat=3):
            w = 1.0
            for pi, b in zip(p[0].tolist(), bits):
                w *= pi if b else 1 - pi
            want += w * float(detects(g, f, to_pattern(g, bits)))
        got = float(sc.detect_prob(p, [f])[0])   # one PO, so s == d
        assert got == pytest.approx(want, abs=1e-6)


def test_gradients_flow_and_gradcheck(c17):
    g, sc, fs = c17
    torch.manual_seed(0)
    p = (torch.rand(len(fs), len(sc.pi_ids), dtype=torch.float64) * 0.8 + 0.1).requires_grad_()
    s = sc.detect_prob(p, fs)
    soft_loss(s).sum().backward()
    assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
    assert torch.autograd.gradcheck(lambda x: sc.detect_prob(x, fs), (p.detach().requires_grad_(),),
                                    eps=1e-6, atol=1e-5)


def test_batch_equals_one_at_a_time(c17):
    g, sc, fs = c17
    torch.manual_seed(2)
    p = torch.rand(len(fs), len(sc.pi_ids))
    batch = sc.detect_prob(p, fs)
    for i, f in enumerate(fs):
        one = sc.detect_prob(p[i:i + 1], [f])
        assert float(one[0]) == pytest.approx(float(batch[i]), abs=1e-6)


def test_no_nan_at_exact_zero_and_one(c17):
    g, sc, fs = c17
    P = len(sc.pi_ids)
    for val in (0.0, 1.0):
        p = torch.full((len(fs), P), val, requires_grad=True)
        loss = soft_loss(sc.detect_prob(p, fs)).sum()
        loss.backward()
        assert torch.isfinite(loss) and torch.isfinite(p.grad).all()


def test_detects_untouched_and_not_differentiable(c17):
    g, sc, fs = c17
    r = detects(g, fs[0], to_pattern(g, [0] * len(sc.pi_ids)))
    assert isinstance(r, bool) and not isinstance(r, torch.Tensor)  # no autograd graph exists
