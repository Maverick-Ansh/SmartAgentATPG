"""The oversmoothing diagnostics (src/oversmoothing.py).

Each metric is checked on matrices whose answer is known in closed form, and
against a brute-force O(N^2) computation. Then the whole set is run on a
positive control, plain neighbour averaging on a real netlist, which is the
textbook oversmoothing process and must read as collapse.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from src.bench import bench_to_verilog, parse_bench
from src.dataset import to_heterodata
from src.graph_builder import build_graph
from src.hgat import HGATEncoder
from src.oversmoothing import (
    diagnostics,
    effective_rank,
    mean_pairwise_cosine,
    node_variance,
    relative_step_change,
    step_cosine,
    varying_fraction,
)
from src.yosys_parser import load_netlist, synthesize

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def c432(tmp_path_factory):
    out = tmp_path_factory.mktemp("os_iscas")
    src, _ = bench_to_verilog(parse_bench(ROOT / "circuits" / "iscas85" / "c432.bench"))
    v = out / "c432.v"
    v.write_text(src)
    return build_graph(load_netlist(synthesize(v, out / "c432.json", flow="techmap")),
                       "techmap")


def test_identical_rows_read_as_full_collapse():
    h = torch.randn(1, 16).repeat(50, 1)
    assert mean_pairwise_cosine(h) == pytest.approx(1.0)
    assert node_variance(h) == pytest.approx(0.0, abs=1e-12)
    assert varying_fraction(h) == pytest.approx(0.0, abs=1e-12)
    assert effective_rank(h) == pytest.approx(1.0, abs=1e-6)


def test_orthonormal_rows_read_as_no_collapse():
    h = torch.eye(8)
    assert mean_pairwise_cosine(h) == pytest.approx(0.0, abs=1e-12)
    assert effective_rank(h) == pytest.approx(8.0)
    # columns of the identity have mean 1/8 and mean square 1/8
    assert varying_fraction(h) == pytest.approx(1 - 1 / 8)


@pytest.mark.parametrize("seed", range(3))
def test_pairwise_cosine_matches_brute_force(seed):
    torch.manual_seed(seed)
    h = torch.randn(40, 7) + 0.5
    h[3] = 0                                    # a zero row counts as cosine 0
    u = torch.nn.functional.normalize(h.double(), dim=-1)
    c = u @ u.t()
    off = ~torch.eye(40, dtype=torch.bool)
    assert mean_pairwise_cosine(h) == pytest.approx(float(c[off].mean()), abs=1e-10)


def test_varying_fraction_is_scale_free_and_bounded():
    torch.manual_seed(4)
    h = torch.randn(30, 5) + 2.0
    v = varying_fraction(h)
    assert 0 < v < 1
    assert varying_fraction(h * 1e3) == pytest.approx(v, rel=1e-6)   # float32 input
    assert varying_fraction(h - h.mean(0)) == pytest.approx(1.0)
    assert node_variance(h * 3) == pytest.approx(9 * node_variance(h), rel=1e-9)


def test_step_metrics():
    torch.manual_seed(5)
    h = torch.randn(20, 6)
    assert step_cosine(h, h) == pytest.approx(1.0)
    assert step_cosine(h, -h) == pytest.approx(-1.0)
    assert relative_step_change(h, h) == pytest.approx(0.0)
    assert relative_step_change(h, -h) == pytest.approx(2.0)
    with pytest.raises(ValueError, match="shapes"):
        step_cosine(h, h[:, :3])


def test_diagnostics_shapes_and_width_change():
    """K+1 states give K+1 per-step values and K between-step values; a pair
    whose widths differ (a stacked encoder's raw input) reports nan."""
    hidden = [torch.randn(10, 31)] + [torch.randn(10, 64) for _ in range(3)]
    d = diagnostics(hidden)
    for k in ("cosine", "variance", "varying_fraction", "effective_rank"):
        assert len(d[k]) == 4
    for k in ("step_cosine", "step_change"):
        assert len(d[k]) == 3 and math.isnan(d[k][0]) and not math.isnan(d[k][1])


def _averaging(g, x, steps):
    """h <- D^-1 (A + I) h over the undirected circuit graph: pure smoothing."""
    n = g.num_nodes
    src = torch.tensor([e.src for e in g.edges] + [e.dst for e in g.edges] + list(range(n)))
    dst = torch.tensor([e.dst for e in g.edges] + [e.src for e in g.edges] + list(range(n)))
    deg = torch.zeros(n).index_add_(0, dst, torch.ones(src.numel()))
    hs = [x]
    for _ in range(steps):
        x = torch.zeros_like(x).index_add_(0, dst, x[src]) / deg[:, None]
        hs.append(x)
    return hs


def test_neighbour_averaging_is_detected_as_collapse(c432):
    """Positive control. Repeated averaging over a connected graph converges to
    one vector for every node, so the varying fraction must fall towards 0,
    pairwise cosine rise towards 1, and consecutive steps stop moving."""
    torch.manual_seed(6)
    x = torch.randn(c432.num_nodes, 16).double()
    d = diagnostics(_averaging(c432, x, 400))
    assert d["varying_fraction"][0] > 0.9
    assert d["varying_fraction"][-1] < 0.01 * d["varying_fraction"][0]
    assert d["cosine"][-1] > 0.99
    assert d["effective_rank"][-1] < 1.5
    assert d["step_cosine"][-1] > 0.9999
    # and it is monotone in the large: smoother at 400 steps than at 40
    assert d["varying_fraction"][400] < d["varying_fraction"][40]


def test_runs_on_encoder_states(c432):
    """The diagnostics consume what HGATEncoder(return_hidden=True) returns."""
    d = to_heterodata(c432)
    torch.manual_seed(7)
    enc = HGATEncoder.for_data(d, num_steps=8, shared_weights=True).eval()
    h, hidden = enc(d, return_hidden=True)
    out = diagnostics(hidden)
    assert len(out["cosine"]) == 9 and len(out["step_cosine"]) == 8
    assert all(math.isfinite(v) for vs in out.values() for v in vs)
    assert torch.equal(hidden[-1], h)
