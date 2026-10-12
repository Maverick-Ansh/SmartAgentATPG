"""Stage 6: topological-order encoder, generated circuits, trainer wiring."""

from __future__ import annotations

import random
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from src.bench import eval_bench_words, parse_bench  # noqa: E402
from src.dataset import DRIVE, JUSTIFY  # noqa: E402
from src.hgat import NUM_TYPES  # noqa: E402
from src.topo_encoder import (TopoHGATEncoder, build_schedule,  # noqa: E402
                              longest_path_levels, topo_encoder)
from src.vector_policy import VectorPolicy  # noqa: E402

IN = 7


def graph(edges, n, seed=0):
    """Toy tensors: DRIVE = edges (driver -> reader), JUSTIFY = the reverse."""
    g = torch.Generator().manual_seed(seed)
    e = torch.tensor(edges, dtype=torch.long).t() if edges else torch.zeros(2, 0, dtype=torch.long)
    x = torch.randn(n, IN, generator=g)
    t = torch.randint(0, NUM_TYPES, (n,), generator=g)
    return x, t, {DRIVE: e, JUSTIFY: e.flip(0)}


def readout(h):
    """A fixed random projection. NOT h.sum(): a LayerNorm row sums to a
    constant (zero mean), so its gradient would be exactly zero."""
    w = torch.randn(h.size(-1), generator=torch.Generator().manual_seed(9))
    return (h * w).sum()


def chain(n):
    return [(i, i + 1) for i in range(n - 1)]


def enc(seed=0, **kw):
    torch.manual_seed(seed)
    return TopoHGATEncoder(IN, width=16, **kw)


# ---------------------------------------------------------------- levels

def test_levels_are_longest_paths():
    # 0 -> 2, 1 -> 2, 2 -> 3, 0 -> 3 (a skip edge): 3 is at 2, not 1
    lv = longest_path_levels(np.array([0, 1, 2, 0]), np.array([2, 2, 3, 3]), 5)
    assert lv.tolist() == [0, 0, 1, 2, 0]           # node 4 is isolated: a source


def test_levels_count_parallel_edges_once_each():
    # a gate whose two pins share one net: two edges 0 -> 1
    lv = longest_path_levels(np.array([0, 0, 1]), np.array([1, 1, 2]), 3)
    assert lv.tolist() == [0, 1, 2]


def test_cycle_raises():
    with pytest.raises(ValueError, match="cycle"):
        longest_path_levels(np.array([0, 1, 2]), np.array([1, 2, 0]), 3)


def test_schedule_orders_every_edge_after_its_source():
    rng = random.Random(0)
    n = 60
    edges = [(i, j) for j in range(1, n) for i in rng.sample(range(j), min(j, 2))]
    e = torch.tensor(edges).t()
    sched, level = build_schedule(e, n)
    seen = set(np.flatnonzero(level == 0).tolist())
    covered = 0
    for nodes, src, dst, loc in sched:
        assert set(src.tolist()) <= seen                    # drivers are final
        assert torch.equal(nodes[loc], dst)                 # loc indexes into nodes
        seen |= set(nodes.tolist())
        covered += src.numel()
    assert covered == e.size(1) and len(seen) == n


# ---------------------------------------------------------------- propagation

def test_pi_sees_the_far_end_of_a_chain_deeper_than_k32():
    """One round reaches 100 levels; the K = 32 recurrent HGAT provably cannot."""
    n = 100
    x, t, ei = graph(chain(n), n)
    x.requires_grad_(True)
    h = enc().encode(x, t, ei)
    readout(h[0]).backward()                                # node 0 is the only PI
    assert x.grad[n - 1].abs().sum() > 0                    # the far end reaches it


def test_forward_sweep_keeps_sources_and_backward_keeps_sinks():
    x, t, ei = graph([(0, 2), (1, 2), (2, 3)], 4)
    e = enc()
    _, hid = e.encode(x, t, ei, return_hidden=True)
    h0, hf, hb = hid
    assert torch.equal(hf[[0, 1]], h0[[0, 1]])              # PIs: not updated forward
    assert not torch.allclose(hf[[2, 3]], h0[[2, 3]])
    assert torch.equal(hb[3], hf[3])                        # PO (no reader): not updated backward
    assert not torch.allclose(hb[[0, 1, 2]], hf[[0, 1, 2]])


def test_stem_hears_every_reader():
    # stem 1 (driven by PI 0) feeds readers 2, 3, 4, each feeding its own PO
    edges = [(0, 1), (1, 2), (1, 3), (1, 4), (2, 5), (3, 6), (4, 7)]
    x, t, ei = graph(edges, 8)
    x.requires_grad_(True)
    h = enc().encode(x, t, ei)
    readout(h[1]).backward()
    assert all(x.grad[r].abs().sum() > 0 for r in (2, 3, 4, 5, 6, 7))


def test_batch_equals_parts():
    a = graph(chain(9), 9, seed=1)
    b = graph([(0, 2), (1, 2), (2, 3), (1, 3)], 4, seed=2)
    e = enc().eval()
    ha, hb = e.encode(*a), e.encode(*b)
    x = torch.cat([a[0], b[0]])
    t = torch.cat([a[1], b[1]])
    ei = {r: torch.cat([a[2][r], b[2][r] + 9], 1) for r in (DRIVE, JUSTIFY)}
    h = e.encode(x, t, ei)
    assert torch.allclose(h[:9], ha, atol=1e-5) and torch.allclose(h[9:], hb, atol=1e-5)


def test_permutation_equivariant():
    rng = random.Random(3)
    n = 30
    edges = [(i, j) for j in range(4, n) for i in rng.sample(range(j), 2)]
    x, t, ei = graph(edges, n, seed=3)
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(0))
    inv = torch.empty_like(perm)
    inv[perm] = torch.arange(n)
    e = enc().eval()
    h = e.encode(x, t, ei)
    hp = e.encode(x[perm], t[perm], {r: inv[v] for r, v in ei.items()})
    assert torch.allclose(hp, h[perm], atol=1e-5)


def test_variable_sizes_and_rounds():
    e = enc(rounds=2)
    for n in (1, 2, 5, 40):
        x, t, ei = graph(chain(n), n)
        assert e.encode(x, t, ei).shape == (n, 16)
    _, hid = e.encode(*graph(chain(5), 5), return_hidden=True)
    assert len(hid) == 5                                    # H0 + 2 x (forward, backward)


def test_every_parameter_gets_gradient():
    rng = random.Random(4)
    n = 25
    edges = [(i, j) for j in range(3, n) for i in rng.sample(range(j), 2)]
    x, t, ei = graph(edges, n, seed=4)
    is_pi = torch.zeros(n, dtype=torch.bool)
    is_pi[:3] = True
    torch.manual_seed(0)
    pol = VectorPolicy(topo_encoder(IN))
    readout(pol(x, t, ei, is_pi).unsqueeze(-1)).backward()
    for name, p in pol.named_parameters():
        assert p.grad is not None and p.grad.abs().sum() > 0, name


def test_rejects_wrong_relations_and_width():
    with pytest.raises(ValueError):
        TopoHGATEncoder(IN, relations=(DRIVE,))
    x, t, ei = graph(chain(3), 3)
    with pytest.raises(ValueError):
        enc().encode(torch.randn(3, IN + 1), t, ei)


def test_parameter_count_is_close_to_the_baseline_encoder():
    from src.vector_policy import stage35_encoder
    topo = sum(p.numel() for p in topo_encoder(24).parameters())
    base = sum(p.numel() for p in stage35_encoder(24).parameters())
    assert 0.5 < topo / base < 2.0


# ---------------------------------------------------------------- generated circuits

def _bench(tmp_path, c):
    f = tmp_path / f"{c.name}.bench"
    f.write_text(c.text())
    return parse_bench(f)


@pytest.mark.parametrize("n", [3, 4, 6])
def test_multiplier_multiplies(tmp_path, n):
    from src.synth_circuits import mult
    b = _bench(tmp_path, mult(n))
    rng = random.Random(n)
    for _ in range(100):
        x, y = rng.randrange(2 ** n), rng.randrange(2 ** n)
        w = {f"a{i}": (x >> i) & 1 for i in range(n)}
        w.update({f"b{i}": (y >> i) & 1 for i in range(n)})
        o = eval_bench_words(b, w, 1)
        assert sum(o[b.outputs[k]] << k for k in range(len(b.outputs))) == x * y


def test_adder_and_comparator(tmp_path):
    from src.synth_circuits import cmp, rca
    a, c = _bench(tmp_path, rca(6)), _bench(tmp_path, cmp(6))
    rng = random.Random(0)
    for _ in range(100):
        x, y, ci = rng.randrange(64), rng.randrange(64), rng.randrange(2)
        w = {f"a{i}": (x >> i) & 1 for i in range(6)}
        w.update({f"b{i}": (y >> i) & 1 for i in range(6)})
        o = eval_bench_words(a, dict(w, cin=ci), 1)
        assert sum(o[a.outputs[k]] << k for k in range(7)) == x + y + ci
        o = eval_bench_words(c, w, 1)
        assert (o[c.outputs[0]], o[c.outputs[1]]) == (int(x > y), int(x == y))


def test_catalogue_is_deterministic_and_disjoint_from_iscas(tmp_path):
    from src.synth_circuits import VALIDATION, catalogue
    a, b = catalogue(), catalogue()
    assert {k: v.text() for k, v in a.items()} == {k: v.text() for k, v in b.items()}
    assert set(VALIDATION) <= set(a) and len(set(VALIDATION)) == len(VALIDATION)
    iscas = {p.stem for p in (ROOT / "circuits" / "iscas85").glob("*.bench")}
    assert not (set(a) & iscas) and all(k.startswith("syn_") for k in a)
    for c in a.values():
        _bench(tmp_path, c).topo_gates()                    # acyclic, parseable


# ---------------------------------------------------------------- trainer wiring

def test_stage6_hgat_policy_is_exactly_model_f():
    """--encoder hgat builds Stage 4.5's model: same params, same init, and the
    model-F checkpoint loads strictly."""
    import stage45_train as s45
    import stage6_train as s6
    for head in ("independent", "interaction"):
        a, b = s45.make_policy(head, 24, 0), s6.make_policy("hgat", head, 24, 0)
        sa, sb = a.state_dict(), b.state_dict()
        assert sa.keys() == sb.keys() and all(torch.equal(sa[k], sb[k]) for k in sa)
    ck = ROOT / "results" / "stage45" / "ckpt" / "independent_care_sur0.1_1c_5000_s0.pt"
    if ck.exists():
        st = torch.load(ck, map_location="cpu", weights_only=False)
        in_dim = st["state"]["encoder.input_proj.weight"].shape[1]
        s6.make_policy("hgat", "independent", in_dim, 0).load_state_dict(st["state"], strict=True)


def test_run_tag_names_encoder_and_data(monkeypatch):
    import stage6_train as s6
    seen = {}
    for name in ("OUT", "BUILD", "make_policy", "load_data"):    # restored after the test
        monkeypatch.setattr(s6.s45, name, getattr(s6.s45, name))
    monkeypatch.setattr(s6.s45, "main", lambda: seen.setdefault("argv", list(sys.argv)))
    monkeypatch.setattr(sys, "argv", ["x", "--encoder", "topo", "--data", "orig", "--", "--steps", "1"])
    s6.main()
    assert seen["argv"][-2:] == ["--tag", "_enc-topo_data-orig"]
