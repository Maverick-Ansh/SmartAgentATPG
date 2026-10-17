"""Stage 9: the soft activation term (soft_sim.detect_and_activation, stage45_train --activation)."""

from __future__ import annotations

import itertools
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from src.fault import enumerate_faults
from src.podem import to_pattern
from src.simulate import simulate
from src.soft_sim import SoftCircuit

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from test_soft_sim import iscas, toy  # noqa: E402


def exact_activation(g, f, bits) -> float:
    """1 when the good value on the fault's net differs from its stuck value."""
    return float(simulate(g, to_pattern(g, bits))[f.node] != int(f.stuck_at))


@pytest.fixture(scope="module")
def c17():
    g = iscas("c17")
    return g, SoftCircuit(g), enumerate_faults(g)


@pytest.fixture(scope="module")
def c432():
    g = iscas("c432")
    return g, SoftCircuit(g), enumerate_faults(g)


def test_activation_binary_exact_c17_exhaustive(c17):
    g, sc, fs = c17
    for bits in itertools.product((0, 1), repeat=len(sc.pi_ids)):
        p = torch.tensor([bits], dtype=torch.float32).expand(len(fs), -1).contiguous()
        _, a = sc.detect_and_activation(p, fs)
        assert a.tolist() == [exact_activation(g, f, bits) for f in fs]


def test_activation_binary_exact_c432_sample(c432):
    g, sc, fs = c432
    rng = random.Random(9)
    sel = rng.sample(fs, 200)
    for _ in range(3):
        v = [rng.randint(0, 1) for _ in sc.pi_ids]
        p = torch.tensor([v], dtype=torch.float32).expand(len(sel), -1).contiguous()
        s, a = sc.detect_and_activation(p, sel)
        assert a.tolist() == [exact_activation(g, f, v) for f in sel]
        assert torch.equal(s, sc.detect_prob(p, sel))


def test_detection_part_is_bit_identical_at_fractional_p(c432):
    """The extra output does not change the surrogate the trainer already uses."""
    g, sc, fs = c432
    sel = random.Random(3).sample(fs, 64)
    torch.manual_seed(0)
    p = torch.rand(len(sel), len(sc.pi_ids))
    s, a = sc.detect_and_activation(p, sel)
    assert torch.equal(s, sc.detect_prob(p, sel))
    assert a.min() >= 0 and a.max() <= 1


def test_activation_exact_on_fanout_free_toy_fractional_p():
    """Fanout-free: the independence assumption holds, so a is the true probability."""
    g = toy()
    sc = SoftCircuit(g)
    torch.manual_seed(1)
    p = torch.rand(1, 3)
    for f in enumerate_faults(g):
        want = 0.0
        for bits in itertools.product((0, 1), repeat=3):
            w = 1.0
            for pi, b in zip(p[0].tolist(), bits):
                w *= pi if b else 1 - pi
            want += w * exact_activation(g, f, bits)
        assert float(sc.detect_and_activation(p, [f])[1][0]) == pytest.approx(want, abs=1e-6)


def test_activation_loss_has_gradient_on_the_sites_cone(c17):
    g, sc, fs = c17
    torch.manual_seed(2)
    logits = torch.randn(len(fs), len(sc.pi_ids), requires_grad=True)
    _, a = sc.detect_and_activation(torch.sigmoid(logits), fs)
    (-torch.log(a + 1e-6)).sum().backward()
    assert torch.isfinite(logits.grad).all() and logits.grad.abs().sum() > 0


def test_surrogate_parts_matches_call(c17):
    """stage45_train.Surrogate.parts returns exactly __call__'s surrogate loss."""
    import stage45_train as s45
    g, _, fs = c17
    sur = s45.Surrogate({"c17": SimpleNamespace(graph=g)}, torch.device("cpu"), "cpu", one_circuit=True)
    items = [SimpleNamespace(circuit="c17", fault=f) for f in fs[:8]]
    P = len(SoftCircuit(g).pi_ids)
    b = {"pi_graph": torch.arange(len(items)).repeat_interleave(P)}
    torch.manual_seed(3)
    logits = torch.randn(len(items) * P)
    sl0, s0 = sur(logits, b, items)
    sl1, s1, al, am = sur.parts(logits, b, items)
    assert torch.equal(sl0, sl1) and torch.equal(s0, s1)
    assert torch.isfinite(al) and am.shape == s0.shape


def test_trainer_refuses_activation_without_surrogate(monkeypatch):
    import stage45_train as s45
    monkeypatch.setattr(sys, "argv", ["x", "--activation", "0.1", "--steps", "1"])
    with pytest.raises(ValueError, match="needs --surrogate"):
        s45.main()


def test_run_name_unchanged_without_activation():
    """--activation 0 (the default) leaves every earlier run name, hence checkpoint path, as it was."""
    src = (ROOT / "scripts" / "stage45_train.py").read_text(encoding="utf-8")
    assert "f\"{'_act' + str(a.activation) if a.activation else ''}\"" in src
