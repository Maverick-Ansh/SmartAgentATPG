"""Stage 4.5 changes made after its last full test run (Stage4_5.md section 11):

  1. the surrogate on the CPU, scored on one circuit per step
     (`stage45_train.Surrogate(sim_device="cpu", one_circuit=True)`)
  2. the failure script's `--ckpt` (re-scoring a preserved checkpoint)

Model F was trained with (1); Stage 5's near-miss analysis builds on (2).
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from src.dataset import DRIVE, JUSTIFY
from src.fault import enumerate_faults
from src.graph_builder import build_graph
from src.vector_data import build_examples, circuit_tensors, collate
from src.yosys_parser import load_netlist, synthesize

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import stage45_train as h  # noqa: E402

REL = (DRIVE, JUSTIFY)
SMALL_V = """
module small (input wire a, input wire b, input wire c, output wire y, output wire w);
    assign y = (a & b) ^ c;
    assign w = a | c;
endmodule
"""


@pytest.fixture(scope="module")
def two_circuits(request, tmp_path_factory):
    synth = request.getfixturevalue("synth")
    g1 = synth("c17", "techmap")[0]
    d = tmp_path_factory.mktemp("small")
    (d / "small.v").write_text(SMALL_V)
    g2 = build_graph(load_netlist(synthesize(d / "small.v", d / "small.json", flow="techmap")),
                     flow="techmap")
    cts = {g.name: circuit_tensors(g) for g in (g1, g2)}
    exs = {n: [e for e in build_examples(ct, enumerate_faults(ct.graph)) if e.status == "detected"]
           for n, ct in cts.items()}
    return cts, exs


def mixed_batch(cts, exs):
    a, b = list(cts)
    items = [exs[a][0], exs[b][0], exs[a][1], exs[b][1], exs[a][2], exs[b][2], exs[a][3]]
    return items


def test_one_circuit_surrogate_scores_only_the_first_examples_circuit(two_circuits):
    cts, exs = two_circuits
    items = mixed_batch(cts, exs)
    torch.manual_seed(0)
    b = collate(items, cts, REL)
    logits = torch.randn(b["pi_graph"].numel(), requires_grad=True)
    full = h.Surrogate(cts, torch.device("cpu"))
    one = h.Surrogate(cts, torch.device("cpu"), sim_device="cpu", one_circuit=True)
    lf, sf = full(logits, b, items)
    lo, so = one(logits, b, items)
    first = [i for i, e in enumerate(items) if e.circuit == items[0].circuit]
    assert so.numel() == len(first) == 4 and sf.numel() == len(items)
    assert torch.allclose(so, sf[first], atol=1e-6)
    assert float(lo) == pytest.approx(float(-torch.log(sf[first] + 1e-6).mean()), abs=1e-5)
    lo.backward()
    counts = torch.bincount(b["pi_graph"], minlength=len(items)).tolist()
    grads = torch.split(logits.grad, counts)
    for i, gi in enumerate(grads):
        if i in first:
            assert torch.isfinite(gi).all()
        else:
            assert float(gi.abs().sum()) == 0.0          # other circuit: not scored this step


def test_one_circuit_surrogate_is_unbiased_over_the_draw(two_circuits):
    """The circuit is the one of the batch's first example, which is drawn with
    probability equal to its share of the batch: averaged over that draw, the
    one-circuit loss equals the full-batch mean."""
    cts, exs = two_circuits
    items = mixed_batch(cts, exs)
    b = collate(items, cts, REL)
    logits = torch.randn(b["pi_graph"].numel(), generator=torch.Generator().manual_seed(3))
    full = h.Surrogate(cts, torch.device("cpu"))
    one = h.Surrogate(cts, torch.device("cpu"), sim_device="cpu", one_circuit=True)
    lf, _ = full(logits, b, items)
    # rotate each example to the front: each circuit is first with probability n_c / n
    exp = 0.0
    for i in range(len(items)):
        order = [i] + [j for j in range(len(items)) if j != i]
        it2 = [items[j] for j in order]
        b2 = collate(it2, cts, REL)
        counts = torch.bincount(b["pi_graph"], minlength=len(items)).tolist()
        parts = torch.split(logits, counts)
        l2, _ = one(torch.cat([parts[j] for j in order]), b2, it2)
        exp += float(l2) / len(items)
    assert exp == pytest.approx(float(lf), rel=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU for the cross-device path")
def test_cpu_surrogate_returns_the_loss_on_the_logits_device(two_circuits):
    cts, exs = two_circuits
    items = mixed_batch(cts, exs)
    dev = torch.device("cuda:0")
    cdev = {c: ct.to(dev) for c, ct in cts.items()}
    b = collate(items, cdev, REL, dev)
    logits = torch.randn(b["pi_graph"].numel(), device=dev, requires_grad=True)
    one = h.Surrogate(cdev, dev, sim_device="cpu", one_circuit=True)
    loss, s = one(logits, b, items)
    assert loss.device == dev and s.device.type == "cpu"
    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
    ref, _ = h.Surrogate(cdev, dev, one_circuit=True)(logits.detach(), b, items)
    assert float(loss) == pytest.approx(float(ref), rel=1e-4)


HAVE_DATA = (ROOT / "build" / "stage4" / "c1355.pt").exists()


@pytest.mark.skipif(not HAVE_DATA, reason="needs the rebuilt Stage 4 dataset (build/stage4)")
@pytest.mark.parametrize("run,ckpt", [
    ("stage4_hgat_care_s0", "results/stage4/ckpt/hgat_care_s0.pt"),
    ("independent_care_sur0.1_1c_5000_s0", "results/stage45/ckpt/independent_care_sur0.1_1c_5000_s0.pt"),
])
def test_failure_script_with_ckpt_reproduces_the_stored_report(run, ckpt, tmp_path):
    """Re-run `stage45_failures.py --ckpt` on a preserved checkpoint (a Stage 4
    one without a 'head' argument, and model F): the per-set failure tables
    must equal the ones stored in results/stage45/."""
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "stage45_failures.py"), "--run", run,
                        "--ckpt", str(ROOT / ckpt), "--out", str(tmp_path),
                        "--device", "cuda:0" if torch.cuda.is_available() else "cpu"],
                       cwd=ROOT, capture_output=True, text=True, timeout=1500)
    assert r.returncode == 0, r.stderr[-2000:]
    new = json.loads((tmp_path / f"failures_{run}.json").read_text())
    old = json.loads((ROOT / "results" / "stage45" / f"failures_{run}.json").read_text())
    for name, s in old["sets"].items():
        assert new["sets"][name]["failed"] == s["failed"], name
        assert new["sets"][name]["table"] == s["table"], name
