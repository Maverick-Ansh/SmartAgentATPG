"""Stage 10: the switches for reproducible training, and the hashes that check it.

Stage 9 found that retraining gatesmix with the same seed, code and data moves R8 by up
to 4.2 points. The suspects are the CUDA atomics in the message passing: `index_add_`
in `segment_softmax` and in every sweep's aggregation (src/topo_encoder.py, src/hgat.py)
and in `vector_loss`. A float sum done with atomics depends on the order the threads
land in, so the same inputs can give a different last bit, and training amplifies it.

    configure("on")     torch.use_deterministic_algorithms(True), cuDNN deterministic,
                        CUBLAS_WORKSPACE_CONFIG=:4096:8 (cuBLAS needs a fixed workspace)
    configure("warn")   the same, but an op without a deterministic kernel only warns
                        (lists the offenders instead of stopping the run)
    configure("off")    PyTorch's defaults (what every earlier stage trained with)

Call it before the first CUDA operation: cuBLAS reads the workspace setting when it
creates its handle. Every other random source in this code base is already explicit:
`random.Random(seed)` streams for batches and fault draws, `torch.Generator` for
sampled vectors, `torch.manual_seed` before model construction, no dropout, no
DataLoader workers.

`state_sha256` hashes tensors exactly (dtype, shape and raw bytes, keys sorted), so two
runs agree only if every bit of every parameter agrees.
"""

from __future__ import annotations

import hashlib
import os
from typing import Dict

import torch

MODES = ("off", "on", "warn")


def configure(mode: str = "off") -> Dict[str, object]:
    if mode not in MODES:
        raise ValueError(f"determinism mode {mode!r} not in {MODES}")
    if mode == "off":
        torch.use_deterministic_algorithms(False)
    else:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=(mode == "warn"))
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    return dict(mode=mode, deterministic=torch.are_deterministic_algorithms_enabled(),
                warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
                cublas_workspace=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
                pythonhashseed=os.environ.get("PYTHONHASHSEED"))


def _update(h, key: str, t: torch.Tensor):
    t = t.detach().to("cpu").contiguous()
    h.update(key.encode())
    h.update(str(t.dtype).encode())
    h.update(str(tuple(t.shape)).encode())
    h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes() if t.numel() else b"")


def state_sha256(state: Dict[str, torch.Tensor]) -> str:
    """Exact hash of a state dict: every key, dtype, shape and raw byte."""
    h = hashlib.sha256()
    for k in sorted(state):
        if torch.is_tensor(state[k]):
            _update(h, k, state[k])
    return h.hexdigest()


def optimizer_sha256(opt: torch.optim.Optimizer) -> str:
    """Exact hash of an optimizer's per-parameter state (Adam moments and step counts)."""
    h = hashlib.sha256()
    sd = opt.state_dict()
    for pid in sorted(sd["state"]):
        for k in sorted(sd["state"][pid]):
            v = sd["state"][pid][k]
            if torch.is_tensor(v):
                _update(h, f"{pid}.{k}", v)
            else:
                h.update(f"{pid}.{k}={v!r}".encode())
    for g in sd["param_groups"]:
        h.update(repr(sorted((k, v) for k, v in g.items() if k != "params")).encode())
    return h.hexdigest()


def max_abs_diff(a: Dict[str, torch.Tensor], b: Dict[str, torch.Tensor]) -> float:
    if a.keys() != b.keys():
        raise ValueError("state dicts have different keys")
    return max((float((a[k].detach().cpu().double() - b[k].detach().cpu().double()).abs().max())
                for k in a if torch.is_tensor(a[k]) and a[k].numel()), default=0.0)
