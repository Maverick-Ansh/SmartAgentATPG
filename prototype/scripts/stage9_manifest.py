"""Stage 9 checkpoint manifest: every checkpoint Stage 9 trained or compared against.

    python scripts/stage9_manifest.py          # -> results/stage9/ckpt_manifest.json

Per file: path, size, md5, sha256, the full training arguments stored in it (the exact
configuration: the job files in box/jobs9/ are the commands), best step, and which weights it
holds. Stage 9 checkpoints are read from build/stage9/ckpt on the box and from
results/stage9/ckpt once committed (the same bytes; the md5 is the check).
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "stage9"
P = "independent_care_sur0.1_1c_"
REFERENCE = ([f"results/stage7/ckpt/{P}5000_s0_enc-topo_data-gatesmix{s}.pt" for s in ("", "_at1250")] +
             [f"results/stage8/ckpt/{P}5000_s{k}_enc-topo_data-gatesmix{s}.pt" for k in (1, 2) for s in ("", "_at1250")] +
             [f"results/stage6_5/ckpt/{P}10000_s{k}_enc-topo_data-syn_at2500.pt" for k in range(3)] +
             [f"results/stage6/ckpt/{P}5000_s{k}_enc-topo_data-syn.pt" for k in range(3)])


def entry(p: Path, role: str) -> dict:
    b = p.read_bytes()
    ck = torch.load(p, map_location="cpu", weights_only=False)
    return dict(path=str(p.relative_to(ROOT)), role=role, bytes=len(b), md5=hashlib.md5(b).hexdigest(),
                sha256=hashlib.sha256(b).hexdigest(), best_step=ck.get("best_step"), step=ck.get("step"),
                holds=["best-on-validation (state)"] + (["raw (current)"] if ck.get("current") is not None else []),
                params=int(sum(v.numel() for v in ck["state"].values())), args=ck.get("args"))


def main():
    rows = []
    d9 = ROOT / "build" / "stage9" / "ckpt"
    if not d9.exists():
        d9 = OUT / "ckpt"
    for p in sorted(d9.glob("*.pt")):
        role = "Stage 9: act" if "_act" in p.stem else ("Stage 9: gatesmix seed-1 rerun" if "_rerun" in p.stem else "Stage 9")
        rows.append(entry(p, role + (" snapshot" if re.search(r"_at\d+$", p.stem) else "")))
    for r in REFERENCE:
        p = ROOT / r
        if p.exists():
            rows.append(entry(p, "committed baseline / reference"))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "ckpt_manifest.json").write_text(json.dumps(rows, indent=1, default=str))
    print(len(rows), "checkpoints")


if __name__ == "__main__":
    main()
