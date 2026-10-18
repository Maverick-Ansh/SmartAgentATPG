"""Stage 12: does box 2 reproduce box 1's main runs bit for bit, as far as box 1 got?

    python scripts/stage12_crossbox.py          # -> results/stage12/crossbox.json

Box 1 stopped at iterations 150-190 of 240 (results/stage12/logs_box1/). Its snapshots that reached main are
in results/stage12/ckpt_box1/ (iteration 80 of every run, 160 of seven). For each one, the box-2 snapshot of the
same run and iteration (build/stage12/ckpt/) must have the same generator policy hash, critic hash and selector
hash. Every `IT` line box 1 logged (every 5 iterations, rounded numbers, timing fields excluded) must equal box
2's line for the same iteration. Reads files only.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.determinism import state_sha256  # noqa: E402

OUT = ROOT / "results" / "stage12"
B1, B2 = OUT / "ckpt_box1", ROOT / "build" / "stage12" / "ckpt"
LOG1 = OUT / "logs_box1"
LOG2 = Path("/kaggle/working/logs12")


def hashes(p: Path) -> dict:
    ck = torch.load(p, map_location="cpu", weights_only=False)
    return dict(policy=state_sha256(ck["state"]), critic=state_sha256(ck["critic"]), selector=ck.get("selector_sha256"))


def it_lines(p: Path) -> dict:
    out = {}
    if not p.exists():
        return out
    for line in p.read_text().splitlines():
        if line.startswith("IT "):
            d = json.loads(line[3:])
            out[d["iter"]] = {k: v for k, v in d.items() if not k.startswith("s_")}
    return out


def main():
    snaps = {}
    for p in sorted(B1.glob("*_det_240_s*_at*.pt")):
        q = B2 / p.name
        if not q.exists():
            snaps[p.stem] = dict(box2="missing")
            continue
        a, b = hashes(p), hashes(q)
        snaps[p.stem] = dict(equal=a == b, box1={k: (v or "")[:16] for k, v in a.items()},
                             box2={k: (v or "")[:16] for k, v in b.items()})
    logs = {}
    for f in sorted(LOG1.glob("20_s*_*.txt")):
        a, b = it_lines(f), it_lines(LOG2 / f.name)
        common = sorted(set(a) & set(b))
        diff = [i for i in common if a[i] != b[i]]
        logs[f.stem] = dict(box1_last=max(a) if a else None, compared=len(common), differ=diff[:5], equal=not diff and bool(common))
    out = dict(snapshots=snaps, logs=logs,
               all_snapshots_equal=bool(snaps) and all(v.get("equal") for v in snaps.values()),
               all_logs_equal=bool(logs) and all(v["equal"] for v in logs.values()))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "crossbox.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("all_snapshots_equal", "all_logs_equal")}),
          {k: v.get("equal") for k, v in snaps.items()})
    print("CROSSBOX12_DONE")


if __name__ == "__main__":
    main()
