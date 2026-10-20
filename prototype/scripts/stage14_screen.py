"""Stage 14 confirmation: the M0@10 screen over EVERY fault of a circuit in another netlist flow.

    python scripts/stage14_screen.py --circuit c3540 --flow gates --shard 0/2
    python scripts/stage14_screen.py --circuit r8_b14 --source r8 --flow gates --shard 1/4

Writes FAST records exactly like Stage 13's addendum A (stage13_bench --all-faults
--escalated-only): one per fault of `fault.enumerate_faults(g)`, idx = its position, PODEM with
10 backtracks, every DETECTED cube verified under 0-fill and 1-fill. -> results/stage14/screen/
<flow>/<circuit>_s<i>of<n>.jsonl. The faults it leaves open are the evaluation set of
results/stage14/protocol.md's confirmation addendum; the ones it detects are the adaptation pool.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src.fault import enumerate_faults  # noqa: E402
from src.hybrid_podem import GuidedPodem, solve  # noqa: E402
from stage13_bench import git_commit  # noqa: E402
from stage14_bench import load_graph  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--circuit", required=True)
    ap.add_argument("--source", default="iscas85", choices=("iscas85", "r8"))
    ap.add_argument("--flow", default="gates")
    ap.add_argument("--fast-limit", type=int, default=10)
    ap.add_argument("--timeout", type=float, default=60.0)
    ap.add_argument("--shard", default="0/1")
    a = ap.parse_args()
    c = a.circuit
    t0 = time.perf_counter()
    g = load_graph(c, a.source, a.flow)
    faults = enumerate_faults(g)
    gp = GuidedPodem(g, "level")
    si, sn = (int(x) for x in a.shard.split("/"))
    idx = list(range(len(faults)))[si::sn]
    out = ROOT / "results" / "stage14" / "screen" / a.flow / f"{c}_s{si}of{sn}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {json.loads(line)["idx"] for line in out.read_text().splitlines() if '"kind": "fault"' in line}
    with out.open("a") as f:
        if not done:
            f.write(json.dumps(dict(kind="header", circuit=c, flow=a.flow, source=a.source, fast_limit=a.fast_limit,
                                    timeout_s=a.timeout, nodes=g.num_nodes, pis=len(g.pis), faults=len(faults),
                                    shard=a.shard, n_idx=len(idx), commit=git_commit(),
                                    host=os.uname().nodename if hasattr(os, "uname") else "")) + "\n")
        for n, i in enumerate(idx):
            if i in done:
                continue
            flt = faults[i]
            r = solve(gp, flt, a.fast_limit, timeout_s=a.timeout)
            rec = dict(kind="fault", circuit=c, idx=i, fault=flt.describe(g), node=flt.node,
                       stuck_at=int(flt.stuck_at), branch_to=flt.branch_to, method="FAST", limit=a.fast_limit,
                       **r.as_dict())
            rec["total_ms"] = rec["podem_ms"] + rec["verify_ms"]
            f.write(json.dumps(rec) + "\n")
            if n % 2000 == 0:
                f.flush()
                print(c, a.shard, n, "/", len(idx), f"{time.perf_counter() - t0:.0f}s", flush=True)
    print("SCREEN14_DONE", c, a.flow, a.shard, len(faults), f"{time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
