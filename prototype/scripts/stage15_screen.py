"""Stage 17: the M0@10 screen on a new design, keeping each DETECTED cube's care mask.

    python scripts/stage15_screen.py --circuit n17_s38417 --flow techmap --sample 10000 --shard 0/4

Same records as Stage 14's screen (stage14_screen.py: PODEM with 10 backtracks, every DETECTED
cube verified under 0-fill and 1-fill, idx = position in `fault.enumerate_faults(g)`), plus
`care` (one char per PI in pi_order, "1" = assigned by PODEM). With the care mask in the
record, adaptation needs no second PODEM run: target = `vector` (the 0-filled cube), care
bits = `care`.

--sample N: a design with more than N faults is screened on a fixed sample of N fault
indices, `sorted(random.Random(--sample-seed).sample(range(F), N))`, registered in
results/stage15_18/protocol.md before any screen ran. The fault universe of every design is
recorded in the header (faults, sampled, sample_md5 over the index list).
-> results/stage15_18/screen/<flow>/<circuit>_s<i>of<n>.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src.fault import enumerate_faults  # noqa: E402
from src.hybrid_podem import GuidedPodem, solve  # noqa: E402
from stage13_bench import git_commit  # noqa: E402
from stage15_common import OUT, load_graph, md5, netlist_json  # noqa: E402


def fault_sample(n_faults: int, n: int, seed: int):
    if not n or n_faults <= n:
        return list(range(n_faults))
    return sorted(random.Random(seed).sample(range(n_faults), n))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--circuit", required=True)
    ap.add_argument("--flow", default="techmap")
    ap.add_argument("--fast-limit", type=int, default=10)
    ap.add_argument("--timeout", type=float, default=60.0)
    ap.add_argument("--sample", type=int, default=0)
    ap.add_argument("--sample-seed", type=int, default=17)
    ap.add_argument("--shard", default="0/1")
    a = ap.parse_args()
    c = a.circuit
    t0 = time.perf_counter()
    g = load_graph(c, a.flow)
    faults = enumerate_faults(g)
    universe = fault_sample(len(faults), a.sample, a.sample_seed)
    umd5 = hashlib.md5(",".join(map(str, universe)).encode()).hexdigest()
    gp = GuidedPodem(g, "level")
    si, sn = (int(x) for x in a.shard.split("/"))
    idx = universe[si::sn]
    out = OUT / "screen" / a.flow / f"{c}_s{si}of{sn}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {json.loads(line)["idx"] for line in out.read_text().splitlines() if '"kind": "fault"' in line}
    with out.open("a") as f:
        if not done:
            f.write(json.dumps(dict(kind="header", circuit=c, flow=a.flow, fast_limit=a.fast_limit,
                                    timeout_s=a.timeout, nodes=g.num_nodes, pis=len(g.pis), pos=len(g.pos),
                                    faults=len(faults), sampled=len(universe), sample_seed=a.sample_seed,
                                    sample_cap=a.sample, sample_md5=umd5, netlist_md5=md5(netlist_json(c, a.flow)),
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
            if n % 500 == 0:
                f.flush()
                print(c, a.flow, a.shard, n, "/", len(idx), f"{time.perf_counter() - t0:.0f}s", flush=True)
    print("SCREEN15_DONE", c, a.flow, a.shard, len(faults), len(universe), f"{time.perf_counter() - t0:.0f}s",
          flush=True)


if __name__ == "__main__":
    main()
