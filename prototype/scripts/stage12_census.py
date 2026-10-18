"""Stage 12: census of the generator start on the x7gm training pool.

    python scripts/stage12_census.py [--samples 8] [--det on]

For every pool fault (Stage 8's x7gm training list, 23,898 faults on 82 circuits): does the start's
deterministic vector detect it, and how many of `--samples` sampled vectors do (exact simulation,
stage5_ppo's stochastic_eval, Stage 11's census seed). Per circuit, the mean sample rate initialises
every arm's recent-miss table (arm B selects with it, arm C sees it, arm A logs it). Training faults
only. Also re-simulates every pool target. Writes results/stage12/census.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import stage11_marl as m11  # noqa: E402
import stage12_marl as m12  # noqa: E402
from src.determinism import MODES, configure, state_sha256  # noqa: E402

SEED = 5000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--det", default="on", choices=MODES)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    det = configure(a.det)
    import torch
    from src.adversary import FaultPool
    from src.circuit_adversary import CircuitPool
    from src.ppo_atpg import ExactReward
    from stage5_ppo import stochastic_eval
    if not torch.cuda.is_available():
        a.device = "cpu"
    torch.set_num_threads(1)
    t0 = time.time()
    circuits, train, _val, _r8, forbid_keys, forbid_c, data_rec = m12.load_data("census")
    dev = torch.device(a.device)
    cdev = {c: ct.to(dev) for c, ct in circuits.items()}
    in_dim = circuits["c17"].x_struct.size(1) + train[0].fault_x.size(1)
    model, _ck = m11.load_gen_start(m12.GEN_START, in_dim, circuits["c17"].x_struct.size(1), dev)
    reward = ExactReward(circuits)
    pool = FaultPool(train, circuits, forbid_keys=forbid_keys, forbid_circuits=forbid_c)
    cpool = CircuitPool(pool, circuits)
    verified = pool.verify_targets(reward)
    t1 = time.time()
    with torch.no_grad():
        s = stochastic_eval(model, None, pool.items, cdev, dev, reward, a.samples, seed=SEED)
    secs = time.time() - t1
    rate = [c / a.samples for c in s["sample_counts"]]
    miss = cpool.census_miss(rate).tolist()
    out = dict(gen=str(m12.GEN_START.relative_to(ROOT)), gen_md5=m12.GEN_START_MD5,
               gen_policy=state_sha256(model.policy.state_dict()), pool_sha256=pool.sha256(),
               cpool_sha256=cpool.sha256(), n=len(pool), verified=verified, data=data_rec, samples=a.samples,
               seed=SEED, determinism=det, det=s["det"], sample_det=s["sample_det"], best_of_m=s["best_of_m"],
               all_fail=sum(1 for c in s["sample_counts"] if c == 0) / len(pool),
               all_pass=sum(1 for c in s["sample_counts"] if c == a.samples) / len(pool),
               seconds=round(secs, 1), load_seconds=round(t1 - t0, 1),
               keys=[list(k) for k in pool.keys], circuits=pool.circuit_names,
               circuit_id=pool.circuit_id.tolist(), det_bits=s["det_bits"], sample_rate=rate,
               per_circuit={c: dict(family=cpool.family[i], flow=cpool.flow[i], size=cpool.size[i],
                                    n=len(cpool.members[i]), miss=round(miss[i], 5),
                                    det=round(sum(int(s["det_bits"][j]) for j in cpool.members[i]) / len(cpool.members[i]), 5),
                                    **{k: v for k, v in cpool.meta[i].items() if k in
                                       ("nodes", "gates", "depth", "pis", "pos", "xor_share", "gate_types")})
                            for i, c in enumerate(cpool.names)})
    m12.OUT.mkdir(parents=True, exist_ok=True)
    m12.CENSUS.write_text(json.dumps(out))
    print(f"census: {len(pool)} faults ({verified} targets verified), det {s['det']:.4f}, sample {s['sample_det']:.4f}, "
          f"all-fail {out['all_fail']:.4f}, all-pass {out['all_pass']:.4f}, {secs:.0f}s", flush=True)
    lo = sorted(out["per_circuit"].items(), key=lambda kv: -kv[1]["miss"])[:8]
    print("hardest circuits (miss):", [(c, v["miss"]) for c, v in lo], flush=True)
    print("CENSUS12_DONE", flush=True)


if __name__ == "__main__":
    main()
