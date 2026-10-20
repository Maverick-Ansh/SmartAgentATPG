"""Write box job files (box/jobs15/*.job) for Stage 16 and Stage 17 from the frozen recipe.

    python scripts/stage15_make_jobs.py s16 --recipe "--steps 100 --det off --max-val 150 --eval-at 0,final"
    python scripts/stage15_make_jobs.py s17 --recipe "..."     (after the N17 screens: reads their counts)

Job names sort by priority; `# needs:` lines chain a bench to its adaptation. Adaptation jobs
alternate the two GPUs. K_min = 34 and the strict pool >= 500 rule (protocol) decide which
circuits are adapted; the others run the frozen twins only.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

JOBS = ROOT / "box" / "jobs15"
K_MIN = 34
# escalated counts of the unseen suite (Stage 13 addendum A / Stage 14 addendum B screens), protocol.md
ESC = {
    "techmap": dict(c2670=66, c3540=346, c5315=85, c6288=489, c7552=343, r8_b04=112, r8_b07=78, r8_b11=327,
                    r8_b12=30, r8_b14=696, r8_s1196=24, r8_s13207=92, r8_s1423=37, r8_s15850=347, r8_s5378=10,
                    r8_s641=6, r8_s9234=309),
    "gates": dict(c2670=3, c3540=189, c5315=17, c6288=272, c7552=146, r8_b04=55, r8_b07=34, r8_b11=17, r8_b12=46,
                  r8_b14=1203, r8_s1196=30, r8_s13207=48, r8_s1423=4, r8_s1488=1, r8_s15850=50, r8_s5378=1,
                  r8_s641=2, r8_s9234=72),
}
FLOW = {"techmap": "tm", "gates": "g"}


def shards(n):
    return 4 if n > 900 else 3 if n > 600 else 2 if n > 300 else 1


def write(name, body, needs=()):
    JOBS.mkdir(parents=True, exist_ok=True)
    head = f"# needs: {' '.join(needs)}\n" if needs else ""
    (JOBS / f"{name}.job").write_text(head + body + "\n", newline="\n")


def adapt_and_bench(tag, c, flow, n_esc, seeds, recipe, gpu_counter, prio_ad, prio_bn, ad_tag, cap=0, bn_tag=None):
    jobs = []
    for s in seeds:
        gpu = gpu_counter[0] % 2
        gpu_counter[0] += 1
        ad = f"{prio_ad}_ad_{tag}_{c}_{FLOW[flow]}_s{s}"
        cache = "cold" if s == seeds[0] else "warm"
        write(ad, f"python scripts/stage15_adapt.py --circuit {c} --flow {flow} --strict --seed {s} "
                  f"--device cuda:{gpu} --tag {ad_tag} --cache {cache} {recipe}")
        ck = f"results/stage15_18/ckpt/{ad_tag}/{c}_{flow}_strict_s{s}.pt"
        k = shards(min(n_esc, cap) if cap else n_esc)
        # seed 0's pass also re-runs SC / SCX (memo: one search): same-pass runtime ratios, and a full
        # reproduction check of the reused classical records
        methods = "SC SCX Sba Sbsa SbsaX" if s == seeds[0] and tag == "s16" else "Sba Sbsa SbsaX"
        for i in range(k):
            write(f"{prio_bn}_bn_{tag}_{c}_{FLOW[flow]}_s{s}_{i}of{k}",
                  f"python scripts/stage15_bench.py --circuit {c} --flow {flow} --methods {methods} "
                  f"--adapted {ck} --tag {bn_tag or tag}_s{s} --shard {i}/{k}"
                  + (f" --esc-cap {cap}" if cap else ""), needs=[ad])
        jobs.append(ad)
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("s16", "s17"))
    ap.add_argument("--recipe", required=True)
    a = ap.parse_args()
    gpu = [0]
    if a.what == "s16":
        for flow, esc in ESC.items():
            for c, n in sorted(esc.items(), key=lambda kv: -kv[1]):
                if n >= K_MIN:
                    adapt_and_bench("s16", c, flow, n, [0, 1, 2], a.recipe, gpu, 40, 50, "s16")
                elif flow == "gates":       # Stage 14 ran no SbsX on gates: the frozen twin of SbsaX
                    write(f"55_bn_s16fz_{c}_g", f"python scripts/stage15_bench.py --circuit {c} --flow gates "
                                                f"--methods SbsX --tag s16_frozen")
        return
    # s17: counts from the N17 screens; benches on the addendum-B sample (<= 400 escalated per design-flow)
    from stage15_common import ESC_CAP, screen_records
    from src.hybrid_podem import DETECTED, PROVEN_UNTESTABLE
    for flow in ("techmap", "gates"):
        for raw in ("b15_1", "b17", "s35932", "s38417"):
            c = f"n17_{raw}"
            recs = screen_records(c, flow)
            n = sum(r["status"] not in (DETECTED, PROVEN_UNTESTABLE) for r in recs.values())
            k = shards(min(n, ESC_CAP))
            for i in range(k):
                for prio, meth, tg in ((62, "SC SCX Sbs SbsX", "n17cap_base"), (72, "Sb M0", "n17cap_base2")):
                    write(f"{prio}_bn_{tg}_{raw}_{FLOW[flow]}_{i}of{k}",
                          f"python scripts/stage15_bench.py --circuit {c} --flow {flow} --methods {meth} "
                          f"--tag {tg} --shard {i}/{k} --esc-cap {ESC_CAP}")
            pool = sum(r["status"] == DETECTED for r in recs.values())
            print(c, flow, "escalated", n, "pool", pool, "adapt" if n >= K_MIN and pool >= 500 else "frozen twin")
            if n >= K_MIN and pool >= 500:
                adapt_and_bench("n17", c, flow, n, [0, 1, 2], a.recipe, gpu, 45, 63, "n17", cap=ESC_CAP,
                                bn_tag="n17cap")


if __name__ == "__main__":
    main()
