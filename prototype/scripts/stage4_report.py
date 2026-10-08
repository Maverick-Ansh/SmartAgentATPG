"""Collect results/stage4/*.json into results/stage4/summary.md (tables only).

    python scripts/stage4_report.py
"""

from __future__ import annotations

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results" / "stage4"
ORDER = ["hgat", "drive-only", "justify-only", "no-graph", "random-hgat"]
LETTER = {"no-graph": "A", "hgat": "B", "drive-only": "C", "justify-only": "D", "random-hgat": "E"}


def ms(xs, pct=True):
    xs = [x for x in xs if x is not None]
    if not xs:
        return "-"
    f = (lambda v: f"{100 * v:.1f}") if pct else (lambda v: f"{v:.3f}")
    if len(xs) == 1:
        return f(xs[0])
    return f"{f(statistics.mean(xs))} ± {f(statistics.stdev(xs))}"


def pooled(res, prefix):
    rows = [(v["n"], v) for k, v in res.items() if k.startswith(prefix) and v.get("n")]
    n = sum(r[0] for r in rows)
    return {m: sum(r[0] * r[1][m] for r in rows) / n for m in ("detection", "exact", "cube")} | {"n": n}


def main():
    base = json.loads((RES / "baselines.json").read_text())
    runs = [json.loads(p.read_text()) for p in sorted(RES.glob("*_s*.json"))
            if not p.name.startswith(("analysis_", "latency_"))]
    groups = defaultdict(list)
    for r in runs:
        groups[(r["args"]["variant"], r["args"]["loss"])].append(r)
    out = []
    w = out.append

    w("## PODEM teacher (techmap flow, uncollapsed stem + branch faults)\n")
    w("| circuit | nodes | PIs | POs | faults | used | detected | redundant | aborted | backtrack limit | s |")
    w("|---|---|---|---|---|---|---|---|---|---|---|")
    for c, s in sorted(base["podem"].items(), key=lambda kv: int(kv[0][1:])):
        w(f"| {c} | {s['nodes']} | {s['pis']} | {s['pos']} | {s['faults_total']} | {s['faults_used']} | "
          f"{s['detected']} | {s['redundant']} | {s['aborted']} | {s['backtrack_limit']} | {s['seconds']} |")
    w(f"\nSplit sizes: {json.dumps(base['sizes'])}\n")

    w("## Ablations: detection rate (%) by simulation, mean ± sd over seeds\n")
    w("| | variant | loss | seeds | test-fault det | test-fault cube | held-out circuits det (pooled) | "
      "held-out excl. c6288 | val det | train det |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    for v in ORDER:
        for loss in ("full", "care"):
            rs = groups.get((v, loss))
            if not rs:
                continue
            tf = [r["results"]["test-fault"] for r in rs]
            hc = [pooled(r["results"], "test-circuit:") for r in rs]
            hx = [pooled({k: x for k, x in r["results"].items() if "c6288" not in k}, "test-circuit:")
                  for r in rs]
            w(f"| {LETTER[v]} | {v} | {loss} | {len(rs)} | {ms([x['detection'] for x in tf])} | "
              f"{ms([x['cube'] for x in tf])} | {ms([x['detection'] for x in hc])} | "
              f"{ms([x['detection'] for x in hx])} | "
              f"{ms([r['results']['val']['detection'] for r in rs])} | "
              f"{ms([r['results']['train(sample)']['detection'] for r in rs])} |")
    rnd_tf = base["baselines"]["test-fault"]
    n_tf = sum(x["n"] for x in rnd_tf.values())
    rnd = sum(x["n"] * x["random"] for x in rnd_tf.values()) / n_tf
    hcs = {k: v for k, v in base["baselines"].items() if k.startswith("test-circuit")}
    n_hc = sum(x["n"] for v in hcs.values() for x in v.values())
    rnd_hc = sum(x["n"] * x["random"] for v in hcs.values() for x in v.values()) / n_hc
    w(f"| | random vector (expected) | | | {100 * rnd:.1f} | | {100 * rnd_hc:.1f} | | | |\n")

    for (v, loss) in [("hgat", "full"), ("hgat", "care"), ("no-graph", "full")]:
        rs = groups.get((v, loss))
        if not rs:
            continue
        w(f"## Per circuit: {v}, {loss} loss ({len(rs)} seed(s)), with model-free baselines\n")
        w("| set | circuit | faults | detection | exact PODEM match | cube match | random | all-0 | all-1 | "
          "inference ms/fault |")
        w("|---|---|---|---|---|---|---|---|---|---|")
        for setname in rs[0]["results"]:
            if setname in ("train(sample)", "val"):
                continue
            for c, row in rs[0]["results"][setname]["per_circuit"].items():
                b = base["baselines"][setname][c]
                det = [r["results"][setname]["per_circuit"][c]["detection"] for r in rs]
                ex = [r["results"][setname]["per_circuit"][c]["exact"] for r in rs]
                cu = [r["results"][setname]["per_circuit"][c]["cube"] for r in rs]
                t = [r["inference_ms"][setname] for r in rs]
                w(f"| {setname.split(':')[0]} | {c} | {row['n']} | {ms(det)} | {ms(ex)} | {ms(cu)} | "
                  f"{100 * b['random']:.1f} | {100 * b['all0']:.1f} | {100 * b['all1']:.1f} | "
                  f"{statistics.mean(t):.1f} |")
        w("")

    rs = groups.get(("hgat", "full"))
    if rs:
        r = rs[0]
        w(f"## Training curve ({r['run']})\n")
        w("| step | train loss | val loss | val detection | val exact | minutes |")
        w("|---|---|---|---|---|---|")
        for h in r["history"]:
            w(f"| {h['step']} | {h['train_loss']:.3f} | {h['val_loss']:.3f} | {100 * h['val_detection']:.1f} | "
              f"{100 * h['val_exact']:.1f} | {h['minutes']} |")
        w("")
        w("## Diagnostics\n")
        for rr in rs:
            p = rr["diagnostics"]["permutation"]
            w(f"- PI permutation ({rr['run']}, {p['n']} faults, random relabelling of every node): "
              f"max |Δp| = {p['max_abs_prob_diff']:.2e}, same vector {100 * p['same_vector']:.0f}%, "
              f"same detection result {100 * p['same_detection']:.0f}%; of the {p['detected']} detected, "
              f"{p['still_detected_if_order_ignored'] if p['still_detected_if_order_ignored'] is None else round(100 * p['still_detected_if_order_ignored'])}% "
              "still detected if the permuted rows were read in PyG order (the negative control)")
        w("\n| run | set:circuit | faults | distinct vectors | distinct PODEM targets | mean pairwise Hamming "
          "(model / PODEM) | fault-blind distinct | mean abs Δp vs blind | detection | fault-blind detection |")
        w("|---|---|---|---|---|---|---|---|---|---|")
        for rr in [rs[0]] + groups.get(("no-graph", "full"), [])[:1]:
            for k, c in rr["diagnostics"]["conditioning"].items():
                w(f"| {rr['run']} | {k.replace('test-circuit:', '')} | {c['n']} | {c['distinct_vectors']} | "
                  f"{c['distinct_targets']} | {c['mean_pairwise_hamming']:.3f} / {c['target_pairwise_hamming']:.3f} | "
                  f"{c['distinct_vectors_fault_blind']} | {c['mean_abs_prob_shift_vs_blind']:.3f} | "
                  f"{100 * c['detection']:.1f} | {100 * c['detection_fault_blind']:.1f} |")
        w("")
        w(f"## Failure analysis ({r['run']})\n")
        w("| set | failed / faults | symptom | cause | count |")
        w("|---|---|---|---|---|")
        for setname, f in r["failures"].items():
            for row in f["table"]:
                w(f"| {setname} | {f['failed']} / {f['n']} | {row['symptom']} | {row['cause']} | {row['count']} |")
        w("\nRepresentative failures:\n")
        w("| set | circuit | fault | symptom | cause | wrong / care bits | wrong beyond K | unsure wrong | "
          "max care-PI hops |")
        w("|---|---|---|---|---|---|---|---|---|")
        for e in r["failure_examples"]:
            w(f"| {e['set']} | {e['circuit']} | {e['fault']} | {e['symptom']} | {e['cause']} | "
              f"{e['wrong_care_bits']} / {e['care_bits']} | {e['far_wrong']} | {e['unsure_wrong']} | "
              f"{e['max_care_hops']} |")
    (RES / "summary.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
