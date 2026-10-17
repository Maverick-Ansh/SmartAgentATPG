"""Stage 9 reproduction check: this box's scores of committed checkpoints against the
committed Stage 7 / 8 records, per fault; and the same-box gatesmix seed-1 retrain against
Stage 8's run record.

    python scripts/stage9_repro.py            # -> results/stage9/repro.json

For every non-s9 record in results/stage9/{test,flows,r8_techmap,r8_gates}, the record with the
same id in results/stage8/<mode> (else results/stage7/<mode>) is the reference: the checkpoint
md5 must match, and every set present in both is compared bit for bit (det_bits, and act_bits
where both have them).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "stage9"
MODES = ("test", "flows", "r8_techmap", "r8_gates")
P = "independent_care_sur0.1_1c_"


def compare_records() -> list:
    rows = []
    for mode in MODES:
        for p in sorted((OUT / mode).glob("*.json")) if (OUT / mode).exists() else []:
            r = json.loads(p.read_text())
            if r["id"].startswith("s9/"):
                continue
            ref_p = next((ROOT / "results" / st / mode / p.name for st in ("stage8", "stage7")
                          if (ROOT / "results" / st / mode / p.name).exists()), None)
            row = dict(mode=mode, id=r["id"], reference=None if ref_p is None else str(ref_p.relative_to(ROOT)))
            if ref_p is None:
                rows.append(row)
                continue
            ref = json.loads(ref_p.read_text())
            row["md5_equal"] = r["md5"] == ref["md5"]
            common = sorted(set(r["sets"]) & set(ref["sets"]))
            n = mis = amis = an = 0
            per = {}
            for k in common:
                a, b = r["sets"][k]["det_bits"], ref["sets"][k]["det_bits"]
                if len(a) != len(b):
                    raise AssertionError(f"{p.name} {k}: {len(a)} vs {len(b)} faults")
                m = sum(x != y for x, y in zip(a, b))
                n += len(a)
                mis += m
                if m:
                    per[k] = m
                if "act_bits" in r["sets"][k] and "act_bits" in ref["sets"][k]:
                    aa, ab = r["sets"][k]["act_bits"], ref["sets"][k]["act_bits"]
                    an += len(aa)
                    amis += sum(x != y for x, y in zip(aa, ab))
            row.update(sets_compared=len(common), sets_only_here=sorted(set(r["sets"]) - set(ref["sets"])),
                       faults=n, det_mismatches=mis, act_faults=an, act_mismatches=amis,
                       mismatching_sets=per)
            rows.append(row)
    return rows


def compare_rerun() -> dict:
    mine = OUT / "runs" / f"{P}5000_s1_enc-topo_data-gatesmix_rerun.json"
    ref = ROOT / "results" / "stage8" / "runs" / f"{P}5000_s1_enc-topo_data-gatesmix.json"
    if not (mine.exists() and ref.exists()):
        return dict(available=False)
    hm = {h["step"]: h for h in json.loads(mine.read_text())["history"]}
    hr = {h["step"]: h for h in json.loads(ref.read_text())["history"]}
    keys = ("train_loss", "val_loss", "val_care_loss", "val_detection", "train_soft_det")
    rows = [dict(step=s, **{f"{k}_rerun": hm[s].get(k) for k in keys}, **{f"{k}_stage8": hr[s].get(k) for k in keys},
                 min_rerun=hm[s].get("minutes"), min_stage8=hr[s].get("minutes"))
            for s in sorted(set(hm) & set(hr))]
    return dict(available=True, steps=[r["step"] for r in rows], rows=rows)


def main():
    rows = compare_records()
    tot = dict(records=len(rows), with_reference=sum(1 for r in rows if r.get("reference")),
               faults=sum(r.get("faults", 0) for r in rows),
               det_mismatches=sum(r.get("det_mismatches", 0) for r in rows),
               act_mismatches=sum(r.get("act_mismatches", 0) for r in rows),
               md5_all_equal=all(r.get("md5_equal", True) for r in rows))
    out = dict(total=tot, records=rows, rerun=compare_rerun())
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "repro.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(tot), flush=True)
    for r in rows:
        print(r["mode"], r["id"], r.get("det_mismatches"), "/", r.get("faults"), r.get("mismatching_sets") or "")


if __name__ == "__main__":
    main()
