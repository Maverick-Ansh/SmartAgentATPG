"""Stage 15 ablation table + the registered selection rule (results/stage15_18/protocol.md).

    python scripts/stage15_ablation_report.py   -> results/stage15_18/ablation.md, ablation.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from stage15_common import OUT, md5  # noqa: E402

CIRCUITS = ["c3540", "c6288", "c7552", "r8_b04", "r8_b14", "r8_s15850"]
CONFIGS = ["L300on", "F300on", "F300off", "F100on", "F100off", "F50off", "F25off"]
MARGIN = 23


def main():
    s14 = {ln.split()[1].split("/")[-1]: ln.split()[0]
           for ln in (ROOT / "results/stage14/ckpt/md5.txt").read_text().splitlines() if ln.strip()}
    rows, per = {}, {}
    for cfg in CONFIGS:
        t = dict(prep=0.0, train=0.0, eval=0.0, gate=0.0, legacy=0.0, d1=0, d33=0, n=0, steps_sel=[])
        for c in CIRCUITS:
            j = json.loads((OUT / "adapt" / f"abl_{cfg}" / f"{c}_techmap_strict_s0.json").read_text())
            px = json.loads((OUT / "proxy" / f"abl_{c}.json").read_text())
            m = px["models"][cfg]
            assert m["md5"] == j["ckpt_md5"], (cfg, c)
            t["prep"] += j["adapt_prep_ms"] / 1e3
            t["train"] += j["adapt_train_ms"] / 1e3
            t["eval"] += j["adapt_eval_ms"] / 1e3
            t["gate"] += j["adapt_gate_ms"] / 1e3
            t["legacy"] += j["legacy_cube_ms"] / 1e3
            t["d1"] += m["det1_n"]
            t["d33"] += m["det33_n"]
            t["n"] += px["escalated"]
            t["steps_sel"].append(j["selected_step"])
            per[(cfg, c)] = dict(prep=j["adapt_prep_ms"] / 1e3, train=j["adapt_train_ms"] / 1e3,
                                 eval=j["adapt_eval_ms"] / 1e3, d1=m["det1_n"], d33=m["det33_n"],
                                 n=px["escalated"], sel=j["selected_step"], md5=j["ckpt_md5"])
            if cfg == "L300on":
                per[(cfg, c)]["s14_md5"] = s14.get(f"{c}_strict.pt")
        t["total"] = t["prep"] + t["train"] + t["eval"]
        rows[cfg] = t
    ref = {}
    for c in CIRCUITS:
        px = json.loads((OUT / "proxy" / f"abl_{c}.json").read_text())
        for lab in ("Z", "S14"):
            ref.setdefault(lab, [0, 0])
            ref[lab][0] += px["models"][lab]["det1_n"]
            ref[lab][1] += px["models"][lab]["det33_n"]
    L = rows["L300on"]
    ok = [c for c in CONFIGS[1:] if rows[c]["d33"] >= L["d33"] - MARGIN and rows[c]["d1"] >= L["d1"] - MARGIN]
    if ok:
        fastest = min(rows[c]["total"] for c in ok)
        near = [c for c in ok if rows[c]["total"] <= 1.05 * fastest]
        steps = {c: int(c[1:-2] if c.endswith("on") else c[1:-3]) for c in near}
        chosen = max(near, key=lambda c: steps[c])
    else:
        chosen = "F300off"
    import torch
    from src.determinism import state_sha256

    def sha(p):
        return state_sha256(torch.load(ROOT / p, map_location="cpu", weights_only=False)["state"])
    # file md5s differ by design (the metadata differs); the weights must not
    repro = {c: (sha(f"results/stage15_18/ckpt/abl_L300on/{c}_techmap_strict_s0.pt"),
                 sha(f"results/stage14/ckpt/{c}_strict.pt")) for c in CIRCUITS}
    lines = ["# Stage 15 ablation (techmap, strict, seed 0, 6 circuits, 2,333 escalated faults)", "",
             "| config | prep s | train s | eval s | adapt total s | legacy cube s | 1-shot det | 33-lane det | selected steps |",
             "|---|---|---|---|---|---|---|---|---|"]
    for cfg in CONFIGS:
        t = rows[cfg]
        lines.append(f"| {cfg} | {t['prep']:.1f} | {t['train']:.1f} | {t['eval']:.1f} | {t['total']:.1f}"
                     f"{' (+gate %.1f)' % t['gate'] if t['gate'] else ''} | {t['legacy']:.1f} | {t['d1']} | {t['d33']} | "
                     f"{' '.join(map(str, t['steps_sel']))} |")
    lines += [f"| Z (frozen) | | | | 0 | | {ref['Z'][0]} | {ref['Z'][1]} | |",
              f"| Stage 14 strict ckpt | | | | | | {ref['S14'][0]} | {ref['S14'][1]} | |", "",
              f"Qualifying (within {MARGIN} of L300on on both): {', '.join(ok) or 'none'}. **Kept: {chosen}**.", "",
              "L300on vs Stage 14 strict checkpoint, weights (state_sha256): " + ", ".join(
                  f"{c} {'same' if a == b else 'DIFFERENT'}" for c, (a, b) in repro.items()), "",
              "| config | circuit | escalated | 1-shot | 33-lane | train s | selected step |", "|---|---|---|---|---|---|---|"]
    for cfg in CONFIGS:
        for c in CIRCUITS:
            p = per[(cfg, c)]
            lines.append(f"| {cfg} | {c} | {p['n']} | {p['d1']} | {p['d33']} | {p['train']:.1f} | {p['sel']} |")
    (OUT / "ablation.md").write_text("\n".join(lines) + "\n")
    (OUT / "ablation.json").write_text(json.dumps(dict(rows=rows, ref=ref, qualifying=ok, chosen=chosen,
                                                       repro=repro), indent=1))
    print("\n".join(lines[:16]))


if __name__ == "__main__":
    main()
