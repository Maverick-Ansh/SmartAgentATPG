"""Stage 9 audit: rebuilt data vs committed build records, the training-data identity, and
whether every cell type's parameters moved (Stage 8's gate-weight check) for every Stage 9
and baseline checkpoint.

    python scripts/stage9_audit.py            # -> results/stage9/audit.json

* rebuild: every box build record (logs9/*_box.json) against the committed one, per circuit
  (Stage 8's `rebuild`, pointed at logs9).
* same_data: each Stage 9 run's data record equals Stage 8's gatesmix record (the trainer
  already refuses to run otherwise; repeated here from the files).
* weights: for gatesmix (3 seeds), act (3 seeds) and the seed-1 rerun, the largest absolute
  change from the exact initial value of each cell type's input-projection column and phi rows
  (initial weights rebuilt from the checkpoint's seed). A type exactly at init got no gradient.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import stage8_audit as a8  # noqa: E402

OUT = ROOT / "results" / "stage9"
P = "independent_care_sur0.1_1c_"


def weight_moves(paths: dict) -> dict:
    import stage6_train as s6
    from src.graph_builder import GATE_TYPES
    nt = len(GATE_TYPES)
    rows = {}
    for name, p in paths.items():
        if not p.exists():
            continue
        ck = torch.load(p, map_location="cpu", weights_only=False)
        seed = ck["args"]["seed"]
        rec = {}
        for which in ("state", "current"):
            st = ck.get(which)
            if st is None:
                continue
            in_dim = st["encoder.input_proj.weight"].shape[1]
            init = s6.make_policy("topo", "independent", in_dim, seed).state_dict()
            W0, W = init["encoder.input_proj.weight"], st["encoder.input_proj.weight"]
            col = {t: float((W[:, i] - W0[:, i]).abs().max()) for i, t in enumerate(GATE_TYPES)}
            phi = {}
            for sweep in ("fwd", "bwd"):
                P0, P1 = init[f"encoder.{sweep}.phi.weight"], st[f"encoder.{sweep}.phi.weight"]
                moved = (P1 - P0).abs().max(1).values
                for ti, t in enumerate(GATE_TYPES):
                    idx = [ti * nt + j for j in range(nt)] + [j * nt + ti for j in range(nt)]
                    phi[f"{sweep}:{t}"] = float(moved[idx].max())
            rec[which] = dict(input_proj_col_change=col, phi_row_change=phi,
                              types_at_init=[t for t, v in col.items() if v == 0.0])
        rows[name] = dict(path=str(p.relative_to(ROOT)), **rec)
    return rows


def same_data() -> dict:
    ref = json.loads((ROOT / "results" / "stage8" / "runs" / "data_gatesmix.json").read_text())
    p = OUT / "runs" / "data_gatesmix.json"
    if not p.exists():
        return dict(available=False)
    mine = json.loads(p.read_text())
    return dict(available=True, equal=all(mine[k] == ref[k] for k in ("n_train", "n_ca", "circuits", "per_circuit")),
                n_train=mine["n_train"])


def main():
    paths = {"gatesmix_s0": ROOT / f"results/stage7/ckpt/{P}5000_s0_enc-topo_data-gatesmix.pt"}
    for s in (1, 2):
        paths[f"gatesmix_s{s}"] = ROOT / f"results/stage8/ckpt/{P}5000_s{s}_enc-topo_data-gatesmix.pt"
    for p in sorted((ROOT / "build" / "stage9" / "ckpt").glob("*.pt")):
        m = re.search(r"_act0\.1_5000_s(\d)_enc-topo_data-gatesmix$", p.stem)
        if m:
            paths[f"act_s{m.group(1)}"] = p
        m = re.search(r"_5000_s(\d)_enc-topo_data-gatesmix_box$", p.stem)
        if m:
            paths[f"gatesmix_box_s{m.group(1)}"] = p
        if p.stem.endswith("_rerun_at1250"):
            paths["gatesmix_rerun_s1_at1250"] = p
    a8.LOG = Path("/kaggle/working/logs9")
    res = dict(rebuild=a8.rebuild(), same_data=same_data(), weights=weight_moves(paths))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "audit.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({"rebuild": {k: v.get("ok") for k, v in res["rebuild"].items()}, "same_data": res["same_data"],
                      "at_init": {k: v.get("state", {}).get("types_at_init") for k, v in res["weights"].items()}},
                     indent=1, default=str))
    print("AUDIT9_DONE", flush=True)


if __name__ == "__main__":
    main()
