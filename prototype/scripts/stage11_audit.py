"""Stage 11 baseline audit (Task 1) and minimum-viable-loop check (Task 3).

    python scripts/stage11_audit.py          # -> results/stage11/audit.json

Task 1: arm A's checkpoint (results/stage10/ckpt/ppo_det_240_s0_at160.pt) hashes, arguments and
policy hash against Stage 10's run record; its R8 re-score in this container against Stage 10's
committed per-fault record; the software versions; the pool / validation / evaluation split
hashes (fault keys only: nothing is scored here); the Stage 10 code path after the Stage 11
refactor (`stage10_ppo.update`) re-run for 20 deterministic iterations against Stage 10's
recorded policy and optimizer hashes.
Task 3: the pilot pairs (two runs of each selector arm from the same seed): every snapshot hash
(generator policy, generator optimizer, adversary weights and optimizer, heuristic table) and
every logged number, plus a pilot summary (seconds per iteration, how much harder the selected
faults were than the uniform ones, adversary entropy, validation detection).
"""

from __future__ import annotations

import glob
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

OUT = ROOT / "results" / "stage11"
S10 = ROOT / "results" / "stage10"
A_ID = "s10/ppo_det_240_s0_at160"


def sha(p: Path, algo="sha256") -> str:
    return hashlib.new(algo, Path(p).read_bytes()).hexdigest()


def keys_sha(items) -> str:
    h = hashlib.sha256()
    for k in sorted(repr(e.key) for e in items):
        h.update(k.encode())
    return h.hexdigest()


def versions() -> dict:
    out = dict(torch=torch.__version__, cuda=torch.version.cuda, python=sys.version.split()[0])
    try:
        import torch_geometric
        out["torch_geometric"] = torch_geometric.__version__
    except ImportError:
        pass
    try:
        out["yosys"] = subprocess.run(["yosys", "-V"], capture_output=True, text=True).stdout.strip()
    except OSError:
        pass
    out["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    try:
        out["commit"] = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                                       cwd=ROOT).stdout.strip()
    except OSError:
        pass
    return out


def r8_vs_stage10() -> dict:
    out = {}
    import stage8_select as s8sel
    for rep in ("techmap", "gates"):
        f = A_ID.replace("/", "__") + ".json"
        p11, p10 = OUT / f"r8_{rep}" / f, S10 / f"r8_{rep}" / f
        if not p11.exists():
            out[rep] = None
            continue
        a, b = json.loads(p11.read_text()), json.loads(p10.read_text())
        diff = {k: sum(x != y for x, y in zip(a["sets"][k]["det_bits"], b["sets"][k]["det_bits"]))
                for k in b["sets"]}
        out[rep] = dict(faults=sum(len(v["det_bits"]) for v in b["sets"].values()),
                        differ=sum(diff.values()), sets=len(b["sets"]), same_sets=set(a["sets"]) == set(b["sets"]),
                        R_stage11=s8sel.R(a, rep), R_stage10=s8sel.R(b, rep))
    return out


def strip(logs):
    return [{k: v for k, v in d.items() if not k.startswith("s_")} for d in logs]


def pair(ra: dict, rb: dict) -> dict:
    snaps = sorted(set(ra["snapshots"]) | set(rb["snapshots"]), key=int)
    eq = {it: ra["snapshots"].get(it) == rb["snapshots"].get(it) for it in snaps}
    hist = lambda r: [{k: v for k, v in h.items() if k != "minutes"} for h in r["history"]]  # noqa: E731
    return dict(snapshots_equal=eq, all_snapshots_equal=all(eq.values()) and bool(eq),
                logs_equal=strip(ra["iters"]) == strip(rb["iters"]), monitor_equal=hist(ra) == hist(rb),
                hashes={it: {k: v[:16] for k, v in ra["snapshots"][it].items()} for it in ra["snapshots"]})


def summary(r: dict) -> dict:
    it = r["iters"]
    h = len(it) // 2
    mean = lambda k, xs: float(np.mean([x[k] for x in xs if x.get(k) is not None])) if xs else None  # noqa: E731
    chosen = [c for x in it for c in x["chosen"][r["args"]["faults"] - r["args"]["adv_slots"]:]]
    return dict(run=r["run"], iters=len(it), s_per_iter=r["s_per_iter"], wall_minutes=r["wall_minutes"],
                load_seconds=r["load_seconds"], policy_updates=r["policy_updates"],
                kl_stops=sum(1 for x in it if x["kl_stop"]), peak_mem_mb=r["peak_mem_mb"],
                miss_uniform=[mean("miss_uniform", it[:h]), mean("miss_uniform", it[h:])],
                miss_selected=[mean("miss_selected", it[:h]), mean("miss_selected", it[h:])],
                sel_entropy=[mean("sel_entropy", it[:h]), mean("sel_entropy", it[h:])],
                sel_entropy_last5=mean("sel_entropy", it[-5:]),
                miss_diff=[float(np.mean(d := [x["miss_selected"] - x["miss_uniform"] for x in it])),
                           float(np.std(d) / np.sqrt(len(d)))],
                selected_distinct=len(set(chosen)), selected_total=len(chosen),
                val_det=[x["val"]["det"] for x in r["history"]],
                val_sample_det=[x["val"]["sample_det"] for x in r["history"]],
                kl_ref_val=[x["val"]["kl_ref"] for x in r["history"]],
                reward=[mean("reward", it[:h]), mean("reward", it[h:])])


def main():
    sys.path.insert(0, str(ROOT / "scripts"))
    import stage10_ppo as t10
    import stage11_marl as m11
    out = dict(versions=versions())
    ck = torch.load(m11.GEN_START, map_location="cpu", weights_only=False)
    s10run = json.loads((S10 / "runs" / "ppo_det_240_s0.json").read_text())
    from src.determinism import state_sha256
    out["task1"] = dict(
        generator=dict(path=str(m11.GEN_START.relative_to(ROOT)), md5=sha(m11.GEN_START, "md5"),
                       sha256=sha(m11.GEN_START), policy_sha256=state_sha256(ck["state"]),
                       stage10_recorded_policy=s10run["snapshots"]["160"]["policy"],
                       critic_sha256=state_sha256(ck["critic"]), iter=ck["iter"], tag=ck["args"]["tag"],
                       stage10_args={k: ck["args"]["stage10"][k] for k in ("arm", "seed", "iters", "lr", "kl_ref",
                                                                            "ent", "clip", "samples", "det")}),
        reference=dict(path=str(t10.START.relative_to(ROOT)), md5=sha(t10.START, "md5"), sha256=sha(t10.START)),
        stage10_selection_md5=sha(S10 / "selection.json", "md5"),
        r8_rescore=r8_vs_stage10())
    out["task1"]["generator"]["policy_matches_stage10"] = (out["task1"]["generator"]["policy_sha256"]
                                                           == out["task1"]["generator"]["stage10_recorded_policy"])
    # the Stage 10 path after the refactor, 20 deterministic iterations, against Stage 10's record
    rep = S10 / "runs" / "ppo_det_20_s0_s11rep.json"
    if rep.exists():
        a, b = json.loads(rep.read_text()), json.loads((S10 / "runs" / "ppo_det_20_s0_aud2A.json").read_text())
        out["stage10_repro"] = dict(recorded=b["snapshots"], rerun=a["snapshots"],
                                    equal=a["snapshots"] == b["snapshots"],
                                    logs_equal=strip(a["iters"]) == strip(b["iters"]))
        (OUT / "repro").mkdir(parents=True, exist_ok=True)
        (OUT / "repro" / rep.name).write_text(rep.read_text())
    # split hashes: fault keys only
    circuits, train, val, r8, forbid_keys, forbid_c, data_rec = m11.load_data("audit")
    from src.adversary import FaultPool
    pool = FaultPool(train, circuits, forbid_keys=forbid_keys, forbid_circuits=forbid_c)
    import stage7_eval as e7
    _, _, tsets = e7.test_sets()
    _, _, fsets = e7.flow_sets()
    out["splits"] = dict(pool=dict(n=len(pool), sha256=pool.sha256(), circuits=len(pool.circuit_names)),
                         val=dict(n=len(val), sha256=keys_sha(val)),
                         r8={k: dict(n=len(v), sha256=keys_sha(v)) for k, v in sorted(r8.items())},
                         test={k: dict(n=len(v), sha256=keys_sha(v)) for k, v in sorted(tsets.items())},
                         flows={k: dict(n=len(v), sha256=keys_sha(v)) for k, v in sorted(fsets.items())
                                if k.startswith("gates:")},
                         forbid_keys=len(forbid_keys), forbid_circuits=sorted(forbid_c), data=data_rec)
    if (OUT / "census.json").exists():
        c = json.loads((OUT / "census.json").read_text())
        out["census"] = {k: c[k] for k in ("n", "verified", "det", "sample_det", "best_of_m", "all_fail",
                                          "all_pass", "seconds", "pool_sha256", "gen_md5")}
        out["census"]["pool_matches"] = c["pool_sha256"] == pool.sha256()
    # pilot pairs
    pil = {}
    for pa in sorted(glob.glob(str(OUT / "runs" / "*_pil*.json"))):
        if pa.endswith("_pilB.json"):
            continue
        pb = Path(pa.replace("_pilA", "_pilB"))
        ra = json.loads(Path(pa).read_text())
        pil[ra["run"]] = dict(summary=summary(ra), adv_lr=ra["args"].get("adv_lr"))
        if pa.endswith("_pilA.json") and pb.exists():
            pil[ra["run"]]["replay"] = pair(ra, json.loads(pb.read_text()))
    out["pilot"] = pil
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "audit.json").write_text(json.dumps(out, indent=1))
    t = out["task1"]
    print("generator policy matches Stage 10:", t["generator"]["policy_matches_stage10"], "| R8 re-score:",
          {k: (v and (v["differ"], round(v["R_stage11"], 4))) for k, v in t["r8_rescore"].items()})
    print("stage10 repro:", {k: out.get("stage10_repro", {}).get(k) for k in ("equal", "logs_equal")})
    for k, v in pil.items():
        print(k, json.dumps({x: v["summary"][x] for x in ("s_per_iter", "miss_uniform", "miss_selected",
                                                           "sel_entropy", "val_det")}),
              "| replay", v.get("replay", {}).get("all_snapshots_equal"), v.get("replay", {}).get("logs_equal"))
    print("AUDIT11_DONE")


if __name__ == "__main__":
    main()
