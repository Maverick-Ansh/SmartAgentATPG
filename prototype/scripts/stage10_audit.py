"""Stage 10 determinism audit summary (Task 2) and reproduction record (Task 1).

    python scripts/stage10_audit.py          # -> results/stage10/audit.json

Supervised half: the four 250-step gatesmix runs of scripts/stage10_train.py (offA / offB with
PyTorch's defaults, onA / onB with src/determinism.configure("on")), all seed 2 from the same
initialisation. For each same-mode pair: exact hashes of the raw 250-step weights and of the
best-so-far weights, the largest parameter difference, whether every logged loss / validation
number agrees, R8 detection bits of the 250-step weights (how many faults score differently),
and ms per step. PPO half: the 20-iteration runs of scripts/stage10_ppo.py (ppo off A/B, ppo
on A/B, sl on A/B): snapshot hashes (policy and optimizer state), the per-iteration reward /
loss logs, the monitoring rows, seconds per iteration and peak GPU memory.
Task 1: the start checkpoint's hashes and arguments, the software versions, the data records
against Stage 8's, and the start's R8 detection bits against Stage 9's committed record.
"""

from __future__ import annotations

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

from src.determinism import max_abs_diff, state_sha256  # noqa: E402

OUT = ROOT / "results" / "stage10"
AUD = OUT / "audit"
RUN = "independent_care_sur0.1_1c_5000_s2_enc-topo_data-gatesmix"
START = ROOT / "results" / "stage8" / "ckpt" / f"{RUN}.pt"
START_ID = f"s8/{RUN}"


def sha(p: Path, algo="sha256") -> str:
    return hashlib.new(algo, p.read_bytes()).hexdigest()


def rec(mode_dir: str, cid: str):
    p = OUT / mode_dir / (cid.replace("/", "__") + ".json")
    return json.loads(p.read_text()) if p.exists() else None


def bits(r):
    return {k: np.frombuffer(v["det_bits"].encode(), dtype=np.uint8) - 48 for k, v in r["sets"].items()}


def r8_compare(ida: str, idb: str) -> dict:
    out = {}
    for rep in ("techmap", "gates"):
        a, b = rec(f"r8_{rep}", ida), rec(f"r8_{rep}", idb)
        if not a or not b:
            out[rep] = None
            continue
        ba, bb = bits(a), bits(b)
        n = sum(len(v) for v in ba.values())
        diff = sum(int((ba[k] != bb[k]).sum()) for k in ba)
        macro = lambda bs: float(np.mean([v.mean() for v in bs.values()]))  # noqa: E731
        out[rep] = dict(faults=n, differ=diff, a=macro(ba), b=macro(bb), gap=macro(ba) - macro(bb))
    return out


def sup_pair(x: str, y: str) -> dict:
    tags = (x, y)
    ck = [ROOT / "build" / "stage10" / "audit" / t / "ckpt" / f"{RUN}_{t}_at250.pt" for t in tags]
    if not all(p.exists() for p in ck):
        return dict(missing=[str(p.name) for p in ck if not p.exists()])
    cks = [torch.load(p, map_location="cpu", weights_only=False) for p in ck]
    runs = [json.loads((AUD / "runs" / f"{RUN}_{t}.json").read_text()) if (AUD / "runs" / f"{RUN}_{t}.json").exists()
            else None for t in tags]
    keys = ("train_loss", "train_sup", "train_sur", "val_loss", "val_care_loss", "val_detection", "grad_norm_mean")
    hist = [[{k: h.get(k) for k in keys} for h in r["history"]] if r else None for r in runs]
    first_diff = None
    if all(hist):
        for i, (ha, hb) in enumerate(zip(*hist)):
            if ha != hb:
                first_diff = dict(step=runs[0]["history"][i]["step"],
                                  a=ha, b=hb)
                break
    return dict(
        raw_sha=[state_sha256(c["current"]) for c in cks],
        best_sha=[state_sha256(c["state"]) for c in cks],
        identical_raw=state_sha256(cks[0]["current"]) == state_sha256(cks[1]["current"]),
        max_abs_diff_raw=max_abs_diff(cks[0]["current"], cks[1]["current"]),
        history_identical=bool(all(hist) and hist[0] == hist[1]), first_history_difference=first_diff,
        history=[[{k: h.get(k) for k in ("step",) + keys} for h in r["history"]] if r else None for r in runs],
        ms_per_step=[r["ms_per_step"] if r else None for r in runs],
        train_minutes=[r["train_minutes"] if r else None for r in runs],
        latency=[r.get("latency_shared_device") if r else None for r in runs],
        r8=r8_compare(f"s10a/{x}/{RUN}_{x}_at250#cur", f"s10a/{y}/{RUN}_{y}_at250#cur"))


def ppo_pair(a: str, b: str) -> dict:
    rs = []
    for name in (a, b):
        p = OUT / "runs" / f"{name}.json"
        rs.append(json.loads(p.read_text()) if p.exists() else None)
    if not all(rs):
        return dict(missing=[n for n, r in zip((a, b), rs) if not r])
    strip = lambda ls: [{k: v for k, v in d.items() if not k.startswith("s_")} for d in ls]  # noqa: E731
    mon = lambda r: [{k: v for k, v in h.items() if k != "minutes"} for h in r["history"]]  # noqa: E731
    first = None
    for la, lb in zip(strip(rs[0]["iters"]), strip(rs[1]["iters"])):
        if la != lb:
            first = dict(iter=la["iter"], a={k: la[k] for k in la if la[k] != lb.get(k)},
                         b={k: lb[k] for k in la if la[k] != lb.get(k)})
            break
    return dict(
        snapshots=[r["snapshots"] for r in rs],
        identical_policy={it: rs[0]["snapshots"][it]["policy"] == rs[1]["snapshots"][it]["policy"]
                          for it in rs[0]["snapshots"]},
        identical_optimizer={it: rs[0]["snapshots"][it]["optimizer"] == rs[1]["snapshots"][it]["optimizer"]
                             for it in rs[0]["snapshots"]},
        iteration_logs_identical=strip(rs[0]["iters"]) == strip(rs[1]["iters"]), first_log_difference=first,
        monitor_identical=mon(rs[0]) == mon(rs[1]),
        monitor_final=[{k: v for k, v in r["history"][-1].items()} for r in rs],
        rewards=[[l.get("reward") for l in r["iters"]] for r in rs],
        s_per_iter=[r["s_per_iter"] for r in rs], wall_minutes=[r["wall_minutes"] for r in rs],
        load_seconds=[r["load_seconds"] for r in rs], peak_mem_mb=[r["peak_mem_mb"] for r in rs],
        determinism=[r["determinism"] for r in rs])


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


def task1() -> dict:
    ck = torch.load(START, map_location="cpu", weights_only=False)
    out = dict(start=str(START.relative_to(ROOT)), md5=sha(START, "md5"), sha256=sha(START),
               state_sha256=state_sha256(ck["state"]), best_step=ck.get("best_step"), args=ck["args"],
               params=int(sum(v.numel() for v in ck["state"].values())))
    man = ROOT / "results" / "stage9" / "ckpt_manifest.json"
    if man.exists():
        m = json.loads(man.read_text())
        hit = [v for v in (m.values() if isinstance(m, dict) else m)
               if isinstance(v, dict) and str(v.get("path", "")).endswith(START.name)]
        out["stage9_manifest"] = hit[0] if hit else None
    for name in ("data_gatesmix.json",):
        a, b = OUT / "runs" / name, ROOT / "results" / "stage8" / "runs" / name
        if a.exists():
            ja, jb = json.loads(a.read_text()), json.loads(b.read_text())
            out["data_record_equal_stage8"] = all(ja[k] == jb[k] for k in ("n_train", "n_ca", "circuits", "per_circuit"))
            out["data_n_train"] = ja["n_train"]
    rs = {}
    for rep in ("techmap", "gates"):
        mine = rec(f"r8_{rep}", START_ID)
        p9 = ROOT / "results" / "stage9" / f"r8_{rep}" / (START_ID.replace("/", "__") + ".json")
        if mine and p9.exists():
            b9, b10 = bits(json.loads(p9.read_text())), bits(mine)
            rs[rep] = dict(faults=sum(len(v) for v in b10.values()),
                           mismatches=sum(int((b9[k] != b10[k]).sum()) for k in b10 if k in b9),
                           sets_missing=sorted(set(b9) ^ set(b10)),
                           macro=float(np.mean([v.mean() for v in b10.values()])),
                           macro_stage9=float(np.mean([v.mean() for v in b9.values()])))
    out["r8_rescore"] = rs
    return out


def main():
    res = dict(versions=versions(), task1=task1(),
               supervised={"off": sup_pair("offA", "offB"), "on": sup_pair("onA", "onB")},
               supervised_cross_mode=r8_compare(f"s10a/offA/{RUN}_offA_at250#cur", f"s10a/onA/{RUN}_onA_at250#cur"),
               ppo={"ppo off": ppo_pair("ppo_20_s0_audA", "ppo_20_s0_audB"),
                    "ppo on": ppo_pair("ppo_det_20_s0_audA", "ppo_det_20_s0_audB"),
                    "ppo on, cached reference (main-run code)": ppo_pair("ppo_det_20_s0_aud2A", "ppo_det_20_s0_aud2B"),
                    "sl on": ppo_pair("sl_det_20_s0_audA", "sl_det_20_s0_audB")})
    (OUT / "audit.json").write_text(json.dumps(res, indent=1))
    s = res["supervised"]
    for k, v in s.items():
        print("supervised", k, {x: v.get(x) for x in ("identical_raw", "max_abs_diff_raw", "history_identical",
                                                      "ms_per_step")}, v.get("r8"))
    for k, v in res["ppo"].items():
        print(k, {x: v.get(x) for x in ("identical_policy", "identical_optimizer", "iteration_logs_identical",
                                        "monitor_identical", "s_per_iter", "peak_mem_mb")})
    print("task1", json.dumps({k: v for k, v in res["task1"].items() if k != "args"})[:1500])


if __name__ == "__main__":
    main()
