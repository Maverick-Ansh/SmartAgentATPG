"""Stage 12 baseline audit (Task 1), pool audit, and the registered pilot rules (Tasks 3-4).

    python scripts/stage12_audit.py [--now HH:MM:SS]      # -> results/stage12/audit.json

Task 1: Z's checkpoint (results/stage10/ckpt/ppo_det_240_s0_at160.pt) hashes against Stage 10's run record;
its R8 re-score in this container against Stage 11's committed per-fault record; Stage 11's PPO baseline
(arm B, seed 0) re-run for 20 deterministic iterations against Stage 11's record, every logged number; the
software versions; the pool / validation / evaluation split hashes (fault keys only).
Pool audit: per family, the circuits, flows, faults, sizes, depths, PIs, gate mix and Z's census difficulty;
the forbidden circuits and keys the pool was checked against.
Pilots: per run, speed, selection entropy and concentration, family coverage, window / cap bindings, the
selected-minus-anchor miss; the replay check; and the three rules of results/stage12/protocol.md applied
mechanically (adversary learning rate, floor + cap kept or dropped, iteration count N).
"""

from __future__ import annotations

import argparse
import datetime
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from stage11_audit import keys_sha, sha, strip, versions  # noqa: E402

OUT = ROOT / "results" / "stage12"
S10, S11 = ROOT / "results" / "stage10", ROOT / "results" / "stage11"
Z_ID = "s10/ppo_det_240_s0_at160"
BOX_START = "17:57:47"                  # first Stage 12 job on the box (UTC, 2026-10-18)
BUDGET_H, RESERVE_MIN, REGISTER_MIN = 5.0, 50.0, 5.0
LR_RULE, ENT_MIN = (1e-2, 3e-3), 3.3
N_CHOICES = (240,)              # protocol amendment 18:16 UTC: N fixed at 240 (projection still recorded)


def r8_vs_stage11() -> dict:
    import stage8_select as s8sel
    out = {}
    for rep in ("techmap", "gates"):
        f = Z_ID.replace("/", "__") + ".json"
        p12, p11 = OUT / f"r8_{rep}" / f, S11 / f"r8_{rep}" / f
        if not p12.exists():
            out[rep] = None
            continue
        a, b = json.loads(p12.read_text()), json.loads(p11.read_text())
        diff = {k: sum(x != y for x, y in zip(a["sets"][k]["det_bits"], b["sets"][k]["det_bits"])) for k in b["sets"]}
        out[rep] = dict(faults=sum(len(v["det_bits"]) for v in b["sets"].values()), differ=sum(diff.values()),
                        sets=len(b["sets"]), same_sets=set(a["sets"]) == set(b["sets"]),
                        R_stage12=s8sel.R(a, rep), R_stage11=s8sel.R(b, rep))
    return out


def stage11_repro() -> dict:
    p = OUT / "repro" / "ppo_det_20_s0_s12rep.json"
    if not p.exists():
        return {}
    a = json.loads(p.read_text())
    b = json.loads((S11 / "runs" / "ppo_det_240_s0.json").read_text())
    la, lb = strip(a["iters"]), strip(b["iters"][:len(a["iters"])])
    first = next((i + 1 for i, (x, y) in enumerate(zip(la, lb)) if x != y), None)
    h0 = lambda r: {k: v for k, v in r["history"][0].items() if k not in ("minutes", "selector")}  # noqa: E731
    return dict(iters=len(la), logs_equal=la == lb, first_differing_iter=first, monitor0_equal=h0(a) == h0(b),
                pool_sha_equal=a["pool"]["sha256"] == b["pool"]["sha256"],
                reward_first_last=[la[0]["reward"], la[-1]["reward"]])


def pool_audit(census: dict, run: dict) -> dict:
    pc = census["per_circuit"]
    fams = {}
    for c, v in pc.items():
        f = fams.setdefault(v["family"], dict(circuits=[], flows=Counter(), faults=0, nodes=[], depth=[], pis=[],
                                              xor=[], miss=[], det_w=0.0))
        f["circuits"].append(c)
        f["flows"][v["flow"]] += 1
        f["faults"] += v["n"]
        f["nodes"].append(v["nodes"])
        f["depth"].append(v["depth"])
        f["pis"].append(v["pis"])
        f["xor"].append(v["xor_share"])
        f["miss"].append(v["miss"])
        f["det_w"] += v["det"] * v["n"]
    table = {k: dict(circuits=len(f["circuits"]), flows=dict(f["flows"]), faults=f["faults"],
                     nodes=[min(f["nodes"]), max(f["nodes"])], depth=[min(f["depth"]), max(f["depth"])],
                     pis=[min(f["pis"]), max(f["pis"])], xor_share=round(float(np.mean(f["xor"])), 3),
                     z_det=round(f["det_w"] / f["faults"], 4), z_sample_miss=round(float(np.mean(f["miss"])), 4),
                     members=sorted(f["circuits"])) for k, f in sorted(fams.items())}
    sizes = Counter(v["size"] for v in pc.values())
    return dict(families=table, n_families=len(table), n_circuits=len(pc), n_faults=census["n"],
                sizes=dict(sizes), size_edges_nodes=None, flows=dict(Counter(v["flow"] for v in pc.values())),
                hardest=sorted(((c, v["miss"]) for c, v in pc.items()), key=lambda x: -x[1])[:10],
                easiest=sorted(((c, v["miss"]) for c, v in pc.items()), key=lambda x: x[1])[:5],
                below_window=[c for c, v in pc.items() if 1 - v["miss"] < 0.05],
                forbid_circuits=run["pool"]["forbid_circuits"] if run else None,
                forbid_keys=run["pool"]["forbid_keys"] if run else None)


def pilot_summary(r: dict) -> dict:
    it = r["iters"]
    a = r["args"]
    n_uni = a["faults"] - a["adv_slots"]
    fam = r["pool"]["family"]
    n_c = len(r["pool"]["circuits"])
    win = lambda lo, hi: [x for x in it if lo <= x["iter"] <= hi]  # noqa: E731
    late, mid = win(31, 40), win(21, 40)
    picks_late = Counter(c for x in late for c in x["circuits"])
    top5 = sum(v for _, v in picks_late.most_common(5)) / max(1, sum(picks_late.values()))
    fam_mid = Counter(fam[c] for x in mid for c in x["circuits"])
    zero_fams = sorted(set(fam) - set(fam_mid))
    all_picks = Counter(c for x in it for c in x["circuits"])
    d = [x["miss_selected"] - x["miss_uniform"] for x in it]
    mean = lambda k, xs: float(np.mean([x[k] for x in xs])) if xs else None  # noqa: E731
    return dict(run=r["run"], arm=r["arm"], safeguards=a["safeguards"], adv_lr=a["adv_lr"], iters=len(it),
                s_per_iter=r["s_per_iter"], wall_s_per_iter=r["wall_minutes"] * 60 / len(it),
                wall_minutes=r["wall_minutes"], load_seconds=r["load_seconds"], policy_updates=r["policy_updates"],
                kl_stops=sum(1 for x in it if x["kl_stop"]), peak_mem_mb=r["peak_mem_mb"],
                q_entropy_first=it[0]["q_entropy"], q_entropy_31_40=mean("q_entropy", late),
                q_eff_31_40=mean("q_eff", late), q_max_31_40=mean("q_max", late),
                top5_share_31_40=top5, top5_31_40=picks_late.most_common(5), zero_families_21_40=zero_fams,
                min_eligible=min(x["n_eligible"] for x in it), max_capped=max(x["n_capped"] for x in it),
                window_bound_iters=sum(1 for x in it if x["n_eligible"] < n_c),
                miss_uniform=mean("miss_uniform", it), miss_selected=mean("miss_selected", it),
                miss_diff=[float(np.mean(d)), float(np.std(d) / np.sqrt(len(d)))],
                miss_diff_31_40=float(np.mean([x["miss_selected"] - x["miss_uniform"] for x in late])) if late else None,
                window_reward=mean("window_reward", it), zero_selected=mean("zero_selected", it),
                family_share={f: round(sum(v for c, v in all_picks.items() if fam[c] == f) / max(1, sum(all_picks.values())), 4)
                              for f in sorted(set(fam))},
                reward=[mean("reward", it[:len(it) // 2]), mean("reward", it[len(it) // 2:])],
                val_det=[x["val"]["det"] for x in r["history"]], kl_ref_val=[x["val"]["kl_ref"] for x in r["history"]])


def replay(ra: dict, rb: dict, at: str = "10") -> dict:
    n = len(rb["iters"])
    return dict(at=at, snapshot_equal=ra["snapshots"].get(at) == rb["snapshots"].get(at),
                hashes={k: v[:16] for k, v in (rb["snapshots"].get(at) or {}).items()},
                logs_equal=strip(ra["iters"][:n]) == strip(rb["iters"]))


def rules(pil: dict, now: datetime.datetime) -> dict:
    out = {}
    ent = {lr: next((p["q_entropy_31_40"] for p in pil.values()
                     if p["arm"] == "adv" and p["safeguards"] == 1 and p["adv_lr"] == lr and p["iters"] == 40), None)
           for lr in LR_RULE}
    lr = next((x for x in LR_RULE if ent[x] is not None and ent[x] >= ENT_MIN), 1e-3)
    out["adv_lr"] = dict(rule=f"the larger of {LR_RULE} with mean q-entropy over iterations 31-40 >= {ENT_MIN} nats, else 1e-3",
                         entropy=ent, chosen=lr)
    trig = {}
    for p in pil.values():
        if p["safeguards"] == 0 and p["iters"] == 40 and (p["arm"] == "heur" or p["adv_lr"] == 1e-2):
            trig[p["run"]] = dict(top5_over_half=p["top5_share_31_40"] > 0.5, entropy_below_2_5=p["q_entropy_31_40"] < 2.5,
                                  family_without_picks=bool(p["zero_families_21_40"]),
                                  values=[p["top5_share_31_40"], p["q_entropy_31_40"], p["zero_families_21_40"]])
    keep = any(any(v for k, v in t.items() if k != "values") for t in trig.values())
    out["safeguards"] = dict(rule="keep floor + cap if a no-safeguard pilot (B, or C at 1e-2) puts > 1/2 of its picks in "
                                  "iterations 31-40 on <= 5 circuits, or has q-entropy < 2.5, or leaves a family without "
                                  "picks over iterations 21-40", triggers=trig, keep_floor_and_cap=keep,
                             window_bound_in_any_pilot={p["run"]: p["window_bound_iters"] for p in pil.values()})
    conc = [p for p in pil.values() if p["iters"] == 40]
    s = float(np.mean([p["wall_s_per_iter"] for p in conc])) if conc else None
    start = datetime.datetime.combine(now.date(), datetime.time.fromisoformat(BOX_START), tzinfo=datetime.timezone.utc)
    end = start + datetime.timedelta(hours=BUDGET_H)
    avail = (end - now).total_seconds() / 60 - RESERVE_MIN - REGISTER_MIN
    s12 = s * 12 / max(1, len(conc)) * 1.15 if s else None
    fits = [n for n in N_CHOICES if s12 and n * s12 / 60 <= avail]
    out["iterations"] = dict(rule="N fixed at 240 (amendment before the pilots); projection vs the 5 h budget recorded",
                             pilot_wall_s_per_iter=s, concurrent_pilots=len(conc), s12=s12, minutes_available=avail,
                             now=now.isoformat(timespec="seconds"), budget_end=end.isoformat(timespec="seconds"),
                             chosen=240, fits_budget=bool(fits),
                             projected_minutes={n: (n * s12 / 60 if s12 else None) for n in N_CHOICES})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--now", default="", help="UTC HH:MM:SS to apply the iteration rule at (default: now)")
    ap.add_argument("--skip-splits", action="store_true")
    a = ap.parse_args()
    import stage12_marl as m12
    from src.determinism import state_sha256
    now = datetime.datetime.now(datetime.timezone.utc)
    if a.now:
        now = datetime.datetime.combine(now.date(), datetime.time.fromisoformat(a.now), tzinfo=datetime.timezone.utc)
    out = dict(versions=versions(), written_at=now.isoformat(timespec="seconds"))
    ck = torch.load(m12.GEN_START, map_location="cpu", weights_only=False)
    s10run = json.loads((S10 / "runs" / "ppo_det_240_s0.json").read_text())
    import stage10_ppo as t10
    out["task1"] = dict(
        generator=dict(path=str(m12.GEN_START.relative_to(ROOT)), md5=sha(m12.GEN_START, "md5"), sha256=sha(m12.GEN_START),
                       policy_sha256=state_sha256(ck["state"]), stage10_recorded_policy=s10run["snapshots"]["160"]["policy"],
                       critic_sha256=state_sha256(ck["critic"]), iter=ck["iter"], tag=ck["args"]["tag"]),
        reference=dict(path=str(t10.START.relative_to(ROOT)), md5=sha(t10.START, "md5")),
        r8_rescore=r8_vs_stage11(), stage11_repro=stage11_repro())
    g = out["task1"]["generator"]
    g["policy_matches_stage10"] = g["policy_sha256"] == g["stage10_recorded_policy"]
    g["md5_matches"] = g["md5"] == m12.GEN_START_MD5
    census = json.loads(m12.CENSUS.read_text()) if m12.CENSUS.exists() else None
    runs = {p.stem: json.loads(p.read_text()) for p in sorted((OUT / "runs").glob("*_pil*.json"))}
    if census:
        out["census"] = {k: census[k] for k in ("n", "verified", "det", "sample_det", "best_of_m", "all_fail", "all_pass",
                                                "seconds", "pool_sha256", "cpool_sha256", "gen_md5")}
        out["pool"] = pool_audit(census, next(iter(runs.values()), None))
    if not a.skip_splits:
        circuits, train, val, r8, forbid_keys, forbid_c, data_rec = m12.load_data("audit")
        from src.adversary import FaultPool
        from src.circuit_adversary import CircuitPool
        pool = FaultPool(train, circuits, forbid_keys=forbid_keys, forbid_circuits=forbid_c)
        cp = CircuitPool(pool, circuits)
        import stage7_eval as e7
        _, _, tsets = e7.test_sets()
        _, _, fsets = e7.flow_sets()
        out["splits"] = dict(pool=dict(n=len(pool), sha256=pool.sha256(), circuits=len(cp), cpool_sha256=cp.sha256(),
                                       size_edges_nodes=list(cp.size_edges)),
                             val=dict(n=len(val), sha256=keys_sha(val)),
                             r8={k: dict(n=len(v), sha256=keys_sha(v)) for k, v in sorted(r8.items())},
                             test={k: dict(n=len(v), sha256=keys_sha(v)) for k, v in sorted(tsets.items())},
                             flows={k: dict(n=len(v), sha256=keys_sha(v)) for k, v in sorted(fsets.items())
                                    if k.startswith("gates:")},
                             forbid_keys=len(forbid_keys), forbid_circuits=sorted(forbid_c), data=data_rec)
        if census:
            out["census"]["pool_matches"] = census["pool_sha256"] == pool.sha256()
            out["pool"]["size_edges_nodes"] = list(cp.size_edges)
    pil = {k: pilot_summary(r) for k, r in runs.items()}
    out["pilot"] = pil
    ra, rb = runs.get("adv_det_40_s0_piladv1e-2"), runs.get("adv_det_10_s0_piladv1e-2_rep")
    if ra and rb:
        out["replay"] = replay(ra, rb)
    if pil:
        out["rules"] = rules(pil, now)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "audit.json").write_text(json.dumps(out, indent=1, default=str))
    t = out["task1"]
    print("Z md5 ok:", g["md5_matches"], "| policy matches Stage 10:", g["policy_matches_stage10"], "| R8 re-score:",
          {k: (v and (v["differ"], v["faults"], round(v["R_stage12"], 4))) for k, v in t["r8_rescore"].items()})
    print("Stage 11 repro:", t["stage11_repro"])
    for k, v in pil.items():
        print(k, json.dumps({x: v[x] for x in ("wall_s_per_iter", "q_entropy_31_40", "top5_share_31_40",
                                                "zero_families_21_40", "miss_diff", "window_bound_iters", "max_capped")}))
    print("replay:", out.get("replay"))
    print("rules:", json.dumps(out.get("rules"), default=str))
    print("AUDIT12_DONE")


if __name__ == "__main__":
    main()
