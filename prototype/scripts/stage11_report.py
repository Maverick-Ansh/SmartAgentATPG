"""Stage 11 tables: results/stage11/tables.md and summary.json, from result files only.

    python scripts/stage11_report.py

Reads results/stage11/{audit.json, census.json, selection.json, runs/*.json, r8_*/, test/, flows/}
and Stage 7's prand.json (fault difficulty). Loads no dataset and no model.

Arms: A = Stage 10's ppo_det_240_s0_at160, frozen; B = PPO continuation (uniform faults);
C = learned adversary; D = heuristic selector (lowest recent detection rate). Statistics
(results/stage11/protocol.md): the unit of replication is the seed; for a pair of trained arms
X, Y of the same seed, D_s = detection(X_s) - detection(Y_s) on the pooled faults of a set,
reported as the mean over seeds with a 95% t interval, the per-seed values, Stage 9's two-level
bootstrap and per-seed exact McNemar p values. Arm A is one fixed checkpoint: X - A intervals
cover X's run spread only.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import stage10_report as r10  # noqa: E402
from stage10_report import emit, fmt2, fmt_t, mcnemar, msd, pct, t_interval, table, two_level, vec  # noqa: E402

OUT = ROOT / "results" / "stage11"
r10.OUT = OUT                      # rec() reads Stage 11's records
HELD = r10.HELD
A_ID = "s10/ppo_det_240_s0_at160"
ARMS = ("ppo", "adv", "heur")
NAME = dict(ppo="B (PPO continuation)", adv="C (learned adversary)", heur="D (heuristic)")
CONTRASTS = (("adv", "ppo", "C - B"), ("heur", "ppo", "D - B"), ("adv", "heur", "C - D"))
LINES, SUMMARY = r10.LINES, r10.SUMMARY
load, rec = r10.load, r10.rec


# ------------------------------------------------------------------ helpers


def by_seed(sel, key="chosen_id"):
    out = {}
    for r in sel["runs"].values():
        out.setdefault(r["seed"], {})[r["arm"]] = r[key]
    return dict(sorted(out.items()))


def arm_vecs(P, arm, mode, names, key="det_bits", mask=None):
    """seed -> pooled bit vector of `arm`'s checkpoint for that seed."""
    out = {}
    for s, ids in P.items():
        if arm not in ids:
            continue
        r = rec(mode, ids[arm])
        if r and all(n in r["sets"] for n in names):
            v = vec(r, names, key)
            out[s] = v if mask is None else v[mask]
    return out


def a_vec(mode, names, key="det_bits", mask=None):
    r = rec(mode, A_ID)
    if not r or not all(n in r["sets"] for n in names):
        return None
    v = vec(r, names, key)
    return v if mask is None else v[mask]


def contrast(VX, VY):
    seeds = sorted(set(VX) & set(VY))
    D = [VX[s].mean() - VY[s].mean() for s in seeds]
    mc = [mcnemar(VX[s], VY[s]) for s in seeds]
    return seeds, D, mc


def per_seed(D, mc=None):
    if mc is None:
        return ", ".join(f"{100 * d:+.1f}" for d in D)
    return ", ".join(f"{100 * d:+.1f} (p {m[2]:.2g})" for d, m in zip(D, mc))


GROUPS = [
    ("held-out techmap (5 circuits)", "test", [f"test-circuit:{c}" for c in HELD]),
    ("held-out gates (5 circuits)", "flows", [f"gates:test-circuit:{c}" for c in HELD]),
    ("familiar unseen faults (test-fault)", "test", ["test-fault"]),
] + [(f"{c} techmap", "test", [f"test-circuit:{c}"]) for c in HELD] + \
    [(f"{c} gates", "flows", [f"gates:test-circuit:{c}"]) for c in HELD]


# ------------------------------------------------------------------ sections


def section_task1(aud):
    emit("## 1. Baseline and protocol audit (Task 1)")
    emit()
    if not aud:
        emit("audit.json missing.")
        emit()
        return
    t = aud["task1"]
    g = t["generator"]
    table(["item", "value"], [
        ["arm A / generator start", f"`{g['path']}` (Stage 10 {g['tag'].split('_s10-')[-1]}, iteration {g['iter']})"],
        ["md5 / sha256", f"`{g['md5']}` / `{g['sha256'][:16]}...`"],
        ["policy weight hash", f"`{g['policy_sha256'][:16]}...`, equal to Stage 10's run record: "
                               f"**{g['policy_matches_stage10']}**"],
        ["critic weight hash", f"`{g['critic_sha256'][:16]}...`"],
        ["KL reference", f"`{t['reference']['path']}`, md5 `{t['reference']['md5']}`"],
        ["software", ", ".join(f"{k} {v}" for k, v in aud["versions"].items() if k != "commit")],
        ["commit", aud["versions"].get("commit", "")[:12]],
    ])
    rows = []
    for rep, v in (t.get("r8_rescore") or {}).items():
        if v:
            rows.append([f"R8 {rep}", v["sets"], v["faults"], v["differ"], pct(v["R_stage10"]), pct(v["R_stage11"])])
    if rows:
        emit("Arm A re-scored on R8 (validation) in this container, against Stage 10's committed per-fault record:")
        emit()
        table(["set", "circuits", "faults", "faults that differ", "R, Stage 10", "R, Stage 11"], rows)
    rp = aud.get("stage10_repro")
    if rp:
        emit(f"Stage 10's deterministic 20-iteration PPO audit run (`ppo_det_20_s0_aud2A`) re-run through the "
             f"refactored `stage10_ppo.update`: snapshot hashes equal to Stage 10's record: **{rp['equal']}**; "
             f"every logged number equal: **{rp['logs_equal']}** (policy at 20: `{rp['rerun']['20']['policy'][:16]}...`, "
             f"recorded `{rp['recorded']['20']['policy'][:16]}...`).")
        emit()
    sp = aud.get("splits")
    if sp:
        emit(f"Splits (sha256 over sorted fault keys): pool {sp['pool']['n']:,} faults / {sp['pool']['circuits']} "
             f"circuits `{sp['pool']['sha256'][:16]}`, familiar validation {sp['val']['n']:,} "
             f"`{sp['val']['sha256'][:16]}`, R8 {sum(v['n'] for v in sp['r8'].values()):,} faults in {len(sp['r8'])} sets, "
             f"test {sum(v['n'] for v in sp['test'].values()):,} in {len(sp['test'])} sets, gates-flow "
             f"{sum(v['n'] for v in sp['flows'].values()):,} in {len(sp['flows'])} sets. The pool is asserted disjoint "
             f"from {sp['forbid_keys']:,} validation / test fault keys and from {len(sp['forbid_circuits'])} held-out "
             f"and R8 circuits.")
        emit()
    c = aud.get("census")
    if c:
        emit(f"Census of arm A on the pool ({c['n']:,} faults, {c['verified']:,} PODEM targets re-simulated and "
             f"detecting): deterministic detection {pct(c['det'])}, one-sample {pct(c['sample_det'])}, best-of-8 "
             f"{pct(c['best_of_m'])}; {pct(c['all_fail'])}% of pool faults are missed by all 8 samples and "
             f"{pct(c['all_pass'])}% are hit by all 8 ({c['seconds']:.0f} s).")
        emit()


def section_pilot(aud):
    emit("## 2. Minimum viable loop: pilot pairs (Task 3)")
    emit()
    pil = (aud or {}).get("pilot") or {}
    rows = []
    for name, v in sorted(pil.items()):
        s, rp = v["summary"], v.get("replay")
        rows.append([name, s["iters"], f"{s['s_per_iter']:.1f}", pct(s["miss_uniform"][0]) + " / " + pct(s["miss_uniform"][1]),
                     pct(s["miss_selected"][0]) + " / " + pct(s["miss_selected"][1]),
                     "" if s["sel_entropy"][0] is None else f"{s['sel_entropy'][0]:.3f} / {s['sel_entropy'][1]:.3f}",
                     " -> ".join(pct(x) for x in s["val_det"]),
                     "n/a" if not rp else f"{rp['all_snapshots_equal']} / {rp['logs_equal']} / {rp['monitor_equal']}"])
    if rows:
        table(["pilot run", "iters", "s / iter", "miss, uniform slots (1st / 2nd half)", "miss, selected slots",
               "selector entropy (nats)", "familiar val det", "replay: snapshots / logs / monitor equal"], rows)
        emit("Replay = a second run from the same seed (`_pilB`): every snapshot hash (generator policy and optimizer, "
             "adversary weights and optimizer, heuristic table), every logged number and every monitoring row.")
        emit()


def main_runs(sel):
    runs = {}
    for name in (sel or {}).get("runs", {}):
        r = load(OUT / "runs" / f"{name}.json")
        if r:
            runs[name] = r
    return runs


def selection_stats(r, census):
    """How hard and how concentrated the selected slots were (census rates are arm A's; analysis only)."""
    a = r["args"]
    n_uni = a["faults"] - a["adv_slots"]
    sel = [c for x in r["iters"] for c in x["chosen"][n_uni:]]
    uni = [c for x in r["iters"] for c in x["chosen"][:n_uni]]
    cnt = Counter(sel)
    out = dict(n=len(sel), distinct=len(cnt), repeat_share=sum(v for v in cnt.values() if v > 1) / max(1, len(sel)),
               max_count=max(cnt.values()) if cnt else 0)
    if census:
        rate = np.asarray(census["sample_rate"])
        cid = np.asarray(census["circuit_id"])
        out.update(census_rate_sel=float(rate[sel].mean()), census_rate_uni=float(rate[uni].mean()),
                   census_allfail_sel=float((rate[sel] == 0).mean()), census_allfail_uni=float((rate[uni] == 0).mean()),
                   census_allpass_sel=float((rate[sel] == 1).mean()), census_allpass_uni=float((rate[uni] == 1).mean()))
        ps = np.bincount(cid[sel], minlength=len(census["circuits"])) / len(sel)
        pu = np.bincount(cid, minlength=len(census["circuits"])) / len(cid)
        m = ps > 0
        out["kl_circuits"] = float((ps[m] * np.log(ps[m] / pu[m])).sum())
        top = np.argsort(-ps)[:3]
        out["top_circuits"] = [(census["circuits"][i], float(ps[i]), float(pu[i])) for i in top]
    return out


def section_training(runs, census):
    emit("## 3. Training: rewards, selection and policy diagnostics")
    emit()
    rows = []
    for name, r in sorted(runs.items(), key=lambda kv: (kv[1]["seed"], ARMS.index(kv[1]["arm"]))):
        it = r["iters"]
        q = max(1, len(it) // 4)
        mu = lambda k, xs: float(np.mean([x[k] for x in xs if x.get(k) is not None]))  # noqa: E731
        h0, h1 = r["history"][0], r["history"][-1]
        rows.append([name, r["policy_updates"], sum(1 for x in it if x["kl_stop"]),
                     f"{mu('reward', it[:q]):.3f} -> {mu('reward', it[-q:]):.3f}",
                     f"{mu('miss_uniform', it):.3f}", f"{mu('miss_selected', it):.3f}",
                     f"{mu('miss_selected', it[:q]) - mu('miss_uniform', it[:q]):+.3f} -> "
                     f"{mu('miss_selected', it[-q:]) - mu('miss_uniform', it[-q:]):+.3f}",
                     "" if r["arm"] != "adv" else f"{mu('sel_entropy', it[:q]):.3f} -> {mu('sel_entropy', it[-q:]):.3f}",
                     f"{h0['val']['kl_ref']:.2f} -> {h1['val']['kl_ref']:.2f}",
                     f"{h0['val']['entropy_per_pi']:.3f} -> {h1['val']['entropy_per_pi']:.3f}",
                     f"{pct(h0['val']['det'])} -> {pct(h1['val']['det'])}",
                     f"{pct(h0['val']['sample_det'])} -> {pct(h1['val']['sample_det'])}"])
    table(["run", "policy updates", "KL stops", "train reward (first -> last quarter)", "miss, uniform slots",
           "miss, selected slots", "selected - uniform miss (first -> last quarter)", "adversary entropy",
           "KL to ref, val", "entropy / PI, val", "val det", "val one-sample det"], rows)
    emit("\"Miss\" is 1 - the sample detection rate of a slot's fault under the current generator, from the "
         "training rollouts themselves. For arm B both halves are uniform, so its difference is noise around 0. The "
         "selected-slot miss is the adversary's reward (arm C).")
    emit()
    # selection effectiveness over seeds
    rows, eff = [], {}
    for arm in ARMS:
        d = [float(np.mean([x["miss_selected"] - x["miss_uniform"] for x in r["iters"]]))
             for r in runs.values() if r["arm"] == arm]
        eff[arm] = d
        rows.append([NAME[arm], fmt_t(t_interval(d)), per_seed(d)])
    table(["arm", "selected - uniform miss, mean over training [95% t over seeds]", "per seed"], rows)
    SUMMARY["selection_effect"] = {k: dict(d=v, t=t_interval(v)) for k, v in eff.items()}
    rows = []
    stats = {}
    for name, r in sorted(runs.items(), key=lambda kv: (kv[1]["seed"], ARMS.index(kv[1]["arm"]))):
        s = selection_stats(r, census)
        stats[name] = s
        rows.append([name, s["n"], s["distinct"], pct(s["repeat_share"]), s["max_count"],
                     pct(s.get("census_rate_uni")), pct(s.get("census_rate_sel")),
                     pct(s.get("census_allfail_uni")), pct(s.get("census_allfail_sel")),
                     pct(s.get("census_allpass_sel")),
                     "" if "kl_circuits" not in s else f"{s['kl_circuits']:.3f}",
                     "; ".join(f"{c} {100 * a:.1f}% (pool {100 * b:.1f}%)" for c, a, b in s.get("top_circuits", []))])
    table(["run", "selected slots", "distinct faults", "share in repeated faults", "most picks of one fault",
           "arm A rate, uniform slots", "arm A rate, selected", "all-fail share, uniform", "all-fail share, selected",
           "all-pass share, selected", "KL(selected circuits || pool)", "top circuits among selected"], rows)
    emit("Arm A rate = the census sample-detection rate of arm A on the picked faults (analysis only; arm C never "
         "sees it, arm D starts its table from it). With groups of 4, a fault's selection rate is capped at 4x uniform.")
    emit()
    SUMMARY["selection_stats"] = stats
    # collapse check (Stage 5's rule on familiar validation)
    flags = []
    for name, r in runs.items():
        h0 = r["history"][0]["val"]
        for h in r["history"][1:]:
            v = h["val"]
            why = []
            if v["entropy_per_pi"] < 0.02:
                why.append("entropy")
            if v["saturated"] > 0.98:
                why.append("saturated")
            if v["det"] < h0["det"] - 0.10:
                why.append("val det drop")
            if why:
                flags.append(f"{name}@{h['iter']}: {', '.join(why)}")
        if r["arm"] == "adv":
            ent = [x["sel_entropy"] for x in r["iters"]]
            if min(ent) < 0.1:
                flags.append(f"{name}: adversary entropy fell to {min(ent):.3f} nats (collapse threshold 0.1)")
    emit("Collapse flags (generator: Stage 5's rule on familiar validation; adversary: mean group entropy < 0.1 nats): "
         + ("none." if not flags else "; ".join(flags)))
    emit()
    SUMMARY["collapse_flags"] = flags


def section_selection(sel):
    emit("## 4. Checkpoint selection (validation only)")
    emit()
    if not sel:
        emit("selection.json missing.")
        emit()
        return
    rows = []
    for name, r in sorted(sel["runs"].items(), key=lambda kv: (kv[1]["seed"], ARMS.index(kv[1]["arm"]))):
        rows.append([name, ", ".join(f"{it}: {pct(v['R'], 2)}" for it, v in r["snapshots"].items()), r["chosen_iter"]])
    table(["run", "R8 R per snapshot (iteration: R)", "chosen"], rows)
    emit(f"Written {sel['written_at']}; arm A R8 R = {pct(sel['a_r8']['R'], 2)} (techmap {pct(sel['a_r8']['techmap'], 2)}, "
         f"gates {pct(sel['a_r8']['gates'], 2)}).")
    emit()


def section_validation(sel):
    emit("## 5. Validation at the selected checkpoints (R8)")
    emit()
    import stage8_select as s8sel
    P = by_seed(sel)
    R = {}
    for rep in ("techmap", "gates"):
        for arm in ARMS:
            R[(rep, arm)] = {s: s8sel.R(r, rep) for s, ids in P.items() if arm in ids and (r := rec(f"r8_{rep}", ids[arm]))}
    for arm in ARMS:
        R[("R", arm)] = {s: (R[("techmap", arm)][s] + R[("gates", arm)][s]) / 2
                         for s in R[("techmap", arm)] if s in R[("gates", arm)]}
    a = {rep: sel["a_r8"][rep] for rep in ("techmap", "gates", "R")}
    rows = []
    for rep in ("techmap", "gates", "R"):
        row = [f"R8 {rep}" if rep != "R" else "R (mean of flows)", pct(a[rep])]
        row += [msd(list(R[(rep, arm)].values())) for arm in ARMS]
        for x, y, _ in CONTRASTS:
            ss = sorted(set(R[(rep, x)]) & set(R[(rep, y)]))
            d = [R[(rep, x)][s] - R[(rep, y)][s] for s in ss]
            row.append(f"{fmt_t(t_interval(d))} ({per_seed(d)})")
        rows.append(row)
    table(["set", "A (frozen)"] + [NAME[a_] for a_ in ARMS] + [c for _, _, c in CONTRASTS], rows)
    emit("These are the numbers selection maximised, for every trained arm alike; they are not an unbiased estimate.")
    emit()
    SUMMARY["validation"] = {f"{rep}|{arm}": R[(rep, arm)] for rep in ("techmap", "gates", "R") for arm in ARMS}


def section_test(sel, key_ids="chosen_id", title="## 6. Blind test (scored after selection.json)", tag="test"):
    emit(title)
    emit()
    P = by_seed(sel, key_ids)
    pr = load(ROOT / "results" / "stage7" / "prand.json") or {}
    out, rows = {}, []
    prim = {}
    for label, mode, names in GROUPS:
        V = {arm: arm_vecs(P, arm, mode, names) for arm in ARMS}
        if not V["ppo"]:
            continue
        av = a_vec(mode, names)
        row = [label, len(next(iter(V["ppo"].values()))), pct(None if av is None else float(av.mean()))]
        row += [msd([v.mean() for v in V[arm].values()]) for arm in ARMS]
        o = dict(A=None if av is None else float(av.mean()), arms={arm: {s: float(v.mean()) for s, v in V[arm].items()}
                                                                   for arm in ARMS})
        for x, y, cname in CONTRASTS:
            seeds, D, mc = contrast(V[x], V[y])
            row.append(f"{fmt_t(t_interval(D))}" if D else "n/a")
            o[cname] = dict(seeds=seeds, D=D, t=t_interval(D) if D else None,
                            two_level=two_level([V[x][s] for s in seeds], [V[y][s] for s in seeds]) if D else None,
                            mcnemar_p=[m[2] for m in mc])
        out[label] = o
        if label.startswith("held-out"):
            prim[label] = V
        rows.append(row)
    table(["set", "faults", "A (frozen)"] + [NAME[a] for a in ARMS] + [f"{c} [95% t]" for _, _, c in CONTRASTS], rows)
    # pooled-flow contrasts, per seed detail
    rows = []
    for label in ("held-out techmap (5 circuits)", "held-out gates (5 circuits)", "familiar unseen faults (test-fault)"):
        if label not in out:
            continue
        for _, _, cname in CONTRASTS:
            o = out[label][cname]
            if o["D"]:
                rows.append([label, cname, fmt_t(o["t"]), fmt2(o["two_level"]),
                             per_seed(o["D"], [(0, 0, p) for p in o["mcnemar_p"]])])
    if rows:
        table(["set", "contrast", "mean over seeds [95% t]", "two-level bootstrap", "per seed (McNemar p)"], rows)
    if len(prim) == 2:
        Vt, Vg = prim["held-out techmap (5 circuits)"], prim["held-out gates (5 circuits)"]
        prims = {}
        for x, y, cname in CONTRASTS:
            seeds = sorted(set(Vt[x]) & set(Vt[y]) & set(Vg[x]) & set(Vg[y]))
            both = [((Vt[x][s].mean() - Vt[y][s].mean()) + (Vg[x][s].mean() - Vg[y][s].mean())) / 2 for s in seeds]
            prims[cname] = dict(seeds=seeds, D=both, t=t_interval(both), positive=sum(d > 0 for d in both))
        out["PRIMARY"] = prims["C - B"]
        out["held-out mean of flows"] = prims
        p = prims["C - B"]
        emit(f"**Primary outcome** (held-out, mean of the two flows): C - B = {fmt_t(p['t'])} over {len(p['D'])} seeds; "
             f"per seed {per_seed(p['D'])}; {p['positive']} of {len(p['D'])} positive. Secondary: D - B = "
             f"{fmt_t(prims['D - B']['t'])} ({per_seed(prims['D - B']['D'])}); C - D = {fmt_t(prims['C - D']['t'])} "
             f"({per_seed(prims['C - D']['D'])}).")
        emit()
    # each arm against arm A
    rows = []
    for label, mode, names in GROUPS[:3]:
        av = a_vec(mode, names)
        if av is None:
            continue
        for arm in ARMS:
            d = [v.mean() - av.mean() for v in arm_vecs(P, arm, mode, names).values()]
            if d:
                rows.append([label, NAME[arm], fmt_t(t_interval(d)), per_seed(d)])
    if rows:
        emit("Each trained arm against arm A (one fixed checkpoint, so the interval covers the arm's run spread only):")
        emit()
        table(["set", "arm", "arm - A over seeds [95% t]", "per seed"], rows)
    # difficulty
    rows = []
    for flow, mode, prefix, pk in (("techmap", "test", "", "test|test-circuit:{}"),
                                   ("gates", "flows", "gates:", "flows|gates:test-circuit:{}")):
        names = [f"{prefix}test-circuit:{c}" for c in HELD]
        keys = [pk.format(c) for c in HELD]
        if not all(k in pr for k in keys):
            continue
        p = np.concatenate([np.asarray(pr[k]) for k in keys])
        for lab, m in (("hard (p_rand < 1%)", p < 0.01), ("1% <= p_rand < 10%", (p >= 0.01) & (p < 0.1)),
                       ("p_rand >= 10%", p >= 0.1)):
            V = {arm: arm_vecs(P, arm, mode, names, mask=m) for arm in ARMS}
            if not V["ppo"]:
                continue
            av = a_vec(mode, names, mask=m)
            row = [flow, lab, int(m.sum()), pct(None if av is None else float(av.mean()))]
            row += [msd([v.mean() for v in V[arm].values()]) for arm in ARMS]
            for x, y, cname in CONTRASTS:
                _, D, _ = contrast(V[x], V[y])
                row.append(fmt_t(t_interval(D)) if D else "n/a")
                out[f"{flow} {lab}|{cname}"] = dict(D=D, t=t_interval(D) if D else None)
            rows.append(row)
    if "test|test-fault" in pr:
        p = np.asarray(pr["test|test-fault"])
        m = p < 0.01
        V = {arm: arm_vecs(P, arm, "test", ["test-fault"], mask=m) for arm in ARMS}
        if V["ppo"]:
            av = a_vec("test", ["test-fault"], mask=m)
            row = ["familiar", "hard (p_rand < 1%)", int(m.sum()), pct(None if av is None else float(av.mean()))]
            row += [msd([v.mean() for v in V[arm].values()]) for arm in ARMS]
            for x, y, cname in CONTRASTS:
                _, D, _ = contrast(V[x], V[y])
                row.append(fmt_t(t_interval(D)) if D else "n/a")
                out[f"familiar hard|{cname}"] = dict(D=D, t=t_interval(D) if D else None)
            rows.append(row)
    if rows:
        emit("By fault difficulty (p_rand from Stage 7's prand.json; held-out circuits pooled):")
        emit()
        table(["flow", "difficulty", "faults", "A"] + [NAME[a] for a in ARMS] + [c for _, _, c in CONTRASTS], rows)
    # activation / propagation, retention
    rows, rrows = [], []
    for label, mode, names in GROUPS[:3]:
        av, aa = a_vec(mode, names), a_vec(mode, names, "act_bits")
        if av is not None and aa is not None:
            rows.append([label, "A (frozen)", pct(aa.mean()), pct(av[aa == 1].mean())])
        for arm in ARMS:
            acts, dets, keep, gain, lost = [], [], [], [], []
            for s, ids in P.items():
                r = rec(mode, ids.get(arm, ""))
                if r and all("act_bits" in r["sets"].get(n, {}) for n in names):
                    a_, d_ = vec(r, names, "act_bits"), vec(r, names)
                    acts.append(a_.mean())
                    dets.append(d_[a_ == 1].mean())
                    if av is not None:
                        keep.append(d_[av == 1].mean())
                        gain.append(d_[av == 0].mean())
                        lost.append(int(((av == 1) & (d_ == 0)).sum()))
            if acts:
                rows.append([label, NAME[arm], msd(acts), msd(dets)])
            if keep:
                rrows.append([label, NAME[arm], msd(keep), msd(gain), f"{np.mean(lost):.1f}"])
    if rows:
        emit("Activation (the vector excites the fault) and detection among activated faults:")
        emit()
        table(["set", "model", "activated %", "detected among activated %"], rows)
    if rrows:
        emit("Retention against arm A: of the faults arm A detects, the share each arm still detects; of the faults arm A "
             "misses, the share each arm newly detects:")
        emit()
        table(["set", "arm", "kept (of A's detected) %", "gained (of A's missed) %", "A-detected faults lost, mean"], rrows)
    SUMMARY[tag] = out


def section_a_repro():
    """Arm A's Stage 11 blind records against the ones Stage 10 committed for the same checkpoint."""
    rows = []
    for mode in ("test", "flows"):
        f = A_ID.replace("/", "__") + ".json"
        a, b = load(OUT / mode / f), load(ROOT / "results" / "stage10" / mode / f)
        if not a or not b:
            continue
        common = sorted(set(a["sets"]) & set(b["sets"]))
        n = sum(len(b["sets"][k]["det_bits"]) for k in common)
        d = sum(x != y for k in common for x, y in zip(a["sets"][k]["det_bits"], b["sets"][k]["det_bits"]))
        rows.append([mode, len(common), n, d])
    if rows:
        emit("Arm A's blind records, re-scored in Stage 11 after selection, against Stage 10's committed records for the "
             "same checkpoint:")
        emit()
        table(["mode", "sets", "faults", "faults that differ"], rows)
        SUMMARY["a_repro"] = rows


def section_compute(runs, aud, census):
    emit("## 8. Compute")
    emit()
    rows = []
    for name, r in sorted(runs.items(), key=lambda kv: (kv[1]["seed"], ARMS.index(kv[1]["arm"]))):
        rows.append([name, f"{r['load_seconds']:.0f}", f"{r['wall_minutes']:.1f}", f"{r['monitor_minutes']:.1f}",
                     f"{r['s_per_iter']:.2f}", r["policy_updates"], f"{r['reward_vectors']:,}",
                     f"{r['peak_mem_mb']:.0f}" if r.get("peak_mem_mb") else "", r["determinism"]["mode"]])
    table(["run", "data load s", "wall min", "of which monitoring min", "s / iteration", "policy updates",
           "exactly simulated vectors", "peak GPU MB", "determinism"], rows)
    if census:
        emit(f"Arm D's census (arm A on all {census['n']:,} pool faults, 8 samples + the deterministic vector): "
             f"{census['seconds']:.0f} s, once, shared by all D seeds.")
        emit()
    mon = next((p for p in (OUT / "logs" / "mon.txt", Path("/kaggle/working/logs11/mon.txt")) if p.exists()), None)
    if mon and runs:
        rows = []
        for line in mon.read_text().splitlines():
            parts = line.split()
            try:
                load1 = float(parts[1])
                mem = int(parts[4].split("=")[1])
                gpus = [g.strip() for g in line.split("gpu=")[1].split(";") if g.strip()]
                util = [int(g.split(",")[1].strip().rstrip("%").strip()) for g in gpus]
                memg = [int(g.split(",")[0].strip().split()[0]) for g in gpus]
            except (IndexError, ValueError):
                continue
            rows.append((parts[0], load1, mem, util, memg))
        if rows:
            busy = [r for r in rows if r[1] > 6]          # the main-run phase: many trainers on 4 vCPUs
            sel = busy or rows
            emit(f"Box monitor (`logs/mon.txt`, every 2 min, {len(rows)} samples, {rows[0][0]} to {rows[-1][0]} UTC; "
                 f"{len(busy)} samples with 1-min load > 6): 1-min load mean {np.mean([r[1] for r in sel]):.1f} on 4 vCPUs, "
                 f"lowest available memory {min(r[2] for r in rows):,} MB of 31 GB, GPU utilisation mean "
                 f"{' / '.join(f'{np.mean([r[3][i] for r in sel if len(r[3]) > i]):.0f}%' for i in range(2))}, "
                 f"peak GPU memory {' / '.join(f'{max(r[4][i] for r in rows if len(r[4]) > i):,} MB' for i in range(2))} "
                 f"(GPU 0 / GPU 1).")
            emit()
    lat = load(OUT / "latency.json")                 # scripts/stage6_latency.py, run after training
    if lat:
        names = sorted(lat)
        circ = list(lat[names[0]]["ms"])
        rows = [[c] + [f"{lat[n]['ms'][c]['ms_one']:.1f} / {lat[n]['ms'][c]['ms_batched']:.2f}" for n in names]
                for c in circ]
        params = ", ".join(f"{n}: {lat[n]['params']:,} parameters" for n in names)
        emit(f"Generator inference latency, ms per fault one at a time / batched (64 faults of one circuit), "
             f"{lat[names[0]]['gpu']}; the architecture is unchanged, so every arm costs the same ({params}):")
        emit()
        table(["circuit"] + names, rows)


def main():
    aud = load(OUT / "audit.json")
    sel = load(OUT / "selection.json")
    census = load(OUT / "census.json")
    emit("# Stage 11 tables (generated by scripts/stage11_report.py; do not edit)")
    emit()
    section_task1(aud)
    section_pilot(aud)
    runs = main_runs(sel)
    if runs:
        section_training(runs, census)
    section_selection(sel)
    if sel:
        section_validation(sel)
        section_test(sel)
        section_a_repro()
        if sel.get("secondary_ids"):
            section_test(sel, "final_id", "## 7. Secondary: final iterates (no selection)", tag="final")
    section_compute(runs, aud, census)
    (OUT / "tables.md").write_text("\n".join(LINES) + "\n")
    (OUT / "summary.json").write_text(json.dumps(SUMMARY, indent=1, default=float))
    print("\n".join(LINES)[-3000:])


if __name__ == "__main__":
    main()
