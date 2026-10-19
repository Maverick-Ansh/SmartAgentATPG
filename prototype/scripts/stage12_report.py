"""Stage 12 tables: results/stage12/tables.md and summary.json, from result files only.

    python scripts/stage12_report.py

Reads results/stage12/{audit.json, census.json, selection.json, runs/*.json, r8_*/, test/, flows/, v7_*/,
latency.json} and Stage 7's prand.json (fault difficulty). Loads no dataset and no model.

Arms: Z = Stage 10's ppo_det_240_s0_at160 frozen (Stage 11's arm A); A = uniform circuit sampling; B = heuristic
(hardest recent circuits); C = learned circuit adversary. Statistics (results/stage12/protocol.md): the unit of
replication is the seed; for trained arms X, Y of the same seed, D_s = detection(X_s) - detection(Y_s) on the
pooled faults of a set, reported as the mean over seeds with a 95% t interval, the per-seed values, Stage 9's
two-level bootstrap and per-seed exact McNemar p values. Z is one fixed checkpoint: X - Z intervals cover X's
run spread only.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import stage10_report as r10  # noqa: E402
from stage10_report import emit, fmt2, fmt_t, mcnemar, msd, pct, t_interval, table, two_level, vec  # noqa: E402

OUT = ROOT / "results" / "stage12"
r10.OUT = OUT                      # rec() reads Stage 12's records
HELD = r10.HELD
Z_ID = "s10/ppo_det_240_s0_at160"
ARMS = ("uni", "heur", "adv")
NAME = dict(uni="A (uniform circuits)", heur="B (heuristic)", adv="C (learned adversary)")
SHORT = dict(uni="A", heur="B", adv="C")
CONTRASTS = (("adv", "uni", "C - A"), ("adv", "heur", "C - B"), ("heur", "uni", "B - A"))
LINES, SUMMARY = r10.LINES, r10.SUMMARY
load, rec = r10.load, r10.rec


# ------------------------------------------------------------------ helpers


def by_seed(sel, key="chosen_id"):
    out = {}
    for r in sel["runs"].values():
        out.setdefault(r["seed"], {})[r["arm"]] = r[key]
    return dict(sorted(out.items()))


def arm_vecs(P, arm, mode, names, key="det_bits", mask=None):
    out = {}
    for s, ids in P.items():
        if arm not in ids:
            continue
        r = rec(mode, ids[arm])
        if r and all(n in r["sets"] for n in names):
            v = vec(r, names, key)
            out[s] = v if mask is None else v[mask]
    return out


def z_vec(mode, names, key="det_bits", mask=None):
    r = rec(mode, Z_ID)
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


def order(runs):
    return sorted(runs.items(), key=lambda kv: (kv[1]["seed"], ARMS.index(kv[1]["arm"])))


GROUPS = [
    ("held-out techmap (5 circuits)", "test", [f"test-circuit:{c}" for c in HELD]),
    ("held-out gates (5 circuits)", "flows", [f"gates:test-circuit:{c}" for c in HELD]),
    ("familiar unseen faults (test-fault)", "test", ["test-fault"]),
] + [(f"{lab} {flow}", mode, [f"{pre}test-circuit:{c}" for c in cs])        # Stage 7's size groups
     for flow, mode, pre in (("techmap", "test", ""), ("gates", "flows", "gates:"))
     for lab, cs in (("similar size (c2670, c3540)", ("c2670", "c3540")),
                     ("larger (c5315, c7552, c6288)", ("c5315", "c7552", "c6288")))] + \
    [(f"{c} techmap", "test", [f"test-circuit:{c}"]) for c in HELD] + \
    [(f"{c} gates", "flows", [f"gates:test-circuit:{c}"]) for c in HELD]


# ------------------------------------------------------------------ sections


def section_task1(aud):
    emit("## 1. Baseline, protocol and pool audit (Task 1)")
    emit()
    if not aud:
        emit("audit.json missing.")
        emit()
        return
    t = aud["task1"]
    g = t["generator"]
    table(["item", "value"], [
        ["Z = generator start", f"`{g['path']}` (Stage 10 {g['tag'].split('_s10-')[-1]}, iteration {g['iter']}; Stage 11's arm A)"],
        ["md5 / sha256", f"`{g['md5']}` / `{g['sha256'][:16]}...`; md5 equal to the recorded value: **{g['md5_matches']}**"],
        ["policy weight hash", f"`{g['policy_sha256'][:16]}...`, equal to Stage 10's run record: **{g['policy_matches_stage10']}**"],
        ["critic weight hash", f"`{g['critic_sha256'][:16]}...`"],
        ["KL reference", f"`{t['reference']['path']}`, md5 `{t['reference']['md5']}`"],
        ["software", ", ".join(f"{k} {v}" for k, v in aud["versions"].items() if k != "commit")],
        ["box commit (clone)", aud["versions"].get("commit", "")[:12]],
    ])
    rows = [[f"R8 {rep}", v["sets"], v["faults"], v["differ"], pct(v["R_stage11"]), pct(v["R_stage12"])]
            for rep, v in (t.get("r8_rescore") or {}).items() if v]
    if rows:
        emit("Z re-scored on R8 (validation) in this container, against Stage 11's committed per-fault record:")
        emit()
        table(["set", "circuits", "faults", "faults that differ", "R, Stage 11", "R, Stage 12"], rows)
    rp = t.get("stage11_repro") or {}
    if rp:
        emit(f"Stage 11's PPO baseline (arm B, uniform faults, seed 0, `stage11_marl.py`) re-run for {rp['iters']} "
             f"deterministic iterations against Stage 11's run record: every logged number equal: **{rp['logs_equal']}** "
             f"(first differing iteration: {rp['first_differing_iter']}); iteration-0 monitor equal: "
             f"**{rp['monitor0_equal']}**; pool hash equal: **{rp['pool_sha_equal']}**.")
        emit()
    sp = aud.get("splits")
    if sp:
        emit(f"Splits (sha256 over sorted fault keys): pool {sp['pool']['n']:,} faults / {sp['pool']['circuits']} circuits "
             f"`{sp['pool']['sha256'][:16]}`, familiar validation {sp['val']['n']:,} `{sp['val']['sha256'][:16]}`, R8 "
             f"{sum(v['n'] for v in sp['r8'].values()):,} faults in {len(sp['r8'])} sets, test "
             f"{sum(v['n'] for v in sp['test'].values()):,} in {len(sp['test'])} sets, gates-flow "
             f"{sum(v['n'] for v in sp['flows'].values()):,} in {len(sp['flows'])} sets. The pool is asserted disjoint "
             f"from {sp['forbid_keys']:,} validation / test fault keys and from {len(sp['forbid_circuits'])} held-out, "
             f"R8, Stage 6 validation and V7 circuits.")
        emit()
    c = aud.get("census")
    if c:
        emit(f"Census of Z on the pool ({c['n']:,} faults, {c['verified']:,} PODEM targets re-simulated and detecting): "
             f"deterministic detection {pct(c['det'])}%, one-sample {pct(c['sample_det'])}%, best-of-8 {pct(c['best_of_m'])}%; "
             f"{pct(c['all_fail'])}% of pool faults are missed by all 8 samples and {pct(c['all_pass'])}% hit by all 8 "
             f"({c['seconds']:.0f} s).")
        emit()
    po = aud.get("pool")
    if po:
        emit(f"**The pool by family** ({po['n_circuits']} circuits, {po['n_faults']:,} faults, {po['n_families']} families; "
             f"flows {po['flows']}; size buckets by node count {po['sizes']} with edges {po.get('size_edges_nodes')}). "
             f"Z det = Z's deterministic detection on the family's pool faults, Z miss = mean over its circuits of Z's "
             f"sample miss rate (the initial recent-miss value):")
        emit()
        rows = [[f, v["circuits"], ", ".join(f"{k} {n}" for k, n in sorted(v["flows"].items())), f"{v['faults']:,}",
                 f"{v['nodes'][0]:,}-{v['nodes'][1]:,}", f"{v['depth'][0]}-{v['depth'][1]}", f"{v['pis'][0]}-{v['pis'][1]}",
                 f"{v['xor_share']:.2f}", pct(v["z_det"]), pct(v["z_sample_miss"])]
                for f, v in po["families"].items()]
        table(["family", "circuits", "flows", "pool faults", "nodes", "depth", "PIs", "XOR share", "Z det %", "Z miss %"], rows)
        emit("Hardest circuits for Z (sample miss): " + ", ".join(f"{c} {pct(m)}" for c, m in po["hardest"]) + ". Circuits "
             "below the 5% detection window: " + (", ".join(po["below_window"]) or "none") + ".")
        emit()
        SUMMARY["pool"] = po


def section_pilot(aud):
    emit("## 2. Pilots and the registered rules (Tasks 3-4)")
    emit()
    pil = (aud or {}).get("pilot") or {}
    rows = []
    for name, p in sorted(pil.items()):
        late = p["q_entropy_31_40"] is not None
        rows.append([name, p["iters"], f"{p['wall_s_per_iter']:.1f}",
                     f"{p['q_entropy_first']:.2f} -> {p['q_entropy_31_40']:.2f}" if late else f"{p['q_entropy_first']:.2f} -> n/a",
                     f"{p['q_eff_31_40']:.1f}" if late else "n/a", pct(p["top5_share_31_40"]) if late else "n/a",
                     len(p["zero_families_21_40"]) if late else "n/a",
                     p["window_bound_iters"], p["max_capped"],
                     f"{100 * p['miss_diff'][0]:+.1f} (se {100 * p['miss_diff'][1]:.1f})",
                     " -> ".join(pct(x) for x in p["val_det"])])
    if rows:
        table(["pilot run", "iters", "s / iter (wall)", "q-entropy, first -> mean 31-40 (nats)", "effective circuits 31-40",
               "top-5 share of picks 31-40", "families without picks 21-40", "iterations window bound",
               "most circuits at cap", "selected - anchor miss, pts", "familiar val det"], rows)
        emit("Uniform over 82 circuits = 4.41 nats. Effective circuits = exp(q-entropy). The anchor half (slots 0-31) is "
             "uniform over faults in every arm.")
        emit()
    rp = (aud or {}).get("replay")
    if rp:
        emit(f"Replay: C at lr 1e-2 re-run for 10 iterations from the same seed: snapshot at iteration {rp['at']} (generator "
             f"policy and optimizer, selector state, adversary optimizer) equal: **{rp['snapshot_equal']}**; every logged "
             f"number of iterations 1-10 equal: **{rp['logs_equal']}** (policy `{rp['hashes'].get('policy', '')}`).")
        emit()
    ru = (aud or {}).get("rules")
    if ru:
        a, s, n = ru["adv_lr"], ru["safeguards"], ru["iterations"]
        emit(f"- **Adversary learning rate:** {a['rule']}: entropies {json.dumps(a['entropy'])} -> **{a['chosen']}**.")
        emit(f"- **Floor and cap:** {s['rule']}: triggers {json.dumps({k: {x: y for x, y in v.items() if x != 'values'} for k, v in s['triggers'].items()})} "
             f"-> **{'kept' if s['keep_floor_and_cap'] else 'dropped'}**. Window bindings per pilot (iterations): "
             f"{json.dumps(s['window_bound_in_any_pilot'])}.")
        emit(f"- **Iterations:** {n['rule']}: pilot wall {n['pilot_wall_s_per_iter']:.1f} s / iteration over "
             f"{n['concurrent_pilots']} pilots -> s12 = {n['s12']:.1f} s; {n['minutes_available']:.0f} min available at "
             f"{n['now']} -> **N = {n['chosen']}** (projected {', '.join(f'{k}: {v:.0f} min' for k, v in n['projected_minutes'].items())}).")
        emit()
        SUMMARY["rules"] = ru


def main_runs(sel):
    runs = {}
    for name in (sel or {}).get("runs", {}):
        r = load(OUT / "runs" / f"{name}.json")
        if r:
            runs[name] = r
    return runs


def picks(r, lo=1, hi=10**9):
    return [c for x in r["iters"] if lo <= x["iter"] <= hi for c in x["circuits"]]


def selection_stats(r, census):
    """Where the selected half went: families, sizes, flows, concentration, Z's census difficulty (analysis only)."""
    a = r["args"]
    n_uni = a["faults"] - a["adv_slots"]
    fam, size, flow = r["pool"]["family"], r["pool"]["size"], r["pool"]["flow"]
    pk = picks(r)
    cnt = Counter(pk)
    n = max(1, len(pk))
    out = dict(n=len(pk), distinct_circuits=len(cnt), max_circuit_share=max(cnt.values()) / n if cnt else 0,
               top=[(r["pool"]["circuits"][c], v / n) for c, v in cnt.most_common(5)],
               family={f: sum(v for c, v in cnt.items() if fam[c] == f) / n for f in sorted(set(fam))},
               size={s: sum(v for c, v in cnt.items() if size[c] == s) / n for s in ("small", "medium", "large")},
               flow={f: sum(v for c, v in cnt.items() if flow[c] == f) / n for f in ("techmap", "gates")},
               x7=sum(v for c, v in cnt.items() if fam[c].startswith("x7_")) / n,
               min_family_share=min(sum(v for c, v in cnt.items() if fam[c] == f) / n for f in set(fam)))
    if census:
        rate = np.asarray(census["sample_rate"])
        sel = [i for x in r["iters"] for i in x["chosen"][n_uni:]]
        uni = [i for x in r["iters"] for i in x["chosen"][:n_uni]]
        out.update(census_rate_sel=float(rate[sel].mean()), census_rate_uni=float(rate[uni].mean()),
                   census_allfail_sel=float((rate[sel] == 0).mean()), census_allfail_uni=float((rate[uni] == 0).mean()))
    it = r["iters"]
    out["window_bound_iters"] = sum(1 for x in it if x["n_eligible"] < len(fam))
    out["cap_bound_iters"] = sum(1 for x in it if x["n_capped"] > 0)
    out["q_entropy_min"] = min(x["q_entropy"] for x in it)
    return out


def section_training(runs, census):
    emit("## 3. Training: rewards, circuit selection and policy diagnostics")
    emit()
    rows = []
    for name, r in order(runs):
        it = r["iters"]
        q = max(1, len(it) // 4)
        mu = lambda k, xs: float(np.mean([x[k] for x in xs if x.get(k) is not None]))  # noqa: E731
        h0, h1 = r["history"][0], r["history"][-1]
        rows.append([name, r["policy_updates"], sum(1 for x in it if x["kl_stop"]),
                     f"{mu('reward', it[:q]):.3f} -> {mu('reward', it[-q:]):.3f}",
                     f"{mu('miss_uniform', it):.3f}", f"{mu('miss_selected', it):.3f}",
                     f"{mu('miss_selected', it[:q]) - mu('miss_uniform', it[:q]):+.3f} -> "
                     f"{mu('miss_selected', it[-q:]) - mu('miss_uniform', it[-q:]):+.3f}",
                     f"{mu('q_entropy', it[:q]):.2f} -> {mu('q_entropy', it[-q:]):.2f}",
                     f"{mu('window_reward', it[:q]):.3f} -> {mu('window_reward', it[-q:]):.3f}",
                     f"{h0['val']['kl_ref']:.2f} -> {h1['val']['kl_ref']:.2f}",
                     f"{pct(h0['val']['det'])} -> {pct(h1['val']['det'])}",
                     f"{pct(h0['val']['sample_det'])} -> {pct(h1['val']['sample_det'])}"])
    table(["run", "policy updates", "KL stops", "train reward (first -> last quarter)", "miss, anchor slots",
           "miss, selected slots", "selected - anchor miss (first -> last quarter)", "q-entropy (nats)",
           "window reward (C's pay)", "KL to ref, val", "val det", "val one-sample det"], rows)
    emit("\"Miss\" is 1 - the sample detection rate of a slot's fault under the current generator, from the training "
         "rollouts. The window reward is (1 - p) if p > 0 else 0 per selected slot (what arm C is paid; logged for all arms).")
    emit()
    rows, eff = [], {}
    for arm in ARMS:
        d = [float(np.mean([x["miss_selected"] - x["miss_uniform"] for x in r["iters"]])) for r in runs.values() if r["arm"] == arm]
        w = [float(np.mean([x["window_reward"] for x in r["iters"]])) for r in runs.values() if r["arm"] == arm]
        eff[arm] = dict(miss=d, window=w)
        rows.append([NAME[arm], fmt_t(t_interval(d)), per_seed(d), f"{np.mean(w):.3f}" if w else ""])
    table(["arm", "selected - anchor miss, mean over training [95% t over seeds]", "per seed", "window reward, mean"], rows)
    SUMMARY["selection_effect"] = {k: dict(d=v["miss"], t=t_interval(v["miss"]), window=v["window"]) for k, v in eff.items()}
    stats = {name: selection_stats(r, census) for name, r in runs.items()}
    rows = []
    for name, r in order(runs):
        s = stats[name]
        rows.append([name, s["distinct_circuits"], pct(s["max_circuit_share"]), pct(s["min_family_share"]), pct(s["x7"]),
                     " / ".join(pct(s["size"][k]) for k in ("small", "medium", "large")), pct(s["flow"]["gates"]),
                     pct(s.get("census_rate_uni")), pct(s.get("census_rate_sel")), pct(s.get("census_allfail_sel")),
                     f"{s['q_entropy_min']:.2f}", s["window_bound_iters"], s["cap_bound_iters"],
                     "; ".join(f"{c} {100 * v:.1f}%" for c, v in s["top"][:3])])
    table(["run", "circuits picked", "largest circuit share", "smallest family share", "X7 share", "small / medium / large",
           "gates-flow share", "Z rate, anchor", "Z rate, selected", "Z all-fail, selected", "min q-entropy",
           "iterations window bound", "iterations cap bound", "top circuits"], rows)
    emit("Shares are of the selected half over all iterations. Under arm A (uniform circuits) the expected X7 share is "
         "24/82 = 29.3%, each family's share its circuit count / 82, and the gates-flow share 26/82 = 31.7%. Z rate = "
         "Z's census sample-detection rate on the picked faults (analysis only; B starts its table and C its recent-miss "
         "feature from Z's census aggregated per circuit).")
    emit()
    fams = sorted({f for r in runs.values() for f in r["pool"]["family"]})
    r0 = next(iter(runs.values()))
    n_fc = Counter(r0["pool"]["family"])
    rows = []
    for f in fams:
        row = [f, n_fc[f], pct(n_fc[f] / len(r0["pool"]["family"]))]
        for arm in ARMS:
            v = [stats[n]["family"][f] for n, r in runs.items() if r["arm"] == arm]
            row.append(msd(v))
        cv = [stats[n]["family"][f] for n, r in runs.items() if r["arm"] == "adv"]
        late = [Counter(r["pool"]["family"][c] for c in picks(r, lo=len(r["iters"]) * 3 // 4 + 1)) for r in runs.values()
                if r["arm"] == "adv"]
        row.append(msd([l[f] / max(1, sum(l.values())) for l in late]) if late else "")
        rows.append(row)
    table(["family", "circuits", "uniform share"] + [f"{NAME[a]} share" for a in ARMS] + ["C, last quarter"], rows)
    emit("Mean (sd over seeds) of each family's share of the selected picks.")
    emit()
    SUMMARY["selection_stats"] = stats
    flags = []
    for name, r in runs.items():
        h0 = r["history"][0]["val"]
        for h in r["history"][1:]:
            v = h["val"]
            why = [w for w, bad in (("entropy", v["entropy_per_pi"] < 0.02), ("saturated", v["saturated"] > 0.98),
                                    ("val det drop", v["det"] < h0["det"] - 0.10)) if bad]
            if why:
                flags.append(f"{name}@{h['iter']}: {', '.join(why)}")
        if r["arm"] != "uni":
            m = min(x["q_eff"] for x in r["iters"])
            if m < 5:
                flags.append(f"{name}: effective circuits fell to {m:.1f}")
    emit("Collapse flags (generator: Stage 5's rule on familiar validation; selector: fewer than 5 effective circuits): "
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
    rows = [[name, ", ".join(f"{it}: {pct(v['R'], 2)}" for it, v in r["snapshots"].items()), r["chosen_iter"]]
            for name, r in sorted(sel["runs"].items(), key=lambda kv: (kv[1]["seed"], ARMS.index(kv[1]["arm"])))]
    table(["run", "R8 R per snapshot (iteration: R)", "chosen"], rows)
    emit(f"Written {sel['written_at']}; Z R8 R = {pct(sel['a_r8']['R'], 2)} (techmap {pct(sel['a_r8']['techmap'], 2)}, "
         f"gates {pct(sel['a_r8']['gates'], 2)}). Missing runs: {sel['missing'] or 'none'}.")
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
    z = {rep: sel["a_r8"][rep] for rep in ("techmap", "gates", "R")}
    rows = []
    for rep in ("techmap", "gates", "R"):
        row = [f"R8 {rep}" if rep != "R" else "R (mean of flows)", pct(z[rep])]
        row += [msd(list(R[(rep, arm)].values())) for arm in ARMS]
        for x, y, _ in CONTRASTS:
            ss = sorted(set(R[(rep, x)]) & set(R[(rep, y)]))
            d = [R[(rep, x)][s] - R[(rep, y)][s] for s in ss]
            row.append(f"{fmt_t(t_interval(d))} ({per_seed(d)})" if d else "n/a")
        rows.append(row)
    table(["set", "Z (frozen)"] + [NAME[a] for a in ARMS] + [c for _, _, c in CONTRASTS], rows)
    emit("These are the numbers selection maximised, for every trained arm alike; they are not an unbiased estimate.")
    emit()
    SUMMARY["validation"] = {f"{rep}|{arm}": R[(rep, arm)] for rep in ("techmap", "gates", "R") for arm in ARMS}


def section_test(sel, key_ids="chosen_id", title="## 6. Blind test (scored after selection.json)", tag="test"):
    emit(title)
    emit()
    P = by_seed(sel, key_ids)
    pr = load(ROOT / "results" / "stage7" / "prand.json") or {}
    out, rows, prim = {}, [], {}
    for label, mode, names in GROUPS:
        V = {arm: arm_vecs(P, arm, mode, names) for arm in ARMS}
        if not V["uni"]:
            continue
        zv = z_vec(mode, names)
        row = [label, len(next(iter(V["uni"].values()))), pct(None if zv is None else float(zv.mean()))]
        row += [msd([v.mean() for v in V[arm].values()]) for arm in ARMS]
        o = dict(Z=None if zv is None else float(zv.mean()),
                 arms={arm: {s: float(v.mean()) for s, v in V[arm].items()} for arm in ARMS})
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
    table(["set", "faults", "Z (frozen)"] + [NAME[a] for a in ARMS] + [f"{c} [95% t]" for _, _, c in CONTRASTS], rows)
    rows = []
    for label in ("held-out techmap (5 circuits)", "held-out gates (5 circuits)", "familiar unseen faults (test-fault)"):
        if label not in out:
            continue
        for _, _, cname in CONTRASTS:
            o = out[label][cname]
            if o["D"]:
                rows.append([label, cname, fmt_t(o["t"]), fmt2(o["two_level"]), per_seed(o["D"], [(0, 0, p) for p in o["mcnemar_p"]])])
    if rows:
        table(["set", "contrast", "mean over seeds [95% t]", "two-level bootstrap", "per seed (McNemar p)"], rows)
    if len(prim) == 2:
        Vt, Vg = prim["held-out techmap (5 circuits)"], prim["held-out gates (5 circuits)"]
        prims = {}
        for x, y, cname in CONTRASTS:
            seeds = sorted(set(Vt[x]) & set(Vt[y]) & set(Vg[x]) & set(Vg[y]))
            both = [((Vt[x][s].mean() - Vt[y][s].mean()) + (Vg[x][s].mean() - Vg[y][s].mean())) / 2 for s in seeds]
            prims[cname] = dict(seeds=seeds, D=both, t=t_interval(both), positive=sum(d > 0 for d in both))
        means = {arm: float(np.mean([(Vt[arm][s].mean() + Vg[arm][s].mean()) / 2 for s in Vt[arm] if s in Vg[arm]]))
                 for arm in ARMS if Vt[arm]}
        zt, zg = z_vec("test", GROUPS[0][2]), z_vec("flows", GROUPS[1][2])
        if zt is not None and zg is not None:
            means["Z"] = float((zt.mean() + zg.mean()) / 2)
        out["held-out mean of flows"] = prims
        out["held-out mean of flows, arm means"] = means
        out["PRIMARY"] = prims["C - A"]
        out["CO-PRIMARY"] = prims["C - B"]
        emit(f"**Held-out, mean of the two flows:** " + ", ".join(f"{SHORT.get(k, k)} {pct(v)}" for k, v in means.items()) + ".")
        emit()
        emit(f"**Primary (Q1): C - A = {fmt_t(prims['C - A']['t'])}** over {len(prims['C - A']['D'])} seeds; per seed "
             f"{per_seed(prims['C - A']['D'])}; {prims['C - A']['positive']} of {len(prims['C - A']['D'])} positive. "
             f"**Co-primary (Q2): C - B = {fmt_t(prims['C - B']['t'])}** ({per_seed(prims['C - B']['D'])}; "
             f"{prims['C - B']['positive']} positive). Secondary: B - A = {fmt_t(prims['B - A']['t'])} "
             f"({per_seed(prims['B - A']['D'])}).")
        emit()
    rows = []
    for label, mode, names in GROUPS[:3]:
        zv = z_vec(mode, names)
        if zv is None:
            continue
        for arm in ARMS:
            d = [v.mean() - zv.mean() for v in arm_vecs(P, arm, mode, names).values()]
            if d:
                rows.append([label, NAME[arm], fmt_t(t_interval(d)), per_seed(d)])
                out.setdefault("vs Z", {})[f"{label}|{arm}"] = dict(D=d, t=t_interval(d))
    if rows:
        emit("Each trained arm against Z (one fixed checkpoint, so the interval covers the arm's run spread only):")
        emit()
        table(["set", "arm", "arm - Z over seeds [95% t]", "per seed"], rows)
    rows = []
    for flow, mode, prefix, pk in (("techmap", "test", "", "test|test-circuit:{}"), ("gates", "flows", "gates:", "flows|gates:test-circuit:{}")):
        names = [f"{prefix}test-circuit:{c}" for c in HELD]
        keys = [pk.format(c) for c in HELD]
        if not all(k in pr for k in keys):
            continue
        p = np.concatenate([np.asarray(pr[k]) for k in keys])
        for lab, m in (("hard (p_rand < 1%)", p < 0.01), ("1% <= p_rand < 10%", (p >= 0.01) & (p < 0.1)), ("p_rand >= 10%", p >= 0.1)):
            V = {arm: arm_vecs(P, arm, mode, names, mask=m) for arm in ARMS}
            if not V["uni"]:
                continue
            zv = z_vec(mode, names, mask=m)
            row = [flow, lab, int(m.sum()), pct(None if zv is None else float(zv.mean()))]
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
        if V["uni"]:
            zv = z_vec("test", ["test-fault"], mask=m)
            row = ["familiar", "hard (p_rand < 1%)", int(m.sum()), pct(None if zv is None else float(zv.mean()))]
            row += [msd([v.mean() for v in V[arm].values()]) for arm in ARMS]
            for x, y, cname in CONTRASTS:
                _, D, _ = contrast(V[x], V[y])
                row.append(fmt_t(t_interval(D)) if D else "n/a")
                out[f"familiar hard|{cname}"] = dict(D=D, t=t_interval(D) if D else None)
            rows.append(row)
    if rows:
        emit("By fault difficulty (p_rand from Stage 7's prand.json; held-out circuits pooled):")
        emit()
        table(["flow", "difficulty", "faults", "Z"] + [NAME[a] for a in ARMS] + [c for _, _, c in CONTRASTS], rows)
    rows, rrows = [], []
    for label, mode, names in GROUPS[:3]:
        zv, za = z_vec(mode, names), z_vec(mode, names, "act_bits")
        if zv is not None and za is not None:
            rows.append([label, "Z (frozen)", pct(za.mean()), pct(zv[za == 1].mean())])
        for arm in ARMS:
            acts, dets, keep, gain, lost = [], [], [], [], []
            for s, ids in P.items():
                r = rec(mode, ids.get(arm, ""))
                if r and all("act_bits" in r["sets"].get(n, {}) for n in names):
                    a_, d_ = vec(r, names, "act_bits"), vec(r, names)
                    acts.append(a_.mean())
                    dets.append(d_[a_ == 1].mean())
                    if zv is not None:
                        keep.append(d_[zv == 1].mean())
                        gain.append(d_[zv == 0].mean())
                        lost.append(int(((zv == 1) & (d_ == 0)).sum()))
            if acts:
                rows.append([label, NAME[arm], msd(acts), msd(dets)])
                out.setdefault("activation", {})[f"{label}|{arm}"] = dict(act=acts, det_given_act=dets)
            if keep:
                rrows.append([label, NAME[arm], msd(keep), msd(gain), f"{np.mean(lost):.1f}"])
    if rows:
        emit("Activation (the vector excites the fault) and detection among activated faults:")
        emit()
        table(["set", "model", "activated %", "detected among activated %"], rows)
    if rrows:
        emit("Retention against Z: of the faults Z detects, the share each arm still detects; of the faults Z misses, the "
             "share each arm newly detects:")
        emit()
        table(["set", "arm", "kept (of Z's detected) %", "gained (of Z's missed) %", "Z-detected faults lost, mean"], rrows)
    SUMMARY[tag] = out


def section_v7(sel):
    """V7 (validation suite, never trained on and never used for selection here): per family and flow."""
    try:
        from src.synth7 import V7_FAMILY, V7_VARIANTS
    except Exception:                     # noqa: BLE001
        return
    P = by_seed(sel)
    rows, out = [], {}
    for rep in ("techmap", "gates"):
        zr = rec(f"v7_{rep}", Z_ID)
        if not zr:
            continue
        fams = sorted(set(V7_FAMILY.values()))
        for f in fams + ["ALL"]:
            names = [k for k in zr["sets"] if (f == "ALL" or V7_FAMILY.get(k.split(":")[2]) == f)]
            if not names:
                continue
            zv = vec(zr, names)
            V = {arm: arm_vecs(P, arm, f"v7_{rep}", names) for arm in ARMS}
            if not V["uni"]:
                continue
            row = [rep, f, len(names), len(zv), pct(zv.mean())] + [msd([v.mean() for v in V[a].values()]) for a in ARMS]
            for x, y, cname in CONTRASTS:
                _, D, _ = contrast(V[x], V[y])
                row.append(fmt_t(t_interval(D)) if D else "n/a")
                out[f"{rep}|{f}|{cname}"] = dict(D=D, t=t_interval(D) if D else None)
            rows.append(row)
    if rows:
        emit("## 6b. V7 per family (Stage 7's validation suite: the Stage 6 families at sizes never trained on and "
             "composition variants; scored after selection, analysis only)")
        emit()
        table(["flow", "family", "circuits", "faults", "Z"] + [NAME[a] for a in ARMS] + [c for _, _, c in CONTRASTS], rows)
        emit(f"V7 has no X7-family circuit: X7 families are training-only. Composition variants: {', '.join(sorted(V7_VARIANTS))} "
             "and the randx / randw circuits.")
        emit()
        SUMMARY["v7"] = out


def section_r8_circuits(sel):
    """R8 per circuit at the selected checkpoints (validation; per-circuit structure, analysis only)."""
    P = by_seed(sel)
    rows = []
    for rep in ("techmap", "gates"):
        zr = rec(f"r8_{rep}", Z_ID)
        if not zr:
            continue
        for name in sorted(zr["sets"]):
            zv = vec(zr, [name])
            V = {arm: arm_vecs(P, arm, f"r8_{rep}", [name]) for arm in ARMS}
            if not V["uni"]:
                continue
            _, D, _ = contrast(V["adv"], V["uni"])
            rows.append([rep, name.split(":")[-1], len(zv), pct(zv.mean())] + [msd([v.mean() for v in V[a].values()]) for a in ARMS]
                        + [fmt_t(t_interval(D)) if D else "n/a"])
    if rows:
        emit("R8 per circuit at the selected checkpoints (validation, so selection-biased for every arm alike):")
        emit()
        table(["flow", "circuit", "faults", "Z"] + [NAME[a] for a in ARMS] + ["C - A [95% t]"], rows)


def section_z_repro():
    rows = []
    for mode in ("test", "flows"):
        f = Z_ID.replace("/", "__") + ".json"
        a, b = load(OUT / mode / f), load(ROOT / "results" / "stage11" / mode / f)
        if not a or not b:
            continue
        common = sorted(set(a["sets"]) & set(b["sets"]))
        n = sum(len(b["sets"][k]["det_bits"]) for k in common)
        d = sum(x != y for k in common for x, y in zip(a["sets"][k]["det_bits"], b["sets"][k]["det_bits"]))
        rows.append([mode, len(common), n, d])
    if rows:
        emit("Z's blind records, re-scored in Stage 12 after selection, against Stage 11's committed records for the same "
             "checkpoint:")
        emit()
        table(["mode", "sets", "faults", "faults that differ"], rows)
        SUMMARY["z_repro"] = rows


def section_crossbox():
    cb = load(OUT / "crossbox.json")
    if not cb:
        return
    emit("Box 2 against box 1 (box 1 stopped at iterations 150-190; `crossbox.json`): snapshot hashes (policy, critic, "
         f"selector) equal for every box-1 snapshot that reached main: **{cb['all_snapshots_equal']}** "
         f"({sum(1 for v in cb['snapshots'].values() if v.get('equal'))} of {len(cb['snapshots'])}); every IT line box 1 "
         f"logged equal on box 2: **{cb['all_logs_equal']}** ({sum(v['compared'] for v in cb['logs'].values())} lines in "
         f"{len(cb['logs'])} runs).")
    emit()
    SUMMARY["crossbox"] = {k: cb[k] for k in ("all_snapshots_equal", "all_logs_equal")}


def section_compute(runs, census):
    emit("## 8. Compute")
    emit()
    rows = []
    for name, r in order(runs):
        rows.append([name, f"{r['load_seconds']:.0f}", f"{r['wall_minutes']:.1f}", f"{r['monitor_minutes']:.1f}",
                     f"{r['s_per_iter']:.2f}", r["policy_updates"], f"{r['reward_vectors']:,}",
                     f"{r['peak_mem_mb']:.0f}" if r.get("peak_mem_mb") else "", r["determinism"]["mode"]])
    if rows:
        table(["run", "data load s", "wall min", "of which monitoring min", "s / iteration (fwd + sim + update)",
               "policy updates", "exactly simulated vectors", "peak GPU MB", "determinism"], rows)
        per_arm = {arm: [r["wall_minutes"] for r in runs.values() if r["arm"] == arm] for arm in ARMS}
        emit("Wall minutes per arm (mean over seeds): " + ", ".join(f"{SHORT[a]} {np.mean(v):.1f}" for a, v in per_arm.items() if v) + ".")
        emit()
        SUMMARY["compute_per_arm"] = per_arm
    if census:
        emit(f"Census (Z on all {census['n']:,} pool faults, 8 samples + the deterministic vector): {census['seconds']:.0f} s, "
             f"once, shared by every arm (the initial recent-miss table).")
        emit()
    mon = next((p for p in (OUT / "logs" / "mon.txt", Path("/kaggle/working/logs12/mon.txt")) if p.exists()), None)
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
            busy = [r for r in rows if r[1] > 6]
            s = busy or rows
            emit(f"Box monitor (`logs/mon.txt`, every 2 min, {len(rows)} samples, {rows[0][0]} to {rows[-1][0]} UTC; {len(busy)} "
                 f"samples with 1-min load > 6): 1-min load mean {np.mean([r[1] for r in s]):.1f} on 4 vCPUs, lowest available "
                 f"memory {min(r[2] for r in rows):,} MB of 31 GB, GPU utilisation mean "
                 f"{' / '.join(f'{np.mean([r[3][i] for r in s if len(r[3]) > i]):.0f}%' for i in range(2))}, peak GPU memory "
                 f"{' / '.join(f'{max(r[4][i] for r in rows if len(r[4]) > i):,} MB' for i in range(2))} (GPU 0 / GPU 1).")
            emit()
    lat = load(OUT / "latency.json")
    if lat:
        names = sorted(lat)
        circ = list(lat[names[0]]["ms"])
        rows = [[c] + [f"{lat[n]['ms'][c]['ms_one']:.1f} / {lat[n]['ms'][c]['ms_batched']:.2f}" for n in names] for c in circ]
        params = ", ".join(f"{n}: {lat[n]['params']:,} parameters" for n in names)
        emit(f"Generator inference latency, ms per fault one at a time / batched (64 faults of one circuit), "
             f"{lat[names[0]]['gpu']}; the architecture is unchanged, so every arm costs the same ({params}):")
        emit()
        table(["circuit"] + names, rows)


def main():
    aud = load(OUT / "audit.json")
    sel = load(OUT / "selection.json")
    census = load(OUT / "census.json")
    emit("# Stage 12 tables (generated by scripts/stage12_report.py; do not edit)")
    emit()
    section_task1(aud)
    section_pilot(aud)
    runs = main_runs(sel)
    if runs:
        section_training(runs, census)
    section_selection(sel)
    if sel:
        section_validation(sel)
        section_r8_circuits(sel)
        section_test(sel)
        section_v7(sel)
        section_z_repro()
        if sel.get("secondary_ids"):
            section_test(sel, "final_id", "## 7. Secondary: final iterates (no selection)", tag="final")
    section_compute(runs, census)
    section_crossbox()
    (OUT / "tables.md").write_text("\n".join(LINES) + "\n")
    (OUT / "summary.json").write_text(json.dumps(SUMMARY, indent=1, default=float))
    print("\n".join(LINES)[-3000:])


if __name__ == "__main__":
    main()
