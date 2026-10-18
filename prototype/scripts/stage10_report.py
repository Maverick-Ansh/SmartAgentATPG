"""Stage 10 tables: results/stage10/tables.md and summary.json, from result files only.

    python scripts/stage10_report.py

Reads results/stage10/{audit.json, selection.json, runs/*.json, r8_*/, test/, flows/} and Stage 7's
prand.json (fault difficulty). Loads no dataset and no model.

Statistics (results/stage10/protocol.md): the unit of replication is the seed pair. For each pair
D_s = detection(PPO_s) - detection(SL_s) on the pooled faults of a set; reported as the mean over
pairs with a 95% t interval over pairs, the per-pair values, Stage 9's two-level bootstrap (runs
within arm and faults resampled together) and per-pair exact McNemar p values (fault level).
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "stage10"
HELD = ("c2670", "c3540", "c5315", "c7552", "c6288")
START_ID = "s8/independent_care_sur0.1_1c_5000_s2_enc-topo_data-gatesmix"
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365}
LINES = []
SUMMARY = {}


def emit(s=""):
    LINES.append(s)


def table(head, rows):
    emit("| " + " | ".join(str(h) for h in head) + " |")
    emit("|" + "---|" * len(head))
    for r in rows:
        emit("| " + " | ".join(str(x) for x in r) + " |")
    emit()


def load(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def rec(mode_dir, cid):
    return load(OUT / mode_dir / (cid.replace("/", "__") + ".json"))


def vec(r, names, key="det_bits"):
    return np.concatenate([np.frombuffer(r["sets"][n][key].encode(), dtype=np.uint8).astype(float) - 48
                           for n in names])


def pct(x, d=1):
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.{d}f}"


def msd(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return "n/a"
    return f"{100 * np.mean(xs):.1f} +- {100 * np.std(xs, ddof=1):.1f}" if len(xs) > 1 else f"{100 * xs[0]:.1f}"


def t_interval(d):
    d = np.asarray(d, dtype=float)
    k = len(d)
    if k < 2:
        return float(d.mean()) if k else None, None, None
    h = T975[k - 1] * d.std(ddof=1) / math.sqrt(k)
    return float(d.mean()), float(d.mean() - h), float(d.mean() + h)


def fmt_t(t):
    m, lo, hi = t
    if m is None:
        return "n/a"
    return f"{100 * m:+.2f}" if lo is None else f"{100 * m:+.2f} [{100 * lo:+.2f}, {100 * hi:+.2f}]"


def two_level(A, B, n_boot=2000, seed=0):
    if len(A) < 2 or len(B) < 2:
        return None
    rng = np.random.default_rng(seed)
    A, B = np.stack(A), np.stack(B)
    d0 = float(A.mean() - B.mean())
    out = []
    for _ in range(n_boot):
        f = rng.integers(0, A.shape[1], A.shape[1])
        ia, ib = rng.integers(0, len(A), len(A)), rng.integers(0, len(B), len(B))
        out.append(A[ia][:, f].mean() - B[ib][:, f].mean())
    return d0, float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def fmt2(t):
    return "n/a" if t is None else f"{100 * t[0]:+.2f} [{100 * t[1]:+.2f}, {100 * t[2]:+.2f}]"


def mcnemar(a, b):
    n10, n01 = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    n = n10 + n01
    if n == 0:
        return n10, n01, 1.0
    try:
        from scipy.stats import binomtest
        return n10, n01, float(binomtest(n10, n, 0.5).pvalue)
    except ImportError:
        k = min(n10, n01)
        p = 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
        return n10, n01, min(1.0, p)


# ------------------------------------------------------------------ sections


def section_task1(aud):
    emit("## 1. Reproducible baseline (Task 1)")
    emit()
    if not aud:
        emit("audit.json missing.")
        emit()
        return
    t, v = aud["task1"], aud["versions"]
    rows = [["start checkpoint", f"`{t['start']}`"], ["md5", f"`{t['md5']}`"], ["sha256", f"`{t['sha256']}`"],
            ["weights sha256 (exact tensors)", f"`{t['state_sha256']}`"], ["best step / parameters", f"{t['best_step']} / {t['params']:,}"],
            ["training arguments", "`" + json.dumps({k: t["args"].get(k) for k in ("head", "loss", "surrogate", "surrogate_one_circuit", "steps", "batch", "lr", "seed", "tag")}) + "`"],
            ["gatesmix data record == Stage 8's", str(t.get("data_record_equal_stage8"))],
            ["training examples", str(t.get("data_n_train"))]]
    m = t.get("stage9_manifest")
    if m:
        rows.append(["Stage 9 manifest md5 / sha256 match", str(m.get("md5") == t["md5"] and m.get("sha256") == t["sha256"])])
    rows += [[k, str(v.get(k))] for k in ("commit", "torch", "cuda", "torch_geometric", "yosys", "gpu", "python")]
    table(["item", "value"], rows)
    rows = []
    for rep, r in t.get("r8_rescore", {}).items():
        rows.append([f"R8 {rep}", r["faults"], r["mismatches"], pct(r["macro_stage9"]), pct(r["macro"]),
                     ", ".join(r["sets_missing"]) or "none"])
    if rows:
        emit("The start re-scored on R8 (validation) against Stage 9's committed record, fault by fault:")
        emit()
        table(["set", "faults", "detection mismatches", "committed R", "re-scored R", "sets missing"], rows)
    SUMMARY["task1"] = dict(md5=t["md5"], r8=t.get("r8_rescore"))


def section_audit(aud):
    emit("## 2. Determinism audit (Task 2)")
    emit()
    if not aud:
        emit("audit.json missing.")
        emit()
        return
    rows = []
    for mode, s in aud["supervised"].items():
        if "missing" in s:
            rows.append([mode, "missing: " + ", ".join(s["missing"])] + [""] * 7)
            continue
        r8 = s.get("r8") or {}
        f = lambda rep: (f"{r8[rep]['differ']} / {r8[rep]['faults']} ({100 * r8[rep]['gap']:+.2f})"  # noqa: E731
                         if r8.get(rep) else "n/a")
        rows.append([mode, "yes" if s["identical_raw"] else "no", f"{s['max_abs_diff_raw']:.3g}",
                     "yes" if s["history_identical"] else f"no (from step {s['first_history_difference']['step']})",
                     f("techmap"), f("gates"),
                     " / ".join(f"{x:.0f}" for x in s["ms_per_step"] if x is not None),
                     " / ".join(f"{x:.1f}" for x in s["train_minutes"] if x is not None),
                     f"`{s['raw_sha'][0][:12]}` / `{s['raw_sha'][1][:12]}`"])
    emit("**Supervised** (gatesmix trainer unchanged, seed 2, 250 steps of the 5,000-step schedule, "
         "two runs per mode, same initial weights and batch stream):")
    emit()
    table(["determinism", "weights bit-identical", "max |param diff|", "logged losses identical",
           "R8 techmap faults differing (R gap)", "R8 gates faults differing (R gap)", "ms / step",
           "minutes", "raw-weight sha256"], rows)
    cm = aud.get("supervised_cross_mode") or {}
    if cm.get("techmap"):
        emit(f"Across modes (offA vs onA, same seed): R8 techmap {cm['techmap']['differ']} / {cm['techmap']['faults']} "
             f"faults differ, gates {cm['gates']['differ']} / {cm['gates']['faults']}.")
        emit()
    rows = []
    for name, p in aud["ppo"].items():
        if "missing" in p:
            rows.append([name, "missing: " + ", ".join(p["missing"])] + [""] * 6)
            continue
        idp = all(p["identical_policy"].values())
        ido = all(p["identical_optimizer"].values())
        fd = p.get("first_log_difference")
        rows.append([name, "yes" if idp else "no", "yes" if ido else "no",
                     "yes" if p["iteration_logs_identical"] else f"no (from iteration {fd['iter']})",
                     "yes" if p["monitor_identical"] else "no",
                     " / ".join(f"{x:.2f}" for x in p["s_per_iter"]),
                     " / ".join(f"{x:.0f}" for x in p["peak_mem_mb"] if x is not None)])
    emit("**PPO / control updates** (20 iterations from the start, seed 0, two runs per row):")
    emit()
    table(["run", "policy bit-identical (it 10, 20)", "optimizer state identical", "per-iteration logs identical",
           "monitoring (exact detection) identical", "s / iteration", "peak GPU MB"], rows)
    SUMMARY["audit"] = dict(supervised={k: dict(identical=v.get("identical_raw"), r8=v.get("r8"),
                                                ms_per_step=v.get("ms_per_step")) for k, v in aud["supervised"].items()},
                            ppo={k: dict(identical=all(v.get("identical_policy", {0: False}).values()),
                                         s_per_iter=v.get("s_per_iter")) for k, v in aud["ppo"].items()})


def main_runs(sel):
    runs = {}
    for p in sorted((OUT / "runs").glob("*.json")):
        if p.name.startswith("data_"):
            continue
        r = load(p)
        if "_aud" in r["run"]:
            continue
        if sel and re.fullmatch(rf"(ppo|sl){'_det' if sel['det'] else ''}_{sel['iters']}_s\d+", r["run"]):
            runs[r["run"]] = r
    return runs


def section_training(runs):
    emit("## 3. Training runs (Task 4)")
    emit()
    rows = []
    for name, r in sorted(runs.items()):
        h0, h1 = r["history"][0], r["history"][-1]
        it = r["iters"]
        pol = [l for l in it if l["policy_update"]]
        rw = [l.get("reward") for l in it if l.get("reward") is not None]
        rows.append([name, r["policy_updates"], sum(1 for l in it if l.get("kl_stop")),
                     f"{r['wall_minutes']:.1f}", f"{r['s_per_iter']:.2f}",
                     f"{np.mean(rw[:20]):.3f} -> {np.mean(rw[-20:]):.3f}" if rw else "",
                     f"{h1['val']['kl_ref']:.3f}", f"{h0['val']['entropy_per_pi']:.3f} -> {h1['val']['entropy_per_pi']:.3f}",
                     f"{100 * h1['val']['bits_changed']:.1f}",
                     f"{pct(h0['val']['det'])} -> {pct(h1['val']['det'])}",
                     f"{pct(h0['r8_techmap']['det'])} -> {pct(h1['r8_techmap']['det'])}",
                     f"{pct(h0['r8_gates']['det'])} -> {pct(h1['r8_gates']['det'])}",
                     f"{pct(h0['val']['sample_det'])} -> {pct(h1['val']['sample_det'])}"])
    table(["run", "policy updates", "KL early stops", "wall min", "s / iter", "train reward (first -> last 20 it)",
           "KL to start (val, end)", "entropy / PI (val)", "det. bits changed %", "familiar val det (300)",
           "R8 techmap sample det", "R8 gates sample det", "one-sample det (val)"], rows)
    emit("Monitoring columns are the fixed in-training samples (300 familiar validation faults, 15 faults per "
         "R8 set and flow), iteration 0 -> the last iteration. Selection does not use them.")
    emit()
    curve = {}
    for name, r in runs.items():
        curve[name] = [dict(iter=h["iter"], val_det=h["val"]["det"], r8_tm=h["r8_techmap"]["det"],
                            r8_g=h["r8_gates"]["det"], kl=h["val"]["kl_ref"], ent=h["val"]["entropy_per_pi"],
                            sample=h["val"]["sample_det"]) for h in r["history"]]
    SUMMARY["curves"] = curve


def section_selection(sel):
    emit("## 4. Selection (validation only)")
    emit()
    if not sel:
        emit("selection.json missing.")
        emit()
        return
    emit(f"Rule: {sel['rule']}. Written {sel['written_at']}. Start R8: techmap {pct(sel['start_r8']['techmap'])}, "
         f"gates {pct(sel['start_r8']['gates'])}, R {pct(sel['start_r8']['R'])}.")
    emit()
    rows = []
    for name, r in sorted(sel["runs"].items()):
        rows.append([name, r["chosen_iter"]] + [f"{it}: {pct(v['R'])}" for it, v in sorted(r["snapshots"].items(), key=lambda kv: int(kv[0]))])
    width = max(len(r) for r in rows) if rows else 2
    table(["run", "chosen iteration"] + [f"snapshot {i + 1}: R" for i in range(width - 2)],
          [r + [""] * (width - len(r)) for r in rows])


def pairs(sel, key="chosen_id"):
    out = {}
    for name, r in sel["runs"].items():
        out.setdefault(r["seed"], {})[r["arm"]] = r[key]
    return {s: v for s, v in sorted(out.items()) if "ppo" in v and "sl" in v}


def compare(sel, P, mode_dir, names, key="det_bits", mask=None):
    """-> rows of (seed, ppo, sl, D, mcnemar) and the vectors, for one pooled set group."""
    A, B, D, rows = [], [], [], []
    for s, ids in P.items():
        ra, rb = rec(mode_dir, ids["ppo"]), rec(mode_dir, ids["sl"])
        if not ra or not rb or not all(n in ra["sets"] and n in rb["sets"] for n in names):
            continue
        a, b = vec(ra, names, key), vec(rb, names, key)
        if mask is not None:
            a, b = a[mask], b[mask]
        A.append(a)
        B.append(b)
        D.append(a.mean() - b.mean())
        rows.append((s, a.mean(), b.mean(), a.mean() - b.mean(), mcnemar(a, b)))
    return A, B, D, rows


def start_vec(mode_dir, names, key="det_bits", mask=None):
    r = rec(mode_dir, START_ID)
    if not r or not all(n in r["sets"] for n in names):
        return None
    v = vec(r, names, key)
    return v if mask is None else v[mask]


GROUPS = [
    ("held-out techmap (5 circuits)", "test", [f"test-circuit:{c}" for c in HELD]),
    ("held-out gates (5 circuits)", "flows", [f"gates:test-circuit:{c}" for c in HELD]),
    ("familiar unseen faults (test-fault)", "test", ["test-fault"]),
] + [(f"{c} techmap", "test", [f"test-circuit:{c}"]) for c in HELD] + \
    [(f"{c} gates", "flows", [f"gates:test-circuit:{c}"]) for c in HELD]


def section_validation(sel):
    emit("## 5. Validation at the selected checkpoints (R8)")
    emit()
    P = pairs(sel)
    rows, Dall = [], {}
    for rep in ("techmap", "gates"):
        import importlib
        sys.path.insert(0, str(ROOT / "scripts"))
        s8sel = importlib.import_module("stage8_select")
        dA, dB, D = [], [], []
        for s, ids in P.items():
            ra, rb = rec(f"r8_{rep}", ids["ppo"]), rec(f"r8_{rep}", ids["sl"])
            if ra and rb:
                dA.append(s8sel.R(ra, rep))
                dB.append(s8sel.R(rb, rep))
                D.append(dA[-1] - dB[-1])
        Dall[rep] = D
        rows.append([f"R8 {rep} (macro)", pct(sel["start_r8"][rep]), msd(dA), msd(dB), fmt_t(t_interval(D)),
                     ", ".join(f"{100 * d:+.1f}" for d in D)])
    both = [(a + b) / 2 for a, b in zip(Dall.get("techmap", []), Dall.get("gates", []))]
    rows.append(["R (mean of flows)", pct(sel["start_r8"]["R"]), "", "", fmt_t(t_interval(both)),
                 ", ".join(f"{100 * d:+.1f}" for d in both)])
    table(["set", "start", "PPO (A)", "SL control (B)", "A - B, mean over pairs [95% t]", "per pair"], rows)
    emit("These are the numbers selection maximised, for both arms alike; they are not an unbiased estimate.")
    emit()
    SUMMARY["validation_D"] = dict(techmap=Dall.get("techmap"), gates=Dall.get("gates"), both=both,
                                   both_t=t_interval(both) if both else None)


def section_test(sel, key_ids="chosen_id", title="## 6. Blind test (scored after selection.json)", tag="test"):
    emit(title)
    emit()
    P = pairs(sel, key_ids)
    pr = load(ROOT / "results" / "stage7" / "prand.json") or {}
    rows, out = [], {}
    prim = {}
    for label, mode, names in GROUPS:
        A, B, D, pr_rows = compare(sel, P, mode, names)
        if not D:
            continue
        sv = start_vec(mode, names)
        out[label] = dict(D=D, t=t_interval(D), A=[a.mean() for a in A], B=[b.mean() for b in B],
                          start=None if sv is None else float(sv.mean()), n=int(len(A[0])))
        if label.startswith("held-out"):
            prim[label] = (A, B, D)
        rows.append([label, len(A[0]), pct(out[label]["start"]), msd(out[label]["A"]), msd(out[label]["B"]),
                     fmt_t(t_interval(D)), fmt2(two_level(A, B)),
                     ", ".join(f"{100 * d:+.1f} (p {m[2]:.2g})" for _, _, _, d, m in pr_rows)])
    table(["set", "faults", "start", "PPO (A)", "SL control (B)", "A - B over pairs [95% t]",
           "A - B two-level bootstrap", "per pair: A - B (McNemar p)"], rows)
    if len(prim) == 2:
        k = min(len(v[2]) for v in prim.values())
        both = [(prim["held-out techmap (5 circuits)"][2][i] + prim["held-out gates (5 circuits)"][2][i]) / 2 for i in range(k)]
        t = t_interval(both)
        out["PRIMARY"] = dict(D=both, t=t, positive=sum(d > 0 for d in both), pairs=k)
        emit(f"**Primary outcome** (held-out, mean of the two flows): A - B = {fmt_t(t)} over {k} pairs; "
             f"per pair {', '.join(f'{100 * d:+.2f}' for d in both)}; {sum(d > 0 for d in both)} of {k} positive.")
        emit()
    # each arm against the start
    rows = []
    for label, mode, names in GROUPS[:3]:
        sv = start_vec(mode, names)
        if sv is None:
            continue
        for arm in ("ppo", "sl"):
            vs = [vec(r, names) for s, ids in P.items() if (r := rec(mode, ids[arm])) and all(n in r["sets"] for n in names)]
            if vs:
                d = [v.mean() - sv.mean() for v in vs]
                rows.append([label, arm, fmt_t(t_interval(d)), ", ".join(f"{100 * x:+.1f}" for x in d)])
    if rows:
        emit("Each arm against the start (the start is one fixed checkpoint, so the interval covers the arm's run "
             "spread only):")
        emit()
        table(["set", "arm", "arm - start over seeds [95% t]", "per seed"], rows)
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
            A, B, D, _ = compare(sel, P, mode, names, mask=m)
            if not D:
                continue
            sv = start_vec(mode, names, mask=m)
            rows.append([flow, lab, int(m.sum()), pct(None if sv is None else float(sv.mean())),
                         msd([a.mean() for a in A]), msd([b.mean() for b in B]), fmt_t(t_interval(D)), fmt2(two_level(A, B))])
            out[f"{flow} {lab}"] = dict(D=D, t=t_interval(D), A=[a.mean() for a in A], B=[b.mean() for b in B])
    if "test|test-fault" in pr:
        p = np.asarray(pr["test|test-fault"])
        A, B, D, _ = compare(sel, P, "test", ["test-fault"], mask=p < 0.01)
        if D:
            sv = start_vec("test", ["test-fault"], mask=p < 0.01)
            rows.append(["familiar", "hard (p_rand < 1%)", int((p < 0.01).sum()), pct(None if sv is None else float(sv.mean())),
                         msd([a.mean() for a in A]), msd([b.mean() for b in B]), fmt_t(t_interval(D)), fmt2(two_level(A, B))])
            out["familiar hard"] = dict(D=D, t=t_interval(D))
    if rows:
        emit("By fault difficulty (p_rand from Stage 7's prand.json; held-out circuits pooled):")
        emit()
        table(["flow", "difficulty", "faults", "start", "PPO (A)", "SL (B)", "A - B over pairs [95% t]",
               "two-level"], rows)
    # activation / propagation split
    rows = []
    for label, mode, names in GROUPS[:2]:
        for arm in ("ppo", "sl"):
            acts, dets = [], []
            for s, ids in P.items():
                r = rec(mode, ids[arm])
                if r and all("act_bits" in r["sets"].get(n, {}) for n in names):
                    a, d = vec(r, names, "act_bits"), vec(r, names)
                    acts.append(a.mean())
                    dets.append(d[a == 1].mean())
            if acts:
                rows.append([label, arm, msd(acts), msd(dets)])
        r0 = rec(mode, START_ID)
        if r0 and all("act_bits" in r0["sets"].get(n, {}) for n in names):
            a, d = vec(r0, names, "act_bits"), vec(r0, names)
            rows.append([label, "start", pct(a.mean()), pct(d[a == 1].mean())])
    if rows:
        emit("Activation (the vector excites the fault) and detection among activated faults:")
        emit()
        table(["set", "model", "activated %", "detected among activated %"], rows)
    SUMMARY[tag] = out


def section_compute(runs, aud):
    emit("## 8. Compute")
    emit()
    rows = []
    for name, r in sorted(runs.items()):
        rows.append([name, f"{r['load_seconds']:.0f}", f"{r['wall_minutes']:.1f}", f"{r['monitor_minutes']:.1f}",
                     f"{r['s_per_iter']:.2f}", r["policy_updates"], f"{r['reward_vectors']:,}",
                     f"{r['peak_mem_mb']:.0f}" if r.get("peak_mem_mb") else "", r["determinism"]["mode"]])
    table(["run", "data load s", "wall min", "of which monitoring min", "s / iteration", "policy updates",
           "exactly simulated vectors", "peak GPU MB", "determinism"], rows)
    lat = []
    if aud:
        for mode, s in aud["supervised"].items():
            if mode != "off":                       # deterministic kernels are a training setting
                continue
            for L in s.get("latency") or []:
                if isinstance(L, dict) and L and "error" not in L:
                    lat.append(L)
    if lat:
        circ = sorted(set().union(*[set(L) for L in lat]))
        rows = [[c, f"{np.mean([L[c]['ms_one'] for L in lat if c in L]):.1f}",
                 f"{np.mean([L[c]['ms_batched'] for L in lat if c in L]):.2f}"] for c in circ]
        emit("Inference latency of this architecture (unchanged by PPO or the control; the two default-mode audit runs' "
             "post-training probe, PyTorch's default kernels, on a T4 shared with three other trainers):")
        emit()
        table(["circuit", "ms / fault, one at a time", "ms / fault, batched (64)"], rows)


def main():
    aud = load(OUT / "audit.json")
    sel = load(OUT / "selection.json")
    emit("# Stage 10 tables (generated by scripts/stage10_report.py; do not edit)")
    emit()
    section_task1(aud)
    section_audit(aud)
    runs = main_runs(sel) if sel else {}
    if runs:
        section_training(runs)
    section_selection(sel)
    if sel:
        section_validation(sel)
        section_test(sel)
        if sel.get("secondary_ids"):
            section_test(sel, "final_id", "## 7. Secondary: final iterates (no selection)", tag="final")
    section_compute(runs, aud)
    (OUT / "tables.md").write_text("\n".join(LINES) + "\n")
    (OUT / "summary.json").write_text(json.dumps(SUMMARY, indent=1, default=float))
    print("\n".join(LINES)[-3000:])


if __name__ == "__main__":
    main()
