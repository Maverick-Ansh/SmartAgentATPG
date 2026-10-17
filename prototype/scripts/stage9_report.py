"""Stage 9: every table of the report, from stored per-fault results only.

    python scripts/stage9_report.py          # -> results/stage9/tables.md, summary.json

Reads results/stage9/{r8_techmap,r8_gates,val7,test,flows,failures,runs,logs}/, pilot.json,
selection.json, repro.json, audit.json, protocol.md; Stage 7 / 8 run records (training curves of
the gatesmix baseline) and Stage 7's prand.json (fault difficulty). Loads no dataset and no model.

Statistics are Stage 7 / 8's: per-fault paired tests, seed-matched (95% bootstrap interval of the
seed-averaged difference, 10,000 resamples; exact McNemar pooled over seed pairs, "b/c" = faults
only the first / only the second detects).
"""

from __future__ import annotations

import json
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import stage7_report as r7  # noqa: E402
import stage8_select as s8sel  # noqa: E402

R9 = ROOT / "results" / "stage9"
HELD = r7.HELD
P = "independent_care_sur0.1_1c_"
OUT, SUMMARY = [], {}
bits, paired, fmt_paired, pct, msd = r7.bits, r7.paired, r7.fmt_paired, r7.pct, r7.msd


def emit(s=""):
    OUT.append(s)


def table(head, rows):
    emit("| " + " | ".join(head) + " |")
    emit("|" + "---|" * len(head))
    for r in rows:
        emit("| " + " | ".join(str(x) for x in r) + " |")
    emit()


def records(d: Path):
    out = {}
    for p in sorted(d.glob("*.json")) if d.exists() else []:
        r = json.loads(p.read_text())
        out[r["id"]] = r
    return out


def load(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def gm(seed, suffix=""):
    return f"{'s7' if seed == 0 else 's8'}/{P}5000_s{seed}_enc-topo_data-gatesmix{suffix}"


def act(seed, suffix=""):
    return f"s9/{P}act0.1_5000_s{seed}_enc-topo_data-gatesmix{suffix}"


G = {
    "gatesmix": [gm(k) for k in range(3)],
    "act": [act(k) for k in range(3)],
    "Stage 7 selected": [f"s65/{P}10000_s{k}_enc-topo_data-syn_at2500#cur" for k in range(3)],
    "CA": [f"s6/{P}5000_s{k}_enc-topo_data-syn" for k in range(3)],
}
RTM, RG, VAL, TEST, FLOWS, FAIL = ({} for _ in range(6))


def have(recs, gname, names=None):
    out = []
    for i in G[gname]:
        r = recs.get(i)
        if r and (names is None or all(n in r["sets"] for n in names)):
            out.append(r)
    return out


def cat(rec, names, key="det_bits"):
    if key == "det_bits":
        return np.concatenate([bits(rec, n) for n in names])
    return np.concatenate([np.frombuffer(rec["sets"][n][key].encode(), dtype=np.uint8).astype(float) - 48
                           for n in names])


def held_names(prefix=""):
    return [f"{prefix}test-circuit:{c}" for c in HELD]


def r8_macro(rec, rep, key="det_bits"):
    pc = s8sel.per_circuit(rec, rep, key)
    return float(np.mean([v.mean() for v in pc.values()])) if pc else None


def r8_prop(rec, rep):
    pc, pa = s8sel.per_circuit(rec, rep), s8sel.per_circuit(rec, rep, "act_bits")
    vals = [pc[c][pa[c] == 1].mean() for c in pc if (pa[c] == 1).any()]
    return float(np.mean(vals)) if vals else None


# -------------------------------------------------------------------------- sections

def section_repro():
    emit("## 1. Reproduction of the committed results on this box")
    emit()
    rep = load(R9 / "repro.json")
    if not rep:
        emit("repro.json not available.")
        emit()
        return
    t = rep["total"]
    emit(f"Records re-scored: {t['records']} ({t['with_reference']} with a committed reference); faults compared "
         f"{t['faults']:,}; detection mismatches **{t['det_mismatches']}**; activation mismatches {t['act_mismatches']}; "
         f"checkpoint md5 all equal: {t['md5_all_equal']}.")
    emit()
    rows = []
    for r in rep["records"]:
        rows.append([r["mode"], r["id"].replace(P, "…"), r.get("reference") or "none", r.get("md5_equal", "n/a"),
                     r.get("sets_compared", ""), f"{r.get('faults', 0):,}", r.get("det_mismatches", "n/a"),
                     r.get("act_mismatches", "n/a")])
    table(["mode", "checkpoint", "committed reference", "md5 equal", "sets", "faults", "det mismatches",
           "act mismatches"], rows)
    SUMMARY["repro"] = t
    # headline numbers recomputed from this box's records
    rows = []
    for label, gname, recs, names in [
            ("CA, held-out techmap", "CA", TEST, held_names()),
            ("Stage 7 selected, held-out techmap", "Stage 7 selected", TEST, held_names()),
            ("gatesmix, held-out techmap", "gatesmix", TEST, held_names()),
            ("CA, held-out gates (own faults)", "CA", FLOWS, held_names("gates:")),
            ("gatesmix, held-out gates (own faults)", "gatesmix", FLOWS, held_names("gates:")),
            ("Stage 7 selected, held-out gates (own faults)", "Stage 7 selected", FLOWS, held_names("gates:")),
            ("gatesmix, familiar", "gatesmix", TEST, ["test-fault"])]:
        v = [cat(r, names).mean() for r in have(recs, gname, names)]
        rows.append([label, len(v), msd(v)])
    emit("Headline numbers, recomputed from this box's scores (Stage 8 reported CA 37.9, Stage 7 selected 44.0, "
         "gatesmix techmap 39.4 / gates 47.0, CA gates 25.4, gatesmix familiar 65.4):")
    emit()
    table(["number", "seeds", "this box"], rows)
    rr = rep.get("rerun", {})
    if rr.get("available"):
        emit("**Same-box retrain of gatesmix seed 1 to step 1,250** (same code path, same seed, same schedule), "
             "against Stage 8's run record:")
        emit()
        rows = [[r["step"], f"{r['train_loss_rerun']:.4f} / {r['train_loss_stage8']:.4f}",
                 f"{r['val_loss_rerun']:.4f} / {r['val_loss_stage8']:.4f}",
                 f"{100 * r['val_detection_rerun']:.1f} / {100 * r['val_detection_stage8']:.1f}",
                 f"{r['min_rerun']:.1f} / {r['min_stage8']:.1f}"] for r in rr["rows"]]
        table(["step", "train loss (rerun / Stage 8)", "val loss", "val detection (300 faults)", "minutes"], rows)
    pil = load(R9 / "pilot.json") or {}
    rr8 = pil.get("rerun_seed1_vs_committed") or {}
    if rr8:
        rows = [[rep_, pct(v["rerun"]), pct(v["committed"]), f"{v['faults_differing']} / {v['faults']}"]
                for rep_, v in rr8.items()]
        emit("The rerun's raw 1,250-step weights against Stage 8's committed raw 1,250-step weights of the same seed, on R8:")
        emit()
        table(["R8 flow", "rerun R", "committed R", "faults scored differently"], rows)


def section_weights():
    emit("## 2. Do NAND / NOR / XNOR parameters receive training signal?")
    emit()
    a = load(R9 / "audit.json")
    if not a:
        emit("audit.json not available.")
        emit()
        return
    rows = []
    for name, r in a["weights"].items():
        st = r.get("state") or {}
        col = st.get("input_proj_col_change", {})
        phi = st.get("phi_row_change", {})
        rows.append([name, *(f"{col.get(t, float('nan')):.3f}" for t in ("NAND", "NOR", "XNOR", "AND")),
                     f"{max(phi.get('fwd:NAND', 0), phi.get('bwd:NAND', 0)):.3f} / "
                     f"{max(phi.get('fwd:XNOR', 0), phi.get('bwd:XNOR', 0)):.3f}",
                     ", ".join(t for t in st.get("types_at_init", []) if t in ("NAND", "NOR", "XNOR")) or "none"])
    table(["checkpoint", "NAND column", "NOR column", "XNOR column", "AND column", "NAND / XNOR phi rows",
           "of NAND / NOR / XNOR exactly at init"], rows)
    emit(f"Training data identical to Stage 8's gatesmix record: {a['same_data']}.")
    emit()
    rb = a.get("rebuild", {})
    if rb:
        rows = [[k, v.get("available"), v.get("rows_box", ""), v.get("differing", ""), v.get("ok", "")] for k, v in rb.items()]
        emit("Data rebuilt on this box against the committed build records (per circuit):")
        emit()
        table(["build", "available", "rows", "differing", "ok"], rows)


def section_pilot():
    emit("## 3. Pilot (pre-registered stop rule)")
    emit()
    p = load(R9 / "pilot.json")
    if not p:
        emit("pilot.json not available.")
        emit()
        return
    rows = []
    for r in p["per_seed"]:
        line = [r["seed"]]
        for rep in ("techmap", "gates"):
            v = r.get(rep)
            line += ["n/a"] * 3 if not v else [f"{pct(v['act'])} / {pct(v['base'])}", f"{100 * (v['act'] - v['base']):+.1f}",
                                               f"{pct(v['act_activation'])} / {pct(v['base_activation'])}"]
        rows.append(line)
    table(["seed", "R8 techmap act / gatesmix", "diff", "activation act / gatesmix",
           "R8 gates act / gatesmix", "diff", "activation act / gatesmix"], rows)
    D = p.get("D")
    emit(f"Rule: {p['rule']}. D = {'n/a' if D is None else f'{100 * D:+.2f}'} points "
         f"(techmap {100 * (p['diff_per_flow']['techmap'] or 0):+.2f}, gates {100 * (p['diff_per_flow']['gates'] or 0):+.2f}). "
         f"**Decision: {p['decision']}.**")
    emit()
    SUMMARY["pilot"] = dict(D=D, decision=p["decision"], diff_per_flow=p["diff_per_flow"])


def run_record(cid):
    stage, stem = cid.split("/", 1)
    d = {"s7": "stage7", "s8": "stage8", "s9": "stage9"}[stage]
    return load(ROOT / "results" / d / "runs" / f"{stem}.json")


def section_training():
    emit("## 4. Training curves (familiar validation sample, every run's own log)")
    emit()
    rows = []
    for gname in ("gatesmix", "act"):
        for cid in G[gname]:
            r = run_record(cid)
            if not r:
                rows.append([cid.replace(P, "…"), "not available"] + [""] * 7)
                continue
            h = {x["step"]: x for x in r["history"]}
            cells = [pct(h[s]["val_detection"]) if s in h else "" for s in (1250, 2500, 3750, 5000)]
            last = r["history"][-1]
            rows.append([cid.replace(P, "…"), *cells, pct(last.get("train_soft_det")),
                         pct(last.get("train_soft_act")) if "train_soft_act" in last else "",
                         r["best_step"], f"{r['train_minutes']:.0f} ({r['ms_per_step'] / 1000:.2f} s/step)"])
    table(["run", "val det @1250", "@2500", "@3750", "@5000", "train soft P(detect), last", "train soft P(activate), last",
           "best step", "training minutes"], rows)


def section_validation():
    emit("## 5. Validation: does the activation term beat gatesmix? (R8, V7)")
    emit()
    rows = []
    for gname in ("gatesmix", "act", "Stage 7 selected"):
        for seed, cid in enumerate(G[gname]):
            a, b = RTM.get(cid), RG.get(cid)
            rows.append([gname, seed,
                         pct(r8_macro(a, "techmap")) if a else "n/a", pct(r8_macro(a, "techmap", "act_bits")) if a else "n/a",
                         pct(r8_prop(a, "techmap")) if a else "n/a",
                         pct(r8_macro(b, "gates")) if b else "n/a", pct(r8_macro(b, "gates", "act_bits")) if b else "n/a",
                         pct(r8_prop(b, "gates")) if b else "n/a"])
    table(["model", "seed", "R8 techmap R", "activation", "propagation | activated", "R8 gates R", "activation",
           "propagation | activated"], rows)
    sel = load(R9 / "selection.json")
    if sel and sel.get("have_act"):
        ci = sel["ci_per_flow"]
        rows = [[rep, f"{100 * sel['diff_per_flow'][rep]:+.2f} [{100 * ci[rep][0]:+.2f}, {100 * ci[rep][1]:+.2f}]",
                 ", ".join(f"{100 * d[rep]:+.1f}" for d in sel["per_seed_diff"]),
                 f"{100 * sel['activation_diff'][rep]:+.2f}"] for rep in ("techmap", "gates")]
        rows.append(["mean of the two (H1)", f"{100 * sel['D']:+.2f} [{100 * sel['ci_D'][0]:+.2f}, {100 * sel['ci_D'][1]:+.2f}]",
                     ", ".join(f"{100 * x:+.1f}" for x in sel["seed_D"]), ""])
        table(["act - gatesmix, final weights, R8", "seed-mean difference [95% CI]", "per seed", "activation-rate difference"], rows)
        emit(f"**H1 (registered): {'CONFIRMED' if sel['H1'] else 'NOT confirmed'}.**")
        emit()
        SUMMARY["H1"] = dict(D=sel["D"], ci=sel["ci_D"], seed_D=sel["seed_D"], confirmed=sel["H1"],
                             per_flow=sel["diff_per_flow"], ci_per_flow=sel["ci_per_flow"])
    # R8 misses split (validation)
    rows = []
    for gname in ("gatesmix", "act"):
        for rep, recs in (("techmap", RTM), ("gates", RG)):
            na, npg, tot = [], [], []
            for r in have(recs, gname):
                d = np.concatenate(list(s8sel.per_circuit(r, rep).values()))
                a_ = np.concatenate(list(s8sel.per_circuit(r, rep, "act_bits").values()))
                miss = d == 0
                na.append(((a_ == 0) & miss).sum() / max(1, miss.sum()))
                tot.append(miss.mean())
            if tot:
                rows.append([gname, rep, len(tot), msd(tot), msd(na), msd([1 - x for x in na])])
    if rows:
        emit("R8 misses split by exact simulation (validation, pooled faults):")
        emit()
        table(["model", "R8 flow", "seeds", "miss rate", "misses never activated", "activated, not propagated"], rows)
    # V7
    rows = []
    for gname in ("gatesmix", "act"):
        vals = {}
        for r in have(VAL, gname):
            for prefix in ("v7:techmap", "v7:gates", "v7:aig"):
                pcs = [bits(r, k).mean() for k in r["sets"] if k.startswith(prefix + ":")]
                if pcs:
                    vals.setdefault(prefix, []).append(float(np.mean(pcs)))
            if "val" in r["sets"]:
                vals.setdefault("val", []).append(bits(r, "val").mean())
        if vals:
            rows.append([gname, len(have(VAL, gname)), *(msd(vals.get(k, [])) for k in ("v7:techmap", "v7:gates", "v7:aig", "val"))])
    if rows:
        emit("Secondary validation (circuit-macro detection on V7 per flow; the familiar validation set, micro):")
        emit()
        table(["model", "seeds", "V7 techmap", "V7 gates", "V7 aig", "familiar val"], rows)


def section_selection():
    emit("## 6. Selection (validation only) and the Stage 10 starting checkpoint")
    emit()
    sel = load(R9 / "selection.json")
    if not sel:
        emit("selection.json not available.")
        emit()
        return
    emit(f"Chosen configuration: **{sel['chosen_config']}**; seed {sel['chosen_seed']}: `{sel['chosen_id']}` "
         f"(mean of R8 techmap and gates {pct(sel['chosen_val'])}). H1: {sel['H1']}.")
    emit()
    SUMMARY["selection"] = {k: sel[k] for k in ("chosen_config", "chosen_seed", "chosen_id", "chosen_val", "H1")}


TEST_SETS = {"techmap held-out (the test)": ("test", held_names()),
             "gates held-out (own faults)": ("flows", held_names("gates:")),
             "gates-dec (same faults)": ("flows", held_names("gatesdec:")),
             "native (techmap faults)": ("flows", held_names("native:")),
             "PI/PO-mapped, gates": ("flows", [f"mapped-gates:{c}" for c in HELD]),
             "aig held-out (own faults)": ("flows", held_names("aig:")),
             "familiar (techmap)": ("test", ["test-fault"])}


def vecs(gname, key):
    mode, names = TEST_SETS[key]
    src = {"test": TEST, "flows": FLOWS}[mode]
    return [cat(r, names) for r in have(src, gname, names)]


def section_test():
    emit("## 7. Blind test (scored after selection.json), by flow, circuit and difficulty")
    emit()
    rows = []
    for g in ("CA", "Stage 7 selected", "gatesmix", "act"):
        line = [g]
        for k in TEST_SETS:
            v = vecs(g, k)
            line.append(msd([x.mean() for x in v]) + (f" ({len(v)})" if v and len(v) != 3 else ""))
        rows.append(line)
    table(["model (3 seeds)"] + list(TEST_SETS), rows)
    rows, res = [], {}
    for a, b in (("act", "gatesmix"), ("act", "Stage 7 selected"), ("gatesmix", "Stage 7 selected")):
        line = [f"{a} - {b}"]
        for k in TEST_SETS:
            A, B = vecs(a, k), vecs(b, k)
            n = min(len(A), len(B))
            t = paired(A[:n], B[:n]) if n else None
            res[(a, b, k)] = t
            line.append(fmt_paired(t))
        rows.append(line)
    table(["paired, seed-matched"] + list(TEST_SETS), rows)
    SUMMARY["test_act_minus_gatesmix"] = {k: res[("act", "gatesmix", k)][:3] if res[("act", "gatesmix", k)] else None
                                          for k in TEST_SETS}
    # per circuit
    for flow, mode, prefix in (("techmap", "test", ""), ("gates", "flows", "gates:")):
        src = {"test": TEST, "flows": FLOWS}[mode]
        rows = []
        for c in HELD:
            n = f"{prefix}test-circuit:{c}"
            A = [bits(r, n) for r in have(src, "act", [n])]
            B = [bits(r, n) for r in have(src, "gatesmix", [n])]
            S = [bits(r, n) for r in have(src, "Stage 7 selected", [n])]
            k = min(len(A), len(B))
            rows.append([c, len(B[0]) if B else "", msd([x.mean() for x in S]), msd([x.mean() for x in B]),
                         msd([x.mean() for x in A]), fmt_paired(paired(A[:k], B[:k])) if k else "n/a"])
        emit(f"Per circuit, {flow} flow (held-out):")
        emit()
        table(["circuit", "faults", "Stage 7 selected", "gatesmix", "act", "act - gatesmix"], rows)
    # difficulty
    pr = load(ROOT / "results" / "stage7" / "prand.json") or {}
    rows = []
    for flow, mode, prefix, key in (("techmap", "test", "", "test|"), ("gates", "flows", "gates:", "flows|gates:")):
        names = held_names(prefix)
        pkeys = [key + f"test-circuit:{c}" if key == "test|" else f"flows|gates:test-circuit:{c}" for c in HELD]
        if not all(k in pr for k in pkeys):
            continue
        p = np.concatenate([np.asarray(pr[k]) for k in pkeys])
        src = {"test": TEST, "flows": FLOWS}[mode]
        for label, m in (("hard (p_rand < 1%)", p < 0.01), ("1% <= p_rand < 10%", (p >= 0.01) & (p < 0.1)),
                         ("p_rand >= 10%", p >= 0.1)):
            if not m.any():
                continue
            A = [cat(r, names)[m] for r in have(src, "act", names)]
            B = [cat(r, names)[m] for r in have(src, "gatesmix", names)]
            S = [cat(r, names)[m] for r in have(src, "Stage 7 selected", names)]
            k = min(len(A), len(B))
            rows.append([flow, label, int(m.sum()), pct(float(p[m].mean())), msd([x.mean() for x in S]),
                         msd([x.mean() for x in B]), msd([x.mean() for x in A]),
                         fmt_paired(paired(A[:k], B[:k])) if k else "n/a"])
    if rows:
        emit("By fault difficulty (p_rand: share of 1,024 uniform random vectors that detect the fault, Stage 7's "
             "prand.json; held-out circuits pooled):")
        emit()
        table(["flow", "difficulty", "faults", "one random vector", "Stage 7 selected", "gatesmix", "act",
               "act - gatesmix"], rows)
    # snapshots of act on test (curve)
    rows = []
    for step in (1250, 2500, 3750):
        for w, suf in (("best-so-far", ""), ("raw", "#cur")):
            v = [held(TEST[act(k, f"_at{step}{suf}")]).mean() for k in range(3) if act(k, f"_at{step}{suf}") in TEST]
            g_ = [held(TEST[gm(k, f"_at{step}{suf}")]).mean() for k in range(3) if gm(k, f"_at{step}{suf}") in TEST]
            if v:
                rows.append([step, w, msd(v), msd(g_) if g_ else "not re-scored"])
    if rows:
        emit("act snapshots on the techmap test (reported, not used for any choice):")
        emit()
        table(["step", "weights", "act held-out techmap", "gatesmix"], rows)


def held(rec):
    return cat(rec, held_names())


def section_failures():
    emit("## 8. Failure diagnosis: activation vs propagation (exact simulation)")
    emit()
    if not FAIL:
        emit("No failure records.")
        emit()
        return
    rows, pooled = [], {}
    for gname in ("Stage 7 selected", "gatesmix", "act"):
        recs = have(FAIL, gname)
        if not recs:
            continue
        keys = [k for k in recs[0]["sets"]]
        for k in keys:
            det, na, one, two_ex, two_s = [], [], [], [], []
            for r in recs:
                s = r["sets"][k]
                d = np.array([int(x) for x in s["det"]])
                a = np.array([int(x) for x in s["act"]])
                o = np.array([int(x) for x in s["one_flip"]])
                miss = d == 0
                det.append(d.mean())
                na.append(((a == 0) & miss).sum() / max(1, miss.sum()))
                one.append((o[miss] == 1).mean() if miss.any() else np.nan)
                if s.get("two_flip"):
                    t = np.array([int(x) for x in s["two_flip"]])
                    two_ex.append(((o == 1) | (t == 1))[miss].mean() if miss.any() else np.nan)
                ts = s.get("two_flip_sample")
                if ts and ts["idx"]:
                    share = np.mean([int(x) for x in ts["two_flip"]])
                    one_r = (o[miss] == 1).mean()
                    two_s.append(one_r + (1 - one_r) * share)
                pk = (gname, k.split(":")[0])
                pooled.setdefault(pk, dict(miss=0, na=0, n=0, one=0))
                pooled[pk]["miss"] += int(miss.sum())
                pooled[pk]["na"] += int(((a == 0) & miss).sum())
                pooled[pk]["n"] += len(d)
                pooled[pk]["one"] += int((o[miss] == 1).sum())
            within2 = msd(two_ex) + " (exhaustive)" if two_ex else (msd(two_s) + f" (est., {recs[0].get('sample2')} sampled)" if two_s else "")
            flow, circ = k.split(":")
            rows.append([gname, flow, circ, msd(det), msd(na), msd([1 - x for x in na]), msd(one), within2])
    table(["model (3 seeds)", "flow", "circuit", "detected", "misses never activated", "activated, not propagated",
           "misses 1 flip from detection", "within 2 flips"], rows)
    rows = []
    for (g, flow), v in pooled.items():
        rows.append([g, flow, v["n"], v["miss"], pct(v["na"] / max(1, v["miss"])), pct(1 - v["na"] / max(1, v["miss"])),
                     pct(v["one"] / max(1, v["miss"]))])
        SUMMARY.setdefault("failures_pooled", {})[f"{g}|{flow}"] = dict(misses=v["miss"], never_activated=v["na"] / max(1, v["miss"]))
    emit("Pooled over the five circuits and the seeds:")
    emit()
    table(["model", "flow", "faults x seeds", "misses", "never activated", "activated, not propagated", "1 flip from detection"], rows)


def section_compute():
    emit("## 9. Compute")
    emit()
    w = R9 / "logs" / "worker.txt"
    rows = []
    if w.exists():
        start = {}
        for line in w.read_text().splitlines():
            m = re.match(r"(\S+) (\S+) (start|end) (\S+)(?: rc=(\S+))?", line)
            if not m:
                continue
            t = datetime.fromisoformat(m.group(1))
            if m.group(3) == "start":
                start[m.group(4)] = (t, m.group(2))
            elif m.group(4) in start:
                t0, wk = start.pop(m.group(4))
                rows.append([m.group(4), wk, t0.strftime("%H:%M"), t.strftime("%H:%M"),
                             f"{(t - t0).total_seconds() / 60:.1f}", m.group(5)])
        for j, (t0, wk) in start.items():
            rows.append([j, wk, t0.strftime("%H:%M"), "(running at push)", "", ""])
    if rows:
        table(["job", "worker", "start (UTC)", "end", "minutes", "rc"], rows)
    mon = R9 / "logs" / "mon.txt"
    if mon.exists():
        loads, mem, util = [], [], []
        for line in mon.read_text().splitlines():
            m = re.search(r"T\S+ (\S+) \S+ \S+ mem_avail_MB=(\d+) gpu=(.*)$", line)
            if m:
                loads.append(float(m.group(1)))
                mem.append(int(m.group(2)))
                util += [int(x) for x in re.findall(r"(\d+) %", m.group(3))]
        if loads:
            emit(f"Monitor (every 2 min): peak 1-min load {max(loads):.1f} on 4 vCPUs, minimum available memory "
                 f"{min(mem):,} MB, GPU utilisation mean {np.mean(util):.0f}% (max {max(util)}%) over both T4s.")
            emit()


def section_tests():
    emit("## 10. Tests")
    emit()
    for name in ("10_test9", "2h_tests_full"):
        p = R9 / "logs" / f"{name}.txt"
        if p.exists():
            tail = [x for x in p.read_text(errors="replace").splitlines() if re.search(r"passed|failed|FAILED|error", x)]
            emit(f"`{name}`:")
            emit()
            emit("```")
            for x in tail[-12:]:
                emit(x)
            emit("```")
            emit()


def main():
    for d, store in ((R9 / "r8_techmap", RTM), (R9 / "r8_gates", RG), (R9 / "val7", VAL), (R9 / "test", TEST),
                     (R9 / "flows", FLOWS), (R9 / "failures", FAIL)):
        store.update(records(d))
    emit("# Stage 9 tables (generated by scripts/stage9_report.py from stored results only)")
    emit()
    for sec in (section_repro, section_weights, section_pilot, section_training, section_validation, section_selection,
                section_test, section_failures, section_compute, section_tests):
        try:
            sec()
        except Exception as e:                       # a missing piece must not hide the others
            emit(f"**{sec.__name__} failed: {type(e).__name__}: {e}**")
            emit()
    (R9 / "tables.md").write_text("\n".join(OUT) + "\n", encoding="utf-8")
    (R9 / "summary.json").write_text(json.dumps(SUMMARY, indent=1, default=float))
    print("REPORT9_DONE", len(OUT), "lines")


if __name__ == "__main__":
    main()
