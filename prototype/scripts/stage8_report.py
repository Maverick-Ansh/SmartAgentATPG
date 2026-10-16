"""Stage 8: every table of the report, from stored per-fault results only.

    python scripts/stage8_report.py          # -> results/stage8/tables.md, summary.json

Reads results/stage7/{val,test,flows}/ and results/stage8/{r8_techmap,r8_gates,val7,test,flows,
failures}/, selection.json, repro.json, audit.json, audit_pools.json, build_r8.json, runs/, logs/,
and Stage 7's siteinfo.json. Loads no dataset and no model.

Statistics are Stage 7's: per-fault paired tests (95% bootstrap interval of the seed-averaged
difference, 10,000 resamples; exact McNemar pooled over seed-matched pairs, "b/c" = faults
only the first / only the second detects); Spearman's rho across checkpoints with intervals
that resample whole training runs.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import stage7_report as r7  # noqa: E402
import stage7_select as s7sel  # noqa: E402
import stage8_select as s8sel  # noqa: E402

R7 = ROOT / "results" / "stage7"
R8 = ROOT / "results" / "stage8"
HELD = r7.HELD
P = "independent_care_sur0.1_1c_"
OUT, SUMMARY = [], {}
bits, paired, fmt_paired, pct, msd = r7.bits, r7.paired, r7.fmt_paired, r7.pct, r7.msd


def num(xs, d=0):
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and np.isnan(x))]
    if not xs:
        return "n/a"
    return f"{np.mean(xs):.{d}f}" + (f" ± {np.std(xs, ddof=1):.{d}f}" if len(xs) > 1 else "")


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


# -------------------------------------------------------------------------- groups

def ids(stage, steps, data, seeds, suffix=""):
    return [f"{stage}/{P}{steps}_s{s}_enc-topo_data-{data}{suffix}" for s in seeds]


G = {
    "CA (Stage 6, 5k)": ids("s6", 5000, "syn", range(3)),
    "CA10k (Stage 6.5)": ids("s65", 10000, "syn", range(3)),
    "CA10k@2500 raw (Stage 7 selected)": ids("s65", 10000, "syn", range(3), "_at2500#cur"),
    "vocab (Stage 7)": ids("s7", 5000, "vocab", range(3)),
    "x7 (Stage 7)": ids("s7", 5000, "x7", range(3)),
    "gatesmix (s0 Stage 7, s1-2 Stage 8)": ids("s7", 5000, "gatesmix", [0]) + ids("s8", 5000, "gatesmix", [1, 2]),
    "x7gm (Stage 8)": ids("s8", 5000, "x7gm", [0, 1]),
}
VAL, TEST, FLOWS, RTM, RG, FAIL = {}, {}, {}, {}, {}, {}
SITE = {}


def have(recs, gname):
    return [recs[i] for i in G[gname] if i in recs]


def cat(rec, names):
    return np.concatenate([bits(rec, n) for n in names])


def held_names(prefix=""):
    return [f"{prefix}test-circuit:{c}" for c in HELD]


def held(rec):
    return cat(rec, held_names())


# -------------------------------------------------------------------------- R8 metrics

R8B = None


def r8_size_thirds():
    b = load(R8 / "build_r8.json")
    if not b:
        return {}
    nodes = {r["circuit"]: r["structure"]["nodes"] for r in b["rows"] if r["rep"] == "techmap"}
    order = sorted(nodes, key=nodes.get)
    k = len(order)
    return {c: ("small" if i < k / 3 else "medium" if i < 2 * k / 3 else "large") for i, c in enumerate(order)}


def r8_metrics(rec, rep="techmap") -> dict:
    from src import real8
    pc = s8sel.per_circuit(rec, rep)
    pa = s8sel.per_circuit(rec, rep, "act_bits")
    if not pc:
        return {}
    det = {c: v.mean() for c, v in pc.items()}
    act = {c: pa[c].mean() for c in pa}
    prop = {c: (pc[c][pa[c] == 1].mean() if (pa[c] == 1).any() else np.nan) for c in pa}
    suites = {}
    for c, v in det.items():
        suites.setdefault(real8.suite_of(c), []).append(v)
    th = r8_size_thirds()
    sz = {}
    for c, v in det.items():
        sz.setdefault(th.get(c, "?"), []).append(v)
    m = dict(R=float(np.mean(list(det.values()))), R_suite=float(np.mean([np.mean(v) for v in suites.values()])),
             R_act=float(np.mean(list(act.values()))), R_prop=float(np.nanmean(list(prop.values()))),
             R_micro=float(np.concatenate(list(pc.values())).mean()))
    for k, v in sz.items():
        m[f"R_{k}"] = float(np.mean(v))
    for k, v in suites.items():
        m[f"R_{k}"] = float(np.mean(v))
    return m


def val_metrics(cid):
    r = VAL.get(cid)
    return s7sel.metrics(r, s7sel.large_members()) if r else {}


def test_micro(cid):
    r = TEST.get(cid)
    return float(held(r).mean()) if r else None


# -------------------------------------------------------------------------- sections

def section_audit():
    emit("## 1. Reproduction and audit of Stage 7")
    emit()
    rep = load(R8 / "repro.json")
    if rep:
        emit(f"Re-scored from committed checkpoints on data rebuilt from scratch: "
             f"**{rep['total_mismatches']} per-fault mismatches in {rep['total_scored']:,} scored faults**.")
        emit()
        rows = []
        for mode in ("test", "flows"):
            for cid, v in rep[mode].items():
                rows.append([mode, cid, v["n"], v["mismatches"], "yes" if v["md5_now"] == v["md5_stored"] else "NO"])
        table(["sets", "checkpoint", "faults", "mismatches", "same md5 as Stage 7"], rows)
        table(["Stage 7 claim", "recomputed"], [[k, pct(v)] for k, v in rep["claims"].items()])
        SUMMARY["repro"] = dict(mismatches=rep["total_mismatches"], scored=rep["total_scored"], claims=rep["claims"])
    diff = R8 / "logs" / "report7_diff.txt"
    if diff.exists():
        t = diff.read_text()
        emit(f"* Stage 7 tables regenerated from the committed result files: `{t.strip().splitlines()[-1] if t.strip() else ''}` "
             f"(rc=0 means tables.md and summary.json are byte-identical).")
        emit()
    au = load(R8 / "audit.json")
    if au:
        rows = []
        for data, v in au["split"].items():
            rows.append([data, v["n"], v["circuits"], ", ".join(f"{k} {n}" for k, n in sorted(v["reps"].items())),
                         len(v["forbidden_circuits"]), len(v["nontechmap_outside_syn_train"]),
                         v["test_key_overlap"] + v["val_key_overlap"], v["test_site_overlap"] + v["val_site_overlap"],
                         f"{v.get('test_node_overlap_info', '')} / {v.get('test_nodes', '')}",
                         "ok" if v["ok"] else "**FAIL**"])
        table(["training condition", "examples", "circuits", "representations", "test / validation / R8 circuits",
               "non-techmap outside generated training", "fault-key overlap (test+val)",
               "wire-site overlap (test+val)", "familiar test faults whose NODE has another wire in training (info)",
               "verdict"], rows)
        sd = au["same_data"]
        if sd.get("available"):
            emit(f"* Stage 8 gatesmix training list vs Stage 7's: n {sd['n_train'][0]} / {sd['n_train'][1]}, "
                 f"circuits equal {sd['circuits_equal']}, per-circuit split equal {sd['per_circuit_equal']}.")
        rb = au["rebuild"]
        emit("* Data rebuilt on this box vs the committed build records (per-circuit detected / redundant / aborted "
             "counts, mapping checks): " + ", ".join(f"{k} {'equal' if v.get('ok') else ('n/a' if not v.get('available') else 'DIFFERS (' + str(v.get('differing')) + ')')}"
                                                     for k, v in rb.items()) + ".")
        emit()
        SUMMARY["audit"] = dict(split={k: v["ok"] for k, v in au["split"].items()}, same_data=sd,
                                rebuild={k: v.get("ok") for k, v in rb.items()})
    ap = load(R8 / "audit_pools.json")
    if ap:
        emit(f"* Cross-pool duplicate check: {ap['n']} circuits (ISCAS-85 training and test, Stage 6 generated "
             f"training and validation, V7, X7, R8), fingerprinted by gate-type counts and by a name-free hash of the "
             f"gate DAG: **{len(ap['clashes'])} shared fingerprints**.")
        emit()


def section_weights():
    au = load(R8 / "audit.json")
    if not au:
        return
    emit("## 2a. Why the NAND / NOR / XNOR parameters never trained, and which conditions train them")
    emit()
    rows = []
    for name, v in au["weights"].items():
        s = v.get("state")
        if not s:
            continue
        c = s["input_proj_col_change"]
        ph = s["phi_row_change"]
        rows.append([name, f"{c['NAND']:.2g}", f"{c['NOR']:.2g}", f"{c['XNOR']:.2g}", f"{c['AND']:.2g}",
                     f"{ph['fwd:NAND']:.2g} / {ph['bwd:NAND']:.2g}", f"{ph['fwd:XNOR']:.2g} / {ph['bwd:XNOR']:.2g}",
                     ", ".join(s["types_at_init"]) or "none"])
    table(["checkpoint", "|ΔW| NAND column", "NOR", "XNOR", "AND", "|Δphi| NAND rows fwd / bwd",
           "XNOR rows fwd / bwd", "types still exactly at init"], rows)
    rows = []
    for data, v in au["vocab"].items():
        n, s, r = v["node_types"], v["site_types"], v["branch_reader_types"]
        rows.append([data, v["examples"], n.get("NAND", 0), n.get("NOR", 0), n.get("XNOR", 0),
                     s.get("NAND", 0), s.get("NOR", 0), s.get("XNOR", 0),
                     r.get("NAND", 0) + r.get("NOR", 0), r.get("XNOR", 0)])
    table(["training condition", "examples", "NAND nodes in training graphs", "NOR nodes", "XNOR nodes",
           "NAND fault sites", "NOR sites", "XNOR sites", "branch faults read by NAND/NOR", "read by XNOR"], rows)
    SUMMARY["vocab"] = au["vocab"]


def section_gatemix():
    emit("## 2b. The gate-mix experiment, three seeds")
    emit()
    sets = {"gates held-out (own faults)": ("flows", held_names("gates:")),
            "gates-dec (same faults)": ("flows", held_names("gatesdec:")),
            "native (techmap faults)": ("flows", held_names("native:")),
            "PI/PO-mapped, gates": ("flows", [f"mapped-gates:{c}" for c in HELD]),
            "aig held-out (own faults)": ("flows", held_names("aig:")),
            "techmap held-out (the test)": ("test", held_names()),
            "familiar (techmap)": ("test", ["test-fault"])}
    models = ["CA (Stage 6, 5k)", "vocab (Stage 7)", "gatesmix (s0 Stage 7, s1-2 Stage 8)", "x7 (Stage 7)",
              "x7gm (Stage 8)", "CA10k@2500 raw (Stage 7 selected)"]
    src = {"flows": FLOWS, "test": TEST}

    def vecs(gname, key):
        mode, names = sets[key]
        out = []
        for i in G[gname]:
            r = src[mode].get(i)
            if r and all(n in r["sets"] for n in names):
                out.append(cat(r, names))
        return out
    rows = []
    for g in models:
        line = [g]
        for k in sets:
            v = vecs(g, k)
            line.append(msd([x.mean() for x in v]) + (f" ({len(v)})" if v and len(v) != 3 else ""))
        rows.append(line)
    table(["model (seeds)"] + list(sets), rows)
    comps = [("gatesmix (s0 Stage 7, s1-2 Stage 8)", "CA (Stage 6, 5k)"),
             ("gatesmix (s0 Stage 7, s1-2 Stage 8)", "vocab (Stage 7)"),
             ("vocab (Stage 7)", "CA (Stage 6, 5k)"),
             ("x7gm (Stage 8)", "x7 (Stage 7)"),
             ("x7gm (Stage 8)", "gatesmix (s0 Stage 7, s1-2 Stage 8)")]
    rows = []
    res = {}
    for a, b in comps:
        line = [f"{a.split(' (')[0]} - {b.split(' (')[0]}"]
        for k in sets:
            A, B = vecs(a, k), vecs(b, k)
            n = min(len(A), len(B))
            t = paired(A[:n], B[:n]) if n else None
            res[(line[0], k)] = t
            line.append(fmt_paired(t))
        rows.append(line)
    table(["paired, seed-matched"] + list(sets), rows)
    t_g = res.get(("gatesmix - CA", "gates held-out (own faults)"))
    t_t = res.get(("gatesmix - CA", "techmap held-out (the test)"))
    if t_g and t_t:
        ok = t_g[1] > 0 and t_t[1] > -0.01
        emit(f"**H3 (registered): gates-flow held-out CI above zero ({100 * t_g[1]:+.1f}) and techmap CI lower bound "
             f"above -1.0 ({100 * t_t[1]:+.1f}): {'CONFIRMED' if ok else 'NOT confirmed'}.**")
        emit()
        SUMMARY["H3"] = dict(gates=t_g[:3], techmap=t_t[:3], confirmed=bool(ok))
    # per seed
    rows = []
    for gname in ("gatesmix (s0 Stage 7, s1-2 Stage 8)", "x7gm (Stage 8)"):
        for i, cid in enumerate(G[gname]):
            fr, tr = FLOWS.get(cid), TEST.get(cid)
            ca_f, ca_t = FLOWS.get(G["CA (Stage 6, 5k)"][i]), TEST.get(G["CA (Stage 6, 5k)"][i])
            if not (fr and tr):
                continue
            g, t = cat(fr, held_names("gates:")).mean(), held(tr).mean()
            line = [cid.split("/")[1].replace(P, ""), pct(g), pct(t), pct(bits(tr, "test-fault").mean())]
            if ca_f and ca_t:
                line += [f"{100 * (g - cat(ca_f, held_names('gates:')).mean()):+.1f}",
                         f"{100 * (t - held(ca_t).mean()):+.1f}"]
            rows.append(line)
    table(["run", "gates held-out", "techmap held-out", "familiar", "gates vs CA same seed", "techmap vs CA same seed"],
          rows)
    # per circuit
    rows = []
    for g in models:
        for key, pre in (("gates", "gates:"), ("techmap", "")):
            mode = "flows" if pre else "test"
            recs = [src[mode][i] for i in G[g] if i in src[mode]]
            if not recs:
                continue
            rows.append([g, key] + [pct(np.mean([bits(r, f"{pre}test-circuit:{c}").mean() for r in recs])) for c in HELD])
    table(["model", "flow"] + list(HELD), rows)
    # by gate type of the fault (gates held-out faults), XNOR separately
    sites = sum((SITE.get(f"flows|gates:test-circuit:{c}", []) for c in HELD), [])
    if sites:
        groups = {"site or reader NAND/NOR": lambda s: s["site"] in ("NAND", "NOR") or s["reader"] in ("NAND", "NOR"),
                  "site or reader XNOR (not NAND/NOR)": lambda s: (s["site"] == "XNOR" or s["reader"] == "XNOR")
                  and not (s["site"] in ("NAND", "NOR") or s["reader"] in ("NAND", "NOR")),
                  "none of the three": lambda s: not (s["site"] in ("NAND", "NOR", "XNOR")
                                                      or s["reader"] in ("NAND", "NOR", "XNOR"))}
        rows = []
        for g in models[:5]:
            recs = [FLOWS[i] for i in G[g] if i in FLOWS]
            if not recs:
                continue
            v = np.mean([cat(r, held_names("gates:")) for r in recs], 0)
            vd = np.mean([cat(r, held_names("gatesdec:")) for r in recs], 0)
            if len(v) != len(sites):
                continue
            for gn, f in groups.items():
                m = np.array([f(s) for s in sites])
                rows.append([g, gn, int(m.sum()), pct(v[m].mean()), pct(vd[m].mean()),
                             f"{100 * (vd[m].mean() - v[m].mean()):+.1f}"])
        table(["model", "gates held-out faults", "n", "on gates", "same faults on gates-dec", "gates-dec - gates"],
              rows)


def section_r8():
    b = load(R8 / "build_r8.json")
    if not b:
        return
    from src import real8
    emit("## 3. R8: the real-benchmark validation tier")
    emit()
    by = {}
    for r in b["rows"]:
        by.setdefault(r["circuit"], {})[r["rep"]] = r
    rows = []
    for c in sorted(by, key=lambda c: by[c]["techmap"]["structure"]["nodes"]):
        t, g = by[c]["techmap"], by[c].get("gates", {})
        fs = b["fullscan"][c]
        rows.append([c, real8.suite_of(c), fs["pis"], fs["dffs"], fs["pos"], t["structure"]["nodes"],
                     t["structure"]["depth"], g.get("structure", {}).get("nodes", ""),
                     g.get("structure", {}).get("depth", ""),
                     f"{t['detected']} / {t['redundant']} / {t['aborted']}",
                     f"{g.get('detected', '')} / {g.get('redundant', '')} / {g.get('aborted', '')}"])
    table(["circuit", "suite", "PIs", "flip-flops (scan)", "POs", "techmap nodes", "depth", "gates nodes", "depth",
           "techmap faults det / red / abort", "gates faults"], rows)
    emit(f"Yosys {b['yosys'].split(' (')[0]}; every netlist checked against its .bench file on 4,096 random patterns "
         f"at every output before labelling.")
    emit()


def section_selection():
    emit("## 4. Checkpoint selection: does R8 predict blind transfer?")
    emit()
    common = [i for i in RTM if i in TEST]
    if len(common) < 5:
        emit("Not enough checkpoints with both R8 and test scores.")
        emit()
        return
    met = {}
    for i in common:
        m = dict(r8_metrics(RTM[i]))
        if i in RG:
            m["R_gates"] = r8_metrics(RG[i], "gates").get("R", np.nan)
        vm = val_metrics(i)
        m["M"] = vm.get("M", np.nan)
        m["old_val"] = vm.get("old_val", np.nan)
        m["v7_all"] = vm.get("v7_all", np.nan)
        met[i] = m
    hv = {i: test_micro(i) for i in common}
    run_of = {i: RTM[i]["spec"]["stage"].replace("s8", "s7") + "/" + RTM[i]["spec"]["run"] for i in common}
    keys = ["R", "R_suite", "R_iscas89", "R_itc99", "R_act", "R_prop", "R_small", "R_medium", "R_large", "M",
            "old_val"]
    elig = lambda i: s7sel.eligible(RTM[i]["spec"])
    groups = {"all checkpoints": common,
              "CA architecture": [i for i in common if elig(i)],
              "CA architecture, Stages 6-7 (scored on test before R8 existed)": [i for i in common if elig(i) and not i.startswith("s8/")],
              "Stage 8-trained (blind)": [i for i in common if i.startswith("s8/")]}
    rng = np.random.default_rng(0)
    rows, res = [], {}
    for gname, gi in groups.items():
        if len(gi) < 4:
            continue
        runs = sorted({run_of[i] for i in gi})
        by_run = {r: [i for i in gi if run_of[i] == r] for r in runs}
        boots = {k: [] for k in keys}
        for _ in range(2000):
            pick = [i for r in rng.choice(runs, len(runs)) for i in by_run[r]]
            for k in keys:
                boots[k].append(r7.spearman([met[i].get(k, np.nan) for i in pick], [hv[i] for i in pick]))
        line = [gname, len(gi), len(runs)]
        for k in keys:
            vals = [met[i].get(k, np.nan) for i in gi]
            if np.isnan(vals).all():
                line.append("n/a")
                continue
            ok = ~np.isnan(vals)
            rho = r7.spearman(np.array(vals)[ok], np.array([hv[i] for i in gi])[ok])
            bb = np.array(boots[k])
            bb = bb[~np.isnan(bb)]
            lo, hi = (np.percentile(bb, 2.5), np.percentile(bb, 97.5)) if len(bb) else (np.nan, np.nan)
            res.setdefault(gname, {})[k] = dict(rho=rho, lo=lo, hi=hi)
            line.append(f"{rho:+.2f} [{lo:+.2f}, {hi:+.2f}]")
        for a, b in (("R", "M"), ("R", "old_val")):
            d = np.array(boots[a]) - np.array(boots[b])
            d = d[~np.isnan(d)]
            if len(d) and a in res.get(gname, {}) and b in res.get(gname, {}):
                pt = res[gname][a]["rho"] - res[gname][b]["rho"]
                res[gname][f"{a}_minus_{b}"] = dict(diff=pt, lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)))
                line.append(f"{pt:+.2f} [{np.percentile(d, 2.5):+.2f}, {np.percentile(d, 97.5):+.2f}]")
            else:
                line.append("n/a")
        rows.append(line)
    table(["checkpoints", "n", "runs"] + [f"rho {k}" for k in keys] + ["rho(R) - rho(M)", "rho(R) - rho(old val)"], rows)
    a = res.get("all checkpoints", {}).get("R")
    c = res.get("CA architecture", {}).get("R_minus_M")
    if a:
        emit(f"**H1 (registered): rho(R, held-out) over all checkpoints {a['rho']:+.2f} [{a['lo']:+.2f}, {a['hi']:+.2f}]: "
             f"{'CONFIRMED' if a['lo'] > 0 else 'NOT confirmed'}.**")
    if c:
        emit(f"**H2 (registered): among CA-architecture checkpoints rho(R) - rho(M) = {c['diff']:+.2f} "
             f"[{c['lo']:+.2f}, {c['hi']:+.2f}]: {'CONFIRMED' if c['lo'] > 0 else 'NOT confirmed'}.**")
    emit()
    SUMMARY["D"] = res
    # within-run agreement
    rows = []
    gi = groups["CA architecture"]
    by_run = {}
    for i in gi:
        by_run.setdefault(run_of[i], []).append(i)
    taus = {k: [] for k in ("R", "R_act", "M", "old_val")}
    for r, its in by_run.items():
        if len(its) < 3:
            continue
        for k in taus:
            taus[k].append(r7.kendall([met[i].get(k, np.nan) for i in its], [hv[i] for i in its]))
    if taus["R"]:
        rows.append(["CA architecture", len(taus["R"])] + [f"{np.nanmean(v):+.2f}" for v in taus.values()])
        table(["within-run (checkpoints of one run)", "runs", "Kendall tau R", "R activation", "M", "old val"], rows)
    best = max(gi, key=lambda i: hv[i])
    for k in ("R", "M", "old_val"):
        cand = [i for i in gi if not np.isnan(met[i].get(k, np.nan))]
        if cand:
            pick = max(cand, key=lambda i: met[i][k])
            emit(f"* the single CA-architecture checkpoint with the best {k}: {pick} -> held-out {pct(hv[pick])} "
                 f"(best possible {pct(hv[best])}, {best})")
    emit()
    SUMMARY["met"] = {i: dict(met[i], held=hv[i]) for i in common}


def section_selected():
    sel = load(R8 / "selection.json")
    if not sel:
        return
    emit("## 5. The Stage 8 selection and the named checkpoints")
    emit()
    top = sel["ranked"][:10]
    rows = []
    for k in top:
        v = sel["configs"][k]
        hs = [test_micro(i) for i in v["ids"]]
        hs = [h for h in hs if h is not None]
        rows.append([k, len(v["ids"]), pct(v["R"]), pct(sel["bootstrap_win_share_top8"].get(k, 0)) + "%",
                     msd(hs) if hs else "not scored"])
    table(["configuration (R-ranked)", "runs", "R", "bootstrap wins", "held-out (test, after selection)"], rows)
    emit(f"Chosen: **{sel['chosen']}**; it wins {100 * sel['winner_share']:.1f}% of 2,000 R8 fault resamples, so the "
         f"selection is **{'resolved' if sel['resolved'] else 'UNRESOLVED (under the registered 80%)'}**.")
    emit()
    SUMMARY["selection"] = dict(chosen=sel["chosen"], ids=sel["chosen_ids"], share=sel["winner_share"],
                                resolved=sel["resolved"])
    named = dict(G)
    for tag in ("gatesmix", "x7gm"):
        cfgs = [k for k in sel["configs"] if f"|{tag}|" in k and len(set(sel["configs"][k]["seeds"])) >= 2]
        if cfgs:
            b = max(cfgs, key=lambda k: sel["configs"][k]["R"])
            named[f"best-R {tag} point: {b.split('|@')[1]}"] = sel["configs"][b]["ids"]
    named["Stage 8 selected"] = sel["chosen_ids"]
    rows = []
    for g, gi in named.items():
        t = [TEST[i] for i in gi if i in TEST]
        rm = [r8_metrics(RTM[i]) for i in gi if i in RTM]
        rg = [r8_metrics(RG[i], "gates") for i in gi if i in RG]
        vm = [val_metrics(i) for i in gi if i in VAL]
        rows.append([g, len(gi), msd([m["R"] for m in rm]), msd([m["R"] for m in rg]),
                     msd([m["R_act"] for m in rm]), msd([m["R_prop"] for m in rm]),
                     msd([m.get("M", np.nan) for m in vm]), msd([held(r).mean() for r in t]),
                     msd([bits(r, "test-fault").mean() for r in t])])
    table(["checkpoint", "seeds", "R (R8 techmap)", "R8 gates", "R8 activation", "R8 propagation", "M (V7 techmap)",
           "held-out (test)", "familiar (test)"], rows)
    # R8 per circuit (validation detail: suite, size, depth, gate composition)
    b8 = load(R8 / "build_r8.json")
    if b8:
        from src import real8
        st = {r["circuit"]: r["structure"] for r in b8["rows"] if r["rep"] == "techmap"}
        show = ["CA (Stage 6, 5k)", "CA10k (Stage 6.5)", "CA10k@2500 raw (Stage 7 selected)",
                "gatesmix (s0 Stage 7, s1-2 Stage 8)", "x7gm (Stage 8)", "Stage 8 selected"]
        rows = []
        for c in sorted(st, key=lambda c: st[c]["nodes"]):
            line = [c, real8.suite_of(c), st[c]["nodes"], st[c]["depth"]]
            for g in show:
                v = [s8sel.per_circuit(RTM[i]).get(c) for i in named.get(g, []) if i in RTM]
                v = [x.mean() for x in v if x is not None]
                line.append(pct(np.mean(v)) if v else "")
            rows.append(line)
        table(["R8 circuit (techmap)", "suite", "nodes", "depth"] + show, rows)
    ref = "CA10k@2500 raw (Stage 7 selected)"
    rows = []
    for g, gi in named.items():
        if g == ref:
            continue
        A = [held(TEST[i]) for i in gi if i in TEST]
        B = [held(TEST[i]) for i in G[ref] if i in TEST]
        n = min(len(A), len(B))
        if n:
            per_seed = [f"{100 * (A[k].mean() - B[k].mean()):+.1f}" for k in range(n)]
            rows.append([f"{g} - Stage 7 selected", fmt_paired(paired(A[:n], B[:n])), ", ".join(per_seed)])
    table(["held-out (test), paired per fault", "difference", "per seed"], rows)


def section_failures():
    if not FAIL:
        return
    emit("## 6. What causes the c7552 and c6288 failures (exact simulation)")
    emit()
    by_model = {}
    for cid, r in FAIL.items():
        name = next((g for g, gi in list(G.items()) + [("Stage 8 selected", SUMMARY.get("selection", {}).get("ids", []))]
                     if cid in gi), cid)
        by_model.setdefault(name, []).append(r)
    rows = []
    rows2 = []
    for name, recs in by_model.items():
        for c in ("c7552", "c6288"):
            agg = []
            for r in recs:
                s = r["sets"][c]
                d = np.array([x == "1" for x in s["det"]])
                a = np.array([x == "1" for x in s["act"]])
                one = np.array([x == "1" for x in s["one_flip"]])
                two = np.array([x == "1" for x in s["two_flip"]]) if s.get("two_flip") else None
                miss = ~d
                na, npg = miss & ~a, miss & a
                reach = np.array(s["reach"], float)
                pod = np.array(s["po_dist"], float)
                reach = np.where(reach < 0, pod, reach)      # error never left the site: covered 0
                frac = 1 - reach[npg] / np.maximum(pod[npg], 1)
                agg.append(dict(det=d.mean(), na=na.sum() / max(1, miss.sum()), np_=npg.sum() / max(1, miss.sum()),
                                one_na=one[na].mean() if na.any() else np.nan,
                                one_np=one[npg].mean() if npg.any() else np.nan,
                                one=one[miss].mean() if miss.any() else np.nan,
                                two=(one | two)[miss].mean() if two is not None and miss.any() else np.nan,
                                frac=np.median(frac) if len(frac) else np.nan,
                                near_po=(reach[npg] <= 1).mean() if npg.any() else np.nan,
                                site_hops=np.median(pod[npg]) if npg.any() else np.nan))
            f = lambda k: msd([x[k] for x in agg])
            rows.append([name, c, len(agg), f("det"), f("na"), f("np_"), f("one"), f("one_na"), f("one_np"), f("two")])
            rows2.append([name, c, f("frac"), f("near_po"), num([x["site_hops"] for x in agg], 1)])
    table(["model", "circuit", "seeds", "detected", "misses: never activated", "activated, not propagated",
           "misses 1 flip from detection", "of never-activated", "of not-propagated", "misses within 2 flips (c6288)"],
          rows)
    table(["model", "circuit", "not-propagated: median share of the site-to-output distance the error covered",
           "error got within 1 hop of an output", "median PO distance of those sites (hops)"], rows2)
    SUMMARY["failures"] = {r[0] + "|" + r[1]: r[3:] for r in rows}
    # c6288 hypotheses
    emit("### c6288: four hypotheses, each with its controlled comparison")
    emit()
    # (1) depth, same faults: techmap (240 levels) vs native (121), models with trained NAND/NOR cells
    rows = []
    for g in ("CA (Stage 6, 5k)", "vocab (Stage 7)", "gatesmix (s0 Stage 7, s1-2 Stage 8)", "x7gm (Stage 8)"):
        recs = [FLOWS[i] for i in G[g] if i in FLOWS]
        if not recs:
            continue
        A = [bits(r, "native:test-circuit:c6288") for r in recs]
        B = [bits(r, "techmap:test-circuit:c6288") for r in recs]
        A2 = [cat(r, [f"native:test-circuit:{c}" for c in HELD if c != "c6288"]) for r in recs]
        B2 = [cat(r, [f"techmap:test-circuit:{c}" for c in HELD if c != "c6288"]) for r in recs]
        rows.append([g, len(recs), msd([b.mean() for b in B]), msd([a.mean() for a in A]), fmt_paired(paired(A, B)),
                     fmt_paired(paired(A2, B2))])
    table(["model", "seeds", "c6288 techmap (depth 240)", "c6288 native (depth 121, same faults)",
           "native - techmap, c6288", "native - techmap, other four held-out circuits (control)"], rows)
    # (2)+(4) multiplier function and size: generated multipliers vs c6288
    rows = []
    for name, recs in by_model.items():
        line = [name]
        for key in ("mult:4:train", "mult:6:train", "mult:8:train", "mult:7:v7", "mult:10:v7", "mult:12:v7",
                    "mult:14:new", "mult:16:new", "c6288"):
            vals, nas, dep = [], [], None
            for r in recs:
                s = r["sets"].get(key)
                if not s:
                    continue
                d = np.array([x == "1" for x in s["det"]])
                a = np.array([x == "1" for x in s["act"]])
                vals.append(d.mean())
                nas.append((~a & ~d).sum() / max(1, (~d).sum()))
                dep = s["depth"]
            line.append(f"{msd(vals)} / {msd(nas)} (d {dep})" if vals else "")
        rows.append(line)
    table(["model: detection / misses never activated (depth)", "mult4 (train)", "mult6 (train)", "mult8 (train)",
           "mult7 (V7)", "mult10 (V7)", "mult12 (V7)", "mult14 (new)", "mult16 (new)", "c6288 (16x16)"], rows)
    # (3) input coordination and depth inside c6288 / c7552
    rows = []
    for name, recs in by_model.items():
        for c in ("c6288", "c7552"):
            s0 = recs[0]["sets"][c]
            care = np.array(s0["care"])
            lvl = np.array(s0["level"])
            d = np.mean([[x == "1" for x in r["sets"][c]["det"]] for r in recs], 0)
            qc = np.percentile(care, [33, 67])
            ql = np.percentile(lvl, [33, 67])
            rows.append([name, c, f"{int(qc[0])} / {int(qc[1])}", pct(d[care <= qc[0]].mean()),
                         pct(d[(care > qc[0]) & (care <= qc[1])].mean()), pct(d[care > qc[1]].mean()),
                         f"{r7.spearman(care, d):+.2f}", pct(d[lvl <= ql[0]].mean()),
                         pct(d[(lvl > ql[0]) & (lvl <= ql[1])].mean()), pct(d[lvl > ql[1]].mean()),
                         f"{r7.spearman(lvl, d):+.2f}"])
    table(["model", "circuit", "care-bit terciles", "detection: few care bits", "middle", "many", "rho(care bits, det)",
           "detection: shallow third (site level)", "middle", "deep third", "rho(level, det)"], rows)


def section_levers():
    emit("## 7. Levers: longer training, structural diversity, gate-mix, and both")
    emit()

    def run_json(cid):
        stage, rest = cid.split("/", 1)
        rest = rest.split("#")[0]
        if re.search(r"_at\d+$", rest):
            return None
        for d in {"s6": [ROOT / "results/stage6"], "s65": [ROOT / "results/stage6_5"],
                  "s7": [R7 / "runs"], "s8": [R8 / "runs"]}[stage]:
            p = d / f"{rest}.json"
            if p.exists():
                return json.loads(p.read_text())
        return None
    rows = []
    levers = {"CA, 5k steps (base)": "CA (Stage 6, 5k)", "longer: CA, 10k steps": "CA10k (Stage 6.5)",
              "diversity: x7, 5k": "x7 (Stage 7)", "gate-mix: gatesmix, 5k": "gatesmix (s0 Stage 7, s1-2 Stage 8)",
              "both: x7gm, 5k": "x7gm (Stage 8)"}
    for lab, g in levers.items():
        rj = [run_json(i) for i in G[g]]
        rj = [r for r in rj if r]
        steps = rj[0]["args"]["steps"] if rj else ""
        ntr = rj[0]["sizes"].get("train") if rj and isinstance(rj[0].get("sizes"), dict) else ""
        t = [TEST[i] for i in G[g] if i in TEST]
        f = [FLOWS[i] for i in G[g] if i in FLOWS]
        rm = [r8_metrics(RTM[i]) for i in G[g] if i in RTM]
        rows.append([lab, len(t), steps, ntr, f"{steps * 64:,}" if steps else "",
                     num([r["train_minutes"] for r in rj]) if rj else "",
                     msd([held(r).mean() for r in t]), msd([cat(r, held_names('gates:')).mean() for r in f]),
                     msd([bits(r, "test-fault").mean() for r in t]), msd([m["R"] for m in rm])])
    table(["lever", "seeds", "steps", "training examples", "examples drawn", "training minutes",
           "held-out techmap", "held-out gates", "familiar", "R (R8)"], rows)
    comps = [("x7 (Stage 7)", "CA10k (Stage 6.5)"), ("gatesmix (s0 Stage 7, s1-2 Stage 8)", "CA10k (Stage 6.5)"),
             ("x7gm (Stage 8)", "CA10k (Stage 6.5)"), ("x7 (Stage 7)", "gatesmix (s0 Stage 7, s1-2 Stage 8)"),
             ("x7gm (Stage 8)", "x7 (Stage 7)"), ("x7gm (Stage 8)", "gatesmix (s0 Stage 7, s1-2 Stage 8)"),
             ("x7 (Stage 7)", "CA (Stage 6, 5k)"), ("gatesmix (s0 Stage 7, s1-2 Stage 8)", "CA (Stage 6, 5k)")]
    rows = []
    for a, b in comps:
        A = [held(TEST[i]) for i in G[a] if i in TEST]
        B = [held(TEST[i]) for i in G[b] if i in TEST]
        n = min(len(A), len(B))
        if not n:
            continue
        t = paired(A[:n], B[:n])
        signs = [np.sign(A[k].mean() - B[k].mean()) for k in range(n)]
        agree = len(set(signs)) == 1
        rows.append([f"{a.split(' (')[0]} - {b.split(' (')[0]}", n, fmt_paired(t),
                     ", ".join(f"{100 * (A[k].mean() - B[k].mean()):+.1f}" for k in range(n)),
                     "yes" if (t[1] > 0 or t[2] < 0) and agree else "no"])
    table(["held-out techmap, paired", "seed pairs", "difference", "per seed", "H4 rule met (CI excludes 0, every seed agrees)"],
          rows)


def section_tests():
    logs = R8 / "logs"
    rows = []
    for name in ("0t_test8", "2h_tests_full"):
        p = logs / f"{name}.txt"
        if p.exists():
            lines = [l for l in p.read_text(errors="replace").splitlines() if re.search(r"\d+ (passed|failed)", l)]
            fails = [l for l in p.read_text(errors="replace").splitlines() if l.startswith("FAILED")]
            rows.append([name, lines[-1] if lines else "?", "; ".join(fails) or "none"])
    if rows:
        emit("## 8. Tests")
        emit()
        table(["run", "summary", "failures"], rows)


def main():
    global VAL, TEST, FLOWS, RTM, RG, FAIL, SITE
    VAL = {**records(R7 / "val"), **records(R8 / "val7")}
    TEST = {**records(R7 / "test"), **records(R8 / "test")}
    FLOWS = {**records(R7 / "flows"), **records(R8 / "flows")}
    RTM, RG, FAIL = records(R8 / "r8_techmap"), records(R8 / "r8_gates"), records(R8 / "failures")
    SITE = load(R7 / "siteinfo.json") or {}
    emit("# Stage 8 tables (generated by scripts/stage8_report.py)")
    emit()
    emit(f"Records: {len(RTM)} R8 techmap, {len(RG)} R8 gates, {len(VAL)} V7-pool validation, {len(TEST)} test, "
         f"{len(FLOWS)} cross-representation, {len(FAIL)} failure diagnoses.")
    emit()
    for f in (section_audit, section_weights, section_gatemix, section_r8, section_selection, section_selected,
              section_failures, section_levers, section_tests):
        try:
            f()
        except Exception as ex:                      # a missing input must not hide the other tables
            emit(f"*({f.__name__} failed: {type(ex).__name__}: {ex})*")
            emit()
    R8.mkdir(parents=True, exist_ok=True)
    (R8 / "tables.md").write_text("\n".join(OUT) + "\n", encoding="utf-8")
    (R8 / "summary.json").write_text(json.dumps(SUMMARY, indent=1, default=float))
    print("REPORT8_DONE", len(OUT), "lines")


if __name__ == "__main__":
    main()
