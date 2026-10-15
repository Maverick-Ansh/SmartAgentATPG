"""Stage 7: score checkpoints with ONE evaluator, validation first, test only after selection.

    python scripts/stage7_eval.py --mode val   [--shard 0/2] [--only REGEX]
    python scripts/stage7_select.py                         # writes results/stage7/selection.json
    python scripts/stage7_eval.py --mode test  [--shard 0/2]   # refuses without selection.json
    python scripts/stage7_eval.py --mode flows --only REGEX    # Experiment B cross-representation sets

The candidate pool (`candidates()`) is every techmap-flow policy checkpoint of Stages
4.5-6.5 that loads with the Stage 6 loader, plus everything Stage 7 trains
(build/stage7/ckpt: final validation-selected weights, and each snapshot's best-so-far
and raw weights). Each checkpoint is scored exactly as every earlier stage scored:
threshold 0.5 on the network's per-input probabilities, `simulate.detects`.

  val    the SELECTION POOL, the only sets selection may read:
           v7:<flow>:<circuit>   the V7 suite in techmap, aig, gates
           reflow:<flow>:<c>     the six ISCAS training circuits re-synthesized
           val                   Stage 4's 973 familiar validation faults
           synval:<c>            Stage 6's six generated validation circuits
  test   the FINAL TEST SETS: test-fault (984 unseen faults of the training circuits)
         and test-circuit:<c> (the five held-out circuits). Written to a separate
         directory; refuses to run before results/stage7/selection.json exists, and
         records that file's md5 in every output.
  flows  Experiment B: held-out circuits in native, gates and gates-dec, the familiar
         test faults in native, the PI/PO-mapped faults in techmap / gates / gates-dec /
         native, and V7 in native and gates-dec. Also after selection.

Per checkpoint and set: n, detection, det_bits (one character per example, set order),
so every comparison downstream can be paired per fault. Outputs:
results/stage7/{val,test,flows}/<id>.json. Already-scored checkpoints are skipped.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import stage7_data as d7  # noqa: E402

OLD = [
    ("s45", "results/stage45/ckpt", r"^independent_care_sur0\.1_1c_5000_s\d\.pt$|^independent_care_(5000|10000)_s\d\.pt$"
                                    r"|^independent_multi-min_5000_s\d\.pt$|^interaction_care_5000_s\d\.pt$"),
    ("s5", "results/stage5/ckpt", r"^ppo_critic_400_s\d_(kl0\.1|noanchor)_bestdet\.pt$|^slcontrol_3200_s\d_bestdet\.pt$"),
    ("s6", "results/stage6/ckpt", r".*\.pt$"),
    ("s65", "results/stage6_5/ckpt", r".*\.pt$"),
]
SELECTION = d7.OUT / "selection.json"


def md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


def describe(stage: str, path: Path, which: str) -> dict:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    a = ck.get("args", {}) or {}
    tag = a.get("tag", "") or ""
    m = re.search(r"_enc-([a-z0-9]+)_data-([a-z0-9]+)", tag)
    stem = path.stem
    snap = re.search(r"_at(\d+)$", stem)
    return dict(stage=stage, path=str(path.relative_to(ROOT)), which=which,
                seed=a.get("seed", 0), steps=a.get("steps"), head=a.get("head", "independent"),
                loss=a.get("loss"), surrogate=a.get("surrogate"),
                encoder=m.group(1) if m else "hgat", data=m.group(2) if m else "orig",
                flow=tag.split("_flow-")[1] if "_flow-" in tag else "techmap",
                point=int(snap.group(1)) if snap else (a.get("steps") or 0),
                best_step=ck.get("best_step"), ppo=stage == "s5",
                run=re.sub(r"_at\d+$", "", stem))


def candidates() -> dict:
    out = {}
    pools = list(OLD) + [("s7", "build/stage7/ckpt", r".*\.pt$")]
    for stage, d, pat in pools:
        for p in sorted((ROOT / d).glob("*.pt")):
            if not re.search(pat, p.name) or "_smoke" in p.name:
                continue
            ck = torch.load(p, map_location="cpu", weights_only=False)
            whiches = ["best"] + (["current"] if ck.get("current") is not None else [])
            for w in whiches:
                cid = f"{stage}/{p.stem}" + ("#cur" if w == "current" else "")
                out[cid] = describe(stage, p, w)
    return out


def load_any_policy(spec: dict, in_dim: int, dev):
    import stage6_train as s6
    path = ROOT / spec["path"]
    if spec["which"] == "best":
        return s6.load_policy(path, in_dim, dev)
    ck = torch.load(path, map_location="cpu", weights_only=False)
    a = ck["args"]
    pol = s6.make_policy(s6.encoder_of(a), a.get("head", "independent"), in_dim, a.get("seed", 0))
    pol.load_state_dict(ck["current"], strict=True)
    return pol.to(dev).eval()


# -------------------------------------------------------------------------- sets


def rename(exs, k):
    for e in exs:
        e.circuit = k
    return exs


def val_sets():
    from stage65_data import load_eval_sets
    circuits, train, sets = load_eval_sets("techmap", with_val=True)
    sets = {k: v for k, v in sets.items() if k == "val" or k.startswith("synval:")}
    c2, s2 = d7.v7_sets()
    c3, s3 = d7.reflow_sets()
    circuits.update(c2)
    circuits.update(c3)
    sets.update(s2)
    sets.update(s3)
    return circuits, train, sets


def test_sets():
    from stage65_data import load_eval_sets
    circuits, train, sets = load_eval_sets("techmap", with_val=False)
    sets = {k: v for k, v in sets.items() if k == "test-fault" or k.startswith("test-circuit:")}
    return circuits, train, sets


def flow_sets():
    """Experiment B: the same faults in several representations (index-aligned where
    the set names say so), plus each flow's own held-out faults."""
    from stage65_data import load_eval_sets
    circuits, train, sets = load_eval_sets("techmap", with_val=False)
    test_keys = {e.key for e in sets["test-fault"]}
    held_keys = {c: [e.key for e in sets[f"test-circuit:{c}"]] for c in d7.HELDOUT}
    out = {}
    # native: every techmap example of every ISCAS circuit was mapped; pick the test sets
    for c in d7.ISCAS_TRAIN + d7.HELDOUT:
        blob = torch.load(d7.BUILD / "native" / "iscas" / f"{c}.pt", weights_only=False)
        m = dict(zip(blob["src_keys"], [e for e in blob["examples"]]))
        circuits[d7.key(c, "native")] = d7.tensors(c, "native")
        if c in d7.HELDOUT:
            out[f"native:test-circuit:{c}"] = [m[k] for k in held_keys[c]]       # aligned with techmap
            out[f"techmap:test-circuit:{c}"] = sets[f"test-circuit:{c}"]
        else:
            fam = [e for e in sets["test-fault"] if e.circuit == c]
            out.setdefault("native:test-fault", []).extend(m[e.key] for e in fam)
            out.setdefault("techmap:test-fault", []).extend(fam)
    for c in d7.HELDOUT:
        blob = torch.load(d7.BUILD / "gatesdec" / "iscas" / f"{c}.pt", weights_only=False)
        g_own, _ = d7.load_examples(ROOT / "build" / "stage65" / "gates" / "stage4" / f"{c}.pt")
        rename(g_own, d7.key(c, "gates"))
        m = dict(zip(blob["src_keys"], blob["examples"]))
        circuits[d7.key(c, "gates")] = d7.tensors(c, "gates")
        circuits[d7.key(c, "gatesdec")] = d7.tensors(c, "gatesdec")
        out[f"gates:test-circuit:{c}"] = g_own
        out[f"gatesdec:test-circuit:{c}"] = [m[(c, e.fault.node, int(e.fault.stuck_at),
                                               -1 if e.fault.branch_to is None else e.fault.branch_to)]
                                             for e in g_own]
        mp = blob["mapped"]
        out[f"mapped-techmap:{c}"] = mp["techmap"]
        out[f"mapped-gates:{c}"] = rename(mp["gates"], d7.key(c, "gates"))
        out[f"mapped-gatesdec:{c}"] = mp["gatesdec"]
        out[f"mapped-native:{c}"] = mp["native"]
        a_own, _ = d7.load_examples(ROOT / "build" / "stage65" / "aig" / "stage4" / f"{c}.pt")
        circuits[d7.key(c, "aig")] = d7.tensors(c, "aig")
        out[f"aig:test-circuit:{c}"] = rename(a_own, d7.key(c, "aig"))
        am = torch.load(ROOT / "build" / "stage65" / "aig" / "mapped" / f"{c}.pt", weights_only=False)
        out[f"amapped-techmap:{c}"] = am["techmap"]
        out[f"amapped-aig:{c}"] = rename(am["flow"], d7.key(c, "aig"))
    c2, s2 = d7.v7_sets(reps=("native", "gatesdec"))
    circuits.update(c2)
    out.update(s2)
    return circuits, train, out


# --------------------------------------------------------------------------


def score(pol, sets, circuits, cdev, dev, activation=False):
    """activation=True also records, per fault, whether the vector excites it (the good
    value on the faulted net differs from the stuck value): a failure that excites is
    blocked on the way to the outputs, one that does not never started."""
    import stage45_train as s45
    from src.simulate import detect_lanes
    res = {}
    for name, items in sets.items():
        probs, _, _ = s45.predict(pol, items, cdev, dev)
        vecs = [(p >= 0.5).long().tolist() for p in probs]
        det, act = [0] * len(items), [0] * len(items)
        by_c = {}
        for i, e in enumerate(items):
            by_c.setdefault(e.circuit, []).append(i)
        for c, idx in by_c.items():          # one bit-parallel pass per circuit (simulate.detect_lanes)
            g = circuits[c].graph
            d, good = detect_lanes(g, [items[i].fault for i in idx], [vecs[i] for i in idx], order=ORDER.setdefault(c, g.topo_order()))
            for k, i in enumerate(idx):
                det[i] = d[k]
                act[i] = int(((good[items[i].fault.node] >> k) & 1) != int(items[i].fault.stuck_at))
        if VERIFY[0]:                         # the first checkpoint of every process: every pair, one at a time
            ref = [int(s45.detected_by(circuits[e.circuit], e.fault, v)) for e, v in zip(items, vecs)]
            if ref != det:
                raise AssertionError(f"{name}: detect_lanes disagrees with simulate.detects")
        bits = "".join("1" if x else "0" for x in det)
        res[name] = dict(n=len(bits), detection=bits.count("1") / max(1, len(bits)), det_bits=bits)
        if activation:
            res[name]["act_bits"] = "".join("1" if x else "0" for x in act)
    VERIFY[0] = False
    return res


ORDER = {}
# STAGE7_VERIFY=0 skips the one-time pair-by-pair check (already passed on the same sets)
import os as _os
VERIFY = [_os.environ.get("STAGE7_VERIFY", "1") != "0"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=("val", "test", "flows", "list"))
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--only", default="")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    torch.set_num_threads(1)
    cands = candidates()
    if a.only:
        cands = {k: v for k, v in cands.items() if re.search(a.only, k)}
    if a.mode == "list":
        for k, v in cands.items():
            print(k, json.dumps(v))
        print(len(cands), "candidates")
        return
    sel_md5 = None
    if a.mode in ("test", "flows"):
        if not SELECTION.exists():
            raise SystemExit("results/stage7/selection.json does not exist: select on validation first")
        sel_md5 = md5(SELECTION)
    i, n = (int(x) for x in a.shard.split("/"))
    ids = sorted(cands)[i::n]
    outdir = d7.OUT / a.mode
    outdir.mkdir(parents=True, exist_ok=True)
    todo = [c for c in ids if not (outdir / f"{c.replace('/', '__')}.json").exists()]
    if a.mode in ("test", "flows") and not (d7.OUT / "selection_final.json").exists():
        held = [c for c in todo if c.startswith("s7/")]
        if held:
            print(len(held), "Stage 7 checkpoints wait for selection_final.json (phase 2)", flush=True)
        todo = [c for c in todo if not c.startswith("s7/")]
    print(a.mode, len(ids), "in shard,", len(todo), "to score", flush=True)
    if not todo:
        return
    circuits, train, sets = {"val": val_sets, "test": test_sets, "flows": flow_sets}[a.mode]()
    print({k: len(v) for k, v in list(sets.items())[:6]}, len(sets), "sets",
          sum(len(v) for v in sets.values()), "examples", flush=True)
    dev = torch.device(a.device)
    cdev = {c: ct.to(dev) for c, ct in circuits.items()}
    in_dim = circuits["c17"].x_struct.size(1) + train[0].fault_x.size(1)
    for cid in todo:
        t0 = time.time()
        spec = cands[cid]
        pol = load_any_policy(spec, in_dim, dev)
        res = score(pol, sets, circuits, cdev, dev, activation=a.mode == "test")
        rec = dict(id=cid, spec=spec, md5=md5(ROOT / spec["path"]), mode=a.mode, selection_md5=sel_md5,
                   seconds=round(time.time() - t0, 1), sets=res)
        (outdir / f"{cid.replace('/', '__')}.json").write_text(json.dumps(rec))
        print(cid, f"{rec['seconds']}s", flush=True)
    print("EVAL7_DONE", a.mode, a.shard, flush=True)


if __name__ == "__main__":
    main()
