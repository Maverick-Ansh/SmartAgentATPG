"""Stage 6.5: the Stage 4 / Stage 6 data under a chosen synthesis flow.

Every earlier stage used one flow, `techmap` (no abc: the .bench structure is
kept, NAND becomes AND + NOT). Stage 6.5 Experiment B asks whether CA's gain
survives a different gate decomposition, so the same loaders must run on
netlists from another flow without copying their logic. `use_flow(flow)`
re-points the module globals the Stage 4 / Stage 6 loaders read:

  stage4_train.DATA, stage45_train.DATA     the per-circuit PODEM datasets
  stage4_train.load                         the ISCAS-85 graph loader (flow)
  stage6_train.SYN_DATA                     the generated-circuit datasets
  stage6_build.load_any                     the generated-circuit graph loader

With flow == "techmap" nothing changes (the Stage 4 / 6 paths), so a techmap
run through this module IS a Stage 6 run. Any other flow reads
build/stage65/<flow>/{stage4,synth}/ written by scripts/stage65_flow_build.py.

A fault in one flow's netlist is NOT the same fault as the one with the same
node id in another flow (node ids, net names and the fault universe all
change), so nothing here ever mixes datasets, p_rand tables or checkpoints'
outputs across flows. The cross-flow fault correspondence that IS valid
(primary-input stems and primary-output lines) is built and verified
separately in scripts/stage65_flow_map.py.
"""

from __future__ import annotations

import functools
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

FLOW_ROOT = ROOT / "build" / "stage65"
OUT = ROOT / "results" / "stage6_5"

_ORIG = {}


def data_dirs(flow: str):
    """-> (ISCAS dataset dir, generated-circuit dataset dir) for a flow."""
    if flow == "techmap":
        return ROOT / "build" / "stage4", ROOT / "build" / "stage6" / "synth"
    return FLOW_ROOT / flow / "stage4", FLOW_ROOT / flow / "synth"


def use_flow(flow: str) -> None:
    """Point the Stage 4 / 6 loaders at `flow`'s netlists and datasets."""
    import hgat_sweep
    import stage4_build
    import stage4_train
    import stage45_train
    import stage6_build
    import stage6_train
    from src.yosys_parser import SYNTH_FLOWS
    if flow not in SYNTH_FLOWS:
        raise ValueError(f"unknown flow {flow!r}")
    if not _ORIG:
        _ORIG.update(load_any=stage6_build.load_any)
    iscas, syn = data_dirs(flow)
    stage4_train.DATA = iscas
    stage45_train.DATA = iscas
    stage6_train.SYN_DATA = syn
    if flow == "techmap":
        stage4_train.load = hgat_sweep.load
        stage4_build.load = hgat_sweep.load
        stage6_build.load_any = _ORIG["load_any"]
    else:
        def load(circuit, _flow_ignored, build_dir):
            return hgat_sweep.load(circuit, flow, build_dir)
        stage4_train.load = load
        stage4_build.load = load
        stage6_build.load_any = functools.partial(_ORIG["load_any"], flow=flow)


def load_eval_sets(flow: str = "techmap", with_val: bool = True, mapped: str = None):
    """Stage 6's evaluation sets under `flow`: test-fault, test-circuit:<c>,
    synval:<c> (generated validation circuits), and (optionally) val.
    mapped=<other flow>: also mapped:<c>, the PI-stem / PO-line faults that
    correspond between techmap and that flow (scripts/stage65_flow_map.py), in
    THIS flow's representation; index i is the same logical fault in both.
    -> circuits, train, sets"""
    use_flow(flow)
    import stage4_train as s4
    from stage4_build import HELDOUT_CIRCUITS
    from stage6_train import load_synth
    from src.synth_circuits import VALIDATION
    circuits, train, val, test, heldout_sets, _ = s4.load_data(list(HELDOUT_CIRCUITS))
    sets = {"test-fault": test, **{f"test-circuit:{c}": v for c, v in heldout_sets.items()}}
    if with_val:
        sets["val"] = val
    for c, (ct, exs) in load_synth(list(VALIDATION)).items():
        circuits[c] = ct
        sets[f"synval:{c}"] = exs
    if mapped:
        import torch
        side = "flow" if flow == mapped else "techmap" if flow == "techmap" else None
        if side is None:
            raise ValueError(f"mapped={mapped} sets exist in techmap and {mapped} only")
        for c in HELDOUT_CIRCUITS:
            blob = torch.load(FLOW_ROOT / mapped / "mapped" / f"{c}.pt", weights_only=False)
            sets[f"mapped:{c}"] = blob[side]
    return circuits, train, sets
