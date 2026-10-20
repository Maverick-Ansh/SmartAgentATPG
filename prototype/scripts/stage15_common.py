"""Stages 15 to 18: one place for circuits, screens and output paths.

    load_graph(c, flow)          any circuit of the unseen suite (ISCAS-85 held-out, R8) or of
                                 N17 (src/new17.py, prefix n17_); the source is the prefix
    screen_records(c, flow)      {idx: FAST record} of the M0@10 screen of every screened fault:
                                   techmap, unseen suite   Stage 13 addendum A (u_iscas / u_r8)
                                   gates, unseen suite     Stage 14 addendum B (screen/gates)
                                   n17_*, any flow         Stage 17 (results/stage15_18/screen/<flow>)
    screen_md5(c, flow)          md5 over the screen files, in name order (cache validation)
"""

from __future__ import annotations

import glob
import gzip
import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

OUT = ROOT / "results" / "stage15_18"
BUILD = ROOT / "build" / "stage15"
N17_BUILD = ROOT / "build" / "new17"
Z_CKPT = "results/stage10/ckpt/ppo_det_240_s0_at160.pt"
HELDOUT = ["c2670", "c3540", "c5315", "c6288", "c7552"]


def source_of(c: str) -> str:
    return "r8" if c.startswith("r8_") else "n17" if c.startswith("n17_") else "iscas85"


def unseen_suite() -> List[str]:
    from src import real8
    return HELDOUT + [real8.r8_name(n) for n in real8.R8]


def n17_json(c: str, flow: str) -> Path:
    from src.bench import bench_to_verilog, parse_bench
    from src.new17 import DIR
    from src.yosys_parser import synthesize
    N17_BUILD.mkdir(parents=True, exist_ok=True)
    path = N17_BUILD / f"{c}_{flow}.json"
    if not path.exists():
        src, _ = bench_to_verilog(parse_bench(DIR / f"{c}.bench"))
        v = N17_BUILD / f"{c}.v"
        if not v.exists():
            v.write_text(src)
        synthesize(v, path, flow=flow)
    return path


def netlist_json(c: str, flow: str) -> Path:
    s = source_of(c)
    if s == "n17":
        return n17_json(c, flow)
    if s == "r8":
        import stage8_data
        return stage8_data.base_json(c, flow)
    return ROOT / "build" / "iscas85" / f"{c}_{flow}.json"


def load_graph(c: str, flow: str = "techmap"):
    s = source_of(c)
    if s != "n17":
        from stage14_bench import load_graph as lg14
        return lg14(c, s, flow)
    from src.graph_builder import build_graph
    from src.yosys_parser import load_netlist
    return build_graph(load_netlist(n17_json(c, flow)), flow=flow)


def screen_files(c: str, flow: str) -> List[str]:
    if source_of(c) == "n17":
        d = OUT / "screen" / flow
    elif flow == "techmap":
        d = ROOT / "results" / "stage13" / "runs" / ("u_r8" if c.startswith("r8_") else "u_iscas")
    else:
        d = ROOT / "results" / "stage14" / "screen" / flow
    return sorted(glob.glob(str(d / f"{c}_s*of*.jsonl"))) or sorted(glob.glob(str(d / f"{c}_s*of*.jsonl.gz")))


def screen_records(c: str, flow: str) -> Dict[int, dict]:
    files = screen_files(c, flow)
    if not files:
        raise SystemExit(f"no screen records for {c} ({flow})")
    out = {}
    for fn in files:
        for line in (gzip.open(fn, "rt") if fn.endswith(".gz") else open(fn)):
            r = json.loads(line)
            if r.get("kind") == "fault" and r["circuit"] == c and r["method"] == "FAST":
                out[r["idx"]] = r
    return out


def screen_header(c: str, flow: str) -> dict:
    for fn in screen_files(c, flow):
        for line in (gzip.open(fn, "rt") if fn.endswith(".gz") else open(fn)):
            r = json.loads(line)
            if r.get("kind") == "header":
                return r
            break
    return {}


def screen_md5(c: str, flow: str) -> str:
    h = hashlib.md5()
    for fn in screen_files(c, flow):
        h.update(Path(fn).name.encode())
        data = Path(fn).read_bytes()
        h.update(gzip.decompress(data) if fn.endswith(".gz") else data)
    return h.hexdigest()


ESC_CAP = 400


def esc_cap(c: str, flow: str, esc, cap: int = ESC_CAP):
    """Stage 17 (protocol addendum B): at most `cap` escalated faults per design and flow, a fixed sample
    (string seed -> sha512, independent of PYTHONHASHSEED). Sorted, so shards and records stay aligned."""
    import random
    esc = sorted(esc)
    if not cap or len(esc) <= cap:
        return esc
    return sorted(random.Random(f"stage17:{c}:{flow}").sample(esc, cap))


def md5(path) -> str:
    return hashlib.md5(Path(path).read_bytes()).hexdigest()
