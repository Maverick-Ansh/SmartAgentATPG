"""Stage 7 section 1: which OSS CAD Suite nightly first fails the two Yosys depth tests?

    python scripts/stage7_yosys_bisect.py --good 2026-08-22 --bad 2026-10-08

Stage 6.5 measured six builds: 0.68+120 (2026-08-22) maps c432 to the depths the
Stage 3 sweep recorded (nand 41, gates 27) and every 0.69 build tried
(2026-10-08 .. 2026-10-13) maps it deeper (45, 28). The expected values are NOT
edited. This script narrows the change to one nightly: it binary-searches the
dated OSS CAD Suite releases between a passing and a failing date, downloads
each probed build into its own directory, synthesizes c432 under the nand and
gates flows with exactly the repository's flow scripts, and records

  * the Yosys and ABC version banners,
  * the c432 nand / gates longest-path depths and node counts,
  * the `ABC: + <command>` lines Yosys logs for the nand flow (the ABC script
    that actually ran), so a change in the script can be told from a change
    inside ABC.

Each build is deleted after it is probed (about 2.5 GB unpacked). A date with
no release is skipped. Writes results/stage7/yosys_bisect.json.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
URL = ("https://github.com/YosysHQ/oss-cad-suite-build/releases/download/"
       "{d}/oss-cad-suite-linux-x64-{c}.tgz")
EXPECTED = {"nand": 41, "gates": 27}
PROBE = r'''
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from src.bench import bench_to_verilog, parse_bench
from src.graph_builder import build_graph
from src.probes import levels
from src.yosys_parser import load_netlist, synthesize, yosys_version
root, out = Path(sys.argv[1]), Path(sys.argv[2])
res = dict(version=yosys_version(), depth={}, abc_script=[])
src, _ = bench_to_verilog(parse_bench(root / "circuits" / "iscas85" / "c432.bench"))
v = out / "c432.v"
v.write_text(src)
for flow in ("techmap", "nand", "gates"):
    j = synthesize(v, out / f"c432_{flow}.json", flow=flow)
    g = build_graph(load_netlist(j), flow)
    fwd, _ = levels(g)
    res["depth"][flow] = dict(fwd=int(fwd.max()), nodes=g.num_nodes)
    if flow == "nand":
        log = (out / f"c432_{flow}.log").read_text(errors="replace").splitlines()
        res["abc_script"] = [x.strip() for x in log if x.strip().startswith("ABC: + ")]
print("RESULT", json.dumps(res))
'''


def fetch(day: dt.date, base: Path):
    d = day.isoformat()
    dest = base / d
    if (dest / "oss-cad-suite" / "bin" / "yosys").exists():
        return dest / "oss-cad-suite"
    dest.mkdir(parents=True, exist_ok=True)
    tgz = dest / "s.tgz"
    r = subprocess.run(["curl", "-sSfL", "--max-time", "600", "-o", str(tgz),
                        URL.format(d=d, c=d.replace("-", ""))], capture_output=True, text=True)
    if r.returncode != 0:
        shutil.rmtree(dest, ignore_errors=True)
        return None
    subprocess.run(["tar", "xzf", str(tgz), "-C", str(dest)], check=True)
    tgz.unlink()
    return dest / "oss-cad-suite"


def probe(suite: Path):
    exe = suite / "bin" / "yosys"
    env = dict(os.environ, YOSYS=str(exe), PATH=f"{exe.parent}:{os.environ['PATH']}")
    with tempfile.TemporaryDirectory() as td:
        r = subprocess.run([sys.executable, "-c", PROBE, str(ROOT), td], env=env,
                           capture_output=True, text=True, timeout=900)
    line = [x for x in r.stdout.splitlines() if x.startswith("RESULT ")]
    if not line:
        return dict(error=(r.stdout + r.stderr)[-1500:])
    res = json.loads(line[0][7:])
    abc = subprocess.run([str(suite / "bin" / "yosys-abc"), "-c", "version"], env=env,
                         capture_output=True, text=True, timeout=60)
    res["abc_version"] = [x for x in (abc.stdout + abc.stderr).splitlines() if "ABC" in x][:1]
    res["passes"] = all(res["depth"][f]["fwd"] == d for f, d in EXPECTED.items())
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--good", required=True)
    ap.add_argument("--bad", required=True)
    ap.add_argument("--dir", default="/root/ocs_bisect")
    ap.add_argument("--out", default=str(ROOT / "results" / "stage7" / "yosys_bisect.json"))
    a = ap.parse_args()
    base = Path(a.dir)
    base.mkdir(parents=True, exist_ok=True)
    lo, hi = dt.date.fromisoformat(a.good), dt.date.fromisoformat(a.bad)
    probes = {}

    def run(day):
        suite = fetch(day, base)
        if suite is None:
            probes[day.isoformat()] = dict(missing=True)
            print(day, "no release", flush=True)
            return None
        res = probe(suite)
        shutil.rmtree(suite.parent, ignore_errors=True)
        probes[day.isoformat()] = res
        print(day, json.dumps({k: res.get(k) for k in ("version", "depth", "passes", "abc_version")}),
              flush=True)
        return res.get("passes")

    for end, want in ((lo, True), (hi, False)):
        got = run(end)
        if got is not want:
            raise SystemExit(f"{end}: expected passes={want}, got {got}")
    while (hi - lo).days > 1:
        mid = lo + (hi - lo) // 2
        got, step = None, 0
        while got is None:                       # a missing nightly: probe its neighbours
            cand = mid + dt.timedelta(days=(step + 1) // 2 * (1 if step % 2 else -1))
            step += 1
            if not lo < cand < hi:
                if step > 2 * (hi - lo).days:
                    break
                continue
            got = run(cand)
            if got is not None:
                mid = cand
        if got is None:
            break
        lo, hi = (mid, hi) if got else (lo, mid)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(dict(expected=EXPECTED, last_passing=lo.isoformat(),
                                           first_failing=hi.isoformat(), probes=probes), indent=1))
    print("BISECT_DONE last passing", lo, "first failing", hi, flush=True)


if __name__ == "__main__":
    main()
