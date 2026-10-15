"""Stage 6.5: which Yosys builds pass the two known depth-test failures?

    python scripts/stage65_yosys_versions.py /root/oss*/oss-cad-suite/bin/yosys

`tests/test_probes.py::test_depth_matches_the_iscas85_sweep` expects the
longest-path depth Stage 3's ISCAS-85 sweep measured (laptop, Yosys 0.68+120):
c432 techmap 51, nand 41, gates 27; c880 techmap 41. Stage 5 and 6 found the
nand / gates cases failing on the Kaggle box's Yosys 0.69. For each given
yosys executable this script synthesizes c432 and c880 under every flow in a
fresh directory (no cache shared between builds), reports the depths, and runs
that test with the build forced through the YOSYS environment variable. The
expected values are NOT edited: a build that maps c432 differently fails.

Writes results/stage6_5/yosys_versions.json.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

EXPECTED = {("c432", "techmap"): 51, ("c432", "nand"): 41, ("c432", "gates"): 27,
            ("c880", "techmap"): 41}
PROBE = r'''
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from src.bench import bench_to_verilog, parse_bench
from src.graph_builder import build_graph
from src.probes import levels
from src.yosys_parser import load_netlist, synthesize, yosys_version
root, out = Path(sys.argv[1]), Path(sys.argv[2])
res = dict(version=yosys_version(), depth={})
for c in ("c432", "c880"):
    src, _ = bench_to_verilog(parse_bench(root / "circuits" / "iscas85" / f"{c}.bench"))
    v = out / f"{c}.v"
    v.write_text(src)
    for flow in ("techmap", "gates", "nand", "aig"):
        g = build_graph(load_netlist(synthesize(v, out / f"{c}_{flow}.json", flow=flow)), flow)
        fwd, rev = levels(g)
        res["depth"][f"{c}/{flow}"] = dict(fwd=int(fwd.max()), rev=int(rev.max()), nodes=g.num_nodes)
print("RESULT", json.dumps(res))
'''


def main():
    argv = sys.argv[1:]
    out = ROOT / "results" / "stage6_5"
    if "--out" in argv:                      # Stage 7 writes its own copy, never Stage 6.5's
        i = argv.index("--out")
        out = Path(argv[i + 1])
        argv = argv[:i] + argv[i + 2:]
    exes = [Path(p) for p in argv]
    rows = []
    for exe in exes:
        env = dict(os.environ, YOSYS=str(exe), PATH=f"{exe.parent}:{os.environ['PATH']}")
        with tempfile.TemporaryDirectory() as td:
            r = subprocess.run([sys.executable, "-c", PROBE, str(ROOT), td], env=env,
                               capture_output=True, text=True, timeout=900)
        line = [x for x in r.stdout.splitlines() if x.startswith("RESULT ")]
        if not line:
            rows.append(dict(exe=str(exe), error=(r.stdout + r.stderr)[-2000:]))
            continue
        res = json.loads(line[0][7:])
        t = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                            "tests/test_probes.py", "-k", "depth_matches", "-rA"],
                           cwd=ROOT, env=env, capture_output=True, text=True, timeout=1800)
        cases = {}
        for x in t.stdout.splitlines():
            for tag in ("PASSED", "FAILED"):
                if x.startswith(tag + " "):
                    cases[x.split("[", 1)[1].rstrip("]").split("]")[0]] = tag
        res.update(exe=str(exe), pytest=cases, pytest_tail=t.stdout.strip().splitlines()[-1:],
                   matches_expected={f"{c}/{f}": res["depth"][f"{c}/{f}"]["fwd"] == d
                                     for (c, f), d in EXPECTED.items()})
        rows.append(res)
        print(json.dumps({k: res[k] for k in ("version", "pytest", "matches_expected")}), flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "yosys_versions.json").write_text(json.dumps(dict(expected={f"{c}/{f}": d for (c, f), d in
                                                                         EXPECTED.items()},
                                                               builds=rows), indent=1))
    print("YOSYS_VERSIONS_DONE", flush=True)


if __name__ == "__main__":
    main()
