"""Stage 17: N17, genuinely new benchmark DESIGNS, none of which any earlier stage touched.

Stages 1 to 14 used the 11 ISCAS-85 circuits, the generated families and R8 (13 ISCAS-89 +
5 ITC'99 cores, src/real8.py). N17 takes the four large designs Stage 14's report named
as the next test, from the same Tallinn University of Technology mirror R8 came from
(https://pld.ttu.ee/~maksim/benchmarks/, iscas89/bench and iscas99/bench), downloaded
2026-10-20:

  b15_1    ITC'99, 80386 processor subset. The mirror has no plain b15.bench (HTTP 404);
           b15_1 is the suite's re-synthesized version of the same design and is the
           only b15 available there.
  b17      ITC'99, three copies of b15 (a bigger system built from the same processor
           subset), from the plain b17.bench.
  s35932   ISCAS-89.
  s38417   ISCAS-89.

Excluded on purpose: b20 / b21 / b22 (copies of b14, which is in R8) and every `_1`
variant of a design that has a plain file. The four are full-scan combinational cores made
by `real8.fullscan` (Q = DFF(D) cut: Q a pseudo-primary input, D a pseudo-primary output),
the same model as R8: a test for the core is a test for the circuit under full scan. This
is NOT sequential (time-frame) ATPG.

The raw .bench files are vendored unchanged in circuits/new17/raw/ (md5 in RAW_MD5, checked
on every write).
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict

from .real8 import fullscan

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "circuits" / "new17" / "raw"
DIR = ROOT / "circuits" / "new17"
MIRROR = "https://pld.ttu.ee/~maksim/benchmarks"

N17: Dict[str, str] = {"b15_1": "iscas99", "b17": "iscas99", "s35932": "iscas89", "s38417": "iscas89"}
RAW_MD5: Dict[str, str] = {
    "b15_1": "a845771fec33e279859d13eb95a0d155",
    "b17": "a94cb3de3a75dec32ad4a11d1f3b1b4c",
    "s35932": "e27fabc1205948730c376748efb66d04",
    "s38417": "cb62c3afb7c60a2b265cb18a5fe91224",
}
PREFIX = "n17_"


def n17_name(raw: str) -> str:
    return PREFIX + raw


def url(raw: str) -> str:
    return f"{MIRROR}/{N17[raw]}/bench/{raw}.bench"


def write_all() -> Dict[str, dict]:
    """Write circuits/new17/n17_<name>.bench for every N17 design -> {n17 name: stats}."""
    out = {}
    for raw, suite in N17.items():
        src = RAW / f"{raw}.bench"
        data = src.read_bytes()
        got = hashlib.md5(data).hexdigest()
        if got != RAW_MD5[raw]:
            raise AssertionError(f"{src}: md5 {got} != registered {RAW_MD5[raw]}")
        bench, st = fullscan(data.decode(), n17_name(raw))
        dst = DIR / f"{n17_name(raw)}.bench"
        if not dst.exists() or dst.read_text() != bench:
            dst.write_bytes(bench.encode())
        st.update(suite=suite, raw=raw, raw_md5=got, url=url(raw))
        out[n17_name(raw)] = st
    return out
