"""Assemble gate-1-to-gate-1-billion.html, one self-contained page.

The ISCAS-85 netlists are read from prototype/circuits/iscas85 and embedded as
window.BENCH, so the page needs no network for its lab. Run from anywhere:

    python docs/field-guide/build.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BENCH_DIR = HERE.parent.parent / "prototype" / "circuits" / "iscas85"
CIRCUITS = ["c17", "c432", "c880", "c1908", "c2670", "c7552"]
SCRIPTS = ["engine.js", "w_core.js", "w_lab.js", "w_dft.js", "rail.js"]


def read(name):
    return (HERE / name).read_text(encoding="utf-8")


def bench_js():
    out = {}
    for n in CIRCUITS:
        lines = (BENCH_DIR / f"{n}.bench").read_text(encoding="utf-8").splitlines()
        out[n] = "\n".join(l.strip() for l in lines if l.strip() and not l.strip().startswith("#"))
    return ("/* ISCAS-85 netlists (Brglez and Fujiwara, ISCAS 1985), comment lines stripped. */\n"
            "window.BENCH = " + json.dumps(out) + ";\n")


def script(src):
    return "<script>\n" + src.replace("</script", "<\\/script") + "\n</script>"


parts = [read("page_head.html"), read("body1.html"), read("body2.html"), script(bench_js())]
parts += [script(read(s)) for s in SCRIPTS]
html = "\n".join(parts)
target = HERE / "gate-1-to-gate-1-billion.html"
target.write_bytes(html.encode("utf-8"))   # write_bytes keeps LF line endings on Windows
print(f"{target.name}: {len(html):,} bytes")
