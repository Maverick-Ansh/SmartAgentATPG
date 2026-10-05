"""Verilog -> Yosys -> JSON netlist -> neutral in-memory circuit representation.

This module does two separate jobs and keeps them separate on purpose:

  1. `synthesize()`   drives the Yosys binary and leaves a JSON netlist on disk.
  2. `load_netlist()` reads that JSON into plain dataclasses that know nothing
     about graphs, PyTorch or faults.

Everything downstream consumes `Netlist`, so if we ever swap Yosys for another
elaborator only this file changes.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

# A yosys "bit" is either an integer net id, or one of the constant strings.
Bit = Union[int, str]

CONST_BITS = {"0", "1", "x", "z"}


# --------------------------------------------------------------------------
# Locating the tool
# --------------------------------------------------------------------------

_YOSYS_FALLBACKS = [
    Path.home() / "oss-cad-suite" / "bin" / "yosys.exe",
    Path.home() / "oss-cad-suite" / "bin" / "yosys",
    Path("/usr/bin/yosys"),
    Path("/usr/local/bin/yosys"),
]


class YosysNotFound(RuntimeError):
    pass


def find_yosys() -> Path:
    """Return a usable yosys executable, or explain how to get one."""
    override = os.environ.get("YOSYS")
    if override and Path(override).exists():
        return Path(override)
    on_path = shutil.which("yosys")
    if on_path:
        return Path(on_path)
    for cand in _YOSYS_FALLBACKS:
        if cand.exists():
            return cand
    raise YosysNotFound(
        "yosys was not found on PATH or in any known location.\n"
        "  Linux/macOS : conda install -c conda-forge yosys   (or apt install yosys)\n"
        "  Windows     : download OSS CAD Suite from\n"
        "                https://github.com/YosysHQ/oss-cad-suite-build/releases\n"
        "                unpack it, then add <suite>/bin and <suite>/lib to PATH\n"
        "                or set the YOSYS environment variable to yosys.exe."
    )


def _yosys_env() -> dict:
    """OSS CAD Suite on Windows needs its own lib/ directory on PATH."""
    env = dict(os.environ)
    exe = find_yosys()
    extra = [str(exe.parent)]
    lib = exe.parent.parent / "lib"
    if lib.exists():
        extra.append(str(lib))
    env["PATH"] = os.pathsep.join(extra + [env.get("PATH", "")])
    return env


def yosys_version() -> str:
    """Version banner of the yosys we would actually call.

    Worth having as API rather than a test helper: on Windows the OSS CAD Suite
    binary exits 0xC0000135 (missing DLL) unless its sibling lib/ directory is
    on PATH, so `find_yosys()` alone is not enough to run it.
    """
    proc = subprocess.run([str(find_yosys()), "-V"], capture_output=True,
                          text=True, env=_yosys_env())
    if proc.returncode != 0:
        raise RuntimeError(
            f"yosys at {find_yosys()} exited {proc.returncode} on -V. On Windows "
            "this usually means the OSS CAD Suite lib/ directory is missing."
        )
    return proc.stdout.strip()


# --------------------------------------------------------------------------
# Synthesis flows
# --------------------------------------------------------------------------
#
# The flow is a research variable, not a detail. Yosys is free to restructure
# logic, and restructuring changes the *fault universe*: a stuck-at fault list
# is defined on the netlist you actually have, not on the RTL you wrote. So we
# name each flow, keep the generated script on disk, and let the tests prove
# that every flow is still functionally equivalent to the source Verilog.
#
#   techmap  No abc at all. Coarse cells are decomposed into $_AND_/$_NOT_/...
#            Topology and every signal name from the RTL survive, so fault
#            sites keep their real names. This is the default.
#   gates    abc maps into the gate vocabulary the paper's node-type set uses
#            (AND, OR, NAND, NOR, XOR, XNOR, plus INV/BUF). Restructures logic.
#   nand     abc maps to NAND only. On c17 this reproduces the published
#            ISCAS-85 netlist exactly (6 NANDs), at the cost of net names.
#   aig      abc maps to a two-input AND / inverter graph.
#   coarse   No techmap either: the JSON keeps Yosys's word-level cells
#            ($and, $not, $mux, $reduce_xor, ...), some of them many bits
#            wide. Exists to prove the graph builder normalises and bit-splits
#            those itself, i.e. that it accepts a JSON nobody prepared for it.

_TECHMAP = ["techmap", "opt -purge"]   # coarse cells -> single-bit gate cells

SYNTH_FLOWS: Dict[str, List[str]] = {
    "techmap": _TECHMAP,
    "gates": _TECHMAP + ["abc -g AND,OR,NAND,NOR,XOR,XNOR"],
    "nand": _TECHMAP + ["abc -g NAND"],
    "aig": _TECHMAP + ["abc -g AND"],
    "coarse": [],
}

DEFAULT_FLOW = "techmap"


def build_script(
    verilog: Sequence[Union[Path, str]],
    top: Optional[str],
    json_out: Path,
    flow: str,
) -> str:
    """Return the exact .ys script for a run, so it is reproducible by hand."""
    if flow not in SYNTH_FLOWS:
        raise ValueError(f"unknown flow {flow!r}; choose from {sorted(SYNTH_FLOWS)}")

    # -icells: a gate-level source may instantiate Yosys primitives such as
    # $_NAND_ directly; without it they read as unknown user modules.
    lines = [f"read_verilog -icells {Path(v).as_posix()}" for v in verilog]
    lines.append("hierarchy -check" + (f" -top {top}" if top else " -auto-top"))
    lines += [
        "proc",             # behavioural processes -> netlist cells
        "flatten",          # one module, no hierarchy boundaries
        "opt -purge",
    ]
    lines += SYNTH_FLOWS[flow]
    lines += [
        "opt -purge",
        "splitnets -ports",  # every port bit becomes its own 1-bit signal
        "clean",
        "check -assert",
        f"write_json {json_out.as_posix()}",
    ]
    return "\n".join(lines) + "\n"


def synthesize(
    verilog: Union[Path, str, Sequence[Union[Path, str]]],
    json_out: Union[Path, str],
    top: Optional[str] = None,
    flow: str = DEFAULT_FLOW,
    script_out: Optional[Union[Path, str]] = None,
    log_out: Optional[Union[Path, str]] = None,
) -> Path:
    """Run Yosys and leave a JSON netlist at `json_out`. Returns that path."""
    sources = [verilog] if isinstance(verilog, (str, Path)) else list(verilog)
    sources = [Path(s).resolve() for s in sources]
    for s in sources:
        if not s.exists():
            raise FileNotFoundError(f"verilog source not found: {s}")

    json_out = Path(json_out).resolve()
    json_out.parent.mkdir(parents=True, exist_ok=True)
    script_out = Path(script_out).resolve() if script_out else json_out.with_suffix(".ys")
    log_out = Path(log_out).resolve() if log_out else json_out.with_suffix(".log")

    script = build_script(sources, top, json_out, flow)
    script_out.write_text(script, encoding="utf-8")

    exe = str(find_yosys())
    proc = subprocess.run(
        [exe, "-s", str(script_out)],
        capture_output=True,
        text=True,
        env=_yosys_env(),
    )
    log_out.write_text(proc.stdout + proc.stderr, encoding="utf-8")
    if proc.returncode != 0:
        tail = "\n".join((proc.stdout + proc.stderr).splitlines()[-25:])
        raise RuntimeError(
            f"yosys failed (exit {proc.returncode}) on script {script_out}:\n{tail}"
        )
    if not json_out.exists():
        raise RuntimeError(f"yosys reported success but wrote no JSON at {json_out}")
    return json_out


# --------------------------------------------------------------------------
# The neutral circuit representation
# --------------------------------------------------------------------------

# Yosys emits `port_directions` for cells it knows, but liberty-mapped cells can
# arrive without it. This table covers the built-in gate primitives so the
# parser never has to guess which pin is the output.
BUILTIN_PORT_DIRECTIONS: Dict[str, Dict[str, str]] = {
    "$_BUF_": {"A": "input", "Y": "output"},
    "$_NOT_": {"A": "input", "Y": "output"},
    "$_AND_": {"A": "input", "B": "input", "Y": "output"},
    "$_NAND_": {"A": "input", "B": "input", "Y": "output"},
    "$_OR_": {"A": "input", "B": "input", "Y": "output"},
    "$_NOR_": {"A": "input", "B": "input", "Y": "output"},
    "$_XOR_": {"A": "input", "B": "input", "Y": "output"},
    "$_XNOR_": {"A": "input", "B": "input", "Y": "output"},
    "$_ANDNOT_": {"A": "input", "B": "input", "Y": "output"},
    "$_ORNOT_": {"A": "input", "B": "input", "Y": "output"},
    "$_MUX_": {"A": "input", "B": "input", "S": "input", "Y": "output"},
    "$_NMUX_": {"A": "input", "B": "input", "S": "input", "Y": "output"},
    "$_AOI3_": {"A": "input", "B": "input", "C": "input", "Y": "output"},
    "$_OAI3_": {"A": "input", "B": "input", "C": "input", "Y": "output"},
    "$_AOI4_": {"A": "input", "B": "input", "C": "input", "D": "input",
                "Y": "output"},
    "$_OAI4_": {"A": "input", "B": "input", "C": "input", "D": "input",
                "Y": "output"},
}

SEQUENTIAL_PREFIXES = (
    "$_DFF", "$_SDFF", "$_DLATCH", "$_SR_", "$_FF_",
    "$dff", "$adff", "$sdff", "$dlatch", "$mem",
)


class SequentialCircuitError(NotImplementedError):
    """Stage 01 is combinational-only; say so loudly rather than mis-parse."""


@dataclass
class Port:
    name: str
    direction: str            # "input" | "output" | "inout"
    bits: List[Bit]


@dataclass
class Cell:
    name: str
    type: str                                   # raw yosys type, e.g. "$_NAND_"
    connections: Dict[str, List[Bit]]
    port_directions: Dict[str, str]
    parameters: Dict[str, str] = field(default_factory=dict)
    # Set only on the single-bit slices `normalize.lower_coarse_cells` cuts out
    # of a word-level cell: the original Yosys cell name and the bit index.
    source: Optional[str] = None
    bit: Optional[int] = None

    @property
    def input_ports(self) -> List[str]:
        return [p for p, d in self.port_directions.items() if d == "input"]

    @property
    def output_ports(self) -> List[str]:
        return [p for p, d in self.port_directions.items() if d == "output"]

    def output_bits(self) -> List[Bit]:
        return [b for p in self.output_ports for b in self.connections.get(p, [])]


@dataclass
class Netlist:
    """A flat, single-bit, combinational netlist. Faithful to the JSON."""

    name: str
    ports: Dict[str, Port] = field(default_factory=dict)
    cells: Dict[str, Cell] = field(default_factory=dict)
    netnames: Dict[str, List[Bit]] = field(default_factory=dict)
    source_json: Optional[Path] = None

    def input_ports(self) -> List[Port]:
        return [p for p in self.ports.values() if p.direction == "input"]

    def output_ports(self) -> List[Port]:
        return [p for p in self.ports.values() if p.direction == "output"]

    def bit_names(self) -> Dict[Bit, str]:
        """Prefer the public RTL name of a net; callers fall back to n<bit>."""
        names: Dict[Bit, str] = {}
        for net, bits in self.netnames.items():
            if net.startswith("$"):
                continue
            for i, b in enumerate(bits):
                names.setdefault(b, net if len(bits) == 1 else f"{net}[{i}]")
        return names


def _direction_table(cell_name: str, cell_json: dict) -> Dict[str, str]:
    directions = dict(cell_json.get("port_directions") or {})
    if directions:
        return directions
    builtin = BUILTIN_PORT_DIRECTIONS.get(cell_json["type"])
    if builtin:
        return {p: d for p, d in builtin.items() if p in cell_json["connections"]}
    raise ValueError(
        f"cell {cell_name!r} of type {cell_json['type']!r} has no port_directions "
        "and is not a known gate primitive. Add it to BUILTIN_PORT_DIRECTIONS, or "
        "re-run yosys so it emits port_directions for this cell."
    )


def load_netlist(json_path: Union[Path, str], top: Optional[str] = None) -> Netlist:
    """Parse a Yosys JSON netlist into a `Netlist`."""
    json_path = Path(json_path)
    doc = json.loads(json_path.read_text(encoding="utf-8"))
    modules = doc.get("modules", {})
    if not modules:
        raise ValueError(f"{json_path} contains no modules")

    if top is None:
        flagged = [
            n for n, m in modules.items()
            if str(m.get("attributes", {}).get("top", "0")).lstrip("0") == "1"
        ]
        if len(flagged) == 1:
            top = flagged[0]
        elif len(modules) == 1:
            top = next(iter(modules))
        else:
            raise ValueError(
                f"{json_path} has {len(modules)} modules and no unique top "
                f"({sorted(modules)}); pass top=..."
            )
    if top not in modules:
        raise ValueError(f"module {top!r} not in {sorted(modules)}")

    mod = modules[top]
    nl = Netlist(name=top, source_json=json_path)

    for pname, p in mod.get("ports", {}).items():
        nl.ports[pname] = Port(pname, p["direction"], list(p["bits"]))

    for cname, c in mod.get("cells", {}).items():
        ctype = c["type"]
        if any(ctype.startswith(pref) for pref in SEQUENTIAL_PREFIXES):
            raise SequentialCircuitError(
                f"cell {cname!r} has sequential type {ctype!r}. Stage 01 handles "
                "combinational netlists only (full scan assumed): remove the "
                "flip-flops or supply the combinational cone."
            )
        nl.cells[cname] = Cell(
            name=cname,
            type=ctype,
            connections={p: list(b) for p, b in c["connections"].items()},
            port_directions=_direction_table(cname, c),
            parameters=dict(c.get("parameters") or {}),
        )

    for net, n in mod.get("netnames", {}).items():
        nl.netnames[net] = list(n["bits"])

    return nl
