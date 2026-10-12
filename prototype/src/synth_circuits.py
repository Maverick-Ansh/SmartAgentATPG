"""Stage 6: generated combinational circuits, for training-set diversity.

The repository holds only ISCAS-85 (11 circuits; 6 train, 5 held out), so
"more circuits" has to mean generated ones. Every circuit here is written as
an ISCAS .bench file and goes through exactly the Stage 2 path as an ISCAS-85
circuit (`bench_to_verilog` -> Yosys techmap -> `build_graph`), so the node
features, relations and fault universe are defined the same way.

The FAMILIES were fixed before any Stage 6 result was seen, as the standard
building blocks of combinational logic, sized from tiny to about the largest
training circuit, with depths that reach past the deepest training circuit:

    rca      ripple-carry adder             long XOR/AND/OR carry chain (deep)
    mult     array multiplier (AND + FA)    deep, XOR-heavy, heavy reconvergence
    cmp      magnitude + equality compare   XNOR/AND chains, wide OR
    mux      2^k:1 multiplexer + decoder    wide fan-out of select lines
    parity   overlapping XOR parity groups  ECC syndrome style
    alu      n-bit 4-op ALU + zero flag     arithmetic + select + wide NOR
    prio     priority encoder               long AND-NOT masks, OR encoders
    rand     layered random logic           mixed gate types, local reconvergence

Two of these overlap held-out ISCAS functions by family (c6288 IS a 16x16
array multiplier; c2670/c3540/c5315/c7552 contain ALUs and comparators). That
is stated in the report: no held-out netlist is used, and no generated circuit
is larger than 8x8 (mult) or 12 bits (alu).
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, List, Tuple


class B:
    """A tiny .bench writer with fresh net names."""

    def __init__(self, name: str):
        self.name, self.ins, self.outs, self.lines, self.k = name, [], [], [], 0

    def inp(self, n: str) -> str:
        self.ins.append(n)
        return n

    def g(self, op: str, *args: str) -> str:
        self.k += 1
        o = f"n{self.k}"
        self.lines.append(f"{o} = {op}({', '.join(args)})")
        return o

    def out(self, net: str) -> None:
        if net not in self.outs:
            self.outs.append(net)

    def text(self) -> str:
        return "\n".join([f"# generated: {self.name}"] + [f"INPUT({i})" for i in self.ins]
                         + [f"OUTPUT({o})" for o in self.outs] + self.lines) + "\n"


def _fa(b: B, x: str, y: str, c: str) -> Tuple[str, str]:
    p = b.g("XOR", x, y)
    s = b.g("XOR", p, c)
    co = b.g("OR", b.g("AND", x, y), b.g("AND", p, c))
    return s, co


def rca(n: int) -> B:
    b = B(f"rca{n}")
    a = [b.inp(f"a{i}") for i in range(n)]
    y = [b.inp(f"b{i}") for i in range(n)]
    c = b.inp("cin")
    for i in range(n):
        s, c = _fa(b, a[i], y[i], c)
        b.out(s)
    b.out(c)
    return b


def mult(n: int) -> B:
    """Array multiplier: each partial-product row is added into the running sum
    by a row of half/full adders (c6288's structure, smaller)."""
    b = B(f"mult{n}")
    a = [b.inp(f"a{i}") for i in range(n)]
    y = [b.inp(f"b{i}") for i in range(n)]
    pp = [[b.g("AND", a[i], y[j]) for i in range(n)] for j in range(n)]
    acc = {i: pp[0][i] for i in range(n)}          # weight -> net
    for j in range(1, n):
        c = None
        for i in range(n):
            w, x, p = i + j, acc.get(i + j), pp[j][i]
            if x is None and c is None:
                s = p
            elif x is None or c is None:
                o = x if x is not None else c
                s, c = b.g("XOR", p, o), b.g("AND", p, o)
            else:
                s, c = _fa(b, p, x, c)
            acc[w] = s
        acc[j + n] = c
    for w in range(2 * n):
        if acc.get(w) is not None:
            b.out(acc[w])
    return b


def cmp(n: int) -> B:
    b = B(f"cmp{n}")
    a = [b.inp(f"a{i}") for i in range(n)]
    y = [b.inp(f"b{i}") for i in range(n)]
    eq = [b.g("XNOR", a[i], y[i]) for i in range(n)]
    gt_bit = [b.g("AND", a[i], b.g("NOT", y[i])) for i in range(n)]
    gt, alleq = gt_bit[0], eq[0]
    for i in range(1, n):              # MSB-dominant chain from LSB upward
        gt = b.g("OR", gt_bit[i], b.g("AND", eq[i], gt))
        alleq = b.g("AND", alleq, eq[i])
    b.out(gt), b.out(alleq), b.out(b.g("NOR", gt, alleq))
    return b


def mux(k: int) -> B:
    b = B(f"mux{k}")
    s = [b.inp(f"s{i}") for i in range(k)]
    d = [b.inp(f"d{i}") for i in range(2 ** k)]
    sn = [b.g("NOT", x) for x in s]
    terms = []
    for v in range(2 ** k):
        lits = [s[i] if (v >> i) & 1 else sn[i] for i in range(k)]
        dec = lits[0] if k == 1 else b.g("AND", *lits)
        if v % 3 == 0:
            b.out(dec)                 # some decoder outputs are observable too
        terms.append(b.g("AND", dec, d[v]))
    while len(terms) > 1:              # balanced OR tree
        terms = [b.g("OR", *terms[i:i + 2]) if i + 1 < len(terms) else terms[i]
                 for i in range(0, len(terms), 2)]
    b.out(terms[0])
    return b


def parity(n: int, groups: int, seed: int) -> B:
    rng = random.Random(seed)
    b = B(f"parity{n}_{groups}")
    x = [b.inp(f"x{i}") for i in range(n)]
    for _ in range(groups):
        mem = rng.sample(x, max(2, n // 2))
        while len(mem) > 1:
            mem = [b.g("XOR", *mem[i:i + 2]) if i + 1 < len(mem) else mem[i]
                   for i in range(0, len(mem), 2)]
        b.out(mem[0])
    return b


def alu(n: int) -> B:
    b = B(f"alu{n}")
    a = [b.inp(f"a{i}") for i in range(n)]
    y = [b.inp(f"b{i}") for i in range(n)]
    op0, op1, c = b.inp("op0"), b.inp("op1"), b.inp("cin")
    n0, n1 = b.g("NOT", op0), b.g("NOT", op1)
    sel = [b.g("AND", n1, n0), b.g("AND", n1, op0), b.g("AND", op1, n0), b.g("AND", op1, op0)]
    res = []
    for i in range(n):
        s, c = _fa(b, a[i], y[i], c)
        r = b.g("OR", b.g("AND", sel[0], b.g("AND", a[i], y[i])),
                b.g("AND", sel[1], b.g("OR", a[i], y[i])),
                b.g("AND", sel[2], b.g("XOR", a[i], y[i])), b.g("AND", sel[3], s))
        res.append(r)
        b.out(r)
    b.out(b.g("AND", sel[3], c))
    z = res[0]
    for r in res[1:]:
        z = b.g("OR", z, r)
    b.out(b.g("NOT", z))
    return b


def prio(n: int) -> B:
    b = B(f"prio{n}")
    r = [b.inp(f"r{i}") for i in range(n)]
    higher = None
    grants = []
    for i in reversed(range(n)):       # r[n-1] has the highest priority
        g = r[i] if higher is None else b.g("AND", r[i], b.g("NOT", higher))
        grants.append((i, g))
        higher = r[i] if higher is None else b.g("OR", higher, r[i])
    bits = max(1, (n - 1).bit_length())
    for k in range(bits):
        terms = [g for i, g in grants if (i >> k) & 1]
        if terms:
            o = terms[0]
            for t in terms[1:]:
                o = b.g("OR", o, t)
            b.out(o)
    b.out(higher)
    return b


def rand_logic(n_in: int, layers: int, width: int, seed: int, window: int = 3) -> B:
    """Layered random logic: each gate reads 2-4 nets from the last `window` layers
    (so depth ~ layers and reconvergence stays local); every sink is a PO."""
    rng = random.Random(seed)
    b = B(f"rand{n_in}_{layers}x{width}_s{seed}")
    lay = [[b.inp(f"i{i}") for i in range(n_in)]]
    read = set()
    for _ in range(layers):
        pool = [x for L in lay[-window:] for x in L]
        cur = []
        for _ in range(width):
            op = rng.choices(["NAND", "NOR", "AND", "OR", "XOR", "NOT"], [5, 3, 3, 3, 2, 1])[0]
            k = 1 if op == "NOT" else (2 if op == "XOR" else rng.choice([2, 2, 3, 4]))
            # prefer the previous layer so the depth is really ~ layers
            ins = rng.sample(lay[-1], 1) + rng.sample(pool, min(k - 1, len(pool)))
            ins = list(dict.fromkeys(ins))
            if len(ins) < k and op != "NOT":
                ins = (ins + rng.sample(pool, 2))[:max(2, k)]
                ins = list(dict.fromkeys(ins))
            if op != "NOT" and len(ins) < 2:
                op = "NOT"
            o = b.g(op, *(ins[:1] if op == "NOT" else ins))
            read.update(ins)
            cur.append(o)
        lay.append(cur)
    gates = [ln.split(" = ")[0] for ln in b.lines]
    for o in gates:
        if o not in read:
            b.out(o)
    for o in rng.sample(gates, max(1, len(gates) // 25)):
        b.out(o)
    return b


def catalogue() -> Dict[str, B]:
    """name -> circuit. The fixed Stage 6 list (seeded, deterministic)."""
    cs = [rca(8), rca(16), rca(32), mult(4), mult(6), mult(8), cmp(8), cmp(16), cmp(24),
          mux(3), mux(4), mux(5), parity(16, 6, 1), parity(32, 10, 2), parity(48, 12, 3),
          alu(4), alu(8), alu(12), prio(8), prio(16), prio(32),
          rand_logic(16, 10, 12, 11), rand_logic(24, 20, 16, 12), rand_logic(32, 40, 16, 13),
          rand_logic(32, 60, 12, 14), rand_logic(48, 30, 30, 15),
          # validation-only circuits (never trained on): one per family kind
          rca(12), mult(5), cmp(12), alu(6), prio(12), rand_logic(24, 30, 14, 21)]
    out = {}
    for c in cs:
        out["syn_" + c.name] = c
    return out


# never trained on: a transfer-validation pool that is not the test set
VALIDATION = ("syn_rca12", "syn_mult5", "syn_cmp12", "syn_alu6", "syn_prio12",
              "syn_rand24_30x14_s21")


def write_all(directory: Path) -> List[str]:
    directory.mkdir(parents=True, exist_ok=True)
    names = []
    for name, c in catalogue().items():
        (directory / f"{name}.bench").write_text(c.text(), newline="\n")
        names.append(name)
    return names
