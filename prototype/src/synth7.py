"""Stage 7: the transfer-validation suite (V7) and the structural-expansion training
circuits (X7). Both are written as .bench files and go through exactly the Stage 2
path, like every generated circuit before them.

Fixed before any Stage 7 number existed. Three disjoint pools, never mixed:

  training      Stage 6's 26 generated circuits (src/synth_circuits.py) + the six
                ISCAS training circuits                          (every CA run)
  X7 (train)    24 circuits from EIGHT NEW structural families, used only by the
                Experiment C "expanded" runs:
                  cla      carry-lookahead adder, 4-bit groups      wide AND/OR, fan-in 5
                  ksa      Kogge-Stone prefix adder                 log-depth, high fan-out
                  wal      Wallace-tree multiplier                  3:2 compressor tree
                  barrel   logarithmic rotate                       regular mux stages
                  pop      population count (compressor tree)       XOR-heavy, reconvergent
                  ham      Hamming SEC decoder                      syndrome + decode + fix
                  sort     bitonic sorting network                  AND/OR compare-exchange
                  randg    random DAG, global (non-local) reconvergence
  V7 (validation)  31 circuits, never trained on by any model:
                the eight Stage 6 families at sizes no model was trained on (smaller,
                in between and larger: up to 129 primary inputs and depth past every
                training circuit), plus eight "composition variants": the same
                function and size as one V7 member, written with an uncommon gate
                mix (NAND-only / NOR-only forms, an XOR-heavy and a long-range random
                circuit). Each is also rebuilt in the aig and gates flows.

No held-out ISCAS netlist is used anywhere. Family overlap with held-out functions is
the same as Stage 6's (c6288 is a multiplier, c2670 / c3540 / c5315 / c7552 contain
adders, ALUs and comparators) and is stated in the report.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from .synth_circuits import B, _fa, alu, catalogue, cmp, mult, mux, parity, prio, rca, rand_logic

# --------------------------------------------------------------------------
# composition rewrites (same function, uncommon gate mix)
# --------------------------------------------------------------------------


def _parse(line: str) -> Tuple[str, str, List[str]]:
    o, rhs = line.split(" = ")
    op, args = rhs.split("(", 1)
    return o, op, [a.strip() for a in args.rstrip(")").split(",")]


def nandify(src: B, name: str) -> B:
    """Every AND / OR / NOR / XOR / XNOR written with NAND gates (inverters kept)."""
    b = B(name)
    b.ins, b.outs = list(src.ins), list(src.outs)
    k = [0]

    def fresh(o):
        k[0] += 1
        return f"{o}_q{k[0]}"

    def g(op, args, out):
        b.lines.append(f"{out} = {op}({', '.join(args)})")
        return out

    def xor2(x, y, out):
        m = g("NAND", [x, y], fresh(out))
        return g("NAND", [g("NAND", [x, m], fresh(out)), g("NAND", [y, m], fresh(out))], out)

    for line in src.lines:
        o, op, args = _parse(line)
        if op in ("NOT", "BUFF", "NAND"):
            g(op, args, o)
        elif op == "AND":
            g("NOT", [g("NAND", args, fresh(o))], o)
        elif op in ("OR", "NOR"):
            inv = [g("NOT", [a], fresh(o)) for a in args]
            if op == "OR":
                g("NAND", inv, o)
            else:
                g("NOT", [g("NAND", inv, fresh(o))], o)
        elif op in ("XOR", "XNOR"):
            acc = args[0]
            for i, a in enumerate(args[1:]):
                last = i == len(args) - 2
                acc = xor2(acc, a, o if last and op == "XOR" else fresh(o))
            if op == "XNOR":
                g("NOT", [acc], o)
        else:
            raise ValueError(op)
    return b


def norify(src: B, name: str) -> B:
    """Every AND / NAND / OR / XOR / XNOR written with NOR gates (inverters kept)."""
    b = B(name)
    b.ins, b.outs = list(src.ins), list(src.outs)
    k = [0]

    def fresh(o):
        k[0] += 1
        return f"{o}_q{k[0]}"

    def g(op, args, out):
        b.lines.append(f"{out} = {op}({', '.join(args)})")
        return out

    def xnor2(x, y, out):
        m = g("NOR", [x, y], fresh(out))
        return g("NOR", [g("NOR", [x, m], fresh(out)), g("NOR", [y, m], fresh(out))], out)

    for line in src.lines:
        o, op, args = _parse(line)
        if op in ("NOT", "BUFF", "NOR"):
            g(op, args, o)
        elif op == "OR":
            g("NOT", [g("NOR", args, fresh(o))], o)
        elif op in ("AND", "NAND"):
            inv = [g("NOT", [a], fresh(o)) for a in args]
            if op == "AND":
                g("NOR", inv, o)
            else:
                g("NOT", [g("NOR", inv, fresh(o))], o)
        elif op in ("XOR", "XNOR"):
            acc = args[0]
            for i, a in enumerate(args[1:]):
                last = i == len(args) - 2
                acc = g("NOT", [xnor2(acc, a, fresh(o))], o if last and op == "XOR" else fresh(o))
            if op == "XNOR":
                g("NOT", [acc], o)
        else:
            raise ValueError(op)
    return b


def rand_mix(n_in: int, layers: int, width: int, seed: int, ops: Sequence[str],
             weights: Sequence[int], window: int = 3, name: str = "") -> B:
    """Stage 6's layered random logic with a chosen gate mix and reach."""
    rng = random.Random(seed)
    b = B(name or f"randmix{n_in}_{layers}x{width}_s{seed}")
    lay = [[b.inp(f"i{i}") for i in range(n_in)]]
    read = set()
    for _ in range(layers):
        pool = [x for L in lay[-window:] for x in L]
        cur = []
        for _ in range(width):
            op = rng.choices(list(ops), list(weights))[0]
            k = 1 if op == "NOT" else (2 if op in ("XOR", "XNOR") else rng.choice([2, 2, 3, 4]))
            ins = rng.sample(lay[-1], 1) + rng.sample(pool, min(k - 1, len(pool)))
            ins = list(dict.fromkeys(ins))
            if len(ins) < k and op != "NOT":
                ins = list(dict.fromkeys(ins + rng.sample(pool, 2)))[:max(2, k)]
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


# --------------------------------------------------------------------------
# X7: new structural families (training expansion only)
# --------------------------------------------------------------------------


def cla(n: int) -> B:
    b = B(f"cla{n}")
    a = [b.inp(f"a{i}") for i in range(n)]
    y = [b.inp(f"b{i}") for i in range(n)]
    c = b.inp("cin")
    for base in range(0, n, 4):
        idx = list(range(base, min(n, base + 4)))
        gg = [b.g("AND", a[i], y[i]) for i in idx]
        pp = [b.g("XOR", a[i], y[i]) for i in idx]
        carries = [c]
        for j in range(len(idx)):              # c_{j+1} = g_j + p_j g_{j-1} + ... + p_j..p_0 c
            terms = [gg[j]]
            for m in range(j - 1, -2, -1):
                lits = pp[m + 1:j + 1] + ([gg[m]] if m >= 0 else [c])
                terms.append(b.g("AND", *lits))
            carries.append(b.g("OR", *terms))
        for j in range(len(idx)):
            b.out(b.g("XOR", pp[j], carries[j]))
        c = carries[-1]
    b.out(c)
    return b


def ksa(n: int) -> B:
    b = B(f"ksa{n}")
    a = [b.inp(f"a{i}") for i in range(n)]
    y = [b.inp(f"b{i}") for i in range(n)]
    cin = b.inp("cin")
    g = [b.g("AND", a[i], y[i]) for i in range(n)]
    p = [b.g("XOR", a[i], y[i]) for i in range(n)]
    G = list(g)
    P = list(p)
    G[0] = b.g("OR", g[0], b.g("AND", p[0], cin))
    d = 1
    while d < n:
        G2, P2 = list(G), list(P)
        for i in range(d, n):
            G2[i] = b.g("OR", G[i], b.g("AND", P[i], G[i - d]))
            if i - d >= d:                       # P is only needed while i - d can still move
                P2[i] = b.g("AND", P[i], P[i - d])
        G, P, d = G2, P2, 2 * d
    b.out(b.g("XOR", p[0], cin))
    for i in range(1, n):
        b.out(b.g("XOR", p[i], G[i - 1]))
    b.out(G[n - 1])
    return b


def _ha(b: B, x: str, y: str):
    return b.g("XOR", x, y), b.g("AND", x, y)


def _compress(b: B, cols: Dict[int, List[str]]) -> Dict[int, List[str]]:
    """Wallace reduction: rounds of 3:2 / 2:2 counters until every column has <= 2 bits."""
    while any(len(v) > 2 for v in cols.values()):
        nxt: Dict[int, List[str]] = {}
        for w in sorted(cols):
            bits = cols[w]
            i = 0
            while len(bits) - i >= 3:
                s, c = _fa(b, bits[i], bits[i + 1], bits[i + 2])
                nxt.setdefault(w, []).append(s)
                nxt.setdefault(w + 1, []).append(c)
                i += 3
            if len(bits) - i == 2 and len(bits) > 2:
                s, c = _ha(b, bits[i], bits[i + 1])
                nxt.setdefault(w, []).append(s)
                nxt.setdefault(w + 1, []).append(c)
                i += 2
            nxt.setdefault(w, []).extend(bits[i:])
        cols = nxt
    return cols


def _final_ripple(b: B, cols: Dict[int, List[str]]) -> None:
    c = None
    for w in range(max(cols) + 1):
        bits = cols.get(w, []) + ([c] if c else [])
        if not bits:
            continue
        if len(bits) == 1:
            b.out(bits[0])
            c = None
        elif len(bits) == 2:
            s, c = _ha(b, *bits)
            b.out(s)
        else:
            s, c = _fa(b, *bits)
            b.out(s)
    if c:
        b.out(c)


def wal(n: int) -> B:
    b = B(f"wal{n}")
    a = [b.inp(f"a{i}") for i in range(n)]
    y = [b.inp(f"b{i}") for i in range(n)]
    cols: Dict[int, List[str]] = {}
    for i in range(n):
        for j in range(n):
            cols.setdefault(i + j, []).append(b.g("AND", a[i], y[j]))
    _final_ripple(b, _compress(b, cols))
    return b


def barrel(n: int) -> B:
    b = B(f"barrel{n}")
    x = [b.inp(f"x{i}") for i in range(n)]
    k = (n - 1).bit_length()
    s = [b.inp(f"s{j}") for j in range(k)]
    for j in range(k):
        ns = b.g("NOT", s[j])
        x = [b.g("OR", b.g("AND", ns, x[i]), b.g("AND", s[j], x[(i - (1 << j)) % n]))
             for i in range(n)]
    for v in x:
        b.out(v)
    return b


def pop(n: int) -> B:
    b = B(f"pop{n}")
    x = [b.inp(f"x{i}") for i in range(n)]
    _final_ripple(b, _compress(b, {0: x}))
    return b


def ham(k: int) -> B:
    r = 1
    while (1 << r) < k + r + 1:
        r += 1
    n = k + r
    b = B(f"ham{k}")
    y = {i: b.inp(f"y{i}") for i in range(1, n + 1)}
    syn = []
    for j in range(r):
        mem = [y[i] for i in range(1, n + 1) if (i >> j) & 1]
        while len(mem) > 1:
            mem = [b.g("XOR", *mem[t:t + 2]) if t + 1 < len(mem) else mem[t]
                   for t in range(0, len(mem), 2)]
        syn.append(mem[0])
    nsyn = [b.g("NOT", s) for s in syn]
    for i in range(1, n + 1):
        if i & (i - 1) == 0:                    # parity position
            continue
        e = b.g("AND", *[syn[j] if (i >> j) & 1 else nsyn[j] for j in range(r)])
        b.out(b.g("XOR", y[i], e))
    b.out(b.g("OR", *syn))
    return b


def sort(n: int) -> B:
    b = B(f"sort{n}")
    x = [b.inp(f"x{i}") for i in range(n)]
    k = 2
    while k <= n:
        j = k // 2
        while j >= 1:
            for i in range(n):
                m = i ^ j
                if m > i:
                    lo, hi = b.g("AND", x[i], x[m]), b.g("OR", x[i], x[m])
                    x[i], x[m] = (lo, hi) if (i & k) == 0 else (hi, lo)
            j //= 2
        k *= 2
    for v in x:
        b.out(v)
    return b


def randg(n_in: int, n_gates: int, seed: int) -> B:
    """Random DAG: the first input of a gate comes from the newest fifth of the nets
    (so depth grows), the others from ANY earlier net (global reconvergence)."""
    rng = random.Random(seed)
    b = B(f"randg{n_in}_{n_gates}_s{seed}")
    nets = [b.inp(f"i{i}") for i in range(n_in)]
    read = set()
    for _ in range(n_gates):
        op = rng.choices(["NAND", "NOR", "AND", "OR", "XOR", "XNOR", "NOT"], [4, 3, 3, 3, 2, 1, 1])[0]
        k = 1 if op == "NOT" else (2 if op in ("XOR", "XNOR") else rng.choice([2, 2, 3, 4, 5]))
        recent = nets[-max(4, len(nets) // 5):]
        ins = list(dict.fromkeys([rng.choice(recent)] + rng.sample(nets, min(k - 1, len(nets)))))
        if op != "NOT" and len(ins) < 2:
            ins = list(dict.fromkeys(ins + rng.sample(nets, 2)))[:2]
        o = b.g(op, *(ins[:1] if op == "NOT" else ins))
        read.update(ins)
        nets.append(o)
    gates = [ln.split(" = ")[0] for ln in b.lines]
    for o in gates:
        if o not in read:
            b.out(o)
    for o in rng.sample(gates, max(1, len(gates) // 25)):
        b.out(o)
    return b


# --------------------------------------------------------------------------
# the fixed lists
# --------------------------------------------------------------------------

# family of every V7 circuit (composition variants count for their function's family)
V7_FAMILY: Dict[str, str] = {}
X7_FAMILY: Dict[str, str] = {}


def v7_catalogue() -> Dict[str, B]:
    fam = [("rca", [rca(20), rca(48), rca(64)]),
           ("mult", [mult(7), mult(10), mult(12)]),
           ("cmp", [cmp(20), cmp(32), cmp(48)]),
           ("mux", [mux(2), mux(6)]),
           ("parity", [parity(24, 8, 4), parity(64, 16, 5), parity(96, 24, 6)]),
           ("alu", [alu(5), alu(16), alu(24)]),
           ("prio", [prio(20), prio(48), prio(64)]),
           ("rand", [rand_logic(20, 15, 10, 31), rand_logic(40, 40, 20, 32),
                     rand_logic(64, 40, 24, 33)])]
    variants = [("rca", nandify(rca(20), "rca20_nand")), ("cmp", norify(cmp(20), "cmp20_nor")),
                ("alu", nandify(alu(5), "alu5_nand")), ("mult", nandify(mult(7), "mult7_nand")),
                ("prio", norify(prio(20), "prio20_nor")), ("mux", nandify(mux(6), "mux6_nand")),
                ("rand", rand_mix(40, 30, 16, 35, ["XOR", "XNOR", "NAND", "NOR", "AND", "OR", "NOT"],
                                  [4, 3, 2, 1, 1, 1, 1], name="randx40_30x16_s35")),
                ("rand", rand_mix(32, 30, 16, 36, ["NAND", "NOR", "AND", "OR", "XOR", "NOT"],
                                  [5, 3, 3, 3, 2, 1], window=8, name="randw32_30x16_s36"))]
    out = {}
    for f, cs in fam:
        for c in cs:
            out["v7_" + c.name] = c
            V7_FAMILY["v7_" + c.name] = f
    for f, c in variants:
        out["v7_" + c.name] = c
        V7_FAMILY["v7_" + c.name] = f
    return out


V7_VARIANTS = {"v7_rca20_nand": "v7_rca20", "v7_cmp20_nor": "v7_cmp20", "v7_alu5_nand": "v7_alu5",
               "v7_mult7_nand": "v7_mult7", "v7_prio20_nor": "v7_prio20", "v7_mux6_nand": "v7_mux6"}


def x7_catalogue() -> Dict[str, B]:
    fam = [("cla", [cla(8), cla(24), cla(48)]), ("ksa", [ksa(8), ksa(16), ksa(64)]),
           ("wal", [wal(3), wal(9), wal(11)]), ("barrel", [barrel(8), barrel(16), barrel(64)]),
           ("pop", [pop(7), pop(15), pop(48)]), ("ham", [ham(8), ham(16), ham(57)]),
           ("sort", [sort(8), sort(16), sort(32)]),
           ("randg", [randg(24, 250, 41), randg(40, 500, 42), randg(96, 1000, 43)])]
    out = {}
    for f, cs in fam:
        for c in cs:
            out["x7_" + c.name] = c
            X7_FAMILY["x7_" + c.name] = f
    return out


v7_catalogue()
x7_catalogue()


def write(cat: Dict[str, B], directory: Path) -> List[str]:
    directory.mkdir(parents=True, exist_ok=True)
    for name, c in cat.items():
        (directory / f"{name}.bench").write_text(c.text(), newline="\n")
    return list(cat)


def structural_key(c: B) -> Tuple:
    """Name-free fingerprint (counts of gate ops by fan-in, PIs, POs) for duplicate checks."""
    from collections import Counter
    ops = Counter()
    for ln in c.lines:
        _, op, args = _parse(ln)
        ops[(op, len(args))] += 1
    return (len(c.ins), len(c.outs), tuple(sorted(ops.items())))


def disjointness() -> Dict[str, int]:
    """Pools must not share a circuit: by name AND by structural fingerprint."""
    tr = catalogue()
    v7, x7 = v7_catalogue(), x7_catalogue()
    keys = {p: {structural_key(c) for c in cat.values()} for p, cat in
            (("stage6", tr), ("v7", v7), ("x7", x7))}
    names = {p: {n.split("_", 1)[1] for n in cat} for p, cat in (("stage6", tr), ("v7", v7), ("x7", x7))}
    return {f"{a}&{b}": len(keys[a] & keys[b]) + len(names[a] & names[b])
            for a, b in (("stage6", "v7"), ("stage6", "x7"), ("v7", "x7"))}
