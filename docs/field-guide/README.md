# Gate 1 to Gate 1 Billion

A field guide to how chips are tested today, built up from one NAND gate to a
billion-gate SoC, ending in the MARL-HGAT plan and the decisions still open.
Published as a private claude.ai artifact; this folder is its source.

Open `gate-1-to-gate-1-billion.html` in a browser, or rebuild it:

```bash
python docs/field-guide/build.py
```

| File | What it is |
|---|---|
| `page_head.html` | title, CSS tokens (light and dark), MathJax config |
| `body1.html` | hero, why test, rungs 10^0 to 10^4 (gate, c17, ATPG lab, scan) |
| `body2.html` | rungs 10^6 to 10^9, test floor, gaps, MARL-HGAT, open decisions, sources |
| `engine.js` | the real ATPG engine: .bench parser, 32-pattern bit-parallel fault simulator, SCOAP, PODEM |
| `w_core.js` | wafer and yield, defect level, NAND table, c17 explorer |
| `w_lab.js` | the live ATPG lab (random patterns, then PODEM) |
| `w_dft.js` | scan chain, test time, care bits and fill, March C- MBIST, Amdahl |
| `rail.js` | the sticky gate ruler |
| `test_engine.js` | Node checks for the engine |

The engine is checked against the prototype's independent evaluator:

```bash
node docs/field-guide/test_engine.js prototype/circuits/iscas85 oracle.json
# then compare oracle.json with src.bench.eval_bench_words (see the session notes)
```

All 11 ISCAS-85 circuits: zero PO mismatches against `src/bench.py`, zero
disagreements between the bit-parallel and scalar simulators on 9,600 sampled
fault and pattern pairs per circuit, every PODEM vector re-verified, and no
fault PODEM calls untestable is ever hit by extra random patterns.

Measured with this engine (32,768 random patterns, seed 1): raising PODEM's
backtrack limit from 10 to 1,000 finds no new tests on c2670 or c7552. The
aborted faults survive 262,144 more random patterns, so the hard residue on
ISCAS-85 is a proof problem.
