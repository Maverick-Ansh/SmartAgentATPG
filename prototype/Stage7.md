# Stage 7: Transfer-focused validation, gate coverage, structural diversity

```
(circuit, fault) -> topological encoder -> PI head -> one vector                     CA, unchanged
V7     31 generated circuits never trained on, x techmap / aig / gates                 the new validation suite
A      CA at 2,500 steps, at 5,000 (Stage 6), at 10,000 (Stage 6.5)                    selected on V7 only
B      the same faults in native (NAND/NOR cells) and gates-dec netlists; vocab / gatesmix training
C      + 24 circuits from 8 new structural families (X7) against longer training
D      do validation numbers predict held-out numbers, across 62 + 28 checkpoints
judged by exact single-fault simulation, per fault, every number                       ALWAYS
```

Stage 6.5 left two problems: no validation signal tracked held-out transfer (the
2,500-step snapshot of CA's 10,000-step runs had the best held-out score and the
protocol could not see it), and CA lost 13.2 points on a multi-gate synthesis flow full of
NAND / NOR cells it had never seen. Stage 7 builds a transfer-focused validation suite,
tests the NAND / NOR explanation with exact representation pairs and with training,
compares structural diversity against longer training, and measures whether validation
predicts transfer, on checkpoints from every stage. No PPO and no adversary.

Every generated table is in `results/stage7/tables.md` (from `scripts/stage7_report.py`,
which reads only result files). The protocol and its timestamps are in
`results/stage7/protocol.md`.

## 0. The answers

"Held-out" is the 2,459 sampled faults of c2670, c3540, c5315, c7552 and c6288 pooled
(the macro mean is within 0.2 points everywhere). "Familiar" is the 984 unseen faults of
the six ISCAS training circuits. Three seeds unless marked. Paired tests are per fault:
a 95% bootstrap interval of the seed-averaged difference and an exact McNemar test.
Every test number was computed after the selection it depends on was frozen.

1. **Does the new validation suite predict held-out transfer better?** Across model
   families, yes, by a wide margin. Over 90 checkpoints from every stage, the primary
   metric (V7 techmap) correlates with held-out detection at **rho = +0.73**, the old
   familiar validation set at **+0.09** (difference +0.64, CI +0.34 to +0.97). Within
   one architecture, no. Among CA-type checkpoints no validation metric reliably tracks
   held-out detection: on the 28 Stage 7-trained checkpoints, scored blind, rho is -0.20
   for M, +0.16 for all V7 flows and +0.10 for the old set, all with intervals spanning
   zero. The cross-flow part of V7 looked predictive on the earlier checkpoints (+0.82),
   so that was registered as a hypothesis before the blind scoring. It was not
   confirmed. The suite is a much safer selector than the old one but does not solve
   choosing among CA checkpoints.
2. **Does explicit NAND / NOR training coverage improve cross-flow performance?** Yes.
   First, the cause. CA's NAND / NOR / XNOR parameters are bit for bit at their initial
   values (never trained). Splitting those cells in the multi-gate netlists, and changing
   nothing else, raises CA from **25.4 to 43.6%** on the same held-out faults (+18.1, CI
   +16.5 to +19.7). So the Stage 6.5 drop is the cell vocabulary, not the restructuring.
   Then the fix. Showing a quarter of the generated training examples in a NAND / NOR
   netlist (same faults, same count) raises gates-flow held-out detection by **+8.3**
   (CI +7.0 to +9.6), with techmap held-out +1.9 and familiar unchanged. Training on
   gates-flow netlists (one seed) raises it by +25.6 and removes the gap entirely.
3. **Does structural diversity beat longer training at comparable compute?** It matches
   it, at half the steps. At the same 5,000 steps (compute within about 10%), adding 24
   circuits from eight new families raises held-out detection **37.9 -> 41.3% (+3.3, CI
   +2.0 to +4.6)**, exactly what doubling CA's steps gives (41.4%, difference -0.1, n.s.).
   It costs 4.6 familiar points. And with the extra families held-out detection keeps
   rising to the end of training, while on CA's circuits it peaks early.
4. **Which CA checkpoint is best according to validation?** Among Stage 6.5's three,
   CA10k@2500 (M 75.2 against 75.1 for CA10k and 74.1 for CA). Over all 21 eligible
   configurations, CA10k's **raw weights at step 2,500** (M 75.4). On test it is the best
   held-out model of the project: **44.0 ± 2.0%**, +2.6 over CA10k (CI +1.5 to +3.7), +6.0
   over Stage 6's CA, at 54.3% familiar. But validation picked it by 0.1 to 0.3 points of
   M over four close rivals.
5. **Is the selected checkpoint robust across seeds?** On test, yes: 42.0, 43.8 and 46.1%,
   ahead of CA10k in every seed (+3.0, +3.1, +1.5) and on four of five circuits. The
   choice itself is not robust: V7's bootstrap gives the phase-1 winner 70% of resamples,
   and per seed the winner differs (seed 0 preferred CA10k).
6. **What remains difficult on c7552 and c6288?** Different things. On c7552 (207 PIs,
   against at most 65 in training) the model misses faults far from the outputs: 48%
   detected within the median number of hops of a primary output, 10% beyond it, and two
   thirds of the failures excite the fault and then lose it on the way out. On c6288 (a
   16x16 multiplier, depth 240, deeper than any training or validation netlist) **72% of
   failures never excite the fault at all**. Neither is a NAND / NOR effect.
7. **Is there now a reliable basis for considering PPO or adversarial training?** Not
   for PPO. The selection signal still cannot rank checkpoints of one architecture, so
   PPO's gains could not be selected reliably, and every lever that moved transfer in
   Stages 6 to 7 was data, not optimization. For an adversarial circuit generator the
   direction is now supported (more structural families +3.3, cell-vocabulary coverage
   +8.3 to +25.6 cross-flow), but its gains could not be selected either. Two cheaper
   steps come first: multi-flow / multi-library training with three seeds (gatesmix's
   one seed is the largest cross-flow effect measured), and a validation tier of real
   benchmark circuits (for example ITC'99 or EPFL combinational netlists), checked
   against held-out transfer the way section 7 does, before anything is trained against
   it.

## 1. Baselines reproduced and the test suite

`scripts/stage7_repro.py` re-runs Stage 6.5's reproduction on a fresh Kaggle box
(Yosys 0.69+274, torch 2.10.0+cu128, PyG 2.8.1, Python 3.12.13, Tesla T4) and also
re-scores every Stage 6.5 learning-curve checkpoint. Results go to
`results/stage7/repro.json` and `repro_curve.json`. No checkpoint was written by Stage 7
except its own, in `build/stage7/ckpt/` (copied to `results/stage7/ckpt/`).

* F, C and CA (Stage 6, three seeds each): 0 per-fault detection mismatches against
  Stage 6's stored bits for all nine models, on every set. The recomputed means equal
  the reported ones: F 27.2 / 60.9, C 30.3 / 68.8, CA 37.9 / 62.8 / hard 7.0.
* CA trained 10,000 steps (Stage 6.5): the 2,500 / 5,000 / 7,500-step snapshots (best
  and raw weights) and the final model, three seeds: 0 mismatches.
* CA seed 0 changed one output bit between two GPU loads, the nondeterminism Stage 6.5
  measured (at most one fault in 6,300).
* 70 checkpoints are hashed in the manifest (md5, seed, steps, run tag, encoder, head,
  best step, training flow).
* Isolation: train / validation / test fault keys and wire sites are pairwise disjoint;
  no held-out circuit, Stage 6 validation circuit or V7 circuit is in any training set,
  for every Stage 7 training condition (asserted in `tests/test_stage7.py`).

**The two changes made after Stage 6.5's last full test run** (the report layout and
`stage45_train.py --eval-only`) were tested first: the full suite on the box gave
**1,039 passed, 2 failed** (27 minutes), the two being the known
`test_depth_matches_the_iscas85_sweep[c432-nand-41]` and `[c432-gates-27]`. A new test
reproduces a run's final evaluation through `--eval-only` bit for bit.

**The Yosys depth failures, narrowed to one nightly.** `scripts/stage7_yosys_bisect.py`
binary-searched the dated OSS CAD Suite releases between the last known passing build
(2026-08-22) and the first known failing one (2026-10-08):

| nightly | Yosys | c432 nand depth (expected 41) | c432 gates depth (expected 27) | depth tests |
|---|---|---|---|---|
| 2026-08-22 | 0.68+120 | 41 | 27 | pass |
| 2026-09-14 | 0.69+24 | 41 | 27 | pass |
| 2026-09-15 | 0.69+59 | 45 | 28 | fail |
| 2026-09-17 | 0.69+71 | 45 | 28 | fail |
| 2026-09-20 | 0.69+75 | 45 | 28 | fail |
| 2026-09-26 | 0.69+154 | 45 | 28 | fail |
| 2026-10-08 | 0.69+260 | 45 | 28 | fail |

The change entered between 0.69+24 and 0.69+59. The ABC script Yosys runs (the
`ABC: + ...` command lines in its log) is identical in every build, and the NAND netlist
keeps the same 229 cells while its depth grows from 41 to 45. So the change is inside
ABC's mapping, not in this repository's flow. The techmap flow that every model uses is
unaffected (depth 51 in all builds). The expected values were not changed.

## 2. Coverage: what the training netlists contain, and what CA never learned

`scripts/stage7_coverage.py` measures every pool and representation from structure
alone (no model output): gates, wires, PIs, POs, depth, gate types, fan-in and fan-out,
faults by type, and fault-cone size and depth over 200 sampled faults. All of it is in
`results/stage7/coverage.json` and `coverage.md`. The representation gap against CA's
32 training netlists (six ISCAS + 26 generated, techmap):

| pool | gates | gates of a type training never has | edges whose (reader, driver) type pair training never has | max PIs | max depth |
|---|---|---|---|---|---|
| CA training (techmap) | 10,508 | 0% | 0% | 65 | 152 |
| held-out techmap | 12,582 | 0% | 0.7% | 233 | 240 |
| held-out aig | 12,674 | 0% | 0.7% | 233 | 175 |
| **held-out gates** | 5,112 | **61.1%** (NAND 2,594, NOR 153, XNOR 376) | **78.8%** | 233 | 74 |
| held-out native (techmap with NAND/NOR cells) | 9,077 | 38.6% (NAND 1,310, NOR 2,195) | 48.4% | 233 | 121 |
| held-out gates-dec (gates with NAND split) | 8,235 | 0% | 1.3% | 233 | 130 |
| V7 techmap / aig | 13,851 / 28,730 | 0% / 0% | 0% / 0% | 129 | 130 / 261 |
| V7 gates | 7,628 | 52.8% | 62.5% | 129 | 130 |
| re-synthesized training circuits, gates | 986 | 62.2% | 77.9% | 60 | 28 |

So the gates netlists are not just "different structure": most of their gates are of a
type CA has never seen. Training never shows a NAND, NOR or XNOR cell, because the
techmap flow writes NAND as AND plus NOT.

**CA never trained its NAND / NOR parameters, exactly.** The coverage script rebuilds
each CA model with its seed (the exact initial weights, the same code path) and
compares. A node type enters the topological encoder in two places: its one-hot column
of the input projection and its rows of the type-pair embedding phi in both sweeps. For
all six CA checkpoints (5,000 and 10,000 steps, three seeds) the NAND, NOR and XNOR
columns and every phi row involving them are **bit for bit at their initial values**
(largest change 0), while the AND and OR columns moved by 0.13 to 0.41. A NAND node of a
gates netlist therefore enters CA as an untrained random vector, and its attention
weights over its drivers come from untrained random embeddings. The level schedule of
the encoder is type-agnostic and handles these netlists correctly. The type is the only
thing that is wrong.

Training examples by the gate type of the fault site: CA's data has 0 examples on a
NAND / NOR / XNOR site. The Experiment B "vocab" data (section 5) has 87 NAND, 76 NOR
and 130 XNOR sites, and 18.9% of the gates in its native netlists are of those types, so
their parameters do receive gradient.

Graph depth changes with the representation (longest DRIVE path, held-out circuits):

| circuit | techmap | native | gates | gates-dec | aig |
|---|---|---|---|---|---|
| c2670 | 28 | 26 | 22 | 38 | 38 |
| c3540 | 60 | 51 | 29 | 47 | 53 |
| c5315 | 63 | 51 | 26 | 46 | 47 |
| c7552 | 52 | 41 | 36 | 57 | 60 |
| c6288 | 240 | 121 | 74 | 130 | 175 |

## 3. The transfer-validation suite (V7) and the split

`src/synth7.py` defines three generated pools that share no circuit (by name and by a
gate-count fingerprint, asserted at build time and in the tests):

* **Stage 6 training** (26 circuits) and Stage 6's six validation circuits: unchanged.
* **V7, validation only, 31 circuits.** The eight Stage 6 families at sizes no model was
  trained on: rca 20 / 48 / 64, mult 7 / 10 / 12, cmp 20 / 32 / 48, mux 2 / 6, parity
  24 / 64 / 96 inputs, alu 5 / 16 / 24, prio 20 / 48 / 64, and three new random-logic
  seeds. Plus eight composition variants: rca20, alu5, mult7 and mux6 written in NAND
  form, cmp20 and prio20 in NOR form, an XOR/XNOR-heavy random circuit and a random
  circuit with long-range reconvergence. Up to 129 PIs and depth 130 (techmap), so six
  V7 circuits are wider or deeper than every training circuit.
* **X7, Experiment C training only, 24 circuits** from eight structural families that
  are in no other pool: carry-lookahead and Kogge-Stone adders, Wallace-tree
  multipliers, barrel shifters, population counters, Hamming SEC decoders, bitonic
  sorting networks and random DAGs with global reconvergence. Generator correctness is
  tested exactly (sums, products, popcounts, sorted outputs, rotations, single-error
  correction).

Each V7 circuit is built in techmap, aig and gates. Every netlist is checked against its
.bench file on 4,096 random patterns at every output (0 mismatches). PODEM (backtrack
limit 200) labels 200 sampled faults per netlist: 17,406 detected faults over 93 sets
(529 proved redundant, 269 aborted, both excluded). The selection pool also holds the
six ISCAS training circuits re-synthesized in aig and gates (200 of each flow's own
faults, 2,082 faults), Stage 4's 973 familiar validation faults and Stage 6's six
generated validation circuits.

The final test sets are never in the selection pool: the 984 familiar test faults and
the 2,459 sampled faults of the five held-out ISCAS circuits, plus their cross-flow and
cross-representation versions. `scripts/stage7_eval.py --mode test` refuses to run
until `results/stage7/selection.json` exists, Stage 7-trained checkpoints wait for
`selection_final.json`, and the Stage 7 trainer scores no test set at all (its final
evaluation covers validation and a training sample only, tested).

**The protocol was fixed before any number** (`results/stage7/protocol.md`, commit
bd2505f; the selection code, commit cf781a9). Primary metric **M = V7 techmap,
family-balanced macro detection**: per-circuit detection averaged within each family,
then over the eight families, on the techmap netlists because the final test is techmap.
The other V7 parts (aig, gates, all flows, large circuits), the re-synthesized training
circuits, the old familiar validation set and the old generated validation circuits are
secondary: reported and analysed in Experiment D, never used to select.

A word on difficulty. V7 is not saturated across architectures (F-family models score
38 to 45% on M, CA-family 72 to 77%), but CA-family checkpoints sit in a narrow band of
M. Its techmap circuits are easier than the held-out ones for CA (about 75% against 38
to 44%).

## 4. Experiment A: the three CA checkpoints, compared fairly

The three checkpoints are the best-on-validation weights at 2,500 steps of the
10,000-step runs (CA10k@2500), Stage 6's CA (5,000 steps) and the final 10,000-step
model (CA10k), three seeds each. They were scored on the selection pool first, the
choice was written to `results/stage7/selection.json` (17:32 UTC), and only then were
any Stage 7 test files produced.

| checkpoint | M = V7 techmap | V7 aig | V7 gates | V7 all | re-synthesized training circuits | old val | held-out (test) | familiar (test) | held-out hard |
|---|---|---|---|---|---|---|---|---|---|
| CA10k@2500 **(selected)** | 75.2 ± 0.8 | 54.0 ± 3.4 | 40.6 ± 2.5 | 56.6 ± 1.5 | 39.2 ± 3.6 | 55.3 ± 2.1 | **43.3 ± 1.1** | 55.3 ± 2.3 | 5.4 ± 1.6 |
| CA5k (Stage 6) | 74.1 ± 1.4 | 50.5 ± 6.4 | 38.9 ± 0.6 | 54.5 ± 2.7 | 37.6 ± 1.9 | 63.4 ± 3.8 | 37.9 ± 1.9 | 62.8 ± 1.4 | 7.0 ± 2.6 |
| CA10k (Stage 6.5) | 75.1 ± 1.0 | 53.8 ± 3.7 | 40.2 ± 0.3 | 56.3 ± 1.0 | 38.8 ± 1.9 | 67.9 ± 1.5 | 41.4 ± 2.9 | 67.8 ± 2.5 | 4.7 ± 3.6 |

| paired (per fault) | V7 techmap (validation) | held-out (test) | familiar (test) | held-out, per seed | held-out circuits ahead |
|---|---|---|---|---|---|
| CA10k@2500 - CA10k | +0.1 [-0.4, +0.6], p 0.6 | **+1.9 [+0.8, +3.0], 896/753, p 5e-4** | -12.5 [-14.7, -10.3] | +3.1, +3.1, -0.4 | 4 of 5 |
| CA10k@2500 - CA5k | +0.8 [+0.3, +1.2], p 0.001 | +5.4 [+4.1, +6.7], p 1e-19 | -7.5 [-9.6, -5.4] | +5.1, +3.7, +7.4 | 5 of 5 |
| CA10k - CA5k | +0.7 [+0.2, +1.1], p 0.005 | +3.5 [+2.2, +4.7], p 7e-9 | +5.0 [+3.3, +6.7] | +2.0, +0.6, +7.8 | 4 of 5 |

The rule chose CA10k@2500, but by 0.1 point of M over CA10k: it won 70.5% of 2,000
bootstrap resamples of the V7 faults (CA10k 29.5%, CA5k 0%), and per seed it was the
choice for seeds 1 and 2, not seed 0. The old familiar validation set would have chosen
CA10k in every seed, and it ranks the 2,500-step snapshot last (55.3 against 67.9).

Is the 2,500-step advantage real? On the held-out circuits it is repeatable in the
sense that matters here: +1.9 points on 2,459 faults paired (p 5e-4), ahead on four of
the five circuits and in two of three seeds by about 3 points. It is not a validation
artefact (the selection could barely see it) and not one lucky test circuit. What it
is, is a trade. The early snapshot is 12.5 points worse on unseen faults of the circuits
it was trained on, so it imitates PODEM less precisely and transfers better.

The Stage 7 runs show that this is a property of the data, not of step counts. Held-out
detection along each 5,000-step run (snapshot best-so-far weights, three seeds unless
marked):

| run | 1,250 | 2,500 | 3,750 | 5,000 (final) | familiar at 1,250 / final |
|---|---|---|---|---|---|
| vocab (CA's circuits) | **41.1** | 40.3 | 39.6 | 39.9 | 47.9 / 63.9 |
| x7 (CA's + X7 circuits) | 38.2 | 40.5 | 41.1 | **41.3** | 43.2 / 58.2 |
| gatesmix (1 seed) | 36.8 | 39.3 | 39.0 | **40.0** | 48.0 / 62.4 |

On CA's own circuits, held-out detection peaks early and then falls while familiar
detection keeps rising (the vocab runs repeat CA10k's curve). With the eight extra
families, held-out detection keeps rising to the end. So the early-checkpoint advantage
is repeatable for CA's data distribution and is a symptom of over-fitting the familiar
netlists; it is not evidence that fewer steps are better in general. A seed spread of
3 to 5 points at a fixed checkpoint (CA10k: 39.0, 40.7, 44.6) is as large as the
differences between points.

## 5. Experiment B: is it the NAND / NOR cells?

Stage 6.5 saw CA lose 13.2 points on the multi-gate (gates) flow and noted that 54% of
those gates are NAND or NOR cells, which no training netlist contains. But the gates
flow also restructures the logic (abc), so the two causes were confounded. Stage 7
separates them with two exact representation pairs (`src/cell_rewrite.py`):

* **native** = the techmap netlist with every AND / OR / XOR whose only reader is a NOT
  merged into one NAND / NOR / XNOR cell. Nothing else changes: same nets, same names,
  same structure, only the cell vocabulary. (On c17 it gives back the published 6-NAND
  netlist and its 34 faults, a test.)
* **gates-dec** = the gates netlist with every NAND / NOR / XNOR split into AND / OR /
  XOR plus NOT. abc's restructured logic, in the vocabulary training has seen.

**The fault correspondence is exact and checked.** Every net of the merged netlist
exists in the split one with the same bit id, and the split netlist has one extra inner
net per rewritten cell, read only by the NOT. A fault maps to the fault on the same net
(branch faults to the cell that reads the net on the rewritten cell's behalf). A fault on
an inner net maps to the stem fault on the NOT's output with the opposite polarity, which
is an equivalent fault, not an approximation. Every mapped pair was checked by its
detection signature on 2,048 random vectors and every netlist pair on 4,096 patterns at
every output: **0 mismatches** over 12,254 ISCAS examples mapped to native, 2,472
held-out examples mapped to gates-dec, 12,124 V7 examples and 7,818 training examples,
with every transferred PODEM target re-simulated under 0- and 1-fill. The same faults
are therefore scored in both representations, the whole sampled set, not only primary
inputs and outputs.

**Conditions** (encoder, PI head, loss, optimizer, 5,000 steps all fixed; 22,673
parameters in every model):

* A: CA, techmap training data (Stage 6's three seeds).
* B (vocab): the same examples, but for each generated training circuit a fixed random
  half of its examples (chosen by circuit name, not by seed) shown in the native
  netlist. Same faults, same targets, same count (15,656), 3,906 examples re-represented.
* gatesmix (one seed, trimmed): half of each generated circuit's techmap examples
  replaced by as many gates-flow examples (vocabulary and restructuring together).
* C (decomposed representation): CA itself evaluated on gates-dec.
* D (equivalent circuits through other flows): the same faults on techmap, native, gates
  and gates-dec, and the PI-stem / PO-line faults mapped across all four.

**What CA does on the same faults in different representations:**

| set (same faults on both sides) | first | second | second - first |
|---|---|---|---|
| held-out, gates -> gates-dec | 25.4 ± 1.7 | **43.6 ± 0.4** | **+18.1 [+16.5, +19.7], 1871/527, p 2e-175** |
| PI/PO faults, gates -> gates-dec | 57.7 ± 2.4 | 74.9 ± 2.1 | +17.2 [+15.7, +18.6], p 7e-170 |
| PI/PO faults, techmap -> gates | 71.0 ± 4.5 | 57.7 ± 2.4 | -13.2 [-14.7, -11.8], p 1e-96 |
| PI/PO faults, techmap -> native | 71.0 ± 4.5 | 67.5 ± 2.3 | -3.5 [-4.4, -2.6], p 2e-14 |
| held-out, techmap -> native | 37.9 ± 1.9 | 32.5 ± 1.5 | -5.5 [-6.7, -4.3], p 6e-24 |
| familiar test faults, techmap -> native | 62.8 ± 1.4 | 22.4 ± 0.8 | -40.4 [-43.2, -37.6], p 9e-259 |
| V7, techmap -> native | 74.1 ± 1.4 | 62.6 ± 1.8 | |
| V7, gates -> gates-dec | 38.9 ± 0.6 | 54.0 ± 1.7 | |

This settles the Stage 6.5 question for CA. **The multi-gate drop is the unseen cells,
not the restructuring.** Splitting the NAND / NOR / XNOR cells of the gates netlists,
and changing nothing else, takes CA from 25.4 to 43.6% on the same held-out faults, and
on the PI/PO faults from 57.7% to 74.9%, which is above CA's own techmap score (71.0%):
abc's restructured logic, written in familiar cells, is no harder for CA than the
techmap netlist. The reverse also holds: putting NAND / NOR cells into CA's own techmap
structure costs 5.5 points held-out and 40.4 points on familiar faults. The familiar
collapse is the clearest sign that CA's familiar score rests on the exact netlists.

By gate type of the fault (held-out gates faults, CA): faults whose site or branch
reader is a NAND / NOR / XNOR cell rise from 17.8% to 40.9% (+23.1, 1,511 faults); the
other faults rise from 37.5% to 47.7% (+10.2, 961 faults), because NAND nodes elsewhere
in the fault's cone corrupt the embeddings the head reads.

**Does NAND / NOR coverage in training fix it?** The same encoder, head, loss, optimizer
and 5,000 steps; only the training examples change.

| vs CA, paired per fault | vocab (3 seeds) | gatesmix (1 seed) |
|---|---|---|
| held-out, gates netlists (own faults) | **+8.3 [+7.0, +9.6]** (25.4 -> 33.7), p 3e-41 | **+25.6 [+23.6, +27.6]** (-> 51.1), p 2e-105 |
| PI/PO-mapped faults, gates netlists | +4.9 [+3.7, +6.2], p 3e-15 | +17.3 [+15.5, +19.0], p 5e-65 |
| held-out, native netlists | +3.0 [+1.5, +4.4], p 2e-6 | +8.4 [+6.6, +10.1], p 9e-20 |
| held-out, gates-dec netlists | +1.6 [+0.4, +2.7], p 0.005 | +0.9 [-0.7, +2.5], p 0.1 |
| held-out, aig netlists (own faults) | +4.5 [+3.3, +5.6], p 4e-14 | +1.8 [+0.1, +3.4], p 2e-4 |
| held-out, **techmap** (the usual test) | +1.9 [+0.6, +3.3], p 0.002 | +2.1 [+0.4, +3.8], p 0.002 |
| familiar, techmap | +1.1 [-0.4, +2.5], n.s. | -0.4 [-2.8, +2.1], n.s. |
| held-out hard faults (p_rand < 1%) | -3.5 [-5.7, -1.5] | (1 seed) |
| V7 gates / V7 techmap | 46.4 / 75.1 (CA 38.9 / 74.1) | 68.7 / 74.9 |

| model | gates -> gates-dec on the same held-out faults | faults on NAND/NOR/XNOR sites: gates / gates-dec |
|---|---|---|
| CA | +18.1 | 17.8 / 40.9 |
| vocab | +11.4 [+10.2, +12.7] | 29.8 / 44.0 |
| gatesmix | **-6.6** [-8.6, -4.6] | 50.7 / 42.5 |

Yes. Showing 3,906 of the 15,656 training examples (a quarter, the same faults) in the
native vocabulary gives the NAND / NOR / XNOR parameters gradient and raises held-out
detection on gates netlists by 8.3 points, without costing anything on techmap or
familiar faults. It closes a little under half of the vocabulary gap (the gates-dec
version of the same faults is still 11.4 points easier for vocab). Training on gates
netlists directly (gatesmix: vocabulary and restructuring) closes all of it in the one
seed that ran: the gates netlist is now easier than its own decomposition. Neither
condition hurts the techmap test; both improve it slightly (about +2). The cost is
training time per step on this box (vocab 1,816 ms, gatesmix 1,422 ms, versus CA's
1,353 ms on Stage 6's box; the difference is box load, the graphs are no larger).

## 6. Experiment C: structural diversity against longer training

Conditions, all CA's recipe, three seeds:

* A: CA's data, 5,000 steps (Stage 6's CA).
* B: CA's data + the 24 X7 circuits (8,242 extra examples, 23,898 in all), 5,000 steps.
* C: CA's data trained longer at B's compute. The pre-registered rule measured B's
  per-step cost on this box as (x7 seed 0 minutes at step 1,000) / (a CA-data timing
  run started in the same wave, minutes at step 1,000) = 30.8 / 33.5 = **0.92**. At or
  below 1.05 the rule makes C = A, so no extra run was made. Across whole runs the X7
  runs averaged 1,830 ms per step against 1,714 to 1,892 for the vocab runs on CA-sized
  data in the same waves, so the X7 data costs at most about 5 to 10% more per step
  here; wall-clock times on a shared four-core box move by that much with load.
* D: B trained longer: dropped to save time (the user asked for the shorter plan).
* For reference: CA's data trained 10,000 steps (Stage 6.5), twice the steps and twice
  the examples drawn.

| condition | steps | examples drawn | training minutes | M = V7 techmap | V7 aig | held-out | familiar | held-out hard |
|---|---|---|---|---|---|---|---|---|
| A: CA data, 5,000 steps | 5,000 | 320,000 | 113 ± 3 (Stage 6 box) | 74.1 ± 1.4 | 50.5 ± 6.4 | 37.9 ± 1.9 | 62.8 ± 1.4 | 7.0 ± 2.6 |
| B: + X7, 5,000 steps | 5,000 | 320,000 | 152 ± 10 (this box, 5-7 jobs) | 73.9 ± 0.5 | 57.6 ± 6.3 | **41.3 ± 2.0** | 58.2 ± 1.6 | 6.7 ± 3.2 |
| CA data, 10,000 steps | 10,000 | 640,000 | 206 ± 2 (Stage 6.5 box) | 75.1 ± 1.0 | 53.8 ± 3.7 | 41.4 ± 2.9 | 67.8 ± 2.5 | 4.7 ± 3.6 |

| paired | V7 techmap | held-out | familiar |
|---|---|---|---|
| B - A (same steps, same compute within 10%) | -0.8 [-1.3, -0.4] | **+3.3 [+2.0, +4.6], 1125/879, p 4e-8** | -4.6 [-6.5, -2.7] |
| B - CA data at 10,000 steps (half the steps) | -1.5 [-2.0, -1.0] | -0.1 [-1.4, +1.1], p 0.9 | -9.7 [-11.7, -7.6] |

At the same number of steps and examples drawn, adding eight new structural families
gains 3.3 held-out points, and it matches what doubling the training steps gains (41.3
against 41.4, n.s.), at half the optimization steps. It does not beat the longer run.
The price is on the familiar circuits: their faults fall 4.6 points, because each
familiar example is drawn less often. The gain shows on c2670 (+10.2) and
c5315 (+3.4); c6288 is level, c3540 +1.8, c7552 +0.3. V7 techmap does not see the gain
(-0.8); V7 aig does (+7.1).

## 7. Experiment D: does validation predict held-out transfer?

For every candidate checkpoint (62 from Stages 4.5 to 6.5, 28 trained in Stage 7: final
weights and each snapshot's best-so-far weights) the selection-pool metrics and the
held-out micro detection were computed. Spearman correlations across checkpoints, with
95% intervals that resample whole training runs:

| checkpoints | n (runs) | M (V7 techmap) | V7 aig | V7 gates | V7 all | re-synthesized | old val | old synval |
|---|---|---|---|---|---|---|---|---|
| all | 90 (51) | **+0.73** [+0.52, +0.86] | +0.77 [+0.62, +0.85] | +0.72 [+0.52, +0.83] | +0.82 [+0.67, +0.88] | +0.50 [+0.27, +0.67] | **+0.09** [-0.19, +0.29] | +0.75 [+0.56, +0.85] |
| CA architecture, earlier stages (not blind) | 27 (9) | +0.17 [-0.31, +0.94] | +0.85 [+0.20, +0.93] | +0.66 [-0.15, +0.81] | +0.82 [+0.17, +0.94] | +0.69 [-0.15, +0.96] | -0.20 [-0.76, +0.08] | +0.14 [-0.34, +0.78] |
| CA architecture, Stage 7-trained (**blind**) | 28 (7) | -0.20 [-0.66, +0.43] | +0.41 [-0.20, +0.67] | -0.02 [-0.74, +0.56] | +0.16 [-0.56, +0.56] | -0.00 [-0.56, +0.55] | +0.10 [-0.32, +0.46] | +0.43 [-0.15, +0.73] |
| CA architecture, all | 55 (16) | +0.11 [-0.24, +0.59] | +0.57 [+0.21, +0.77] | +0.19 [-0.20, +0.58] | +0.39 [-0.02, +0.63] | +0.28 [-0.13, +0.64] | -0.04 [-0.48, +0.27] | +0.32 [-0.13, +0.69] |

* **Across architectures the suite works and the old validation set does not.** rho(M) -
  rho(old val) = +0.64 [+0.34, +0.97] over all 90 checkpoints. The old familiar
  validation set barely correlates with transfer at all (+0.09), and familiar test
  detection correlates with held-out detection at only +0.11.
* **Within the CA architecture no validation metric reliably predicts transfer.** On the
  earlier checkpoints (not blind) the cross-flow parts of V7 looked strong (V7 aig +0.85,
  V7 all +0.82), and before any Stage 7 checkpoint was scored on test this was written
  down as a hypothesis (protocol addendum, commit 190da13): on the blind Stage 7
  checkpoints, rho(V7 all) would exceed rho(M) and rho(old val). It did not hold up:
  rho(V7 all) - rho(M) = +0.36 [-0.44, +0.90] and rho(V7 all) - rho(old val) = +0.06
  [-0.70, +0.52]. Only V7 aig stays positive over all 55 CA checkpoints (+0.57, interval
  above zero), and it is not the registered metric.
* Within single runs (checkpoints of one run, 10 runs), Kendall's tau between M and
  held-out detection is +0.16, old val -0.10, V7 all -0.29: no metric orders a run's
  snapshots the way the held-out circuits do.
* Selection regret: the single checkpoint with the best M scores 35.9% held-out, the best
  old-val checkpoint 34.6%, the best V7-all checkpoint 39.0%, and the best checkpoint of
  all 46.1%.
* Exploratory, by V7 family (CA architecture): alu (+0.56) and random logic (+0.49) track
  held-out best, comparators and priority encoders not at all.

So the suite solves the coarse problem (it ranks F-type and CA-type models correctly,
which the familiar validation set does not), and it does not solve the fine one
(choosing among CA-type checkpoints). Selecting on it is no worse than on the old set and
much safer across model families, but it cannot be trusted to pick the best CA
checkpoint.

## 8. Fault-signature duplication

On Stage 4's split (by wire site, seed 0, as every model was trained),
`scripts/stage7_prand.py` computes each fault's detection signature on 4,096 random
vectors plus every PODEM target of its circuit. **728 of the 984 familiar test faults
(74.0%)** have a training fault of the same circuit with an identical signature (c1355
269 of 299, c880 141 of 194, c499 32 of 100). The held-out circuits are separate: no
fault of an unseen circuit has any training counterpart.

| model | familiar, with a training twin (728) | familiar, no twin (256) | familiar, all | unseen circuits |
|---|---|---|---|---|
| F | 60.2 ± 3.4 | 63.0 ± 2.0 | 60.9 ± 2.3 | 27.2 ± 1.7 |
| CA (5k) | 62.5 ± 2.0 | 63.5 ± 0.9 | 62.8 ± 1.4 | 37.9 ± 1.9 |
| CA10k | 68.1 ± 2.7 | 67.1 ± 2.0 | 67.8 ± 2.5 | 41.4 ± 2.9 |
| CA10k@2500 | 54.9 ± 2.8 | 56.5 ± 1.8 | 55.3 ± 2.3 | 43.3 ± 1.1 |

A twin does not make a familiar fault easier for any model. The wire-level split is not
inflated by duplicate faults, but it measures something else entirely from transfer:
the familiar score and the unseen-circuit score move in opposite directions along
training (section 4). The original benchmark is kept unchanged; the twin mask is a
separate diagnostic (`results/stage7/dup.json`).

## 9. The selected baseline on every evaluation category

The phase-2 rule (highest three-seed mean M over every eligible configuration, 21
configurations from Stages 6, 6.5 and 7) chose **CA trained 10,000 steps, raw weights at
step 2,500** (`results/stage6_5/ckpt/independent_care_sur0.1_1c_10000_s{0,1,2}_enc-topo_data-syn_at2500.pt`,
the `current` weights), M = 75.4. It is ahead of four other configurations by at most
0.3 points of M (CA10k@7500 75.4, CA10k@2500 best weights 75.2, vocab@3750 75.1, CA10k
75.1), so the choice is as fragile as section 7 predicts. For seeds 0 and 1 the raw and
best weights at step 2,500 are the same file contents. Exact detection, three seeds:

| model | familiar unseen faults | V7 techmap (M) | unseen, similar size (c2670, c3540) | unseen, larger (c5315, c7552, c6288) | held-out micro | macro | held-out hard | gates flow (own faults) | aig flow (own faults) | PI/PO mapped, gates |
|---|---|---|---|---|---|---|---|---|---|---|
| F (Stage 4.5) | 60.9 ± 2.3 | 42.8 ± 2.3 | 27.8 ± 3.0 | 26.8 ± 1.4 | 27.2 ± 1.7 | 27.1 ± 1.7 | 0.9 ± 1.6 | 25.9 ± 1.7 | 29.8 ± 1.8 | 55.6 ± 0.2 |
| CA (Stage 6) | 62.8 ± 1.4 | 74.1 ± 1.4 | 33.9 ± 3.1 | 40.6 ± 2.1 | 37.9 ± 1.9 | 37.8 ± 1.9 | 7.0 ± 2.6 | 25.4 ± 1.7 | 37.9 ± 2.9 | 57.7 ± 2.4 |
| CA10k (Stage 6.5) | 67.8 ± 2.5 | 75.1 ± 1.0 | 38.6 ± 4.4 | 43.2 ± 2.1 | 41.4 ± 2.9 | 41.3 ± 2.9 | 4.7 ± 3.6 | 25.3 ± 0.8 | 39.9 ± 0.6 | 56.2 ± 2.0 |
| **Stage 7 selected** | 54.3 ± 2.3 | 75.4 ± 0.4 | 42.4 ± 4.3 | 45.0 ± 0.8 | **44.0 ± 2.0** | 43.9 ± 2.1 | 6.5 ± 3.5 | 24.7 ± 1.4 | 42.3 ± 3.0 | 57.1 ± 2.1 |
| vocab (Stage 7) | 63.9 ± 2.4 | 75.1 ± 2.3 | | | 39.9 ± 2.7 | | | 33.7 ± 1.3 | 42.4 ± 3.4 | 62.7 ± 2.8 |
| x7 (Stage 7) | 58.2 ± 1.6 | 73.9 ± 0.5 | | | 41.3 ± 2.0 | 41.2 ± 2.0 | 6.7 ± 3.2 | | | |

| model | c2670 | c3540 | c5315 | c7552 | c6288 |
|---|---|---|---|---|---|
| F | 34.2 | 21.3 | 21.8 | 16.8 | 41.5 |
| CA | 40.1 | 27.5 | 45.6 | 26.6 | 49.4 |
| CA10k | 44.1 | 33.1 | 51.6 | 29.8 | 48.0 |
| Stage 7 selected | 50.4 ± 3.3 | 34.2 ± 5.7 | 53.2 ± 8.2 | 30.9 ± 3.9 | 50.8 ± 3.2 |
| x7 | 50.3 | 29.3 | 49.0 | 26.9 | 50.4 |
| vocab | 42.2 | 34.2 | 47.0 | 28.0 | 47.8 |

Paired against the selected baseline on the 2,459 held-out faults: CA10k -2.6 [-3.7,
-1.5] (p 2e-6), CA -6.0, x7 -2.7 [-4.0, -1.4], vocab -4.1. Per seed the selected model
scores 42.0, 43.8 and 46.1% and beats CA10k in every seed (+3.0, +3.1, +1.5). It is the
best held-out model this project has, and the worst on familiar faults (54.3%) of the
CA family.

References. One uniform random vector detects 14 to 19% of the held-out faults (37.5% on
c6288) and 18.9% of the familiar ones. PODEM detects 100% of every evaluation set by
construction, because only faults it detected within its backtrack limit are in them;
on the sampled held-out faults it was given it aborted on 0.2 to 3.2% and proved 0 to
1.2% redundant, and on the training circuits it aborted on up to 13% (c1355 at limit
200). Those faults are outside every denominator for every model.

Cost on an idle T4 (`results/stage7/latency.json`): every CA-family model has 22,673
parameters (F 14,449). One fault takes 47 to 106 ms on c2670 to c7552 and about 390 ms
on c6288 (240 levels, the topological encoder sweeps level by level), 2 to 6 ms per fault
batched (19 ms on c6288). vocab and x7 cost the same as CA at inference. Training: 5,000
steps took 113 minutes for CA (Stage 6's box) and 143 to 163 minutes for the Stage 7 runs
on a box running five to seven jobs; the 10,000-step runs took 206 minutes.

## 10. What remains difficult on c7552 and c6288

Detection of the selected checkpoint family (CA10k@2500, best weights, three seeds) by
fault group, from `results/stage7/siteinfo.json` (cone depth, PO hops) and the
activation bits the test evaluator records (does the vector excite the fault at all):

| circuit | detection | cone depth: shallow third / middle / deep third | fault 1 to median PO hops / beyond | hard (p_rand < 1%) | one random vector | failures that never excite the fault |
|---|---|---|---|---|---|---|
| c7552 | 30.9 | 23.5 / 24.6 / 44.9 | **46.6 / 12.1** | 7.3 | 16.5 | 34.8 ± 2.8% |
| c6288 | 51.2 | 60.0 / 47.6 / 45.8 | 50.7 / 51.7 | (none) | 37.5 | **72.3 ± 2.7%** |

The two circuits fail differently.

* **c7552** (32-bit adder / comparator, 207 PIs, depth 52): the faults the model misses
  are the ones far from any output. Detection is 46.6% for faults within the median
  number of hops of a primary output and **12.1%** beyond it. Two thirds of the failures
  do excite the fault and then lose it on the way out, so the problem is propagation:
  setting the side inputs of a long path to non-controlling values, across the very
  wide input space (207 PIs, against 65 in training). Deep-cone faults are easier here
  because they sit on short paths to the comparator outputs.
* **c6288** (16x16 multiplier, depth 240 in techmap, the deepest netlist anywhere in the
  project): **72% of failures never excite the fault.** The model does not find an input
  assignment that drives the faulted net to the opposite value, which on a multiplier
  means controlling an internal partial-product sum through many levels of XOR. Every
  training and V7 circuit is at most 152 levels deep. Stage 6.5 found 92% of CA's c6288
  failures one PI flip from a test, so search on top of the vector helps here more than
  anywhere else.

Neither circuit's difficulty is a NAND / NOR effect (both are tested in techmap, where
every cell type is familiar).

## Tests

`tests/test_stage7.py` (24 tests) covers: the exact rewrites (merging techmap c17 gives
the published 6-NAND netlist with its 34 faults; every fault maps both ways with an
identical detection set over all input vectors, inner-net faults with flipped polarity;
split-then-merge restores the cell multiset; broken netlists and wrong maps are caught);
target transfer re-verification; the bit-parallel evaluator `simulate.detect_lanes`
against `simulate.detects` pair by pair (c17 exhaustively, random stem and branch faults
on techmap and gates netlists); composition variants computing the same function;
exact correctness of the X7 arithmetic generators (adders, Wallace multipliers,
popcount, sorting network, barrel shifter, single-error correction); pool disjointness
and family coverage; no V7, held-out or Stage 6 validation circuit in any Stage 7
training set, with the vocab data the same size as CA's; coverage-gap arithmetic;
family-balanced aggregation; selection that reads validation only and refuses a record
holding a test set; the Stage 7 trainer scoring no test set; test mode refusing to run
before a frozen selection; the vocab half fixed by circuit and independent of the model
seed; seed reproducibility of the policy; snapshot best and raw weights loading through
the Stage 7 loader; and `stage45_train.py --eval-only` reproducing a run's final
evaluation bit for bit.

**The full suite after all Stage 7 changes, on the box: 1,063 passed, 2 failed** (10
minutes, Yosys 0.69+274). The two failures are the known
`test_depth_matches_the_iscas85_sweep[c432-nand-41]` and `[c432-gates-27]`, which pass on
every build up to 0.69+24 and fail from 0.69+59 (section 1). Their expected values were
not changed.

## 11. Limitations

* **The suite does not solve fine-grained model selection.** It ranks model families
  correctly and the old validation set does not, but within CA-type checkpoints no
  validation metric predicted held-out detection on the blind pool, and the
  pre-registered hypothesis that the cross-flow components would was not confirmed.
* **Three seeds per condition, one for gatesmix.** Per-fault paired tests are strong
  (2,459 held-out faults), but seed spreads of 3 to 5 points at a fixed checkpoint mean
  configuration-level conclusions rest on three samples. Gatesmix and the dropped
  condition D (X7 at 10,000 steps) were cut to fit the session.
* **Compute matching is approximate.** The pre-registered timing ratio (0.92) came from
  two runs started 13 minutes apart on a shared four-core box; whole-run averages put
  X7 at 5 to 10% more per step than CA-sized data. So "same compute" for B against A
  means within about 10%.
* **The exact representation pairs cover one rewrite.** native and gates-dec test the
  cell vocabulary exactly. They do not test other libraries (AOI / OAI cells, MUX cells,
  wider gates), which would fail the same way for the same reason (untrained type
  parameters) unless trained.
* **V7 circuits are easier than the held-out ones** for CA (about 75% against 38 to
  44%), and six of 31 are larger than every training circuit by PIs or depth, none as
  deep as c6288.
* **Yosys builds differ.** All Stage 7 data was built with 0.69+274. The gates flow is
  ABC-dependent and changed between 0.69+24 and 0.69+59.
* Training times come from a box running 5 to 7 jobs and are comparable only within a
  wave.

## Reproduce

```
# a box with the OSS CAD Suite 2026-10-10 (Yosys 0.69+274) on PATH, from prototype/
bash box/setup.sh            # clone, PyG 2.8.1, Yosys 0.69+274, Stage 4 / Stage 6 data
python scripts/stage65_flow_build.py --flow aig --jobs 2     # and --flow gates
python scripts/stage65_flow_map.py --flow aig --jobs 2       # and --flow gates
python scripts/stage7_build.py --what native_synth x7 --jobs 2
python scripts/stage7_build.py --what v7 v7der --jobs 2
python scripts/stage7_build.py --what reflow iscas_maps --jobs 2
python scripts/stage7_repro.py                               # section 1
python scripts/stage7_yosys_bisect.py --good 2026-08-22 --bad 2026-10-08
python scripts/stage7_coverage.py                            # section 2
F="--head independent --loss care --surrogate 0.1 --surrogate-sim cpu --surrogate-one-circuit"
python scripts/stage7_train.py --data vocab -- $F --steps 5000 --snapshots 1250,2500,3750 --seed S   # also x7, gatesmix
python scripts/stage7_train.py --data syn -- $F --steps 1000 --tag _timing --seed 90                  # compute ratio
python scripts/stage7_eval.py --mode val                     # selection pool, every candidate
python scripts/stage7_select.py --phase 1                    # then --phase 2 after Stage 7 training
python scripts/stage7_eval.py --mode test                    # refuses before selection.json
python scripts/stage7_eval.py --mode flows --only REGEX      # Experiment B sets
python scripts/stage7_prand.py                               # p_rand, PODEM reference, duplication
python scripts/stage6_latency.py --out results/stage7/latency.json --run NAME=CKPT ...
python scripts/stage7_report.py                              # every table -> results/stage7/tables.md
```

The box ran everything through `box/worker.sh` (a job queue with dependency files, exit
codes forced to 99 on any traceback) and `box/pusher.sh` (results to a throwaway branch
every 10 minutes, merged into main as they landed). The job files and every job's log
are in `results/stage7/logs/`.

## Files

* `Stage7.md` (this report), `results/stage7/tables.md` and `summary.json` (every table,
  generated), `results/stage7/protocol.md` (pre-registration and addendum).
* `results/stage7/{val,test,flows}/*.json`: per-checkpoint, per-set detection bits
  (and activation bits on test); `selection.json`, `selection_final.json`.
* `results/stage7/runs/*.json`, `results/stage7/ckpt/`: the seven Stage 7 runs and their
  snapshots.
* `results/stage7/{repro,repro_curve,coverage,build_*,prand,siteinfo,podem_reference,dup,
  yosys_bisect,latency}.json`.
* Code: `src/cell_rewrite.py`, `src/synth7.py`, `src/simulate.detect_lanes`,
  `scripts/stage7_*.py`, `box/`, `tests/test_stage7.py`; `circuits/synth7/` holds the V7
  and X7 .bench files.
