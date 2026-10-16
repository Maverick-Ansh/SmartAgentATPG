# Stage 8: Reproducible transfer and real-benchmark validation

```
(circuit, fault) -> topological encoder -> PI head -> one vector                     CA, unchanged
Task 1   re-score Stage 7's headline checkpoints on data rebuilt from scratch; audit splits
Task 2   gatesmix at three seeds (Stage 7 had one); why NAND / NOR / XNOR never trained
Task 3   R8: 18 real benchmark circuits (ISCAS-89, ITC'99 full-scan cores), validation only
Task 4   does R8 rank checkpoints the way the blind held-out circuits do?
Task 5   c7552 / c6288 misses split by exact simulation (never excited / excited but lost)
Task 6   longer training vs more structural families vs gate-mix vs both
judged by exact single-fault simulation, per fault, every number                       ALWAYS
```

Stage 7 left three things open: its largest cross-flow effect (gatesmix, +25.6 points on
multi-gate netlists) rested on one seed, no validation signal could rank checkpoints of one
architecture, and the c7552 / c6288 failures were described but not explained. Stage 8 runs
on one Kaggle box (2 x T4, 4 vCPU) inside a four-hour budget. It reproduces Stage 7 from
committed artifacts, completes gatesmix to three seeds, builds a validation tier of real
circuits that no model has seen, tests whether it predicts held-out transfer, and splits the
hardest failures by exact simulation. No PPO, no adversary, no new architecture.

Every generated table is in `results/stage8/tables.md` (from `scripts/stage8_report.py`, which
reads only result files). The pre-registration is `results/stage8/protocol.md` (commit 8e0af1f,
written before any R8 score existed and before any Stage 8 run had taken a step).


## 0. The answers

"Held-out" is the 2,459 sampled faults of c2670, c3540, c5315, c7552 and c6288 (techmap), the
final test, pooled. "Familiar" is the 984 unseen faults of the six ISCAS training circuits. Paired
tests are per fault: a 95% bootstrap interval of the seed-averaged difference and an exact McNemar
test, seed-matched. Every Stage 8 checkpoint was scored on test only after `selection.json` was
written.

1. **Are the Stage 7 gate-weight findings reproducible across three seeds?** Yes, exactly and
   strongly. Every Stage 7 number reproduces to the fault (0 mismatches in 43,877 re-scored faults;
   25.4 -> 43.6 recomputed as 25.4 -> 43.6). The cause is exact and now explained and tested: a
   cell type absent from every training graph gets exactly zero gradient (no-bias input projection,
   never-indexed phi rows, Adam's zero step), so CA, CA10k and x7 keep NAND, NOR and XNOR at their
   initial values to the bit, and every gatesmix / x7gm seed trains all three, XNOR included. With
   three seeds gatesmix raises held-out gates-flow detection from 25.4 to 47.0 ± 3.5
   (+21.6 [+19.9, +23.3]), every seed.
2. **Does gate-mix training improve unseen gate-level netlists without hurting techmap?** Yes. On
   the gates flow it is the largest effect in the project (+21.6 [+19.9, +23.3] over CA, +13.3 [+12.0, +14.6]
   over vocab). On the techmap test it does not hurt: +1.4 [+0.1, +2.7] over CA (per seed +3.1,
   -0.3, +1.5), so the registered H3 is confirmed. But the one-seed techmap gain Stage 7 reported
   (+2.1) shrinks, and gatesmix is 2.0 points below CA10k on techmap (-2.0 [-3.2, -0.8]).
3. **Does the real-benchmark tier predict blind transfer better than the previous metrics?** Across
   model families, yes: over all 118 checkpoints rho(R, held-out) = +0.74 [+0.51, +0.91] against
   +0.63 for V7's M and -0.04 for the old validation set (H1 confirmed). On the 90 older checkpoints
   it looked like it also solved within-architecture ranking (+0.62 [+0.15, +0.85], M +0.11). **On
   the 28 Stage 8 checkpoints, scored blind, it did not: rho(R, held-out) = -0.51 [-0.71, +0.12].**
   Within the CA architecture overall rho(R) = +0.27 [-0.14, +0.65] and rho(R) - rho(M) = +0.20
   [-0.33, +0.65], so the registered H2 is not confirmed. On this evidence R8 separates model
   families and training lengths, and it inverted on the two recipes (four runs) that differ in
   the cell vocabulary they were trained on.
4. **Which checkpoint performs best, and is the difference meaningful?** The pre-registered rule
   chose gatesmix's raw weights at step 2,500 (R 45.8, 93% of bootstrap resamples, "resolved").
   On test it scores **39.5 ± 4.6** held-out, **-3.5 [-4.9, -1.9] (p 4e-6) below Stage 7's selected
   CA10k@2500 raw (44.0)**. The best held-out model remains Stage 7's selection; no Stage 8
   configuration beats it significantly (x7gm at 3,750 raw: -0.2 [-1.7, +1.3], 2 seeds). The
   R8-stable choice was the wrong choice, so validation stability is not correctness.
5. **Is diversity, more optimization, or gate-mix the most reliable lever?** It depends on the
   target, and no lever dominates. On the techmap test, structural diversity (x7) matches doubling
   the steps (x7 - CA10k -0.1 [-1.4, +1.1]) at half the steps and beats gate-mix (+1.9 [+0.8, +3.0],
   every seed). On gate-level netlists only gate-mix moves anything (+21.6 [+19.9, +23.3]); diversity and
   longer training leave gates-flow detection at 23 to 25%. Combining them (x7gm, two seeds) is
   between the two on techmap (41.0 ± 2.5) and keeps most of the gates gain (46.0, -2.2 [-3.5, -1.0] below gatesmix); no
   comparison with it passes the registered H4 rule.
6. **What causes most c7552 and c6288 failures?** Different things, now measured exactly. **c7552**: two thirds of misses excite the fault and lose
   it on the way out, and detection falls with the number of inputs the test must coordinate
   (rho -0.61). **c6288**: 72% of misses never excite the fault, but 83% are one input flip and 98%
   two flips from a test. Controlled comparisons rule out depth (the same faults at half the depth:
   -1.6, n.s.) and the multiplier function (a generated 16x16 multiplier: 86% vs 51%), leaving its
   NOR-array implementation as the supported, not yet directly tested, cause.
7. **Is checkpoint selection reliable enough to justify PPO or adversarial MARL next?** No. R8 is
   the best family-level signal yet, but on blind checkpoints it ranked backwards, and the rule's
   choice lost 3.5 points to the existing baseline. Any PPO or adversarial gain of a few points
   would be invisible to, or reversed by, the selection step. Section 9 recommends what to do
   first.

## 1. Reproduction and audit of Stage 7

**Everything reproduces, to the fault.** The box was a fresh Kaggle container. All data was rebuilt
from scratch (`box/setup.sh`, then the Stage 6.5 / 7 build scripts, 7 + ~40 minutes) and compared
with the committed build records: all 10 records (gates and aig flow builds and maps, X7, V7, V7
derived, re-flowed training circuits, ISCAS native and gates-dec maps) match per circuit (detected,
redundant, aborted counts and every mapping check). Every cross-representation map was re-verified
while rebuilding (detection signature on 2,048 random vectors per mapped fault, equivalence on
4,096 patterns per netlist pair, every transferred PODEM target re-simulated): 0 mismatches.
`scripts/stage8_repro.py` then re-scored Stage 7's headline checkpoints from the committed `.pt`
files (md5 identical to Stage 7's records) and compared every per-fault bit with Stage 7's stored
records: **0 mismatches in 43,877 scored faults** (test sets: Stage 6's CA x 3, the Stage 7
selected CA10k@2500 raw weights x 3, gatesmix seed 0; cross-flow sets: CA x 3 and gatesmix seed 0
on gates and gates-dec). The headline numbers come out exactly:

| Stage 7 claim | Stage 7 | recomputed |
|---|---|---|
| CA, held-out gates-flow faults | 25.4 | 25.4 |
| CA, the same faults in gates-dec (NAND / NOR / XNOR split) | 43.6 | 43.6 |
| Stage 7 selected (CA10k@2500 raw), held-out | 44.0 | 44.0 |
| CA, held-out | 37.9 | 37.9 |
| gatesmix seed 0, held-out gates | 51.1 | 51.1 |

Stage 7's `tables.md` and `summary.json` also regenerate byte for byte from the committed result
files (`stage7_report.py`, `git diff --exit-code` rc 0).

**Leakage audit** (`scripts/stage8_audit.py`, `results/stage8/audit.json`), for every Stage 8
training condition (syn, gatesmix, x7, x7gm; vocab was asserted by Stage 7's tests):

* no training example comes from a held-out test circuit, a Stage 6 validation circuit, a V7,
  R8 or diagnostic circuit, in any representation;
* every gates-flow training example belongs to one of the 26 generated TRAINING circuits (no
  synthesis flow of a test or validation circuit is trained on);
* fault keys and wire sites are disjoint between training and the familiar test and validation
  sets (0 overlaps in every condition);
* Stage 8's gatesmix list equals Stage 7's exactly (15,656 examples, the same 63 circuit keys, the
  same per-circuit techmap / gates split), so seeds 1 and 2 complete the same condition.

One thing worth stating plainly, because the split unit matters: the Stage 4 split is by WIRE
(`vector_data.split_by_site`: node plus branch, both polarities together), so a stem and its
branches are different wires and may land in different splits. 233 of the 463 nodes that carry a
familiar test fault also carry a training fault on another wire. My first version of the Stage 8
test checked node-level disjointness and failed for that reason; the split itself is as designed
(wire-level disjoint, tested), and the familiar test set was already known to be a measure of
fitting, not transfer (Stage 7 section 8). The held-out circuits share nothing with training.

## 2a. Why the NAND / NOR / XNOR parameters never trained

The mechanism is exact, and it is tested (`test_a_cell_type_absent_from_training_gets_exactly_zero_gradient`).
A node type enters the topological encoder in two places: its one-hot column of the input
projection, and its rows of the type-pair embedding phi in the forward and backward sweeps.

* The input projection has no bias. Its output for node v is W x_v, so the gradient of the loss
  with respect to column t of W is the sum over nodes of (upstream gradient at v) x (x_v)_t. The
  one-hot entry (x_v)_t is 0 on every node whose type is not t. If no training graph contains a
  node of type t, every term is 0 and the column's gradient is exactly 0.
* A phi row for the pair (t_v, t_u) is read only when an edge joins nodes of those types. A row
  that no edge indexes is never in the computation graph and gets no gradient (an embedding's
  gradient is non-zero only on the rows it looked up).
* Adam turns a zero gradient into a zero step: the first and second moments stay 0, so the update
  is 0 / (sqrt(0) + eps) = 0. There is no weight decay. So the parameter stays at its initial value
  to the bit, for any number of steps.

The techmap flow writes every NAND as AND + NOT, NOR as OR + NOT and XNOR as XOR + NOT, so CA's 32
training netlists contain zero NAND, NOR and XNOR nodes (counted from the training graphs, below).
On c17 the test reproduces it in six steps: trained on techmap c17 (AND / NOT) the NAND column and
NAND phi rows are bit-identical to their initial values while AND's move; trained on the native c17
(six NAND cells) the NAND parameters move.

Across the trained checkpoints (largest absolute change from the exact initial value, rebuilt with
each checkpoint's seed; `audit.json`):

| checkpoints | NAND column | NOR column | XNOR column | AND column | NAND / XNOR phi rows | types exactly at init |
|---|---|---|---|---|---|---|
| CA, CA10k, x7 (3 seeds each) | 0 | 0 | 0 | 0.13 to 0.24 | 0 / 0 | NAND, NOR, XNOR (+ 13 cell types no flow emits) |
| vocab (3 seeds) | 0.42 to 0.67 | 0.32 to 0.45 | 0.34 to 0.45 | 0.14 to 0.19 | moved | none of the three |
| gatesmix seed 0 | 0.31 | 0.41 | 0.43 | 0.15 | moved | none of the three |
| gatesmix seeds 1-2, x7gm seeds 0-1 (Stage 8) | 0.26 to 0.36 | 0.33 to 0.37 | 0.45 to 0.55 | 0.15 to 0.21 | moved | none of the three |

**XNOR is part of the same problem and the same fix.** x7's 24 extra circuits add no NAND / NOR /
XNOR node either (the X7 families are written in AND / OR / XOR / NOT and synthesized with techmap),
so x7 leaves all three types untrained, exactly like CA. The gatesmix data contains 915 NAND, 155
NOR and 365 XNOR nodes, with 748 NAND, 165 NOR and 210 XNOR fault sites (plus 706 branch faults
read by a NAND / NOR cell and 155 read by an XNOR), and all three columns move in every gatesmix
and x7gm checkpoint. So XNOR is trained by gatesmix, not only NAND / NOR. Whether that training is
good enough is a separate question, answered per fault type in section 2b.


## 2b. The gate-mix experiment, three seeds

Conditions (encoder, PI head, loss, optimizer, 5,000 steps and 22,673 parameters all fixed; only
the training examples change; evaluation faults identical for every model):

* CA: techmap data only (Stage 6, three seeds).
* vocab (the gate-aware control, Stage 7, three seeds): the same examples, a fixed quarter shown
  in the native netlist (NAND / NOR / XNOR cells, same structure). Vocabulary without restructuring.
* gatesmix (seed 0 from Stage 7, seeds 1 and 2 trained here on the identical list): half of each
  generated circuit's techmap examples replaced by as many gates-flow examples (abc multi-gate
  netlists, about 25% of all examples). Vocabulary and restructuring.
* x7gm (two seeds): gatesmix plus the 24 X7 circuits (section 7).

| model (seeds) | gates held-out (own faults) | gates-dec, same faults | native, techmap faults | PI/PO-mapped, gates | aig held-out | **techmap held-out (the test)** | familiar |
|---|---|---|---|---|---|---|---|
| CA (3) | 25.4 ± 1.7 | 43.6 ± 0.4 | 32.5 ± 1.5 | 57.7 ± 2.4 | 37.9 ± 2.9 | 37.9 ± 1.9 | 62.8 ± 1.4 |
| vocab (3) | 33.7 ± 1.3 | 45.2 ± 3.9 | 35.4 ± 3.5 | 62.7 ± 2.8 | 42.4 ± 3.4 | 39.9 ± 2.7 | 63.9 ± 2.4 |
| **gatesmix (3)** | **47.0 ± 3.5** | 47.2 ± 3.0 | 39.3 ± 1.5 | 72.4 ± 3.0 | 41.8 ± 3.5 | 39.4 ± 0.9 | 65.4 ± 2.6 |
| x7 (3) | 23.1 ± 1.4 | 44.9 ± 1.5 | 35.6 ± 1.1 | 54.9 ± 0.6 | 42.7 ± 2.4 | 41.3 ± 2.0 | 58.2 ± 1.6 |
| x7gm (2) | 46.0 ± 0.0 | 46.5 ± 0.9 | 40.0 ± 0.5 | 74.1 ± 2.1 | 40.0 ± 1.3 | 41.0 ± 2.5 | 57.5 ± 2.3 |

| paired, seed-matched | gates held-out | gates-dec | native | PI/PO-mapped gates | techmap held-out | familiar |
|---|---|---|---|---|---|---|
| gatesmix - CA | **+21.6 [+19.9, +23.3]**, 2161/561, p 5e-220 | +3.7 [+2.4, +4.9] | +6.8 [+5.5, +8.1] | +14.7 [+13.3, +16.1] | **+1.4 [+0.1, +2.7]**, p 0.02 | +2.6 [+1.1, +4.1] |
| gatesmix - vocab | +13.3 [+12.0, +14.6], p 2e-101 | +2.1 [+0.9, +3.2] | +3.8 [+2.3, +5.3] | +9.8 [+8.4, +11.1] | -0.5 [-1.7, +0.6] | +1.5 [-0.1, +3.2] |
| vocab - CA | +8.3 [+7.0, +9.6] | +1.6 [+0.4, +2.7] | +3.0 [+1.5, +4.4] | +4.9 [+3.7, +6.2] | +1.9 [+0.6, +3.3] | +1.1 [-0.4, +2.5] |

Per seed (same-seed differences against CA): gates +26.9, +18.0, +19.8; techmap +3.1, -0.3, +1.5.
**The registered H3 is confirmed**: the gates-flow interval is far above zero and the techmap
interval's lower bound (+0.1) is above -1.0.

* **Reproducible, and large.** Stage 7's single seed (+25.6 on gates) was the lucky end: three
  seeds give +21.6, with every seed above +18. It is the largest effect in the project.
* **It does not hurt techmap.** +1.4 [+0.1, +2.7] over CA (one seed slightly negative). But it does
  not help techmap much either, and gatesmix sits 2.0 points below CA10k there (section 7).
* **gatesmix beats the vocabulary-only control by 13.3 points on gates and ties it on techmap.**
  vocab trains the NAND / NOR / XNOR parameters too (section 2a), so the extra 13 points are from
  seeing abc's restructured netlists, not only their cell names.
* **The vocabulary gap is closed, NAND / NOR and XNOR alike.** Splitting the cells of the same
  faults (gates -> gates-dec) helped CA by +25.2 on faults whose site or reader is a NAND / NOR cell
  and by +1.5 on XNOR ones. For gatesmix the same split changes nothing (-1.1 and +1.0): the
  native cells are now read as well as their decompositions. XNOR was a small part of the gap (134
  of 2,472 faults), and it is closed too; it did not need a separate intervention.

Per circuit (gates flow, held-out): gatesmix lifts every circuit (c2670 30.1 -> 52.3, c3540 15.2 ->
26.4, c5315 28.1 -> 56.8, c7552 24.6 -> 37.3, c6288 29.0 -> 61.7 for CA -> gatesmix, `tables.md` 2b).

## 3. R8: a validation tier of real circuits

**What was available.** The repository holds 11 real circuits, all ISCAS-85, and every one is
already spoken for: c17, c432, c499, c880, c1355 and c1908 are training circuits (their unseen
faults are the "familiar" test and the old validation set), and c2670, c3540, c5315, c7552 and
c6288 are the final held-out test. The held-out circuits have been scored in every stage since
Stage 4, so decisions across the project were made seeing them; only checkpoints trained in
Stage 8 are scored on them blind. No real circuit was free for validation. Moving a test circuit
into validation would have destroyed the test, so R8 comes from two other benchmark suites.

**What R8 is.** 13 ISCAS-89 and 5 ITC'99 circuits as full-scan combinational cores (`src/real8.py`):
every flip-flop `Q = DFF(D)` is cut, Q becomes a pseudo-primary input and D a pseudo-primary
output. That is the circuit scan-based ATPG actually targets, and a test for the core is a test for
the circuit under full scan. The 18 .bench files are vendored unchanged in `circuits/real8/raw/`
(Tallinn University of Technology mirror, md5 recorded). The list was fixed from file headers
alone before any model was scored on them (`protocol.md`): base circuits only, one per
near-duplicate group (s1238 ~ s1196, s1494 ~ s1488, s832 ~ s820, s713 ~ s641, s420 / s838 = scaled
s208), about 100 to 9,000 gates, both suites. A test checks the cut on a toy sequential circuit: one
evaluation of the core equals one clock of the sequential circuit for every state and input.

Each core is synthesized in techmap (the test flow) and gates (abc multi-gate cells), checked
against its .bench file on 4,096 random patterns at every output, and labelled by PODEM (limit
200) on 200 of that flow's OWN sampled faults. No fault is mapped between flows: a gates fault is a
fault of the gates netlist, and its target is re-simulated there (tested). The duplicate audit over
all 116 circuits of every pool (gate-type counts and a name-free hash of the gate DAG) found **no
shared fingerprint**: R8 overlaps nothing.

R8 spans 207 to 11,197 techmap nodes, depth 12 to 108, and 13 to 700 inputs (s13207 has 638 scan
flip-flops, three times c7552's 207 inputs). Its cells are AND, OR, NAND, NOR and NOT only, no XOR,
which is also true of the five held-out ISCAS-85 circuits (c6288 is 2,128 NOR + 256 AND + 32 NOT).
The generated V7 circuits, by contrast, are adder / multiplier / parity families full of XOR. The
largest R8 depth (108, b14) is still below c6288's 240. Full table in `tables.md` section 3.


## 4. Checkpoint selection: does R8 predict transfer?

R (R8 techmap, circuit-macro detection) and its registered secondary parts were computed for
Stage 7's 90 checkpoints (Stages 4.5 to 7) and for the 28 Stage 8 checkpoints (four runs: final
weights, and the best-so-far and raw weights of each snapshot), then correlated (Spearman, run-level
bootstrap) with held-out detection. The metric was fixed in `protocol.md` before any checkpoint
was scored on R8. The 90 older checkpoints had already been scored on test by Stage 7, so for them
R is a new metric meeting old numbers; the 28 Stage 8 checkpoints were scored on test only after
the selection was frozen, so they are the blind check.

| checkpoints | n (runs) | rho R | rho R large third | rho R activation | rho M (V7 techmap) | rho old val | rho(R) - rho(M) |
|---|---|---|---|---|---|---|---|
| all | 118 (55) | **+0.74** [+0.51, +0.91] | +0.80 [+0.61, +0.93] | +0.76 [+0.58, +0.88] | +0.63 [+0.42, +0.81] | -0.04 [-0.31, +0.20] | +0.11 [-0.09, +0.29] |
| CA architecture, all | 83 (20) | +0.27 [-0.14, +0.65] | +0.45 [+0.06, +0.76] | +0.42 [+0.04, +0.69] | +0.07 [-0.21, +0.42] | -0.14 [-0.48, +0.16] | **+0.20 [-0.33, +0.65]** |
| CA architecture, Stages 6-7 (test known) | 55 (16) | +0.62 [+0.15, +0.85] | +0.74 [+0.43, +0.87] | +0.56 [+0.14, +0.77] | +0.11 [-0.26, +0.57] | -0.04 [-0.50, +0.26] | +0.51 [-0.03, +0.86] |
| **Stage 8-trained (blind)** | 28 (4) | **-0.51** [-0.71, +0.12] | -0.50 [-0.77, +0.17] | +0.08 [-0.51, +0.69] | +0.04 [-0.53, +0.48] | -0.52 [-0.82, +0.09] | -0.55 [-0.94, +0.34] |

* **H1 (registered) is confirmed.** Over all 118 checkpoints rho(R, held-out) = +0.74 [+0.51,
  +0.91]. R8 tells model families apart (F-type, HGAT, topological) at least as well as V7 and far
  better than the old familiar set.
* **H2 (registered) is not confirmed, and the blind pool shows why.** On the 55 older CA-type
  checkpoints R looked strong (+0.62, the first within-architecture interval above zero in the
  project). On the 28 blind Stage 8 checkpoints the sign flips: -0.51. The four Stage 8 runs are
  two gatesmix and two x7gm runs. gatesmix scores highest on R8 (44.8 to 45.8) and lowest of the
  CA family on held-out techmap (39.4), while x7gm is the reverse. Training on NAND / NOR cells
  changes which real circuits a model handles, and R8's 18 control-dominated circuits reward that
  in a way the five held-out circuits do not.
* **Within one run R does not order the snapshots** (Kendall tau -0.14 over 14 runs; M +0.07, old
  val -0.12). Selecting a step of a run remains unsolved by every metric tried.
* **Selection regret** (single best checkpoint by each metric, CA architecture, 83 checkpoints):
  best R -> 44.1% held-out, best M -> 35.9%, best old val -> 34.6%; the best possible is 47.6%
  (x7gm seed 0 at 3,750 steps).

Exploratory, not registered: the activation-rate part of R8 (does the vector excite the fault at
all) was the one component whose sign held on the blind pool (+0.08, n.s.), and the large-circuit
third tracked best on the older pool. Neither is a validated selector.

## 5. The Stage 8 selection and the named checkpoints

The registered rule (highest seed-mean R over every eligible configuration with at least two
seeds) chose **gatesmix, raw weights at step 2,500** (seeds 1 and 2). Its R is 45.8 and it won 93.0%
of 2,000 resamples of the R8 faults, above the registered 80%, so by the protocol the selection is
"resolved". Only seeds 1 and 2 exist for that configuration: Stage 7 put only the best-so-far
weights of its own snapshots into its validation pool, so gatesmix seed 0's raw step-2,500 weights
were never scored on R8. Its three-seed twin (best-so-far weights at 2,500) was second, R 45.3.

| checkpoint (seeds) | R (R8 techmap) | R8 gates | R8 activation | R8 propagation | M | held-out (test) | familiar |
|---|---|---|---|---|---|---|---|
| CA, Stage 6 (3) | 37.0 ± 3.4 | 26.7 ± 1.2 | 77.8 ± 5.1 | 46.9 ± 1.6 | 74.1 ± 1.4 | 37.9 ± 1.9 | 62.8 ± 1.4 |
| CA10k, Stage 6.5 (3) | 42.1 ± 2.0 | 27.2 ± 0.1 | 82.2 ± 0.4 | 50.3 ± 2.2 | 75.1 ± 1.0 | 41.4 ± 2.9 | 67.8 ± 2.5 |
| **Stage 7 selected, CA10k@2500 raw (3)** | 41.5 ± 3.6 | 27.9 ± 1.2 | 82.0 ± 1.4 | 49.8 ± 4.3 | 75.4 ± 0.4 | **44.0 ± 2.0** | 54.3 ± 2.3 |
| vocab (3) | 39.5 ± 4.4 | 34.2 ± 0.7 | 79.1 ± 2.3 | 49.2 ± 4.2 | 75.1 ± 2.3 | 39.9 ± 2.7 | 63.9 ± 2.4 |
| x7 (3) | 41.2 ± 2.8 | 27.5 ± 2.6 | 83.3 ± 0.8 | 48.8 ± 3.1 | 73.9 ± 0.5 | 41.3 ± 2.0 | 58.2 ± 1.6 |
| gatesmix, final (3) | 44.8 ± 1.2 | **54.1 ± 0.7** | 81.9 ± 0.8 | 53.7 ± 2.1 | 74.9 ± 0.5 | 39.4 ± 0.9 | 65.4 ± 2.6 |
| x7gm, final (2) | 42.1 ± 3.2 | 52.6 ± 1.3 | 84.1 ± 0.1 | 49.4 ± 3.5 | 76.0 ± 0.9 | 41.0 ± 2.5 | 57.5 ± 2.3 |
| x7gm @3750 raw (2), best-R x7gm point | 43.6 ± 3.0 | | 84.6 ± 0.6 | 51.0 ± 3.2 | 76.4 ± 0.3 | 42.7 ± 2.1 | 55.6 ± 1.4 |
| **Stage 8 selected: gatesmix @2500 raw (2)** | **45.8 ± 0.5** | | 81.9 ± 0.2 | 55.0 ± 0.3 | 74.6 ± 1.2 | 39.5 ± 4.6 | 60.6 ± 0.4 |

| held-out (test), paired per fault, against the Stage 7 selected baseline | difference | per seed |
|---|---|---|
| **Stage 8 selected** (gatesmix @2500 raw) | **-3.5 [-4.9, -1.9], 583/753, p 4e-6** | +0.7, -7.6 |
| gatesmix, final (3 seeds) | -4.6 [-5.9, -3.3], p 3e-13 | -2.0, -4.0, -7.8 |
| x7gm, final (2) | -2.0 [-3.5, -0.5], p 0.01 | +0.7, -4.6 |
| x7gm @3750 raw (2) | -0.2 [-1.7, +1.3], p 0.8 | +2.2, -2.6 |
| CA10k | -2.6 [-3.7, -1.5], p 2e-6 | -3.1, -3.1, -1.5 |
| x7 | -2.7 [-4.0, -1.4], p 1e-5 | +1.3, -2.7, -6.7 |

So the answer to "which checkpoint performs best" is still Stage 7's CA10k@2500 raw weights (44.0
± 2.0 held-out), and the difference to the Stage 8 selection is real (p 4e-6, 2,459 faults). The
selection was stable under resampling of R8 and still wrong: stability of a validation ranking is
not evidence that it ranks the right way. The seed spread of the selected configuration (+0.7 and
-7.6 against the baseline) is itself larger than most differences between configurations.

Per R8 circuit (techmap, `tables.md` section 5) gatesmix's R8 advantage comes from the small ISCAS-89
control circuits (s386 73.0 vs CA10k 61.5, s1488 52.7 vs 44.5); on the three largest (s13207,
s15850, b14) every model is within a few points, and b14 (depth 108) is at 13 to 17% for all.

## 6. What causes the c7552 and c6288 failures

`scripts/stage8_failures.py` takes every sampled held-out fault of c7552 and c6288, the model's
vector (threshold 0.5, as every evaluation), and simulates each (fault, vector) pair exactly in its
own lane of a bit-parallel pass (checked against `simulate.detects` pair by pair in the tests).
Each miss falls in exactly one of two classes, by construction:

* **never activated**: the good value on the faulted line equals the stuck value, so the fault is
  invisible under this vector;
* **activated, not propagated**: the line is flipped but the difference dies before any primary
  output. For these the lane also records how close the error got: the fewest hops from any line
  carrying the error to a primary output, against the fault site's own distance.

Cross-cut: **close to a detecting vector**, tested exhaustively: does any single-input change of
the vector detect the fault (all 207 / 32 inputs tried), and on c6288 any two-input change (all
496 pairs). There is no "other" class: exact simulation decides every miss. The diagnosis ran after
the Stage 8 selection was frozen and feeds no selection.

Misses split by exact simulation (`tables.md` section 6; seeds averaged):

| model | circuit | detected | misses never activated | activated, not propagated | misses 1 flip from detection | within 2 flips |
|---|---|---|---|---|---|---|
| Stage 7 selected, CA10k@2500 raw (3) | c7552 | 30.9 ± 3.9 | 34.1 ± 2.0 | **65.9 ± 2.0** | 37.5 ± 2.4 | |
| CA (3) | c7552 | 26.6 ± 4.6 | 39.6 ± 7.3 | 60.4 ± 7.3 | 34.0 ± 5.9 | |
| gatesmix (3) | c7552 | 26.8 ± 4.5 | 43.1 ± 7.8 | 56.9 ± 7.8 | 38.2 ± 9.4 | |
| Stage 7 selected (3) | c6288 | 50.8 ± 3.2 | **72.3 ± 2.7** | 27.7 ± 2.7 | **82.8 ± 7.1** | **97.7 ± 2.0** |
| CA (3) | c6288 | 49.4 ± 2.9 | 69.2 ± 5.4 | 30.8 ± 5.4 | 92.4 ± 1.8 | 99.1 ± 0.8 |
| gatesmix (3) | c6288 | 46.8 ± 3.6 | 74.0 ± 2.6 | 26.0 ± 2.6 | 58.5 ± 38.3 | 88.0 ± 16.2 |

**c7552: mostly propagation, tied to how many inputs must be coordinated.** Two thirds of the
Stage 7 selected model's c7552 misses excite the fault and then lose it. For those, the error
covers a median 41% of the distance from the fault site to the nearest output (sites about 12 hops
out) and never gets within one hop of an output. Only 37.5% of misses are one input flip from a
test. Inside c7552, detection falls steeply with the number of care bits in PODEM's test cube
(Spearman -0.61; faults needing at most 11 specified inputs: 63% detected; more than 39: 11%),
while the site's depth barely matters (-0.08). So c7552's failures are faults whose test needs many
inputs set together to sensitize a long path, on a circuit with 207 inputs (training has at most 65).

**c6288: mostly activation, and almost right.** 72% of misses never excite the fault, and the
not-propagated ones die at the site (median 0% of the distance covered). Yet 83% of misses are one
input flip from a test and 98% within two flips: the vector is nearly correct, it just does not
put the faulted net at the opposite value. Care-bit count does not predict anything here (-0.06;
c6288 tests need 23 to 27 of 32 inputs almost uniformly); shallow sites are easier (65% vs 44%).

**The four c6288 hypotheses, each against a controlled comparison:**

| hypothesis | controlled comparison | result | verdict |
|---|---|---|---|
| depth (240 levels in techmap) | the SAME faults in the native netlist (NOR cells kept, 121 levels), scored by models whose NAND / NOR cells are trained | gatesmix (3 seeds): 46.8 -> 45.2, -1.6 [-5.6, +2.3], n.s.; x7gm +1.1 [-2.8, +5.1], n.s. (CA -7.6, confounded by its untrained NOR cells) | **not supported**: halving the depth on the same faults changes nothing |
| multiplier function / size | generated array multipliers (AND + full adders) at 4 to 16 bits, 16x16 = c6288's function and width, built in Stage 8 and never trained on | Stage 7 selected: 94% (4x4, train) ... 88% (12x12, V7) ... **86% (16x16, new, depth 89)** vs **51% on c6288** | **not supported**: the same function at the same size is easy |
| input coordination | care bits per test, and near-miss distance | care bits uncorrelated with detection (-0.06); 98% of misses within 2 flips | partly: a few inputs are wrong, not many |
| training-distribution mismatch (implementation) | what is left: c6288 is 2,128 NOR + 256 AND cells (techmap: OR + NOT), a NOR-array full-adder structure unlike any training or generated circuit | consistent with every comparison above | **the supported explanation**, by elimination; not yet tested directly |

So c6288 is hard because of HOW it is built, not what it computes or how deep its graph is: the
same faults at half the depth are no easier, and the same multiplication built from AND + XOR full
adders is detected 35 points more often. A direct test (train with NOR-array arithmetic, or score a
re-synthesized c6288 whose adders are XOR-based) is the obvious next experiment; it was not run.



## 7. Levers: longer training, structural diversity, gate-mix, and both

Same encoder, head, loss, optimizer and batch everywhere; only the data and the step count change.
Compute is wall-clock training minutes on the box that ran each condition (comparable only within
a wave: Stage 8's four runs shared one box, two per T4, with evaluation jobs alongside).

| lever (seeds) | steps | training examples | examples drawn | training minutes | held-out techmap | held-out gates | familiar | R (R8) |
|---|---|---|---|---|---|---|---|---|
| CA, 5k (base) (3) | 5,000 | 15,656 | 320,000 | 113 ± 4 (Stage 6 box) | 37.9 ± 1.9 | 25.4 ± 1.7 | 62.8 ± 1.4 | 37.0 ± 3.4 |
| longer: CA, 10k (3) | 10,000 | 15,656 | 640,000 | 206 ± 2 (Stage 6.5 box) | 41.4 ± 2.9 | 25.3 ± 0.8 | 67.8 ± 2.5 | 42.1 ± 2.0 |
| diversity: x7 (3) | 5,000 | 23,898 | 320,000 | 152 ± 13 (Stage 7 box) | 41.3 ± 2.0 | 23.1 ± 1.4 | 58.2 ± 1.6 | 41.2 ± 2.8 |
| gate-mix: gatesmix (3) | 5,000 | 15,656 | 320,000 | 118 (S7), 127, 127 (S8) | 39.4 ± 0.9 | 47.0 ± 3.5 | 65.4 ± 2.6 | 44.8 ± 1.2 |
| both: x7gm (2) | 5,000 | 23,898 | 320,000 | 134, 136 (S8) | 41.0 ± 2.5 | 46.0 ± 0.0 | 57.5 ± 2.3 | 42.1 ± 3.2 |

| held-out techmap, paired | seed pairs | difference | per seed | registered H4 rule (CI excludes 0 and every seed agrees) |
|---|---|---|---|---|
| x7 - CA (same steps) | 3 | +3.3 [+2.0, +4.6], p 4e-8 | +6.4, +1.0, +2.6 | met |
| gatesmix - CA (same steps) | 3 | +1.4 [+0.1, +2.7], p 0.02 | +3.1, -0.3, +1.5 | not met (one seed negative) |
| x7 - gatesmix | 3 | **+1.9 [+0.8, +3.0], p 0.001** | +3.3, +1.3, +1.1 | **met** |
| x7 - CA10k (half the steps) | 3 | -0.1 [-1.4, +1.1], p 0.9 | +4.4, +0.4, -5.2 | not met |
| gatesmix - CA10k | 3 | -2.0 [-3.2, -0.8], p 7e-4 | +1.1, -0.9, -6.3 | not met (sign varies) |
| x7gm - CA10k | 2 | +1.2 [-0.3, +2.6], p 0.1 | +3.8, -1.5 | not met |
| x7gm - x7 | 2 | -1.2 [-2.7, +0.1], p 0.09 | -0.6, -1.9 | not met |
| x7gm - gatesmix | 2 | +1.1 [-0.3, +2.4], p 0.1 | +2.7, -0.6 | not met |

* **On the techmap test, structural diversity is the most reliable lever at fixed steps.** x7 beats
  the base by 3.3 points in every seed and beats gate-mix by 1.9 in every seed. It matches doubling
  the steps (CA10k) at half the steps; it does not beat it.
* **On gate-level netlists only gate-mix works.** Diversity and longer training leave held-out
  gates-flow detection at 23 to 25%, because neither shows a NAND / NOR / XNOR cell; gatesmix lifts it
  to 47.0 ± 3.5.
* **Combining them (x7gm) gives each partial credit and wins nothing significantly** at two seeds:
  techmap between x7 and gatesmix, gates near gatesmix. It costs about 7% more per step than
  gatesmix on the same box (1.61 against 1.52 s per step).
* So no single lever is "most reliable" for both targets. Which lever to pull depends on whether
  the deployment netlist uses a richer cell library than training; the honest summary is diversity
  for structure, cell coverage for vocabulary, and neither substitutes for the other.

## 8. Compute

| work | where | wall clock |
|---|---|---|
| box setup (clone, PyG, Yosys 0.69+274, Stage 4 / 6 data) | 4 vCPU | 7 min |
| rebuilds (gates / aig flows and maps, X7, V7, V7 derived, re-flow, ISCAS maps), R8, diagnostic multipliers | 2 workers | about 45 min, alongside training |
| four 5,000-step runs (two gatesmix, two x7gm), two per T4 | 2 x T4 | 127 to 136 min each (1.52 to 1.63 s per step) |
| R8 scoring, 90 old + 28 new checkpoints (+ R8 gates for 22) | GPU + CPU | 35 to 75 s per checkpoint |
| Stage 7 reproduction (43,877 faults re-scored) | 1 worker | 18 min |
| test / flows / failure diagnosis of the Stage 8 checkpoints | 4 workers | about 20 min |
| total, first notebook cell (04:49 UTC) to final tables (07:41 UTC) | | 2 h 52 min |

All jobs, their logs and exit codes are in `results/stage8/logs/`; `mon.txt` logs load, memory and
GPU every two minutes (peak load average 9 on 4 vCPUs during the rebuild phase; never short of memory).
Checkpoint md5s are in every result record (`md5`) and in `audit.json`.


## Tests

`tests/test_stage8.py` (14 tests): the full-scan cut (one evaluation of the core equals one clock
of a toy sequential circuit for every state and input); the registered R8 list, near-duplicates
excluded, files parse and are combinational after the cut; R8 shares no circuit with any other
pool (and the pool audit found no shared fingerprint); every R8 fault belongs to its own flow's
netlist and its PODEM target detects it there (no cross-flow mapping); x7gm = gatesmix + X7 and
gatesmix is Stage 7's exact list; no test, validation, V7 or R8 circuit in any Stage 8 training set,
wire sites and fault keys disjoint from the familiar test and validation sets; **the gate-weight
mechanism** (a cell type absent from training keeps its input column and phi rows bit-exact through
training, and moves once the type appears); Stage 7 best and raw checkpoints load strictly;
evaluation is deterministic, leaves every weight and the checkpoint file unchanged and creates no
gradient; R is circuit-macro and selection reads R8 records only and refuses a record holding a
test set; test / flows modes and the failure diagnosis refuse to run before `selection.json`; the
Stage 8 trainer scores no test set; the diagnosis lanes equal `simulate.detects` pair by pair and the
flip search equals brute force.

Two bugs in my own new tests were found by running them, and are worth recording: a split check at
node level instead of the split's wire level (section 1), and a toy training split that overlapped,
which the trainer's own leak guard refused ("split leak"). Both were test bugs, fixed in the tests.

**Full suite on the box after all Stage 8 changes: 1,076 passed, 2 failed, 1 skipped (18.6 minutes, Yosys 0.69+274).** The two failures are the known `test_depth_matches_the_iscas85_sweep[c432-nand-41]` and `[c432-gates-27]` (ABC's NAND / gates mapping changed between Yosys 0.69+24 and 0.69+59, Stage 7 section 1); their expected values were not changed. The skip is Stage 7's vocab-data isolation test (`test_stage7.py:261`, "Stage 7 datasets not built"): it needs Stage 7's native training data, which this box did not rebuild because vocab was not retrained here. No new failure: Stage 7 ended at 1,063 passed + the same 2; Stage 8 adds 14 tests.

## 9. Negative results, limitations, and what to do next

Negative results:

* **R8 selection failed on the blind pool.** The registered rule picked a checkpoint 3.5 points
  worse than the existing baseline, with a 93% bootstrap "win". The older-checkpoint correlation
  (+0.62 within CA) did not survive blind checkpoints (-0.51).
* **Gate-mix's techmap gain is small.** Stage 7's one-seed +2.1 over CA became +1.4 [+0.1, +2.7]
  at three seeds, and gatesmix is 2.0 points below CA10k on techmap.
* **Combining diversity and gate-mix did not add up** (x7gm, two seeds): no comparison passes H4.
* **No validation metric orders the snapshots of one run** (Kendall tau -0.14 to +0.07 for every
  metric tried).

Limitations:

* **Budget.** Four runs in one wave: x7gm has two seeds, and there is no restructuring-only control
  (gates-flow netlists with NAND / NOR split, "gates-dec mix"). vocab (vocabulary without
  restructuring, three seeds) is the gate-aware control used.
* **The held-out circuits are not pristine.** They have been scored in every stage since Stage 4;
  only the 28 Stage 8 checkpoints were scored on them blind, and those come from four runs of two
  recipes, so the blind correlation rests on four runs (its interval is wide: [-0.71, +0.12]).
* **The Stage 8 selection has two seeds**, because Stage 7 scored only best-so-far weights of its own
  snapshots on validation (gatesmix seed 0's raw weights at 2,500 were never in the pool).
* **R8 is control logic.** ISCAS-89 / ITC'99 cores are FSM-and-datapath control circuits with no XOR;
  none is as deep as c6288 (R8 max 108 levels, c6288 240). Full-scan cores are the ATPG target, but
  they are not the sequential circuits.
* **One Yosys build** (0.69+274) for all data; the gates flow is ABC-dependent (Stage 7 section 1).
* Training minutes are comparable only within a wave.

What to do next (Stage 9 recommendation; not started):

1. **Do not start PPO or adversarial MARL yet.** The selection step cannot yet see gains of the size
   those methods would produce, and it inverted on the last blind test.
2. **Make the test distribution and the validation distribution share their cell vocabulary.** The
   inversion happened exactly between recipes that differ in cell vocabulary. A validation tier for
   gate-level transfer should be scored in the same flows as the target (techmap AND gates), and
   selection should be done per deployment flow, not on one number.
3. **Grow the blind pool before trusting any selector.** The project now has R8 and V7 as
   family-level signals; a selector should be accepted only after it ranks checkpoints from at least
   eight to ten new runs correctly, scored blind.
4. **For c6288-type failures, the evidence points at the netlist implementation, not the function**
   (section 6): train on NOR-based arithmetic implementations, or search; neither more steps nor
   more generated families moved c6288.

<!-- REPRODUCE-START -->
## Reproduce

```
# a Kaggle box (2 x T4), OSS CAD Suite 2026-10-10 (Yosys 0.69+274), from prototype/
bash box/setup.sh                                  # clone, PyG 2.8.1, Yosys, Stage 4 / 6 data (7 min)
# the job queue: box/worker.sh with Q=/kaggle/working/q8 LOG=/kaggle/working/logs8, two workers per
# GPU for training ('^2') and two for builds / scoring ('^0'); box/feeder8.sh feeds box/jobs8/*.job
# from main; box/pusher8.sh pushes results to kaggle-xfer; box/mon8.sh logs load / memory / GPU
python scripts/stage65_flow_build.py --flow gates --jobs 2      # and aig; then stage65_flow_map.py
python scripts/stage7_build.py --what x7 / v7 v7der / reflow iscas_maps --jobs 2
python scripts/stage8_build.py --what audit r8 --jobs 2         # R8 (18 full-scan cores), pool audit
python scripts/stage8_build.py --what diag --jobs 2             # 14x14, 16x16 generated multipliers
F="--head independent --loss care --surrogate 0.1 --surrogate-sim cpu --surrogate-one-circuit"
python scripts/stage8_train.py --data gatesmix -- $F --steps 5000 --snapshots 1250,2500,3750 --seed 1   # and 2
python scripts/stage8_train.py --data x7gm -- $F --steps 5000 --snapshots 1250,2500,3750 --seed 0       # and 1
python scripts/stage8_eval.py --mode r8 --rep techmap [--only REGEX] [--shard i/n]    # validation
python scripts/stage8_eval.py --mode val7 --only '^s8/' --sets '^(val$|synval:|v7:techmap:)'
python scripts/stage8_select.py                                  # -> results/stage8/selection.json
python scripts/stage8_eval.py --mode test --only '^s8/'          # refuses before selection.json
python scripts/stage8_eval.py --mode flows --only '^s8/...gatesmix|x7gm$'
python scripts/stage8_failures.py --ids ...                      # refuses before selection.json
python scripts/stage8_repro.py; python scripts/stage8_audit.py
python -m pytest -q tests/
python scripts/stage8_report.py                                  # -> results/stage8/tables.md
```

Every job file and every job's log is in `results/stage8/logs/` (`*.job`, `*.txt`, `*.done`
holding the exit code; `mon.txt` is the box monitor).

## Files

* `Stage8.md` (this report), `results/stage8/tables.md` and `summary.json` (generated),
  `results/stage8/protocol.md` (pre-registration).
* `results/stage8/{r8_techmap,r8_gates,val7,test,flows,failures}/*.json`: per checkpoint, per set,
  detection bits (and activation bits on R8 and test); `selection.json`, `repro.json`, `audit.json`,
  `audit_pools.json`, `build_r8.json`, `build_diag.json`.
* `results/stage8/runs/*.json`, `results/stage8/ckpt/`: the four Stage 8 runs and their snapshots.
* Code: `src/real8.py`, `scripts/stage8_*.py`, `box/{feeder8,pusher8,mon8}.sh`, `box/jobs8/`,
  `tests/test_stage8.py`; `circuits/real8/raw/` holds the 18 vendored .bench files,
  `circuits/real8/` their full-scan cores, `circuits/diag8/` the diagnostic multipliers.
<!-- REPRODUCE-END -->
