# Stage 9: Targeted generalization improvements (one activation term)

```
(circuit, fault) -> topological encoder -> PI head -> one vector                  gatesmix, unchanged
Task 1   re-score the committed CA / Stage 7 selected / gatesmix checkpoints, per fault
Task 2   gatesmix reused (not retrained); does it train NAND / NOR / XNOR; same-seed retrains
Task 3   every held-out miss split by exact simulation: never activated / activated, not propagated
Task 4   ONE change: + 0.1 x -log P(fault activated), from the soft simulator's own pass
Task 5   validation (R8 techmap + gates), selection frozen, then the blind test by circuit / flow / difficulty
judged by exact single-fault simulation, per fault, every number                    ALWAYS
```

Stage 8 left gatesmix as the multi-flow model (held-out gates-flow detection 25.4 -> 47.0) and
named two problems: gate-type coverage (now trained) and fault activation / input coordination.
Stage 9 keeps the encoder, the head, the data and the recipe, and adds one loss term aimed at the
second problem. No PPO, no adversary, no new architecture.

Every generated table is in `results/stage9/tables.md` (from `scripts/stage9_report.py`, which
reads only result files). The pre-registration is `results/stage9/protocol.md`: the plan (commit
49c58a1, before any Stage 9 run took a step), addendum 1 (fa24890, after the pilot, before any
added run existed) and addendum 2 (3eab652, after the first box was lost).

Labels: **[established]** = a committed result from an earlier stage, quoted; **[reproduced]** =
recomputed in Stage 9 from committed files; **[new]** = measured in Stage 9 under the registered
protocol; **[exploratory]** = new, but not a registered test, or with fewer runs than the claim
would need.

## 0. The answers

"Held-out" is the 2,459 sampled faults of c2670, c3540, c5315, c7552 and c6288 (techmap), the final
test, pooled. "Gates held-out" is each of those circuits' own faults in the abc multi-gate flow.
"Familiar" is the 984 unseen faults of the six ISCAS training circuits. R8 is Stage 8's validation
tier (18 ISCAS-89 / ITC'99 full-scan cores), scored in techmap and in gates. Paired tests are per
fault and seed-matched: a 95% bootstrap interval of the seed-averaged difference, plus an exact
McNemar test. A "two-level" interval resamples whole training runs as well as faults.

1. **Did gate-mix behaviour reproduce?** **Yes, exactly, as scoring** [reproduced]. Nine committed
   checkpoints were re-scored on a fresh box. That gave **0 mismatches** in 30,987 test faults,
   344,583 flow-set faults and every R8 record that has a committed reference. CA 37.9, Stage 7
   selected 44.0, gatesmix techmap 39.4, gates 47.0, R8 techmap 44.8 and R8 gates 54.1 all came
   out as committed. NAND, NOR and XNOR parameters move in every gatesmix and act checkpoint.
   **Training does not reproduce at a fixed seed** [new]. The same code, data, seed and schedule
   give R8 differences of up to 4.2 points (mean absolute gap 1.9 over 14 same-seed checkpoint
   comparisons), with about 22% of R8 faults scored differently. GPU message passing is
   nondeterministic. This noise floor is larger than every effect measured in this stage.
2. **What fraction of failures came from activation versus propagation?** **Propagation, except on
   c6288** [new]. These are gatesmix's held-out misses, pooled over circuits and seeds:
   - **techmap:** 44% never activate the fault and 56% are activated but not propagated;
   - **gates flow:** 40% and 60%;
   - **R8 (validation):** 33% and 67%.

   Per circuit, never-activated shares are 28% (c2670), 34% (c3540), 45% (c5315), 43% (c7552) and
   **74% (c6288)**. About half of all misses (51% techmap, 57% gates) are one input flip from a
   detecting vector. Within two flips, the c6288 misses reach 88-99% (exhaustive) and the other
   circuits 52-91% (estimated from samples).
3. **Did the coordination intervention improve validation detection beyond gatesmix?** **No**
   [new]. Registered H1, final weights on R8: act - gatesmix = **+0.27 [-0.36, +0.89]** points
   (techmap +0.25, gates +0.28; per seed +1.4, +0.1, -0.7). **H1 is not confirmed.** The intended
   effect did happen, and that is exactly why detection stayed flat:
   - **activation rose:** R8 techmap 81.9 -> 84.0, gates 85.1 -> 86.1;
   - **detection among activated faults fell:** 53.7 -> 52.8 and 63.1 -> 62.6.

   So the term turned some never-activated misses into activated-but-lost misses, not into
   detections. The pilot (+2.0 at step 1,250) passed its stop rule but sat inside the same-seed
   noise floor.
4. **Did it transfer across circuits and synthesis flows?** **Not reliably** [exploratory].
   - **Blind techmap test:** act - gatesmix = +2.2 [+1.0, +3.3] (p 4e-4). It comes from c2670
     (+5.0) and c5315 (+3.2) and from medium-difficulty faults (+4.3). But the seeds disagree
     (+2.7, -1.4, +5.3), and the two-level interval is +2.2 [-1.0, +5.2].
   - **Gates flow:** -0.1 [-1.1, +0.9], every circuit flat.
   - **Familiar faults:** -3.5 [-5.0, -2.0].
   - **Against Stage 7's selected checkpoint:** act stays 2.4 points below it on techmap.

   Validation was null and the selection had been frozen first, so the techmap number is
   reported, not acted on.
5. **What did the experiment cost?** Two Kaggle boxes (2 x T4, 4 vCPU each):
   - **First box (2 h 46 min):** rebuilds, reproduction, the pilot, three act runs (125-127 min
     each), the seed-1 rerun, and four added runs that were lost.
   - **Second box (1 h 01 min):** rebuild plus the remaining evaluation.
   - **Totals:** about 3 h 50 min of wall clock, about 7.6 T4-hours. The intervention adds no
     parameters and no inference cost. Training time per step was unchanged (1.47-1.50 s, four
     trainers on four vCPUs).
6. **What remains unresolved before PPO?** See section 8. In short:
   - a +-4-point same-seed noise floor that no single-checkpoint comparison or selection survives;
   - checkpoint selection, which nothing validated can do within one recipe;
   - propagation, the majority failure mode, which the activation term does not touch;
   - hard faults (p_rand < 1%) at 2-6%.
7. **Recommended Stage 10 PPO starting checkpoint.** By the registered rule (validation only):
   **gatesmix seed 2**, `results/stage8/ckpt/independent_care_sur0.1_1c_5000_s2_enc-topo_data-gatesmix.pt`.
   - **Hashes:** md5 and sha256 are in `results/stage9/ckpt_manifest.json`.
   - **Validation:** R8 techmap 45.6, R8 gates 53.8.
   - **Blind test:** held-out techmap 38.3, held-out gates 44.7, familiar 66.7.

   If Stage 10 targets techmap netlists only, Stage 7's selected CA10k@2500 raw weights are still
   the best held-out techmap model (44.0). But they have never seen a NAND / NOR / XNOR cell and
   score 24.7 on the gates flow.

## 1. Audit and reproduction (Task 1)

**Every committed score reproduces to the fault** [reproduced]. Both boxes were fresh Kaggle
containers. All data was rebuilt from scratch (`box/setup.sh` and the Stage 6.5 / 7 / 8 build
scripts, about 30 minutes per box). Every rebuilt build record matches the committed one per
circuit: gates and aig flow builds and maps, X7, V7, V7 derived, the re-flowed training circuits,
and the ISCAS native / gates-dec maps (`audit.json`). Nine committed checkpoints were loaded from
their committed `.pt` files (md5 identical) and re-scored: CA, Stage 7 selected CA10k@2500 raw, and
gatesmix final, three seeds each. Each per-fault bit was compared with the committed Stage 7 / 8
records:

| records | faults compared | detection mismatches |
|---|---|---|
| test (9 checkpoints) | 30,987 | 0 |
| flow sets: gates / gates-dec / native / mapped / aig / V7-derived (9) | 344,583 | 0 |
| R8 techmap + gates (every record with a committed reference) | 60,784 | 0 |
| **total** | **436,354** | **0** |

| number | committed | recomputed |
|---|---|---|
| CA, held-out techmap | 37.9 | 37.9 |
| Stage 7 selected, held-out techmap | 44.0 | 44.0 |
| gatesmix, held-out techmap / familiar | 39.4 / 65.4 | 39.4 / 65.4 |
| CA / gatesmix, held-out gates | 25.4 / 47.0 | 25.4 / 47.0 |
| gatesmix, R8 techmap / R8 gates | 44.8 / 54.1 | 44.8 / 54.1 |

**Same-seed retraining does not reproduce, and the spread is large** [new]. gatesmix was retrained
on the first box with the identical code path, data list, seed and schedule: seed 1 to step 1,250,
and seed 0 to step 3,750 before the box was lost. The loss curves agree to the third decimal (seed
1: train loss 0.3501 vs 0.3515 at step 1,250). The checkpoints do not:

| same seed, same code, same data | R8 techmap: retrained / committed | R8 gates: retrained / committed | R8 faults scored differently |
|---|---|---|---|
| seed 1, step 1,250, raw | 39.3 / 43.3 (-4.0) | 50.1 / 50.2 (-0.1) | 757 + 841 of 7,154 |
| seed 0, step 1,250 | 45.1 / 40.9 (+4.2) | 45.8 / 44.7 (+1.1) | 777 + 781 |
| seed 0, step 2,500, best-so-far / raw | 45.3 / 44.4 (+1.0); 44.8 / 42.5 (+2.4) | 51.6 / 50.7 (+1.0); 51.4 / 51.6 (-0.2) | 854 + 829; 864 + 857 |
| seed 0, step 3,750, best-so-far / raw | 44.7 / 43.8 (+0.9); 45.8 / 43.1 (+2.7) | 53.4 / 50.8 (+2.7); 53.5 / 54.2 (-0.7) | 820 + 835; 806 + 837 |

Mean absolute gap 1.9 points, max 4.2, signs mixed. The data record is identical (the trainer
asserts it), and the curves diverge from the first evaluation on. Both point at nondeterministic
GPU scatter-adds in the message passing, not at a code or data difference. A seed-matched pair
therefore shares its initial weights and its batch order, but not its training noise. A
fault-level interval does not cover that noise. Across the three act / gatesmix seed pairs, about
1,280 R8 faults flip in each direction (12% of 10,716), for a net change of +25 (techmap) and +29
(gates).

## 2. The gatesmix baseline (Task 2)

gatesmix was reused, not retrained. Its committed checkpoints reproduce exactly (section 1), and
Stage 8 had already measured it at three seeds [established]: gates held-out 47.0 +- 3.5 (+21.6
over CA), techmap +1.4 over CA, familiar 65.4. Every Stage 9 run asserted that its training list
equals Stage 8's record byte for byte (15,656 examples, 58 circuits).

**NAND / NOR / XNOR receive training signal** [reproduced]. The table gives the largest change of
each cell type's input-projection column from its exact initial value. The initial weights were
rebuilt from each checkpoint's seed (`audit.json`).

| checkpoint | NAND | NOR | XNOR | AND | of the three, still at init |
|---|---|---|---|---|---|
| gatesmix seeds 0 / 1 / 2 | 0.31 / 0.26 / 0.37 | 0.41 / 0.36 / 0.33 | 0.43 / 0.51 / 0.55 | 0.15 / 0.20 / 0.17 | none |
| act seeds 0 / 1 / 2 | 0.27 / 0.28 / 0.49 | 0.44 / 0.44 / 0.39 | 0.43 / 0.41 / 0.41 | 0.16 / 0.24 / 0.19 | none |

CA, CA10k and x7 keep all three exactly at init [established, Stage 8]. Techmap and gates-flow
numbers are kept separate everywhere below.

## 3. Failure diagnosis (Task 3)

`scripts/stage9_failures.py` runs Stage 8's exact per-lane diagnosis unchanged on every sampled
held-out fault of all five circuits, in techmap and in the gates flow. The models are gatesmix and
act (3 seeds each) and the Stage 7 selection (3 seeds). Each miss is either "never activated" (the
good value on the faulted line equals the stuck value) or "activated, not propagated". Exact
simulation decides every miss, so there is no third class. The cross-cuts:

- **1 flip:** every single-input change is tried.
- **2 flips:** exhaustive on c6288 (32 inputs, all pairs). Elsewhere it is estimated from a fixed
  sample of 20 misses per circuit that no single flip fixes, with random.Random(0) choosing them.

It ran after `selection.json` was frozen and feeds no choice. These are gatesmix misses (3 seeds,
`tables.md` section 8):

| circuit | techmap: detected | never activated | not propagated | 1 flip | within 2 | gates: detected | never activated | not propagated | 1 flip | within 2 |
|---|---|---|---|---|---|---|---|---|---|---|
| c2670 | 43.0 | 28 | 72 | 46 | 69 (est.) | 52.3 | 30 | 70 | 37 | 52 (est.) |
| c3540 | 29.9 | 34 | 66 | 57 | 86 (est.) | 26.4 | 33 | 67 | 53 | 90 (est.) |
| c5315 | 49.9 | 45 | 55 | 58 | 82 (est.) | 56.8 | 33 | 67 | 72 | 91 (est.) |
| c7552 | 26.8 | 43 | 57 | 38 | 71 (est.) | 37.3 | 40 | 60 | 46 | 85 (est.) |
| c6288 | 46.8 | **74** | 26 | 59 | 88 (exh.) | 61.7 | **72** | 28 | 89 | 99 (exh.) |
| pooled | | **44** | **56** | 51 | | | **40** | **60** | 57 | |

The reading:

- **Propagation is the larger failure mode** on four of the five circuits and in both flows. A
  fault is excited and the error dies on the way to an output.
- **c6288 is the exception:** about three quarters of its misses never excite the fault. Yet 59-89%
  of those misses are one flip from a test, and 88-99% are within two. That is the Stage 8 picture
  [established], now confirmed in the gates flow.
- **c7552 has the fewest near misses** (38-46% one flip). This matches Stage 8's finding that its
  tests need many coordinated inputs.
- **Validation agrees:** on R8, 33% of gatesmix's misses are never activated and 67% are activated
  but not propagated (techmap and gates alike).

With act, the never-activated share of misses falls in every pooled comparison: techmap 44 -> 42,
gates 40 -> 35, R8 33 -> 29 / 30. Total misses barely change (techmap 4,473 -> 4,311, gates 3,929 ->
3,937, over 3 x 2,459 faults). These counts are correlations across trained models, not
interventions on faults. They show what moved, not why.

## 4. The intervention (Task 4)

**What was inspected.** The loss has two terms:

- **care-bit BCE:** each PI bit is scored on its own, averaged per example;
- **0.1 x -log(s + 1e-6):** s is the soft simulator's detection probability (`src/soft_sim.py`).

The surrogate is the only term that couples the inputs, because it depends on every PI probability
through the circuit. For a fault that is never activated, s is about a x q (a the activation
probability, q the propagation factor). Once s < 1e-6 the eps floor flattens its gradient exactly
where the vector is wrong at the fault site. Stage 8 had measured 72% never-activated among c6288's
misses and about a third among gatesmix's R8 misses [established].

**The change (one).** `--activation 0.1` adds 0.1 x mean(-log(a + 1e-6)), where a = P(good value on
the faulted net != stuck value). It is read from the good half of the fault node's own state in the
same soft-sim pass (`SoftCircuit.detect_and_activation`), on the same one-circuit subset of the
batch as the surrogate.

- **Cost:** zero new parameters (22,673, the same as gatesmix), no new labels (the stuck value is
  part of the fault), no extra simulation, no change at inference.
- **Correctness:** at binary inputs a equals exact activation. That is tested exhaustively on c17,
  on 600 c432 pairs, and exactly at fractional inputs on a fanout-free toy. The surrogate s is
  bit-identical with and without the term (tested).
- **Weight:** 0.1, fixed a priori as the surrogate's own weight, not tuned.
- **Pairing:** the same seed gives the same initial weights and the same batch sequence as the
  gatesmix run of that seed.

**Pilot (registered stop rule).** Step 1,250, raw weights, R8, act - gatesmix (seed-matched):

| seed | R8 techmap | R8 gates | activation rate, techmap | activation rate, gates |
|---|---|---|---|---|
| 0 | 43.0 vs 40.9 (+2.1) | 51.6 vs 44.7 (+6.8) | 83.1 vs 79.4 | 83.7 vs 78.8 |
| 1 | 43.1 vs 43.3 (-0.2) | 52.1 vs 50.2 (+1.9) | 79.4 vs 80.2 | 81.2 vs 80.1 |
| 2 | 41.7 vs 40.4 (+1.3) | 47.1 vs 46.9 (+0.2) | 79.0 vs 77.2 | 78.8 vs 79.0 |

D = +2.0 (techmap +1.0, gates +3.0) > 0, so the rule said **continue**. But the same-seed gatesmix
retrain moved R8 techmap by 4.0 points on its own at the same step. The pilot passed its rule; it
was not evidence of an effect.

**Training.** The term did what it was built to do in training. The training-batch soft
activation probability rose to 0.80 at step 1,250 and 0.88 at the end. The share of
gradient-clipped steps also rose: 0.44-0.61, against 0.42 for gatesmix at step 1,250. Best steps on
familiar validation were 2,500, 3,250 and 5,000. Each run took 125-127 minutes (1.47-1.50 s per
step).

## 5. Validation, selection and the protocol addenda (Task 5)

**Validation (registered H1): no improvement** [new]. Final weights, R8, seed-matched:

| | R8 techmap | activation | detected / activated | R8 gates | activation | detected / activated |
|---|---|---|---|---|---|---|
| gatesmix (3 seeds) | 44.8 +- 1.2 | 81.9 | 53.7 | 54.1 +- 0.7 | 85.1 | 63.1 |
| act (3 seeds) | 45.0 +- 1.4 | 84.0 | 52.8 | 54.4 +- 2.0 | 86.1 | 62.6 |
| act - gatesmix | +0.25 [-0.65, +1.18] | +2.1 | -0.9 | +0.28 [-0.65, +1.19] | +1.0 | -0.5 |

The mean over the two flows is **+0.27 [-0.36, +0.89]**, per seed +1.4 / +0.1 / -0.7. **H1 is not
confirmed.** The two-level interval, which also resamples runs, is wider: [-0.84, +1.43]. The act
snapshots never pulled ahead on R8 either. Seed means of the raw weights at 1,250 / 2,500 / 3,750
steps were 42.6 / 45.1 / 44.1 (techmap) and 50.2 / 54.7 / 54.9 (gates).

Secondary validation (registered as secondary, no decision), act vs gatesmix:

- V7 techmap 74.0 vs 73.2, V7 gates 69.3 vs 69.1, V7 aig 60.1 vs 54.9;
- familiar validation 62.6 vs 64.7.

**Selection.** The registered rule wrote `selection.json` at 18:41 UTC, before any final act
weights were scored on test. H1 was false, so the rule picked **gatesmix**, seed 2 (highest mean of
R8 techmap and gates, 49.7).

**Addendum 1 (after the pilot).** The same-seed retrain had shown a 4-point noise floor. So the plan
was to retrain five gatesmix seeds on the same box, add act seeds 3-4, test a two-level H1b, and
apply a stricter Stage 10 rule (act only if H1 and H1b both hold).

**Addendum 2.** The first box stopped between its 18:51 and 19:01 UTC pushes. The last monitor line
(18:50) shows 19.8 GB of memory free and load 8.2. The laptop session was suspended at the time, so
the cause is unverified. Everything up to 18:51 survived on the pusher branch and is merged.

- **Lost:** gatesmix-box seeds 1-2 and act seed 3 (past step 500, the last evaluation in the pushed
  logs); gatesmix-box seed 0 after its 3,750-step snapshot; act seed 4 and gatesmix-box seeds 3-4,
  which never started; and the remaining evaluation jobs.
- **Not rerun:** H1 was already false in the frozen selection, so no H1b outcome could change the
  recommendation. H1b is reported as not tested.
- **Finished on a second box** (2026-10-18, 01:03 UTC): the rest of the registered evaluation,
  after rebuilding the data. `selection.json` was not recomputed. The surviving same-box seed-0
  snapshots were scored only as noise-floor evidence (section 1).

## 6. Blind test (scored after selection.json)

Every flow, three seeds per model (`tables.md` section 7):

| model | techmap held-out | gates held-out | gates-dec | native | PI/PO-mapped gates | aig held-out | familiar |
|---|---|---|---|---|---|---|---|
| CA | 37.9 +- 1.9 | 25.4 +- 1.7 | 43.6 | 32.5 | 57.7 | 37.9 | 62.8 |
| Stage 7 selected | **44.0 +- 2.0** | 24.7 +- 1.4 | 44.8 | 37.5 | 57.1 | **42.3** | 54.3 |
| gatesmix | 39.4 +- 0.9 | **47.0 +- 3.5** | **47.2** | **39.3** | 72.4 | 41.8 | **65.4** |
| act | 41.6 +- 2.8 | 46.9 +- 2.5 | 46.5 | 38.7 | **76.0** | 41.0 | 61.9 |

| act - gatesmix | techmap held-out | gates held-out | gates-dec | native | PI/PO-mapped | aig | familiar |
|---|---|---|---|---|---|---|---|
| paired, faults | **+2.2 [+1.0, +3.3]**, p 4e-4 | -0.1 [-1.1, +0.9] | -0.8 [-1.8, +0.3] | -0.6 [-1.7, +0.6] | +3.6 [+2.7, +4.6] | -0.8 [-1.9, +0.3] | **-3.5 [-5.0, -2.0]** |
| two-level (runs + faults) | +2.2 [-1.0, +5.2] | -0.1 [-4.5, +4.0] | -0.8 [-5.3, +3.8] | -0.6 [-4.4, +3.1] | +3.6 [-0.4, +7.6] | -0.8 [-4.7, +2.7] | -3.5 [-7.5, +0.5] |

**By circuit**, act - gatesmix, paired:

- **techmap:** c2670 +5.0 [+2.7, +7.2], c3540 -0.1, c5315 +3.2 [+0.5, +6.0], c7552 +2.2
  [-0.1, +4.5], c6288 +0.6;
- **gates:** -0.5, -0.7, -1.1, +0.1 and +1.6, all with intervals spanning 0.

**By difficulty**, act - gatesmix, with p_rand taken from Stage 7's `prand.json`:

| faults by p_rand | techmap | gates |
|---|---|---|
| hard (< 1%) | -1.3 [-3.5, +0.7]; detection 4.9 vs 6.2 | +1.1 [-0.3, +2.7]; detection 3.4 vs 2.3 |
| 1% to 10% | **+4.3 [+2.3, +6.3]** | -1.4 [-3.3, +0.6] |
| 10% or more | +1.7 [+0.1, +3.3] | +0.3 [-1.2, +1.7] |

Put together, there is a fault-level gain on the techmap test, concentrated in two circuits and in
medium-difficulty faults. It comes with a familiar-set loss and nothing on any other flow. The
seeds disagree, and the interval that includes run-to-run noise spans zero. This is a pattern
worth one more look, not a result [exploratory]. Validation had already decided against it.

## 7. Compute

| box | wall clock | what ran |
|---|---|---|
| first (2026-10-17 16:05 to 18:51 UTC) | 2 h 46 min | setup 7 min; rebuilds 52 min on 2-3 CPU workers alongside training; reproduction (test 15 min, flows 75 min, R8 19 min); pilot 20 min; seed-1 rerun 42 min; act seeds 0-2 125-127 min each, two per T4; R8 scoring 7-14 min per shard; four added runs (lost) |
| second (2026-10-18 01:03 to 02:04 UTC) | 1 h 01 min | setup 8 min; rebuilds 26 min; act test 6 min, flows 6-10 min; diagnosis 14 min per three checkpoints; V7 9 min; noise-floor R8 10 min; full suite 13 min |

That is about 3 h 50 min of wall clock and about 7.6 T4-hours, the GPUs shared with CPU work throughout.
The 4 vCPUs, not the GPUs, set the pace: the soft simulator runs on the CPU. Peak load was 9.7 on
the first box (mean GPU utilisation 50%) and 6.9 on the second, which was evaluation only (8%).
Per-job durations, exit codes and two-minute load / memory / GPU logs are in
`results/stage9/logs_box1/` (first box) and `results/stage9/logs/` (second box).

## Tests

`tests/test_stage9.py` (8 tests) covers:

- activation equals exact simulation at binary inputs (c17 exhaustive, 600 c432 pairs);
- the detection output is bit-identical with and without the activation output, at fractional
  inputs;
- activation is exact at fractional inputs on a fanout-free toy;
- the activation loss has a finite, non-zero gradient;
- `Surrogate.parts` returns exactly `__call__`'s surrogate loss;
- the trainer refuses `--activation` without `--surrogate`;
- `--activation 0` leaves every earlier run name unchanged.

The Stage 9 gate (`test_stage9.py`, `test_soft_sim.py`, `test_stage45_harness.py`) passed on the
first box before any training: 32 passed. **Full suite on the second box after all Stage 9 changes:
1,084 passed, 2 failed, 1 skipped (12 min 45 s, Yosys 0.69+274).** The two failures are the known
`test_depth_matches_the_iscas85_sweep[c432-nand-41]` and `[c432-gates-27]` (ABC's mapping changed
between Yosys nightlies 0.69+24 and 0.69+59, Stage 7 section 1); their expected values were not
changed. The log does not name the one skip; as in Stage 8 it is presumably Stage 7's vocab-data
isolation test (`test_stage7.py:261`, "Stage 7 datasets not built"), whose data was not rebuilt.
Stage 8 ended at 1,076 passed with the same 2 failures and 1 skip; Stage 9 adds 8 tests.

## 8. What remains unresolved before PPO, and the Stage 10 starting checkpoint

1. **Training noise is larger than the effects being chased.** The same seed, code and data move
   R8 by up to 4.2 points and flip about 22% of R8 faults. Any PPO comparison needs several
   seeds per arm and a run-level interval, or deterministic kernels. Deterministic scatter in PyG,
   or a CPU reference run, would make a seed a real pairing.
2. **Selection within a recipe is still unsolved.** R8 separates recipes [established, Stage 8]
   but does not order checkpoints of one recipe. Here the act snapshots moved within noise of each
   other.
3. **Propagation is the majority failure mode and nothing has targeted it.** The activation term
   moved misses from "never activated" to "activated, not propagated" without converting them.
   Exact detection is the quantity that couples activation with propagation, so a PPO reward of
   exact detection (Stage 5's one-step bandit) is the natural next lever. Stage 5 found that it
   moved familiar faults (+2.8) but not unseen circuits [established].
4. **Hard faults** (p_rand < 1%) sit at 2-6% for every model in both flows.
5. **c6288's misses are nearly right** (88-99% within two flips) but mostly never activated. That
   is a search-shaped gap, not a training-data gap [established + reproduced].
6. **Two lost pieces:** H1b, the same-box five-seed comparison, was not tested; and the act
   snapshots were not compared with re-scored gatesmix snapshots on test.

**Stage 10 PPO starting checkpoint.** Chosen by the pre-registered rule on validation only (and the
addendum rule, which gives the same answer): **gatesmix seed 2**,
`results/stage8/ckpt/independent_care_sur0.1_1c_5000_s2_enc-topo_data-gatesmix.pt`. Its scores:

- **Validation:** R8 techmap 45.6, R8 gates 53.8 (mean 49.7, the best of the three gatesmix
  finals).
- **Blind test:** techmap 38.3, gates 44.7, familiar 66.7.

Its md5 is `25936abf256f919da9bf1a936d207a77` (best step 4,000, 22,673 parameters); the sha256 and full
training arguments are in `results/stage9/ckpt_manifest.json`. Take its
own seed-2 test numbers as the PPO "before" numbers, and compare PPO runs against several gatesmix
seeds, not one: the seed-to-seed spread of the starting point (techmap 38.3-40.0, gates 44.7-51.1)
is as large as the effects in question. If the PPO target is techmap netlists only, start instead
from Stage 7's selected CA10k@2500 raw weights. They are better on that test (44.0) but blind to
NAND / NOR / XNOR (gates 24.7).

<!-- REPRODUCE-START -->
## Reproduce

```
# a Kaggle box (2 x T4), OSS CAD Suite 2026-10-10 (Yosys 0.69+274), from prototype/
# job queue as in Stage 8: box/worker.sh with Q=/kaggle/working/q9 LOG=/kaggle/working/logs9;
# box/feeder9.sh feeds box/jobs9/*.job from main (box/feeder9b.sh + box/jobs9b for the second box),
# box/pusher9.sh pushes results to kaggle-xfer, box/mon9.sh logs load / memory / GPU
bash box/setup.sh                                  # clone, PyG 2.8.1, Yosys, Stage 4 / 6 data (7 min)
# rebuilds: the box/jobs9/0[1-8]_*.job commands (gates / aig flows and maps, X7, R8, V7, maps)
python -m pytest -q tests/test_stage9.py tests/test_soft_sim.py tests/test_stage45_harness.py
F="--head independent --loss care --surrogate 0.1 --surrogate-sim cpu --surrogate-one-circuit"
python scripts/stage9_train.py --data gatesmix -- $F --activation 0.1 --steps 5000 --snapshots 1250,2500,3750 --seed 0   # 1, 2
python scripts/stage9_train.py --data gatesmix -- $F --steps 5000 --snapshots 1250 --stop-at 1250 --seed 1 --tag _rerun
python scripts/stage9_eval.py --mode r8 --rep techmap --only REGEX     # and --rep gates; validation
python scripts/stage9_pilot.py                                          # the registered stop rule
python scripts/stage9_select.py                                         # -> selection.json (H1, Stage 10 rule)
python scripts/stage9_select_b.py                                       # -> selection_final.json (addendum 1)
python scripts/stage9_eval.py --mode test --only REGEX                  # refuses s9 ids before selection.json
python scripts/stage9_eval.py --mode flows --only REGEX
python scripts/stage9_eval.py --mode val7 --only REGEX --sets '^(val$|v7:)'
python scripts/stage9_failures.py --ids ID ...                          # refuses before selection.json
python scripts/stage9_audit.py; python scripts/stage9_repro.py; python scripts/stage9_manifest.py
python -m pytest -q tests/
python scripts/stage9_report.py                                         # -> results/stage9/tables.md
```

Every job file and every job's log is in `results/stage9/logs_box1/` (first box) and
`results/stage9/logs/` (second box): `*.job`, `*.txt`, and `*.done` holding the exit code.

## Files

* `Stage9.md` (this report), `results/stage9/tables.md` and `summary.json` (generated),
  `results/stage9/protocol.md` (pre-registration + two addenda).
* `results/stage9/{r8_techmap,r8_gates,val7,test,flows,failures}/*.json`: per checkpoint and per
  set, detection bits (and activation bits on R8, test and flows); `pilot.json`,
  `selection.json`, `selection_final.json`, `repro.json`, `audit.json`, `ckpt_manifest.json`.
* `results/stage9/runs/*.json`, `results/stage9/ckpt/`: the Stage 9 runs and their snapshots.
* Code: `src/soft_sim.py` (`detect_and_activation`), `scripts/stage45_train.py` (`--activation`,
  `--stop-at`), `scripts/stage9_*.py`, `box/{feeder9,feeder9b,pusher9,mon9}.sh`,
  `box/jobs9/`, `box/jobs9b/`, `tests/test_stage9.py`.
<!-- REPRODUCE-END -->
