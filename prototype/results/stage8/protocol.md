# Stage 8 protocol (written before any R8 score and before any Stage 8 checkpoint exists)

Committed 2026-10-16, about 05:00 UTC. At this time no model has been scored on any R8
circuit, no Stage 8 run has finished a step, and no Stage 8 checkpoint has been scored on
any set. Later changes go in a dated addendum below; nothing above it is edited.

## Compute budget

One Kaggle box (2 x T4, 4 vCPU), about four hours of wall clock for the whole stage,
including data rebuilds, evaluation and the report. Training is CPU-bound (Stage 7: one
5,000-step CA run = 113 to 163 minutes). So exactly four 5,000-step runs are trained,
in one wave, two per GPU.

## Training conditions (Stage 7's recipe, nothing else changes)

Encoder topo, independent PI head, care loss + 0.1 x soft-sim surrogate (CPU, one
circuit), Adam 2e-3, warm-up 100, cosine over 5,000 steps, batch 64, clip 1.0, snapshots
at 1,250 / 2,500 / 3,750 (best-so-far and raw weights). 22,673 parameters.

| condition | data | seeds | new in Stage 8 |
|---|---|---|---|
| CA (Stage 6) | 6 ISCAS + 26 generated, techmap | 0 1 2 | no |
| CA10k (Stage 6.5) | same, 10,000 steps | 0 1 2 | no |
| vocab (Stage 7) | CA's examples, a fixed quarter in native NAND / NOR cells | 0 1 2 | no |
| gatesmix | CA's, half of each generated circuit's examples replaced by gates-flow examples | 0 (Stage 7), **1, 2** | seeds 1, 2 |
| x7 (Stage 7) | CA's + 24 X7 circuits | 0 1 2 | no |
| **x7gm** | gatesmix + 24 X7 circuits | **0, 1** | yes (two seeds: the budget allows four runs) |

## R8: the real-benchmark validation tier

18 full-scan cores (src/real8.py): ISCAS-89 s386 s510 s526 s641 s820 s953 s1196 s1423
s1488 s5378 s9234 s13207 s15850, ITC'99 b04 b07 b11 b12 b14. Chosen from file headers
only (base circuits, one per near-duplicate group, about 100 to 9,000 gates, both suites).
Flows: techmap (the final test flow) and gates; 200 of each flow's own faults (seed 0),
PODEM limit 200, detected faults only. No fault is mapped across flows. No R8 circuit is
trained on, ever.

## Metrics (fixed now)

* **R = R8 techmap, circuit-macro detection**: per-circuit exact detection, averaged over
  the 18 circuits with equal weight. The Stage 8 primary validation metric.
* Secondary, reported, never used to select: R8 suite-balanced (mean of the ISCAS-89 mean
  and the ITC'99 mean), R8 gates macro, R8 activation rate (the vector excites the fault),
  R8 propagation rate (detected / activated, per circuit, then macro), R by size third.
* Stage 7's M (V7 techmap, family-balanced) and the old familiar validation set, as before.
* Transfer target ("blind transfer"): held-out micro detection on the 2,459 sampled faults of
  c2670 c3540 c5315 c7552 c6288 (techmap), as in Stages 6 to 7.

## Hypotheses

* H1 (validation): over Stage 7's 90 checkpoints plus Stage 8's, Spearman rho(R, held-out)
  > 0 with a run-level bootstrap interval above zero.
* H2 (the Stage 7 failure): among CA-architecture checkpoints, rho(R, held-out) >
  rho(M, held-out); the difference's run-level bootstrap interval must exclude zero.
  Reported separately on the Stage 8-trained checkpoints (scored blind).
* H3 (gate-mix, three seeds): gatesmix vs CA, paired per fault, seed-averaged: held-out
  gates-flow detection rises (95% CI above zero), and held-out techmap detection does not
  fall by more than 1 point (CI lower bound above -1.0).
* H4 (levers): x7gm vs x7, x7gm vs gatesmix and x7 vs CA10k on held-out techmap, paired.
  No claim that one lever beats another unless the paired interval excludes zero AND the
  sign agrees in every seed.

## Selection rule (Stage 8)

Among every eligible configuration (a training condition at a checkpoint point and weight
type, averaged over its seeds; at least two seeds), select the highest three-seed mean R.
If the winner wins fewer than 80% of 2,000 bootstrap resamples of the R8 faults, the
selection is declared **unresolved** and the report says so. The choice is written to
results/stage8/selection.json before any Stage 8 checkpoint is scored on a test set;
`stage8_eval.py --mode test` refuses to run without it.

## Failure diagnosis (c7552, c6288)

Exact simulation of the selected model's vector per missed fault: (a) never activated, (b)
activated but not detected (the effect does not reach an output). Cross-cut by (c) "one PI
flip from detection" (some single-bit change of the vector detects, exhaustive over PIs).
By construction every miss is (a) or (b). c6288 hypotheses, tested only with controlled
comparisons: depth (the same faults in techmap, depth 240, and native, depth 121, scored by
gatesmix models, which have trained NAND / NOR cells), function vs implementation (16x16
multiplier from the generator vs c6288), input coordination (detection vs PODEM cube care
bits), and training-distribution mismatch (multiplier sizes outside training).
