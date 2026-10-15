# Stage 7 protocol (pre-registered)

Written and committed before any Stage 7 validation, test or training number existed.
The selection rules themselves are code: `scripts/stage7_select.py` (committed in cf781a9).

## Splits

* Training (CA): Stage 4's split of the six ISCAS training circuits (seed 0, by wire
  site) plus Stage 6's 26 generated training circuits, techmap netlists.
* Experiment B / C training additions: the same 26 circuits in native or gates
  representation (B), the 24 X7 circuits (C). No V7, Stage 6 validation or held-out
  circuit is in any training set (asserted in tests/test_stage7.py).
* Selection pool (validation): V7 (31 generated circuits x techmap / aig / gates, 200
  sampled faults each), the six ISCAS training circuits re-synthesized in aig and gates
  (200 of each flow's own faults), Stage 4's 973 familiar validation faults, Stage 6's
  six generated validation circuits.
* Final test (never read by selection): Stage 4's 984 familiar test faults and the 2,459
  sampled faults of c2670, c3540, c5315, c7552, c6288; the cross-representation sets of
  those circuits (native, gates, gates-dec, aig, PI/PO-mapped).

## Selection

* Primary metric M: V7 techmap, family-balanced macro detection.
* Phase 1 (Experiment A, existing checkpoints): highest 3-seed mean M among CA10k@2500,
  CA5k, CA10k. Written to results/stage7/selection.json before any test file of Stage 7
  is produced (stage7_eval.py --mode test refuses otherwise).
* Phase 2 (after Stage 7 training): highest 3-seed mean M among every eligible
  configuration (CA architecture and loss, techmap-trained). Stage 7-trained
  checkpoints are scored on test only after results/stage7/selection_final.json exists.

## Training budgets

* Every Stage 7 run uses CA's recipe unchanged (stage45_train via stage7_train.py):
  5,000 steps, batch 64, Adam 2e-3, warm-up 100, cosine, clip 1.0, the in-loop
  validation rule. Snapshots (best-so-far and raw weights) every 1,250 steps.
* Experiment C, compute-matched longer training (condition C): the per-step cost of the
  expanded data is measured on this box as (minutes at step 1,000 of x7 seed 0) /
  (minutes at step 1,000 of a CA-data timing run started in the same wave). C trains on
  CA's data for 5,000 x that ratio steps, rounded to the nearest 250. If the ratio is at
  most 1.05, condition C is CA itself (5,000 steps) and no new run is made.
* Experiment C condition D (expanded data, 10,000 steps): one seed, if the box allows.

## Statistics

Per-fault paired tests: 95% bootstrap interval of the seed-averaged difference (10,000
resamples) and exact McNemar over seed-matched pairs. Correlations across checkpoints:
Spearman, with intervals that resample whole training runs.

## Addendum (2026-10-15, about 18:25 UTC)

Written after the 62 earlier-stage checkpoints were scored on test (not blind) and
BEFORE any Stage 7-trained checkpoint was scored on test (no s7 file exists in
results/stage7/test at this time; phase 2 has not run).

Exploratory finding on the non-blind pool: across all checkpoints the primary metric M
(V7 techmap) tracks held-out detection far better than the old validation set
(Spearman +0.83 against +0.25), but within the CA architecture M is weak (+0.17) while
the cross-flow components are strong (V7 aig +0.85, V7 all +0.82).

The selection rules are NOT changed: phase 2 selects on M as registered.

Confirmatory hypothesis for the blind pool (Stage 7-trained checkpoints, CA
architecture): rho(v7_all, held-out) > rho(M, held-out) and rho(v7_all, held-out) >
rho(old_val, held-out). It is judged on the blind pool only and reported whichever way
it comes out.
