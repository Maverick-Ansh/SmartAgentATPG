# Stage 9 pre-registration

Written 2026-10-17 at about 16:15 UTC, before any Stage 9 run took a training step and
before any Stage 9 checkpoint was scored on anything. The rules below are fixed; any later
change is an addendum with its own commit and reason.

Box: one Kaggle box (2 x T4, 4 vCPU), first cell 16:05 UTC. Budget: everything ends by
21:05 UTC; experiments stop by 20:35 UTC; any training still running at **19:45 UTC** is
stopped and its latest snapshot is reported as a partial run, labelled as such.

## The one intervention

`--activation 0.1` (`scripts/stage45_train.py`, `src/soft_sim.py`): the loss gains
0.1 x mean(-log(a + 1e-6)), where a = P(good value on the faulted net != stuck value),
read from the soft simulator's own pass on the surrogate's examples (one circuit per step).
Zero new parameters, no new labels (the stuck value is part of the fault), no extra
simulation, and a equals exact activation when every input probability is 0 or 1 (tested).

Why this one: Stage 8 found that 72% of c6288 misses never activate the fault and a third
of gatesmix's R8 misses are never activated (R8 activation 81.9%, detection 44.8%), and the
existing surrogate's -log(s + 1e-6) has almost no gradient once s < 1e-6, which is where a
never-activated fault sits. The weight 0.1 is fixed a priori (equal to the surrogate's own
weight, so activation's total weight in log space doubles); it is not tuned.

Everything else is the gatesmix recipe unchanged: Stage 7's gatesmix list (asserted equal
to Stage 8's data record), topological encoder, independent head, care-bit loss + 0.1 x
surrogate (CPU, one circuit), Adam 2e-3, warm-up 100, cosine over 5,000 steps, batch 64,
clip 1.0, snapshots at 1,250 / 2,500 / 3,750, final weights = best on the fixed 300-fault
familiar validation sample (every run since Stage 4.5). Seeds 0, 1, 2: the same initial
weights and the same batch sequence as the gatesmix run of that seed.

## Baseline

gatesmix final weights, 3 seeds: Stage 7 seed 0 (`results/stage7/ckpt`), Stage 8 seeds 1 and
2 (`results/stage8/ckpt`). Not retrained. Every comparison is seed-matched (act seed k vs
gatesmix seed k).

## Pilot (stop rule)

At step 1,250, the raw weights (`#cur`) of the three act runs against the raw 1,250-step
weights of the three gatesmix runs, scored on this box on R8 techmap and R8 gates
(circuit-macro exact detection, Stage 8's R8 sets). D = seed-mean of (act - gatesmix),
averaged over the two flows. **Continue only if D > 0.** Otherwise the act runs are stopped
and the pilot is the result. No test set is read by the pilot.

## Validation (the claim)

Final weights, seed-matched, act - gatesmix:

* primary: R8 circuit-macro detection, techmap and gates, each with a 95% bootstrap interval
  (R8 faults resampled within each circuit, 2,000 resamples, seed-mean difference);
* **H1**: act improves validation detection beyond gatesmix if the mean over the two flows of
  the seed-mean difference is > 0, its interval excludes 0, and all three seeds agree in sign;
* secondary (reported, no decision): R8 activation rate (the mechanism), V7 techmap / gates /
  aig detection, the familiar validation set.

## Stage 10 starting checkpoint (validation only)

Candidates: gatesmix final (3 seeds) and act final (3 seeds). act is recommended only if H1
is confirmed; otherwise gatesmix. Within the chosen configuration, the seed with the highest
mean of R8 techmap and R8 gates detection. Written to `results/stage9/selection.json` before
any Stage 9 checkpoint is scored on test. Stage 7's selected CA10k@2500 raw stays the
reference for techmap-only transfer.

## Blind test (after selection.json)

Stage 7's test sets unchanged (held-out techmap: 2,459 sampled faults of c2670, c3540, c5315,
c7552, c6288; familiar: 984), and Stage 7's flow sets (held-out gates / gates-dec / native /
PI-PO-mapped / aig). Reported per circuit, per flow and per difficulty (hard = p_rand < 1%,
Stage 4's 1,024 uniform vectors); paired per fault, seed-matched (bootstrap interval of the
seed-mean difference + exact McNemar). Nothing on test changes any choice above.

## Reproduction (Task 1 / 2)

* Re-score on this box, from committed files: CA (Stage 6, 3 seeds), Stage 7 selected
  (CA10k@2500 raw, 3 seeds), gatesmix final (3 seeds) on the test and flow sets; compare
  every per-fault bit with the committed Stage 7 / 8 records. Expected: 0 mismatches
  (GPU scoring has shown at most 1 differing fault in 6,300 before).
* Retrain gatesmix seed 1 on this box to step 1,250 (same schedule) and compare its training
  history and its raw 1,250-step R8 score with Stage 8's committed run.

## Failure diagnosis (Task 3)

After selection.json: every sampled held-out fault of the five circuits, techmap and gates
flows, for gatesmix (3 seeds), act (if trained) and the Stage 7 selection; each miss is
"never activated" or "activated, not propagated" by exact simulation (there is no third
class); 1-flip exhaustive on every circuit; 2-flip exhaustive on c6288 (32 inputs) and on a
fixed random sample of misses elsewhere if the budget allows. On R8 (validation) the same
split from the activation bits. Diagnostic only: it selects nothing.

## Addendum 1 (2026-10-17, about 17:20 UTC)

Written after the pilot verdict (continue, D = +2.0) and before any run below took a step, and
before any final Stage 9 weights existed.

**Why.** The same-box retrain of gatesmix seed 1 (identical code, data, seed and schedule; its loss
curve tracks the committed run to the third decimal) scores 39.3 on R8 techmap at step 1,250
against 43.3 for the committed run of the same seed (757 of 3,572 faults scored differently; R8
gates 50.1 vs 50.2). Training is not bit-reproducible on GPU, and the run-to-run spread at a fixed
seed is as large as the pilot's effect. The registered baselines were also trained on other boxes.
A seed-matched pair therefore shares no training noise, and a fault-only bootstrap does not cover
it. Ansh lifted the 5-hour budget for this stage ("free hand", more Kaggle time).

**Added runs (this box, identical recipe, nothing else changed):**

* gatesmix seeds 0-4 retrained here (`--tag _box`): the same-box baseline;
* act seeds 3 and 4 (act then has seeds 0-4, all on this box).

**H1b (same box).** Final weights, R8 circuit-macro detection, techmap and gates: D_b = mean over the
two flows of (mean over act seeds 0-4) - (mean over gatesmix-box seeds 0-4). Its 95% interval is a
two-level bootstrap (2,000 resamples): seeds resampled with replacement within each arm, and R8
faults resampled within each circuit (the same fault resample for every checkpoint). H1b holds if
D_b > 0 and the interval excludes 0. The same two-level interval is also reported for H1 (it does
not change H1's registered rule).

**Stage 10 recommendation (replaces the registered rule; stricter only).** act is recommended only
if H1 AND H1b both hold; otherwise gatesmix. Within the chosen arm, the final checkpoint with the
highest mean of R8 techmap and R8 gates detection among all of that arm's final weights with R8
records (act: seeds 0-4; gatesmix: committed seeds 0-2 and box seeds 0-4). Written to
`results/stage9/selection_final.json`. `selection.json` (the registered rule) is still produced
and frozen before the act seeds 0-2 are scored on test.

**Blind test for the added runs** only after `selection_final.json`. **Budget:** experiments end by
01:30 UTC; the 19:45 UTC hard stop is replaced by that.

## Addendum 2 (2026-10-18, about 01:10 UTC)

**What happened.** The first box stopped between its last results push (2026-10-17 18:51:26 UTC) and
the next one due ten minutes later; no cell ran after 18:15 because the laptop session was
suspended, and the Kaggle session was gone when it resumed (a fresh container at 2026-10-18
00:53 UTC). The last monitor line (18:50) shows 19.8 GB available and load 8.2, so it was not
memory. Everything up to 18:51 survived on the pusher branch and is merged into main: the three
act runs (final weights + snapshots), every R8 record, `selection.json` (frozen 18:41:06, H1 not
confirmed), the audit, and 12 of the 21 act test records.

**Lost:** gatesmix-box seeds 1-2 and act seed 3 (about step 900 of 5,000), gatesmix-box seed 0 after
its 3,750-step snapshot, act seed 4 and gatesmix-box seeds 3-4 (never started), V7, the full test
suite, and the remaining test / flow / failure jobs.

**Decision.** The addendum-1 runs are **not** rerun. The addendum-1 rule recommends act only if H1
AND H1b hold; H1 was already not confirmed in the frozen `selection.json`, so no outcome of H1b can
change the Stage 10 recommendation (gatesmix). H1b is reported as not tested. The surviving
gatesmix-box seed-0 snapshots (1,250 / 2,500 / 3,750, best-so-far and raw) are scored on R8 next to
the committed seed-0 snapshots as more same-seed noise-floor evidence (descriptive; they select
nothing). The remaining registered evaluation (test and flows for the act checkpoints, failure
diagnosis, V7, tests) runs on the second box after rebuilding the data; `selection.json` is not
recomputed.
