# Stage 4.5 — Improving direct neural ATPG before PPO

```
HeteroData(G, fault) -> HGATEncoder (Stage 3.5, K = 32, shared, input injection)   FIXED
                     -> H[is_pi] -> head -> one bit per PI                          (E changes the head)
trained on PODEM cubes  (A full / B care-bit loss)                                  (C budget, D targets, F + surrogate)
judged by simulate.detects on held-out faults                                       ALWAYS
```

Stage 4 showed that the Stage 3.5 representation supports direct test-vector
synthesis on unseen faults (42.6% / 48.1% detection, against 18.9% for a random
vector) but transfers poorly to unseen circuits (about 26%). This stage asks
which of four cheap supervised changes improves **exact fault detection**:
more training (C), several verified targets per fault (D), a head in which
the PIs can coordinate (E), and a differentiable detection surrogate added to
the loss (F). Nothing here searches, samples, or uses PPO / an adversary / a
classical fallback. One deterministic vector per (circuit, fault), scored by
the Stage 2 simulator.

Every number below is generated from `results/stage45/*.json` by
`scripts/stage45_tables.py` (-> `results/stage45/tables.md`) and
`scripts/stage45_compare.py` (-> `results/stage45/comparisons.md`).

## 0. The answers

Seeds: everything that finished. The Kaggle session ended at about 10:50 UTC
(section 13): C10 seeds 1 and 2, the seed-2 runs of C5 / D / E, and the
parameter control E' were lost. Each statement says how many paired seeds it
rests on. Detection is exact simulation throughout; p is an exact McNemar test
on per-fault results, seeds paired (section 2).

1. **Did longer training improve actual detection?** On unseen faults of the
   training circuits, yes: 2,500 -> 5,000 steps adds +4.7 +- 0.3 points (2
   paired seeds, p = 2e-6); 10,000 steps adds +13.0 over B and +8.1 over
   C5 (seed 0 only, p = 1e-9), and hard faults go 21.7 -> 29.6%. On unseen
   circuits, no: similar-scale circuits lose 4.7 points at 10,000 steps
   against 5,000 (p = 5e-4), larger ones gain 2.8. And validation detection stops rising
   after about 3,000 steps while care loss (0.171 -> 0.129), care-bit
   accuracy and cube match (33 -> 39%) keep improving, so most of the later
   steps buy imitation; the seed-0 test gain also depends on which noisy
   validation peak was selected (step 8,500, section 3).
2. **Did multi-target supervision help?** Not reliably. 98.4% of faults got at
   least two verified cubes (mean 4.6), but D vs C5 is +5.0 and -0.1 points
   on the two paired seeds (pooled p = 0.018, carried by one seed), hard
   faults 20.0 vs 22.2%, and similar-scale held-out circuits *lose* 2.6
   points (p = 0.013). The trained model emits a verified alternative almost
   never: any-cube match 39.2% vs PODEM-cube match 38.8%.
3. **Did PI interactions help?** Yes on the training circuits and on the
   larger held-out circuits: +4.7 +- 1.1 points test-fault (p = 3e-5), hard
   faults 31.3 vs 22.2%, held-out larger +4.1 +- 0.3 (p = 7.5e-5, mostly
   c5315: 20 -> 30%), similar-scale +0.4 (n.s.). **Not yet separated from
   "more parameters":** the head has 11,777 parameters against 4,225, and its
   parameter-matched control E' was one of the lost runs.
4. **Did a detection surrogate improve exact detection?** Yes, and it is the
   largest effect of the stage. +7.0 points test-fault on both paired seeds
   (p = 5e-11), 60.9 +- 2.3% over 3 seeds; hard faults **51.9 +- 5.3%**
   against 22.2% (C5) and 19.7% (B); similar-scale held-out +5.2 points
   (p = 1.5e-6), larger +1.2 (n.s.); no extra step time. The surrogate was
   checked first (section 6): exact on binary inputs, a reliable direction
   (model-free ascent finds real detecting vectors for 91 to 100% of faults),
   not a calibrated probability, and stuck on a saddle from p = 0.5 on c499.
   Exploitation is small but visible: 13% of F's failed test-fault vectors
   have surrogate >= 0.5 at the model's soft output, against 6 to 9% for the
   other models.
5. **Best validated baseline.** By validation detection (the only selector
   used): F 60.8 +- 3.0 (3 seeds) > C10 60.1 (1) > E 59.2 +- 0.7 (2) > D 57.2
   > C5 55.3. **F** (independent head, care-bit loss + 0.1 x surrogate, 5,000
   steps) is the Stage 4.5 baseline: best on validation, best on unseen
   faults, by far best on hard faults, best on similar-scale circuits. Among
   purely supervised (imitation-only) models, E and C10 are not separable
   with the seeds that finished. E + F together was not run.
6. **Is direct vector synthesis strong enough to justify PPO?** For a
   narrowly scoped PPO, yes. The one change that moved detection most was
   moving the objective from imitating PODEM toward detection (F), while
   better imitation targets (D) did nothing and more imitation (C) shows
   diminishing returns on validation. And 80% of F's failed test-fault
   vectors (319 of 397) are one care-PI flip away from detecting, verified by
   simulation: near misses that a detection reward sees and imitation does
   not. But direct synthesis is still at about 61% on unseen faults and 25 to
   30% on unseen circuits (random 20%), nothing here moved the larger unseen
   circuits by more than 4 points, and half of the held-out failures do not
   even excite the fault. That is a representation / transfer problem PPO is
   not designed to fix.
7. **What PPO should be expected to solve.** Optimising the exact,
   non-differentiable detection outcome instead of a surrogate of it: one
   sampled vector per (circuit, fault), reward = `simulate.detects` (a
   one-step contextual bandit, so PPO here is a clipped policy gradient with
   a baseline), started from F. Expected: convert near misses and raise
   hard-fault detection on circuits like the training ones, without the
   surrogate's independence error, its XOR saddle, or its exploitation. Not
   expected: cross-circuit transfer. The bar to beat is F, not B.

**Decision.** The rule was: proceed only on a reproducible improvement or a
clear reason supervised learning has hit its limit. F is a reproducible
improvement that comes from the objective, and D plus the C10 validation
curve say imitation is saturating. Recommendation: proceed to a scoped PPO
fine-tune from F, measured against F on hard faults and near-miss conversion,
**after** two cheap runs that this stage owes: the lost seeds (C10 s1/s2,
E' for the parameter question, seed 2 of C5 / D / E) and E + F combined.
Do not expect PPO to fix the held-out circuits; that needs more and more
varied training circuits or a better encoder (Stage 3.5's c6288 depth wall).

## 1. Protocol: what was held fixed

* **Encoder.** Always the Stage 3.5 configuration, `num_steps=32,
  shared_weights=True, input_injection=True`, DRIVE + JUSTIFY, 10,224
  parameters. Graph representation and fault encoding are Stage 2's, untouched.
* **Data.** The Stage 4 dataset, rebuilt on the box by the unchanged
  `stage4_build.py` (c1355 with backtrack limit 200, as in Stage 4).
  `stage45_reeval.py` asserts the split sizes equal Stage 4's: 7,838 train /
  973 val / 984 test-fault examples on c17, c432, c499, c880, c1355, c1908
  (80/10/10 by fault *site*), and 490 / 480 / 498 / 492 / 499 faults on the
  held-out circuits c2670, c3540, c5315, c7552, c6288. The training script
  re-asserts no shared (circuit, fault) key, no shared site, and no held-out
  circuit in train, on every run.
* **Optimiser.** Adam, lr 2e-3, 100 warm-up steps, cosine to 0 over the run's
  own budget, 64 examples per step, gradient clip 1.0, the Stage 4 batch
  sampler (`random.Random(1000 + seed)`). Seeds change initialisation and
  batch order only.
* **Checkpoint selection = early stopping.** Every 250 steps, detection on a
  fixed 300-fault validation sample; the best checkpoint (ties: lower
  validation loss) is the model. Runs go the full budget (`--patience 0`) and
  keep the best checkpoint, so a longer budget can never pick a worse model on
  validation. The test sets are never looked at during training or selection.
  Caveat: 300 faults is a noisy selector (one standard error is about 2.9
  points, and the 10,000-step curve moves by 3 to 6 points between adjacent
  evaluations, section 3).
* **One evaluator.** `stage45_train.evaluate` scores every model, including
  the Stage 4 baselines A and B, whose untouched checkpoints
  (`results/stage4/ckpt/`) are re-scored by `stage45_reeval.py`: its
  test-fault detection equals Stage 4's own number to the last digit for all
  six checkpoints. Detection is `simulate.detects` on the thresholded vector.
  Cube match, exact match, care-bit accuracy and losses are diagnostics only.
* **Sets.** test-fault: 984 faults on unseen sites of the training circuits.
  Hard: the 115 of them that a uniformly random vector detects with
  probability below 1% (1,024 random vectors, seed 0). Held-out *similar
  scale*: c2670, c3540 (970 faults, 1.4 to 1.5x the node count of the largest
  training circuit). Held-out *larger*: c5315, c7552, c6288 (1,489 faults,
  2.7 to 4.5x).
* **Paired statistics.** Every result file stores one detection bit per
  evaluated fault (`det_bits`). `stage45_compare.py` pairs runs with the same
  seed and reports the per-seed difference, mean +- sd over seeds, and an exact
  McNemar test on the discordant faults pooled over seeds.
* **One change per ablation.** C changes only the budget (vs B), D only the
  supervision (vs C5), E only the head (vs C5), E' is E's parameter control,
  F only adds the surrogate term (vs C5). D, E, E', F all use the 5,000-step
  budget, fixed before any 10,000-step result existed, so they can be compared
  with C5 directly.

| row | head | loss | steps | runs as |
|---|---|---|---|---|
| A | independent (Stage 4) | full BCE | 2,500 | `stage4_hgat_full_s*` (Stage 4 checkpoints) |
| B | independent | care-bit BCE | 2,500 | `stage4_hgat_care_s*` (Stage 4 checkpoints) |
| C5 | independent | care-bit | 5,000 | `independent_care_5000_s*` |
| C10 | independent | care-bit | 10,000 | `independent_care_10000_s*` |
| D | independent | min over verified cubes of care-bit BCE | 5,000 | `independent_multi-min_5000_s*` |
| E | PI interaction | care-bit | 5,000 | `interaction_care_5000_s*` |
| E' | independent, widened | care-bit | 5,000 | `independent-wide_care_5000_s*` |
| F | independent | care-bit + 0.1 x (-log soft P(detect)) | 5,000 | `independent_care_sur0.1_1c_5000_s*` |

## 2. Results

Exact detection (%), mean +- sd over the seeds listed. test-fault n = 984, hard n = 115, held-out similar n = 970, larger n = 1,489, val n = 973, train = a 1,000-example sample. Generated: `results/stage45/tables.md`.

|  | what | seeds | test-fault det | hard det (p_rand<1%) | cube match | care-bit acc | held-out similar | held-out larger | val det | train det | params |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A | independent head, full loss, 2,500 steps (Stage 4) | 0,1,2 | 42.6 ± 1.9 | 15.4 ± 1.8 | 22.4 ± 1.1 | 88.0 ± 0.4 | 25.0 ± 1.9 | 27.2 ± 1.7 | 42.9 ± 1.9 | 44.6 ± 3.2 | 14,449 |
| B | independent head, care-bit loss, 2,500 steps (Stage 4) | 0,1,2 | 48.1 ± 3.9 | 19.7 ± 4.3 | 31.4 ± 3.7 | 91.9 ± 1.1 | 24.3 ± 1.1 | 26.1 ± 3.2 | 47.8 ± 4.4 | 48.8 ± 4.4 | 14,449 |
| C5 | B, 5,000 steps | 0,1 | 54.6 ± 2.8 | 22.2 ± 0.6 | 36.2 ± 2.2 | 93.3 ± 0.4 | 24.2 ± 2.1 | 26.2 ± 1.0 | 55.3 ± 0.7 | 57.0 ± 3.1 | 14,449 |
| C10 | B, 10,000 steps | 0 | 60.8 | 29.6 | 41.6 | 94.9 | 20.9 | 28.2 | 60.1 | 64.9 | 14,449 |
| D | C5, min over verified cubes | 0,1 | 57.1 ± 0.8 | 20.0 ± 0.0 | 38.8 ± 0.0 | 93.8 ± 0.1 | 21.6 ± 0.2 | 26.4 ± 1.4 | 57.2 ± 2.4 | 60.9 ± 3.7 | 14,449 |
| E | C5, PI-interaction head | 0,1 | 59.3 ± 1.7 | 31.3 ± 0.0 | 43.4 ± 2.1 | 94.7 ± 0.2 | 24.5 ± 0.0 | 30.3 ± 0.7 | 59.2 ± 0.7 | 62.9 ± 0.8 | 22,001 |
| F | C5, + 0.1 x detection surrogate | 0,1,2 | 60.9 ± 2.3 | 51.9 ± 5.3 | 38.4 ± 2.3 | 93.4 ± 0.5 | 27.8 ± 3.0 | 26.8 ± 1.4 | 60.8 ± 3.0 | 64.7 ± 3.4 | 14,449 |

Diagnostics and cost:

|  | test-fault exact vector | wrong care bits / fault | mean conf of wrong bits | wrong bits with conf > 0.8 | val care loss | val full loss | best step | train min (shared GPU) | ms / step |
|---|---|---|---|---|---|---|---|---|---|
| A | 18.0 ± 1.6 | 2.31 ± 0.08 | 0.718 ± 0.013 | 30.9 ± 4.2 | 0.274 ± 0.010 | 0.166 ± 0.005 | n/a | 24 ± 1 | 574 ± 13 |
| B | 2.2 ± 1.3 | 1.97 ± 0.25 | 0.723 ± 0.007 | 32.8 ± 1.7 | 0.191 ± 0.024 | 0.704 ± 0.051 | n/a | 21 ± 2 | 504 ± 46 |
| C5 | 3.6 ± 2.7 | 1.70 ± 0.10 | 0.740 ± 0.016 | 36.7 ± 6.4 | 0.158 ± 0.010 | 0.761 ± 0.124 | 3125 ± 884 | 51 ± 4 | 612 ± 45 |
| C10 | 5.7 | 1.34 | 0.725 | 31.1 | 0.130 | 1.030 | 8500 | 83 | 500 |
| D | 4.6 ± 1.4 | 1.55 ± 0.00 | 0.729 ± 0.003 | 33.7 ± 2.2 | 0.155 ± 0.005 | 0.978 ± 0.138 | 5000 ± 0 | 45 ± 7 | 538 ± 83 |
| E | 4.1 ± 1.4 | 1.38 ± 0.10 | 0.716 ± 0.000 | 30.1 ± 1.5 | 0.137 ± 0.002 | 0.939 ± 0.185 | 3750 ± 1061 | 54 ± 0 | 646 ± 3 |
| F | 2.8 ± 1.5 | 1.72 ± 0.10 | 0.754 ± 0.011 | 42.0 ± 2.8 | 0.169 ± 0.015 | 0.791 ± 0.070 | 4167 ± 878 | 51 ± 5 | 613 ± 61 |

Test-fault detection per training circuit, then held-out circuits (bold), %.

|  | c17 | c432 | c499 | c880 | c1355 | c1908 | **c2670** | **c3540** | **c5315** | **c7552** | **c6288** |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A | 88.9 ± 9.6 | 70.8 ± 9.8 | 20.0 ± 2.6 | 44.5 ± 1.8 | 37.6 ± 1.6 | 43.1 ± 2.3 | 28.6 ± 0.3 | 21.2 ± 3.7 | 16.9 ± 3.0 | 17.6 ± 0.8 | 47.0 ± 2.8 |
| B | 88.9 ± 9.6 | 82.7 ± 1.4 | 23.7 ± 2.9 | 67.7 ± 11.2 | 32.6 ± 9.5 | 45.9 ± 2.6 | 32.6 ± 3.0 | 15.8 ± 0.8 | 19.1 ± 5.3 | 18.2 ± 1.0 | 40.9 ± 4.0 |
| C5 | 91.7 ± 11.8 | 85.4 ± 2.0 | 31.0 ± 1.4 | 78.6 ± 8.4 | 39.8 ± 2.8 | 49.8 ± 1.5 | 31.1 ± 3.9 | 17.1 ± 0.3 | 20.3 ± 3.1 | 18.4 ± 0.1 | 39.8 ± 0.1 |
| C10 | 100.0 | 87.7 | 37.0 | 87.1 | 44.1 | 57.7 | 28.0 | 13.8 | 18.7 | 19.9 | 45.9 |
| D | 100.0 ± 0.0 | 87.7 ± 1.3 | 37.0 ± 2.8 | 78.9 ± 2.2 | 41.1 ± 2.4 | 53.6 ± 0.3 | 27.8 ± 1.4 | 15.3 ± 1.0 | 20.1 ± 4.5 | 18.6 ± 1.0 | 40.4 ± 1.3 |
| E | 100.0 ± 0.0 | 89.2 ± 0.7 | 36.0 ± 25.5 | 83.2 ± 2.6 | 45.2 ± 0.0 | 53.9 ± 1.3 | 29.2 ± 1.2 | 19.8 ± 1.2 | 30.2 ± 1.0 | 18.5 ± 2.0 | 41.9 ± 5.1 |
| F | 94.4 ± 9.6 | 90.6 ± 1.6 | 33.7 ± 3.2 | 78.9 ± 7.6 | 44.5 ± 6.8 | 63.8 ± 2.8 | 34.2 ± 2.0 | 21.3 ± 4.2 | 21.8 ± 4.0 | 16.8 ± 1.0 | 41.5 ± 4.2 |

Paired comparisons (`results/stage45/comparisons.md`). diff = new - base, per seed; b / c = faults only the new / only the base model detects, pooled over seeds; p = exact McNemar on b vs c. The hard subset is not paired here (its p_rand cache lived on the lost box); its means are in the main table.

### B vs A: care-bit loss

`stage4_hgat_care` vs `stage4_hgat_full` (loss full -> care, 2,500 steps); seeds [0, 1, 2]

| set | n | per-seed diff (pts) | mean diff ± sd | b / c pooled | pooled p |
|---|---|---|---|---|---|
| test-fault | 984 | +3.8, +8.7, +4.0 | +5.5 ± 2.8 | 465 / 303 | 5.5e-09 |
| held-out similar | 970 | -3.4, +1.1, +0.2 | -0.7 ± 2.4 | 358 / 378 | 0.48 |
| held-out larger | 1489 | -0.9, +0.5, -3.0 | -1.1 ± 1.8 | 563 / 613 | 0.15 |

### C: 5,000 vs 2,500 steps

`independent_care_5000` vs `stage4_hgat_care` (budget); seeds [0, 1]

| set | n | per-seed diff (pts) | mean diff ± sd | b / c pooled | pooled p |
|---|---|---|---|---|---|
| test-fault | 984 | +4.9, +4.5 | +4.7 ± 0.3 | 231 / 139 | 2e-06 |
| held-out similar | 970 | +2.4, -1.4 | +0.5 ± 2.7 | 186 / 177 | 0.67 |
| held-out larger | 1489 | +0.5, -2.8 | -1.1 ± 2.3 | 278 / 312 | 0.17 |

### C: 10,000 vs 2,500 steps

`independent_care_10000` vs `stage4_hgat_care` (budget); seeds [0]

| set | n | per-seed diff (pts) | mean diff ± sd | b / c pooled | pooled p |
|---|---|---|---|---|---|
| test-fault | 984 | +13.0 | +13.0 | 201 / 73 | 5.3e-15 |
| held-out similar | 970 | -2.4 | -2.4 | 70 / 93 | 0.085 |
| held-out larger | 1489 | +3.2 | +3.2 | 179 / 131 | 0.0075 |

### C: 10,000 vs 5,000 steps

`independent_care_10000` vs `independent_care_5000` (budget); seeds [0]

| set | n | per-seed diff (pts) | mean diff ± sd | b / c pooled | pooled p |
|---|---|---|---|---|---|
| test-fault | 984 | +8.1 | +8.1 | 128 / 48 | 1.4e-09 |
| held-out similar | 970 | -4.7 | -4.7 | 62 / 108 | 0.00052 |
| held-out larger | 1489 | +2.8 | +2.8 | 207 / 166 | 0.038 |

### D: multi-target vs single

`independent_multi-min_5000` vs `independent_care_5000` (loss care -> min over verified cubes); seeds [0, 1]

| set | n | per-seed diff (pts) | mean diff ± sd | b / c pooled | pooled p |
|---|---|---|---|---|---|
| test-fault | 984 | +5.0, -0.1 | +2.4 ± 3.6 | 221 / 173 | 0.018 |
| held-out similar | 970 | -4.2, -0.9 | -2.6 ± 2.3 | 172 / 222 | 0.013 |
| held-out larger | 1489 | +1.9, -1.5 | +0.2 ± 2.5 | 267 / 261 | 0.83 |

### E: interaction vs independent head

`interaction_care_5000` vs `independent_care_5000` (head); seeds [0, 1]

| set | n | per-seed diff (pts) | mean diff ± sd | b / c pooled | pooled p |
|---|---|---|---|---|---|
| test-fault | 984 | +5.5, +3.9 | +4.7 ± 1.1 | 287 / 195 | 3.2e-05 |
| held-out similar | 970 | -1.1, +1.9 | +0.4 ± 2.1 | 224 / 217 | 0.78 |
| held-out larger | 1489 | +4.3, +3.8 | +4.1 ± 0.3 | 521 / 400 | 7.5e-05 |

### F: + detection surrogate

`independent_care_sur0.1_1c_5000` vs `independent_care_5000` (+ 0.1 x -log soft P(detect)); seeds [0, 1]

| set | n | per-seed diff (pts) | mean diff ± sd | b / c pooled | pooled p |
|---|---|---|---|---|---|
| test-fault | 984 | +7.0, +7.0 | +7.0 ± 0.0 | 289 / 151 | 4.6e-11 |
| held-out similar | 970 | +2.4, +8.0 | +5.2 ± 4.0 | 268 / 167 | 1.5e-06 |
| held-out larger | 1489 | +2.9, -0.5 | +1.2 ± 2.4 | 477 / 442 | 0.26 |


## 3. Longer training (C)

`independent_care_10000`, seeds [0], mean (± sd) over seeds

| step | train loss | val care loss | val det (300 faults) | val cube | val care-bit acc | val wrong-bit conf |
|---|---|---|---|---|---|---|
| 1000 | 0.222 | 0.215 | 42.0 | 26.0 | 90.0 | 0.721 |
| 2000 | 0.178 | 0.191 | 41.7 | 25.0 | 91.2 | 0.749 |
| 3000 | 0.154 | 0.171 | 56.0 | 33.0 | 92.6 | 0.723 |
| 4000 | 0.140 | 0.146 | 54.7 | 34.7 | 93.7 | 0.751 |
| 5000 | 0.124 | 0.147 | 54.7 | 36.3 | 93.5 | 0.716 |
| 6000 | 0.111 | 0.135 | 56.7 | 37.0 | 94.0 | 0.705 |
| 7000 | 0.103 | 0.130 | 52.0 | 35.7 | 93.8 | 0.705 |
| 8000 | 0.095 | 0.130 | 54.0 | 37.0 | 94.6 | 0.721 |
| 9000 | 0.090 | 0.129 | 55.0 | 37.7 | 94.5 | 0.714 |
| 10000 | 0.088 | 0.129 | 55.3 | 38.7 | 94.8 | 0.722 |

Read with the main table: B (2,500 steps) 48.1 +- 3.9, C5 54.6 +- 2.8 (2
seeds), C10 60.8 (1 seed) on test faults; held-out similar 24.3 / 24.2 /
20.9, larger 26.1 / 26.2 / 28.2. Training loss keeps falling to 10,000 steps
and the validation care loss falls with it (0.215 -> 0.129, no overfitting in
the loss), care-bit accuracy 90 -> 94.8%, wrong care bits per test fault 1.97
(B) -> 1.70 (C5) -> 1.34 (C10). Validation detection on the fixed 300-fault
sample, however, is flat at about 55% from step 3,000 on and jumps by 3 to 6
points between adjacent evaluations; the selected checkpoint (step 8,500,
60.3%) is one of those jumps. So: longer training reduces care-bit errors and
that does raise detection on faults like the training ones, but after about
3,000 steps the gain per step is small and noisy, the confidence of wrong bits
does not fall (0.72 throughout), and nothing transfers to the similar-scale
held-out circuits. Train vs test stays close (64.9 vs 60.8% at 10,000 steps),
so memorisation is not the limit either.

## 4. Several verified targets per fault (D)

**Where the extra targets come from.** `src/multi_target.py`.
`RandomizedPodem` is the Stage 4 PODEM with its three heuristic choices drawn
from a seeded random generator: which D-frontier gate to propagate through,
which gate input to sensitise, which unassigned input to backtrace into. The
implication, the two pruning rules and the backtracking are the parent's code,
so a cube it returns is still backed by PODEM's three-valued proof that every
completion detects. `stage45_multi_build.py` runs it k = 4 times per fault
(backtrack limit 200), re-simulates every cube with `simulate.detects` under
the 0-fill, the 1-fill and seeded random fills (a failing cube raises; none
did), removes exact duplicates and strict supersets of a kept cube, and keeps
PODEM's own Stage 4 cube as row 0. `load_multi` refuses a file whose row 0 is
not exactly the Stage 4 target of that example, so the targets always belong
to the same circuit, fault and PI order as the data.

| circuit | faults | with >= 2 verified cubes | mean cubes / fault | distinct cubes 1 / 2 / 3 / 4 / 5 | randomized runs aborted | build s (extra s / fault) |
|---|---|---|---|---|---|---|
| c17 | 46 | 41 | 2.09 | 5 / 32 / 9 / 0 / 0 | 0 / 184 | 0 (0.00) |
| c432 | 1,063 | 1,034 | 4.44 | 29 / 40 / 95 / 174 / 725 | 251 / 4,252 | 90 (0.08) |
| c499 | 982 | 982 | 4.83 | 0 / 6 / 16 / 117 / 843 | 133 / 3,928 | 95 (0.10) |
| c880 | 1,930 | 1,827 | 4.51 | 103 / 79 / 70 / 163 / 1515 | 1 / 7,720 | 235 (0.12) |
| c1355 | 3,014 | 3,013 | 4.89 | 1 / 13 / 47 / 184 / 2769 | 321 / 12,056 | 902 (0.30) |
| c1908 | 2,760 | 2,740 | 4.67 | 20 / 64 / 164 / 299 / 2213 | 308 / 11,040 | 583 (0.21) |
| all | 9,795 | 9,637 (98.4%) | | | | |

7,705 of the 7,838 training faults (98.3%) have at least two verified cubes.
Cost: the randomized runs took 0.08 to 0.30 extra seconds per fault on one
core of a shared 4-vCPU box (c1355: 902 s for 3,014 faults, against 160 s for
the original single-cube PODEM pass over 3,466 faults), so roughly 2 to 7
times the cost of the teacher itself, once, offline.

**The loss.** `multi_target_loss(mode="min")`: per candidate cube, the mean
BCE over that cube's care bits (as the care-bit loss); per example, the
minimum over its candidates; mean over examples. A model that emits any
verified cube is not penalised.

**Bias of the generator.** (1) Only the heuristic choices are randomised; the
first value tried at a decision is PODEM's, so alternatives lean toward
PODEM's value ordering. (2) A randomized run that hits the backtrack limit is
dropped, so hard faults get fewer alternatives than easy ones (308 to 321
aborted runs on c1355 / c1908). (3) Strict supersets are removed and k = 4
caps a fault at 5 cubes. (4) Only faults PODEM detected are in the data at
all (as in Stage 4). The cube set is therefore a sample of PODEM-reachable
cubes, not of all detecting vectors.

**Result** (D vs C5, 2 paired seeds): test-fault +5.0 / -0.1 points
(57.1 +- 0.8 vs 54.6 +- 2.8), held-out similar -2.6 (p = 0.013), larger +0.2,
hard faults 20.0 vs 22.2%. The min-loss lets the model pick whichever verified
cube is closest, yet the trained model's vector matches *any* verified cube
for 39.2% of test faults and PODEM's own cube for 38.8%: when it gets a cube
right it is PODEM's, so the alternatives change the gradient but almost never
the answer, and over half of its detections (57 vs 39%) come from vectors
outside every verified cube anyway. A more diverse cube set (random first
values, more runs, SAT-sampled cubes) might behave differently; with the
cubes PODEM's own search reaches, multi-target supervision is not a lever.

## 5. A head in which the PIs can coordinate (E)

`src/pi_interaction.py`. The Stage 4 head applies one MLP to each PI embedding
on its own, so it cannot make two PIs agree. `PIInteractionHead`: project the
64-d PI embeddings to d = 32, one pre-LayerNorm self-attention block (4 heads,
FFN 64) in which each PI attends to the PIs of its **own** graph only (a
padding mask built from `pi_graph` hides every other graph in the batch), then
a d -> d -> 1 readout. No positional encoding: a PI is identified only by its
embedding, so permuting the PIs of a graph permutes the logits the same way
(tested), PI order is the deterministic `pi_order`, and any number of PIs per
graph is accepted (variable-size batches tested to equal one-at-a-time,
with no leakage across graphs). Head 11,777 parameters (model 22,001) against
4,225 (model 14,449) for the independent head. E' is the parameter control:
the independent head widened to hidden 178 (11,749 head parameters), which
separates "interaction" from "more parameters". No transformer stack, no
autoregression.

**Result** (E vs C5, 2 paired seeds): test-fault +5.5 / +3.9 points
(59.3 +- 1.7 vs 54.6 +- 2.8, p = 3e-5), hard faults 31.3 vs 22.2%, cube match
43.4 vs 36.2%, wrong care bits per fault 1.38 vs 1.70, held-out larger
+4.3 / +3.8 (p = 7.5e-5; c5315 30.2 vs 20.3%), held-out similar +0.4 (n.s.).
Same encoder, data, budget and seeds; only the head differs. Inference cost:
the attention block adds little at one fault at a time (launch-bound) and
costs 1.4 to 3.4x the independent head in a batch (section 10).
**Caveat that matters:** E has 2.8x the head parameters, and E', which would
show whether a plain wider head does the same, was lost with the box. Until
E' runs, "PIs coordinating" and "a bigger head" are not separated.

## 6. A differentiable detection surrogate (F)

**Why a surrogate.** `simulate.detects` is Boolean; no gradient flows through
it, and nothing in this stage claims otherwise (`test_soft_sim.py::
test_detects_untouched_and_not_differentiable`). `src/soft_sim.py` is a
separate path that answers the same question with probabilities: every node
carries a distribution over its joint (good, faulty) value in {00, 01, 10,
11}, a PI with P(1) = p is 00 with probability 1 - p and 11 with probability p,
gates combine their inputs assuming independence, the fault is injected on the
poisoned edges exactly as `simulate` does, and s = 1 - prod over POs of
(1 - P(good != faulty)). With every p in {0, 1} it is exact; with fractional p
it is exact on fanout-free logic and an approximation under reconvergent
fanout.

**Validation before use** (`stage45_surrogate_check.py`,
`stage45_ascent_init.py`; `results/stage45/surrogate_check.json`,
`surrogate_ascent_init.json`):

| circuit | binary checks (mismatches) | Pearson / MAE vs Monte Carlo at p = 0.5 | ascent from p = 0.5: exact detection | from random logits (3 inits) | random vector | ascent vectors that fool the surrogate | hard faults: n, ascent |
|---|---|---|---|---|---|---|---|
| c17 | 1,472 (0) | 0.94 / 0.057 | 100% | 100% | 32.9% | 0 | 0 |
| c432 | 22,000 (0) | 0.72 / 0.138 | 96% | 97% | 13.7% | 0 | 8, 88% |
| c499 | 3,006 (0) | 0.96 / 0.061 | **20%** | **83%** | 23.0% | 13 | 11, 0% |
| c880 | 19,300 (0) | 0.87 / 0.061 | 94% | 100% | 17.3% | 0 | 7, 100% |
| c1355 | 10,398 (0) | 0.93 / 0.036 | 93% | 82% | 15.2% | 0 | 11, 64% |
| c1908 | 11,200 (0) | 0.92 / 0.054 | 99% | 99% | 19.1% | 0 | 27, 96% |
| c2670 | 12,822 (0) | 0.86 / 0.067 | 94% | | 16.6% | 0 | 23, 96% |
| c3540 | 16,728 (0) | 0.80 / 0.071 | 91% | | 15.5% | 8 | 22, 82% |

"Ascent" is model-free: 200 Adam steps on per-fault PI logits to maximise the
surrogate, then threshold and score with the **exact** simulator (100 faults
per circuit). "Fool" = surrogate above 0.9 at the optimum but the thresholded
vector does not detect. torch gradcheck passes (float64, c17).

1. The surrogate is exact on 96,926 binary (vector, fault) checks.
2. As a probability estimate it is rough under reconvergence (c432: Pearson
   0.72, mean bias +0.13), so it is not a calibrated detection probability.
3. As a *direction* it is strong: following its gradient finds a truly
   detecting vector for 91 to 100% of faults on 7 of 8 circuits, including
   64 to 100% of hard faults, against 14 to 23% for a random vector.
4. c499 fails from p = 0.5 and passes from random logits (20% -> 83%, and the
   13 fooled vectors go to 0). Under independence P(a xor b) = pa + pb -
   2 pa pb, so dP/dpa = 1 - 2 pb = 0 at pb = 0.5: c499 (104 XOR cells under
   techmap) starts on a saddle. That is a property of the start point, not of
   the surrogate, and a trained policy's outputs are not at 0.5.
5. Cost: the soft simulator walks ~50 levels and is launch-bound: 62 ms per
   64 faults forward + backward on one CPU core vs 283 ms on a T4 (c432);
   c6288 (240 levels) 758 ms CPU / 340 ms T4.

The script's own strict rule ("ascent beats random on every circuit from p =
0.5") marks it **NOT validated** because of c499. Given points 3 and 4 it was
used as an auxiliary loss term, with the exploitation checks below, and the
result is reported as such.

**Training with it.** loss = care-bit BCE + 0.1 x mean(-log(s + 1e-6)), weight
fixed a priori (not tuned). To make it affordable the soft simulator runs on
the CPU (autograd carries the gradient back to the GPU logits) and scores the
examples of one circuit per step: the circuit of the batch's first example,
which is drawn with probability equal to its share of the batch, so the
per-step term is an unbiased estimate of the batch mean. Step time 543 ms vs
580 ms for C5 on the same shared machine, i.e. no measurable overhead.
Scoring is unchanged: exact simulation of the thresholded vector.

**Exploitation checks.** (a) The surrogate's mean on training batches tracks
exact validation detection throughout training (table in section 3's F
curve). (b) On every failed vector, the failure analysis records the
surrogate at the model's soft output: a failure with s >= 0.5 is a vector the
surrogate believes in but the simulator rejects (section 9). (c) Exact
detection, not the surrogate, is the reported metric.

`independent_care_sur0.1_1c_5000`, seeds [0, 1, 2], mean (± sd) over seeds

| step | train loss | val care loss | val det (300 faults) | val cube | val care-bit acc | val wrong-bit conf | train-batch soft P(detect) |
|---|---|---|---|---|---|---|---|
| 1000 | 0.404 ± 0.008 | 0.259 ± 0.014 | 42.7 ± 1.5 | 22.6 ± 1.2 | 88.6 ± 0.3 | 0.728 ± 0.015 | 43.0 ± 0.1 |
| 2000 | 0.313 ± 0.009 | 0.206 ± 0.010 | 52.1 ± 4.1 | 29.3 ± 1.5 | 91.3 ± 0.4 | 0.748 ± 0.015 | 51.6 ± 1.2 |
| 3000 | 0.267 ± 0.010 | 0.178 ± 0.008 | 56.4 ± 3.5 | 34.1 ± 1.5 | 92.4 ± 0.3 | 0.755 ± 0.018 | 55.6 ± 2.4 |
| 4000 | 0.236 ± 0.007 | 0.166 ± 0.008 | 56.8 ± 6.0 | 34.6 ± 1.3 | 92.8 ± 0.3 | 0.757 ± 0.022 | 57.7 ± 0.6 |
| 5000 | 0.224 ± 0.007 | 0.163 ± 0.007 | 59.1 ± 3.7 | 35.9 ± 1.3 | 93.0 ± 0.1 | 0.756 ± 0.019 | 59.3 ± 0.3 |

**Result** (F vs C5, 2 paired seeds; F has 3 seeds): test-fault +7.0 / +7.0
points (60.9 +- 2.3% over 3 seeds, p = 5e-11), hard faults 46.1 / 53.0 /
56.5% (51.9 +- 5.3) against 21.7 / 22.6% for C5, held-out similar +2.4 / +8.0
(p = 1.5e-6), held-out larger +2.9 / -0.5 (n.s.). The training-batch mean of
the surrogate (59.3% at the end) and exact validation detection (59.1%) move
together for the whole run; the surrogate is not running away from the exact
metric. F's cube match (38.4%) is *lower* than E's (43.4%) while its detection
is higher: it finds detecting vectors that are not PODEM's, which is what an
objective aligned with detection should do. The cost is a slightly higher
rate of confident wrong bits (42% of wrong bits above 0.8 vs 37% for C5) and
13% of failures that the surrogate scores >= 0.5 (6 to 9% for the other
models): mild exploitation, visible only because scoring stays exact.

## 7. Hard faults

Hard = test faults that a uniformly random vector detects with probability
below 1% (115 of 984; 169 of the similar-scale and 78 of the larger held-out
faults).

| row | hard-fault detection (test-fault set) | seeds |
|---|---|---|
| A | 15.4 +- 1.8 | 3 |
| B | 19.7 +- 4.3 | 3 |
| C5 | 22.2 +- 0.6 | 2 |
| C10 | 29.6 | 1 |
| D | 20.0 +- 0.0 | 2 |
| E | 31.3 +- 0.0 | 2 |
| F | **51.9 +- 5.3** | 3 |

Imitation changes (C, D) and the head (E) move hard faults by up to 10
points; the detection surrogate moves them by 30. A random vector detects
about 0.3% of these on average (Stage 4).

## 8. Held-out circuits: similar scale vs larger

Similar scale = c2670, c3540 (1,414 / 1,475 nodes against 993 for c1355,
the largest training circuit; 970 faults). Larger = c5315, c7552, c6288
(2,714 to 4,496 nodes; 1,489 faults). Random-vector detection on these sets is
about 20% (Stage 4).

| row | similar scale | larger | seeds |
|---|---|---|---|
| A | 25.0 +- 1.9 | 27.2 +- 1.7 | 3 |
| B | 24.3 +- 1.1 | 26.1 +- 3.2 | 3 |
| C5 | 24.2 +- 2.1 | 26.2 +- 1.0 | 2 |
| C10 | 20.9 | 28.2 | 1 |
| D | 21.6 +- 0.2 | 26.4 +- 1.4 | 2 |
| E | 24.5 +- 0.0 | **30.3 +- 0.7** | 2 |
| F | **27.8 +- 3.0** | 26.8 +- 1.4 | 3 |

Nothing in this stage changes the picture of Stage 4: about 25 to 30% on
unseen circuits against 20% for random. The two significant gains go to
different groups: F on the similar-scale circuits (+5.2, p = 1.5e-6), E on the
larger ones (+4.1, p = 7.5e-5, almost all c5315). Training longer (C10) and
multi-target supervision (D) *hurt* the similar-scale circuits, consistent
with fitting the training circuits more closely. c6288 (240 levels under
techmap, deeper than K = 32 reaches) stays at 40 to 47%, where all-zero and
random vectors already do well; c7552 stays at chance for every model.

## 9. Why vectors fail (exact simulation)

`scripts/stage45_failures.py` decides every class by simulation, never by
confidence. For each failed vector: is the site excited in the good circuit
(symptom), and what is the smallest repair that makes the same vector detect:
flipping one PI that PODEM's cube constrains (a care PI), flipping one PI
PODEM left free, or several care PIs (copying PODEM's care bits always
detects, which is verified; "other / unresolved" never occurred). All single
flips of a vector are simulated in one bit-parallel pass and checked against
brute force in `test_stage45_harness.py`. The surrogate at the model's soft
output is recorded for each failure. Machine-readable reports, one row per
failure plus representative examples per class:
`results/stage45/failures_<run>.json`.

| model (seed 0) | set | failed / n | not excited | excited, not propagated | one care-PI flip fixes | one don't-care-PI flip fixes | needs several care PIs | surrogate >= 0.5 on a failure |
|---|---|---|---|---|---|---|---|---|
| A | test-fault | 551 / 984 | 43% | 57% | 67% | 1% | 32% | 7% |
| A | held-out (all) | 1815 / 2459 | 54% | 46% | 38% | 6% | 57% | 6% |
| B | test-fault | 514 / 984 | 45% | 55% | 64% | 0% | 35% | 6% |
| B | held-out (all) | 1861 / 2459 | 54% | 46% | 44% | 3% | 52% | 6% |
| C10 | test-fault | 386 / 984 | 40% | 60% | 76% | 1% | 23% | 7% |
| C10 | held-out (all) | 1836 / 2459 | 52% | 48% | 44% | 4% | 52% | 5% |
| D | test-fault | 417 / 984 | 41% | 59% | 75% | 1% | 24% | 6% |
| D | held-out (all) | 1843 / 2459 | 53% | 47% | 47% | 2% | 50% | 7% |
| E | test-fault | 412 / 984 | 39% | 61% | 75% | 0% | 25% | 9% |
| E | held-out (all) | 1778 / 2459 | 52% | 48% | 41% | 3% | 55% | 8% |
| F | test-fault | 397 / 984 | 35% | 65% | 80% | 0% | 20% | 13% |
| F | held-out (all) | 1765 / 2459 | 55% | 45% | 43% | 4% | 53% | 7% |

* On unseen faults of the training circuits, failures split about 40 / 60
  between "the site is never excited" and "excited but not propagated", and
  **75 to 80% are one care-PI flip from detecting**. Better models (C10, E, F)
  shrink the failure count (551 -> 386 to 412) and raise that near-miss share
  (64 to 67% for A/B, 75 to 80% for C10 / D / E / F). One extra flip almost
  never helps on a PI PODEM left free (0 to 1%).
* On unseen circuits the failures are different in kind: more than half are
  not excited, and about half need several care PIs changed. These are not
  near misses; the model has not found the fault's justification cone.
* Confidence does not separate right from wrong bits (mean confidence of a
  wrong care bit 0.72 to 0.75 for every model), which is why Stage 4's
  confidence-based classes were replaced by simulation here.
* Surrogate / exact mismatches: 5 to 9% of failures have surrogate >= 0.5 for
  the imitation models, 13% for F (test faults).

## 10. Cost

**Parameters.** Encoder 10,224 in every model. Independent head 4,225
(model 14,449); interaction head 11,777 (model 22,001); D and F add no
parameters. **Offline cost.** PODEM targets (Stage 4, unchanged): 170 s for
all circuits on the box (3 + 1 processes). Multi-target cubes: 1,905 s of
single-core time for 9,795 faults (section 4). Surrogate: 62 ms per 64 faults
on one CPU core for c432 (section 6), hidden inside the training step.

**Training** (four runs at a time on 2 x T4, 4 vCPU, so times are on a shared
machine): 500 to 650 ms per step for every variant; C5 51 +- 4 min, C10 83
min, D 45 +- 7, E 54 +- 0, F 51 +- 5 (diagnostics table).

**Inference**, ms per fault, one fault at a time / in a batch of 64 faults of
the same circuit, measured at the end of each run **on a GPU shared with
three other training runs** (`latency_shared_device` in each result file;
the idle-device script `stage45_latency.py` was ready but the box was gone):

| model | params (head) | c17 | c432 | c499 | c880 | c1355 | c1908 | c2670 | c3540 | c5315 | c7552 | c6288 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B (stage4_hgat_care_s0) | 14,449 (4,225) | 102 / 10.5 | 112 / 2.0 | 89 / 3.0 | 97 / 3.1 | 101 / 2.5 | 114 / 3.0 | 94 / 3.3 | 108 / 4.6 | 100 / 8.2 | 104 / 9.4 | 106 / 12.2 |
| C10 s0 | 14,449 (4,225) | 84 / 14.6 | 83 / 1.5 | 82 / 1.8 | 82 / 1.9 | 84 / 2.3 | 82 / 2.1 | 83 / 2.9 | 85 / 3.8 | 71 / 6.4 | 71 / 7.9 | 67 / 14.2 |
| E s0 | 22,001 (11,777) | 93 / 20.9 | 86 / 1.7 | 99 / 6.1 | 104 / 4.8 | 104 / 5.7 | 104 / 4.3 | 102 / 6.9 | 105 / 8.0 | 104 / 11.6 | 103 / 13.8 | 100 / 19.7 |
| F s0 | 14,449 (4,225) | 87 / 20.1 | 86 / 4.5 | 88 / 4.6 | 87 / 4.4 | 87 / 5.2 | 87 / 4.9 | 87 / 7.1 | 84 / 5.1 | 84 / 8.3 | 76 / 12.8 | 80 / 22.8 |

One fault at a time every model is launch-bound at 70 to 110 ms on a busy GPU
(Stage 4 measured about 45 ms on an idle T4), independent of circuit size. In
a batch the cost is 2 to 23 ms per fault and grows with the circuit; the
interaction head costs 1.4 to 3.4x the independent head there. F is the
same network as C5 at inference (the surrogate is training-only); its column
differs from C10's only by measurement noise on a shared device. PODEM on the
same machine took 0.02 to 0.05 s per fault on the training circuits (pure
Python, one core), so direct synthesis is not yet cheaper per fault than the
teacher on these circuit sizes when run one fault at a time.

## 11. Tests

New in this stage (all run on the Kaggle box):

| file | covers |
|---|---|
| `tests/test_multi_target.py` (15) | randomized PODEM determinism and diversity, every cube detects under 0 / 1 / random fills and every completion on c17, dedup (exact + superset), row 0 = Stage 4 target, columns follow `pi_order`, `collate_multi` indices, fallback when a fault has no extra cubes, single candidate = `vector_loss`, min picks the best cube, gradients finite, empty-care candidates skipped |
| `tests/test_pi_interaction.py` (10) | parameter counts (and the wide control), variable PI counts, batched = one at a time with no cross-graph leakage, PI permutation equivariance, deterministic eval, fault conditioning, gradients everywhere incl. a single-PI graph, factory, overfits c17 |
| `tests/test_soft_sim.py` (9) | binary exactness (c17 exhaustive, c432 sample), fault-free = 0, probabilities in [0, 1], exact on a fanout-free toy at fractional p, gradcheck, batch = one at a time, no NaN at exact 0 / 1, `simulate.detects` untouched and not differentiable |
| `tests/test_stage45_harness.py` (15) | the independent head is Stage 4's architecture, seed fixes init, `fwd` dispatch, `predict` splits per example in PI order, scoring = exact simulation, the teacher vector scores perfectly, a cube match that does not detect raises, hard bucket uses p_rand, `evaluate` is deterministic, `load_multi` refuses a wrong row 0 (leakage / misalignment guard), surrogate loss reaches every weight and is finite, surrogate = exact detection at saturated outputs, single-flip table = brute force, failure classes decided by simulation |

Full suite on the box (Yosys 0.69), commit e6f8d4e, before the harness test
file existed: **943 passed, 2 failed**; the 2 are the Stage 3 tests that pin `abc` depths for the c432
`nand` / `gates` flows, which fail on Yosys 0.69 and did before Stage 4
(Stage4.md section 14); `techmap`, used everywhere here, is unaffected. The
harness tests (commit 8412c1c): 15 / 15. Split leakage (key, site, held-out circuit) is
asserted inside every training run. Two later harness changes (surrogate on
CPU / one circuit, the failure script's `--ckpt`) were exercised by the
training and failure runs that used them, but the suite was not re-run after
them before the box went down.

## 12. Should the next stage be PPO?

Answers 6 and 7 above carry the argument. What it rests on, in one place:

| evidence | from | what it says about PPO |
|---|---|---|
| detection-aligned objective: +7.0 pts test faults (both seeds), hard 22 -> 52% | F vs C5 | the objective is the lever; PPO optimises the exact version of it |
| better imitation targets: +2.4 +- 3.6, hurts similar circuits | D vs C5 | imitating PODEM more cleverly is not the lever |
| more imitation: validation detection flat after ~3,000 steps while care loss keeps falling | C10 curve | supervised imitation is saturating |
| 80% of F's failures on unseen faults are one care-PI flip from detecting | failure analysis | a reward on the exact outcome has a short distance to cover |
| held-out failures: half not excited, half need several PIs; best gain +4 to +5 pts | sections 8, 9 | a transfer problem PPO is not designed for |

Scope for Stage 5, if Ansh gives the go: one-step episodes (sample a vector
from the policy's Bernoulli outputs, reward = exact detection, optionally a
per-fault baseline), initialised from F, evaluated with this stage's evaluator
against F (not B), on hard faults and on near-miss conversion, with the
surrogate kept as an auxiliary term only if it still helps. Before it: E + F,
E', and the lost seeds.

## 13. Limits

* **Lost runs.** The Kaggle session stopped responding at about 10:50 UTC
  (last result push 10:47; the kernel relay hung and no later job finished).
  Lost: C10 seeds 1 and 2 (at about step 5,500 of 10,000), seed 2 of C5 and
  E (just started), seed 2 of D and E' (never started). Every number above comes from runs that completed and
  were pushed; nothing is extrapolated. The job list is in section 14.
* **Selector noise.** Checkpoints are chosen on a fixed 300-fault validation
  sample (one SE about 2.9 points). Selection never touches test data, but it
  adds variance, most visible in C10.
* **Surrogate.** One weight (0.1), fixed a priori, not tuned; the
  one-circuit-per-step estimator is unbiased but noisier than the full batch.
  It is an independence approximation, poor as a probability under
  reconvergence (c432 Pearson 0.72) and stuck on XOR saddles from p = 0.5.
* **Multi-target bias** (section 4): PODEM-reachable cubes only.
* **As in Stage 4:** uncollapsed `techmap` fault lists (equivalent faults can
  straddle the split); PODEM-aborted faults are excluded from training and
  scoring (13% of c1355); one deterministic vector per fault, no test-set
  coverage or compaction.
* **Statistics.** The pooled McNemar test treats seeds as replications on the
  same faults; the per-seed differences are reported next to it. The
  hard-subset paired test was not computed (its p_rand cache was on the box).
* **Timing** is on a shared machine; idle latency not measured this stage.

## 14. Run it

```bash
python scripts/stage4_build.py --jobs 3 --circuits c17 c432 c499 c880 c1908 c2670 c3540 c5315 c7552 c6288
python scripts/stage4_build.py --jobs 1 --circuits c1355 --limit 200
python scripts/stage45_reeval.py                       # A, B from the Stage 4 checkpoints
python scripts/stage45_surrogate_check.py --held      # surrogate validation
python scripts/stage45_ascent_init.py                  # the c499 saddle
python scripts/stage45_multi_build.py --k 4 --jobs 2 --circuits c1355 c1908 c880 c499 c432 c17
for s in 0 1 2; do
  python scripts/stage45_train.py --head independent --loss care --steps 5000  --seed $s   # C5
  python scripts/stage45_train.py --head independent --loss care --steps 10000 --seed $s   # C10
  python scripts/stage45_train.py --head independent --loss multi-min --steps 5000 --seed $s   # D
  python scripts/stage45_train.py --head interaction --loss care --steps 5000 --seed $s   # E
  python scripts/stage45_train.py --head independent --loss care --steps 5000 --seed $s \
         --surrogate 0.1 --surrogate-one-circuit                                           # F
done
python scripts/stage45_train.py --head independent-wide --loss care --steps 5000 --seed 0  # E'
python scripts/stage45_failures.py --run independent_care_10000_s0      # one per model
python scripts/stage45_failures.py --run stage4_hgat_care_s0 --ckpt results/stage4/ckpt/hgat_care_s0.pt
python scripts/stage45_latency.py --runs ... --device cuda:0           # idle machine only
python scripts/stage45_compare.py && python scripts/stage45_tables.py > results/stage45/tables.md
python scripts/stage45_report.py                                        # every group, every curve
```

All runs were made on one Kaggle machine (4 vCPU, 2 x T4, torch 2.10 +
cu128, PyG 2.8, Yosys 0.69 from the OSS CAD Suite 2026-10-08), four runs at a
time, two per GPU, through a small job queue; training minutes are therefore
on a shared device.

## 15. Files

| path | what it is |
|---|---|
| `scripts/stage45_train.py` | the one training / evaluation harness for every Stage 4.5 model |
| `scripts/stage45_reeval.py` | re-scores the Stage 4 checkpoints (A, B) with the same evaluator |
| `src/multi_target.py`, `scripts/stage45_multi_build.py` | randomized PODEM, verified + deduplicated cubes, the min / soft-min loss |
| `src/pi_interaction.py` | the PI-interaction head and the parameter-matched wide control |
| `src/soft_sim.py` | the probabilistic (good, faulty) simulator used as the surrogate |
| `scripts/stage45_surrogate_check.py`, `stage45_ascent_init.py` | surrogate validation against exact simulation |
| `scripts/stage45_failures.py` | simulation-verified failure classes |
| `scripts/stage45_compare.py`, `stage45_tables.py`, `stage45_report.py`, `stage45_latency.py` | paired tests, curated tables, all-group tables, idle latency |
| `results/stage45/*.json` | every run (with per-fault detection bits), failures, checks |
| `results/stage45/ckpt/*.pt` | best-on-validation weights of every Stage 4.5 run |
| `results/stage45/tables.md`, `comparisons.md`, `summary.md` | generated tables |
| `tests/test_stage45_harness.py`, `test_multi_target.py`, `test_pi_interaction.py`, `test_soft_sim.py` | Stage 4.5 tests |

Stage 5 (PPO) is not started.
