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

ANSWERS_PLACEHOLDER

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

MAIN_TABLE_PLACEHOLDER

COMPARISONS_PLACEHOLDER

## 3. Longer training (C)

CURVE_PLACEHOLDER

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

MULTI_RESULT_PLACEHOLDER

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

HEAD_RESULT_PLACEHOLDER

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

SURROGATE_RESULT_PLACEHOLDER

## 7. Hard faults

HARD_PLACEHOLDER

## 8. Held-out circuits: similar scale vs larger

HELDOUT_PLACEHOLDER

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

FAILURE_PLACEHOLDER

## 10. Cost

COST_PLACEHOLDER

## 11. Tests

TESTS_PLACEHOLDER

## 12. Should the next stage be PPO?

PPO_PLACEHOLDER

## 13. Limits

LIMITS_PLACEHOLDER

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
