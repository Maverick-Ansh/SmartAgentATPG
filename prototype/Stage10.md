# Stage 10: Deterministic training audit and PPO fine-tuning

```
(circuit, fault) -> topological encoder -> PI head -> one vector                   gatesmix seed 2, the start
Task 1   re-score the start on R8, hashes, data records, versions
Task 2   same seed twice: PyTorch defaults vs deterministic kernels, supervised AND PPO updates
Task 3   PPO defined before training: exact detection reward, KL to the start, Stage 5's settings
Task 4   arm A PPO vs arm B supervised continuation, same faults in the same minibatches, 4 seed pairs
Task 5   selection on R8 only, then the blind test by flow / circuit / difficulty, run-level intervals
judged by exact single-fault simulation, per fault, every number                      ALWAYS
```

Stage 9 left a recommended start (gatesmix seed 2) and a warning: retraining with the same seed
moved R8 by up to 4.2 points, so no single-run comparison could be trusted. Stage 10 first asks
whether training can be made exactly repeatable, then runs a paired, pre-registered comparison of
exact-reward PPO against a supervised continuation that sees the same faults with the same number
of updates. No adversary, no new architecture, no new data.

Every generated table is in `results/stage10/tables.md` (from `scripts/stage10_report.py`, which
reads only result files). The pre-registration is `results/stage10/protocol.md` (commit fe40a7f,
written after the determinism audit and before any main run took a step).

Labels: **[established]** = an earlier stage's committed result, quoted; **[reproduced]** =
recomputed in Stage 10 from committed files; **[new]** = measured in Stage 10 under the registered
protocol; **[exploratory]** = new but not a registered test.

## 0. The answers

"Held-out" is the 2,459 techmap faults and 2,472 gates-flow faults of the five blind ISCAS circuits
(c2670, c3540, c5315, c7552, c6288), each flow pooled. "Familiar" is the 984 unseen faults of the six
ISCAS training circuits. A = PPO, B = supervised continuation, both from gatesmix seed 2, four seed
pairs, deterministic kernels. Intervals are run-level: 95% t intervals over the four paired differences
(3 df), plus Stage 9's two-level bootstrap where noted. Every Stage 10 checkpoint was scored on test only
after `selection.json` was written (10:51:00 UTC, pusher commit 6892a68, which holds no test record).

1. **Can supervised and PPO training be made deterministic, and at what cost?** **Yes, bit for bit, on
   this stack** [new]. With `torch.use_deterministic_algorithms(True)`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`
   and `PYTHONHASHSEED=0`, two runs from the same seed have identical weights, identical optimizer
   state, identical logs and identical exact detection on every R8 fault. That holds for the supervised
   gatesmix trainer (250 steps), the PPO arm and the supervised-control arm (20 iterations each). No
   operation in the training path lacked a deterministic kernel. **Cost: 1.6x per supervised step** (3.8
   vs 2.4 s). With PyTorch's defaults the same two runs already differ in the first PPO forward pass (8th
   digit), and after 250 supervised steps they disagree on 5.7% (techmap) and 7.6% (gates) of R8 faults.
2. **How large is run-to-run variation relative to the expected PPO improvement?** With default kernels
   it is larger than any effect here. Stage 9's same-seed retrains moved R8 by up to 4.2 points
   [established], and 250 steps already flip 6-8% of R8 faults [new]. With deterministic kernels the only
   variation left is the seed (data order and sampling). Across seeds the held-out detection of one arm
   varies by 0.2 to 0.6 points (sd), and the paired PPO-minus-control difference by 0.2 points. Stage 5 had
   suggested about +2 points over a matched control on familiar faults [established]. The effect found
   here is about a quarter of that on the primary outcome. It is resolvable only because the design is
   paired and deterministic.
3. **Does PPO outperform compute-matched supervised continuation?** **Yes, narrowly** [new]. Primary
   outcome (held-out, mean of the two flows): **A - B = +0.57 [+0.25, +0.89] points, all four pairs
   positive** (+0.38, +0.83, +0.44, +0.63). Validation agrees: R8 R +1.12 [+0.90, +1.34], all four pairs.
   The supervised continuation itself goes nowhere (held-out -0.2 / -0.3 against the start). PPO is +0.8
   above the start on the gates flow.
4. **Does any gain transfer to unseen circuits and both synthesis flows?** **Unseen circuits yes, both
   flows no.** Held-out gates flow: **+1.13 [+0.52, +1.74]** (two-level bootstrap +1.13 [+0.22, +2.06]),
   with three of four pairs individually significant (McNemar p 0.012 to 0.042). Held-out techmap:
   **+0.01 [-0.63, +0.65]**, nothing. The gates gain sits mostly in c5315 (+3.75 [+0.60, +6.90]) and c7552
   (+1.60 [+0.45, +2.76]). R8 pointed the other way per flow (techmap +1.97, gates +0.27). The validation
   tier detected that PPO helps, not where.
5. **Does PPO improve hard faults or merely familiar faults?** **Neither.** Hard held-out faults (p_rand
   < 1%) stay at 2-7%: techmap +0.71 [-4.79, +6.21], gates -0.17 [-1.08, +0.75]. Familiar faults: -0.03
   [-2.08, +2.03], and familiar hard faults lean negative (-5.0 [-10.3, +0.3]). The gain is in
   medium-difficulty gates-flow faults (1% <= p_rand < 10%: +2.85 [+1.54, +4.16]). It is a propagation
   gain: activation is unchanged (78.0 vs 77.4, start 78.1), while detection among activated faults is
   58.3 vs 57.3 (start 57.2).
6. **Is the gain robust across independent runs?** **In direction, yes. In size it is small and partly
   tied to selection.** Every pair is positive on the primary outcome and on R8. Eleven of PPO's 12
   snapshots score above the start on R8, and every control snapshot scores at or below it. The registered
   no-selection secondary (each run's final iterate) gives +0.49 [-0.78, +1.75], three of four pairs
   positive (gates +1.00 [-0.25, +2.25]). The c5315 gates gain survives there (+4.20 [+2.12, +6.28]).
7. **Is the model ready for adversarial MARL, or does PPO need another iteration?** **The registered
   rule says advance**: mean D > 0 with its 95% interval above 0, D > 0 on R8, and 4 of 4 pairs positive.
   The decision is taken as registered, with its limits stated plainly. The gain is +0.6 points, it lives
   in one synthesis flow, it does not reach hard faults, and it does not fix transfer (held-out techmap
   38.1 for both arms). Stage 11 can build on the PPO machinery and the deterministic setup. It should not
   expect PPO to have solved the coverage of hard faults, which is the adversary's target. Stage 11 is not
   started. If it starts from one PPO checkpoint, the validation-best one is `ppo_det_240_s0_at160`
   (R8 R 50.9, md5 `b1112bfbb4c1b37239a855167303277d`).

## 1. Reproducible baseline (Task 1)

The box was a fresh Kaggle container (2 x T4, 4 vCPU, 31 GB): torch 2.10.0+cu128, CUDA 12.8,
torch_geometric 2.8.1, Python 3.12.13, Yosys 0.69+274. It cloned main at 0ce4c8e (clean apart from
untracked reference PDFs on the laptop, which no code reads) and rebuilt every dataset from scratch
with the Stage 9 build jobs (`box/jobs10/0*.job`, 53 minutes on two CPU workers, alongside the audit).

| item | value |
|---|---|
| start | `results/stage8/ckpt/independent_care_sur0.1_1c_5000_s2_enc-topo_data-gatesmix.pt` |
| md5 / sha256 | `25936abf256f919da9bf1a936d207a77` / `4bf0c79c...cd9784`, equal to Stage 9's manifest |
| exact weight hash | `025cdeb5c6ffe345...` (src/determinism.state_sha256) |
| recipe | independent head, care loss + 0.1 surrogate (CPU, one circuit), 5,000 steps, batch 64, Adam 2e-3, seed 2, best step 4,000, 22,673 parameters |
| training data | gatesmix, 15,656 examples, 58 circuits: the data record equals Stage 8's in every field |
| R8 techmap re-score | **45.6**, 0 of 3,572 faults differ from Stage 9's committed record **[reproduced]** |
| R8 gates re-score | **53.8**, 0 of 3,582 faults differ **[reproduced]** |

The start's blind-test numbers are not recomputed for selection: they are Stage 9's (techmap 38.3,
gates 44.7, familiar 66.7) [established], and the start is re-scored on test only after
`selection.json` existed, as the "before" column.

## 2. Determinism audit (Task 2)

**What was looked at.** Every random source in the training path:

- **Data order:** batches and fault draws come from explicit `random.Random(seed)` streams
  (`stage45_train`: `Random(1000 + seed)`; Stage 10: one stream per iteration). There is no DataLoader
  and no worker process.
- **Sampling:** sampled vectors use a `torch.Generator` seeded per run; the critic is built after
  `torch.manual_seed(10000 + seed)`; the policy is built after `torch.manual_seed(seed)` and then
  overwritten by the strict load.
- **Dropout:** none (the topological encoder has no dropout; HGAT's is 0 by default).
- **Hash order:** `PYTHONHASHSEED=0` in every job. The surrogate scores one circuit per step, so no
  set-iteration order reaches the arithmetic.
- **GPU kernels:** `index_add_` in `segment_softmax`, in every sweep's aggregation (`TopoSweep.forward`)
  and in `vector_loss`, and their backward passes, use atomic float adds on CUDA. `scatter_reduce("amax")`
  (the softmax max) is order-independent. cuBLAS matmuls need a fixed workspace to be repeatable.
- **CPU:** the soft simulator and the exact simulator run on the CPU, single-threaded; both are
  deterministic.

`src/determinism.configure("on")` sets `torch.use_deterministic_algorithms(True)`, cuDNN deterministic,
no benchmark, and `CUBLAS_WORKSPACE_CONFIG=:4096:8`. No operation in the training path raised the
"no deterministic implementation" error, so nothing had to run in warn-only mode.

**Supervised test** (`scripts/stage10_train.py`: Stage 9's gatesmix trainer unchanged, seed 2, 250
steps of the 5,000-step schedule, the four runs at the same time on the same box):

| mode | run | train loss at 50 / 100 / 250 | familiar val det at 100 / 250 | raw-weight sha256 at 250 | ms / step |
|---|---|---|---|---|---|
| defaults | A | 0.836602 / 0.741637 / 0.588292 | 21.0 / 34.3 | `9b706050ef2a...` | 2,390 |
| defaults | B | 0.836591 / 0.738537 / 0.598591 | 18.3 / 32.0 | `c0a513e4174f...` | 2,413 |
| deterministic | A | 0.850408 / 0.738474 / 0.597962 | 20.3 / 32.0 | `4d3467cc49a6...` | 3,866 |
| deterministic | B | 0.850408 / 0.738474 / 0.597962 | 20.3 / 32.0 | `4d3467cc49a6...` | 3,803 |

- **Defaults:** the two runs already differ in the sixth digit of the first logged loss (step 50) and
  end with a largest parameter difference of 0.144. Scored on R8, **203 of 3,572 techmap faults and
  271 of 3,582 gates faults (5.7% / 7.6%) are detected by one run and not the other** after only 250
  steps [new].
- **Deterministic:** every logged number at every step is identical, the weights are identical to the
  bit (largest difference 0.0, same sha256), and **0 R8 faults differ** in either flow [new].
- **Cost:** 1.6x per step (3.8 vs 2.4 s, the four runs sharing four vCPUs). Inference in deterministic
  mode was also slower in the same runs' latency probe (c2670 batched 10.2 vs 4.9 ms per fault), so
  deterministic mode is a training setting; scoring is exact simulation of a 0/1 vector and does not
  depend on it beyond the policy's logits.
- The two modes, same seed, differ from each other from the first step (185 / 254 R8 faults at 250):
  deterministic kernels sum in a different, but fixed, order.

**PPO test** (`scripts/stage10_ppo.py`, 20 iterations from the start, seed 0; iterations 1-10 train
only the critic):

| run | policy hash at 10 | policy hash at 20 | optimizer state equal (10 / 20) | logs and monitoring identical |
|---|---|---|---|---|
| PPO, defaults, A / B | `025cdeb5...` / `025cdeb5...` | `9b288eb2...` / `035c6b45...` | no / no | no (first difference at iteration 1, entropy at the 8th digit) |
| PPO, deterministic, A / B | `025cdeb5...` / `025cdeb5...` | `a036b57e...` / `a036b57e...` | yes / yes | yes |
| PPO, deterministic, cached reference (main-run code), A / B | `025cdeb5...` / `025cdeb5...` | `f6ce2fa4...` / `f6ce2fa4...` | yes / yes | yes |
| supervised control, deterministic, A / B | `025cdeb5...` / `025cdeb5...` | `c6e027dd...` / `c6e027dd...` | yes / yes | yes |

`025cdeb5...` is the start's own weight hash: the warm-up leaves the policy untouched in every mode.
With PyTorch's defaults the critic's optimizer state already differs at iteration 10 and the policy
weights differ after ten policy updates, although after only 20 iterations no monitored fault had
flipped yet (familiar val 68.0 / R8 techmap 44.1 in both). With deterministic kernels both arms are
bit-identical, policy and optimizer state. The cached-reference change made after the audit (the
start's logits computed once per iteration) changes the trajectory (different hash at 20, as expected:
a different batch shape gives a different summation order) but keeps it deterministic.

**What remains nondeterministic:** nothing measured, in either arm, under `configure("on")` on this
software (torch 2.10.0, CUDA 12.8, T4). Different hardware or library versions can change the fixed
order, so "deterministic" means repeatable on the same stack, not identical across stacks.

**What it means for the comparison.** With deterministic kernels a seed is a complete description of a
run, and both arms of a seed see the same faults in the same order. So the four pairs differ only by
seed (data order and sampling), and the PPO-minus-control difference within a pair is caused by the
objective alone. The 1.6x cost was paid: every main run trained in deterministic mode.

## 3. The PPO experiment, defined before training (Task 3)

**Reused, not rewritten.** `src/ppo_atpg.py` is Stage 5's, unchanged: the Bernoulli policy over a
whole vector (log-probabilities from `logsigmoid`, logits clamped to +-20 inside the PPO
distribution), `ExactReward`, the detached critic, `advantages`, `ppo_clip_loss`, `value_loss`.
`scripts/stage10_ppo.py` adds only what Stage 10 needs: the gatesmix start, the gatesmix data, R8
monitoring, the supervised arm and the pairing. Stage 5's evaluation helper (`stage5_ppo.stochastic_eval`)
is imported as is.

**Start, checked.** `load_start` refuses a missing file, an md5 other than `25936abf...`, any
argument that is not the gatesmix recipe (head, loss, surrogate weight, steps, the `_enc-topo_data-gatesmix`
tag), and any missing or unexpected weight (strict `load_state_dict`). There is no code path that builds
a fresh model when loading fails. Every run asserts the file's md5 again at the end.

**Reward = exact detection.** r = 1 iff the good and faulty circuits differ at some primary output under
the sampled vector, by Stage 2's two-valued simulator (bit-parallel, all vectors of one fault in one
pass). That requires activation and propagation to an observable output, and nothing else counts. Tests:
every c17 fault under all 32 vectors equals `simulate.detects`, every rewarded vector activates its
fault, and c17 really has all three cases (detected, activated but blocked, never activated); a fault
PODEM proves redundant gets reward 0 under every vector. No soft-simulator probability enters the
reward or any evaluation.

**Untestable faults.** The training list holds PODEM-detected faults only (asserted at load), so no
impossible target is ever rewarded or counted. R8 and the test sets are Stage 7 / 8's detected-only
sets, unchanged.

**Stay-close constraint.** A frozen copy of the start (`ref`, `requires_grad_(False)`, eval mode) and a
Bernoulli KL(pi || start) per PI, summed over the fault's PIs and averaged over faults, weight 0.1 in
both arms. Tested: zero with zero gradient at the start, finite after updates, and a larger weight holds
the policy closer. The KL to the start, the share of deterministic bits that changed, the entropy and
the saturation are monitored on validation through training.

**Normalisation, action distribution, entropy.** Advantage r - V standardised over the batch's 512
(sample, fault) pairs; when every reward in the batch is equal it is exactly zero (tested), not NaN.
Entropy bonus 0.01 on the joint vector entropy. PPO-clip 0.2 on the whole-vector ratio; epochs stop early
if the approximate KL to the rollout policy exceeds 0.075, logged per iteration.

## 4. The controlled comparison (Task 4)

| | arm A, PPO | arm B, supervised continuation |
|---|---|---|
| start | gatesmix seed 2, strict load, md5 checked | same |
| training faults | gatesmix list, 64 per iteration | the same 64 faults, same minibatches |
| objective | PPO-clip on exact detection reward, entropy 0.01 | care-bit BCE + 0.1 x soft detection surrogate |
| stay-close | KL(pi \|\| start) x 0.1 | same |
| optimiser | Adam 3e-5, clip 1.0 (critic: Adam 1e-3) | Adam 3e-5, clip 1.0 |
| iterations / policy updates | 240 / 1,840 | 240 / 1,840 |
| snapshots | 80, 160, 240 | same |
| selection | best R8 R among snapshots | same |
| determinism | on | on |

Pairing goes further than seeds: iteration `it` of seed `s` draws its faults and shuffles its
minibatches with its own `random.Random(20000 + 1000 s + it)`, so arm A and arm B of a seed train on
exactly the same 64 faults per iteration, split into the same minibatches (tested by spying on every
collate call). With determinism on, each run is a pure function of its seed, so a pair differs only
in the objective. Compute is matched in policy updates and examples. In wall clock the arms differ: arm A
also samples and simulates 9 vectors per fault and trains a critic, arm B runs the soft simulator once
per minibatch.

## 5. Results (Task 5)

Every number below is in `results/stage10/tables.md` (sections 3-7), generated from the result files.

**Training** (`tables.md` section 3). Seven of the eight runs made 1,840 policy updates. PPO seed 2 made
1,838 (one KL early stop in 240 iterations). No run raised a collapse flag. PPO's training reward rose
from 0.68-0.70 to 0.72-0.75, while the deterministic vector's training detection stayed at about 0.75. So
the gain on the training faults is in the sampled policy (one-sample validation detection 58.5 -> 65.8 to
66.9), as in Stage 5. PPO moved away from the start much more than the control: KL to the start on
familiar validation 0.59-0.72 vs 0.04-0.05 nats per fault, and 1.5-2.5% vs 0.5-0.6% of deterministic
bits changed. It moved even more on the unseen R8 circuits (1.7-2.6 nats per fault on techmap, 0.9-1.1 on gates,
against 0.1-0.3 for the control). It lost a little diversity (entropy per PI 0.206 -> 0.17; best-of-8 on
validation 90.3 -> 86.3 to 87.7; the control stayed at 90.0-90.7). The
control's entropy did not move.

**Selection** (section 4, validation only, written 10:51:00 UTC before any test record existed). PPO chose
iterations 160, 240, 240 and 160; the control chose 80, 160, 80 and 80. The 12 PPO snapshots have R8 R
49.3-50.9, all but one above the start's 49.7. The 12 control snapshots have 49.1-49.7, all at or below it.

**Validation at the selected snapshots** (section 5):

| set | start | PPO | control | PPO - control over pairs [95% t] | per pair |
|---|---|---|---|---|---|
| R8 techmap | 45.6 | 47.4 +- 0.4 | 45.4 +- 0.1 | +1.97 [+1.45, +2.48] | +2.0, +2.1, +1.5, +2.3 |
| R8 gates | 53.8 | 54.0 +- 0.5 | 53.7 +- 0.2 | +0.27 [-0.33, +0.87] | +0.6, -0.2, +0.6, +0.1 |
| R (mean) | 49.7 | 50.7 | 49.5 | +1.12 [+0.90, +1.34] | +1.3, +1.0, +1.1, +1.2 |

**Blind test** (section 6):

| set | faults | start | PPO | control | PPO - control [95% t] | two-level bootstrap |
|---|---|---|---|---|---|---|
| held-out techmap | 2,459 | 38.3 | 38.1 +- 0.6 | 38.1 +- 0.2 | +0.01 [-0.63, +0.65] | +0.01 [-1.13, +1.10] |
| held-out gates | 2,472 | 44.7 | 45.5 +- 0.2 | 44.3 +- 0.3 | **+1.13 [+0.52, +1.74]** | +1.13 [+0.22, +2.06] |
| **primary: mean of the two** | | 41.5 | 41.8 | 41.2 | **+0.57 [+0.25, +0.89]** | |
| familiar unseen faults | 984 | 66.7 | 66.4 +- 1.2 | 66.5 +- 0.3 | -0.03 [-2.08, +2.03] | -0.03 [-1.88, +1.75] |

Per circuit (PPO - control, 95% t over pairs):

| circuit | techmap | gates |
|---|---|---|
| c2670 | -0.61 [-2.22, +1.00] | +0.80 [-0.10, +1.70] |
| c3540 | -0.83 [-5.98, +4.31] | -0.25 [-1.97, +1.46] |
| c5315 | +0.55 [-2.32, +3.43] | **+3.75 [+0.60, +6.90]** |
| c7552 | +0.66 [-1.02, +2.34] | **+1.60 [+0.45, +2.76]** |
| c6288 | +0.25 [-1.48, +1.98] | -0.25 [-2.07, +1.57] |

c7552 (the propagation-bound circuit) gains in the gates flow only. c6288 (the activation-bound
multiplier) does not move in either flow. PPO did not change activation, and most of c6288's misses are
never activated [established, Stage 9].

By difficulty (p_rand from Stage 7's prand.json, held-out pooled):

| flow | p_rand < 1% (hard) | 1% to 10% | >= 10% |
|---|---|---|---|
| techmap | 6.7 vs 6.0, +0.71 [-4.79, +6.21] | +0.36 [-1.52, +2.25] | -0.29 [-2.13, +1.55] |
| gates | 2.2 vs 2.3, -0.17 [-1.08, +0.75] | **+2.85 [+1.54, +4.16]** | +0.52 [-0.60, +1.64] |
| familiar | 71.1 vs 76.1, -5.0 [-10.3, +0.3] | | |

On the familiar set PPO seed 0 alone lost 2.0 points.

**Secondary, final iterates without selection** (section 7): primary +0.49 [-0.78, +1.75] (per pair +0.12,
+1.42, -0.41, +0.81); techmap -0.03 [-1.63, +1.57]; gates +1.00 [-0.25, +2.25]; c5315 gates +4.20
[+2.12, +6.28]. The direction holds without validation selection, but the interval does not exclude 0.

**Each arm against the start** (one fixed start, so the interval covers run spread only): PPO held-out
gates +0.82 [+0.49, +1.15], techmap -0.19 [-1.09, +0.71]; control gates -0.31 [-0.80, +0.17], techmap
-0.20 [-0.57, +0.17]. So the difference is PPO gaining a little on the gates flow, not the control losing.

**Policy diagnostics.** No collapse. Entropy fell about 17%, the deterministic vector changed 1.5-2.5% of
its bits, and the KL anchor kept the familiar-validation KL under 0.75 nats per fault. The KL on unseen R8
circuits is 2-3x larger than on familiar faults, and that is where PPO's changes to the deterministic
policy show up. The familiar hard-fault loss is the one sign of over-sharpening (Stage 5 saw the same
pattern, larger, without the anchor).

## 6. Tests and engineering (Task 6)

`tests/test_stage10.py` (16 tests) covers:

- **exact reward:** every c17 fault under all 32 vectors equals `simulate.detects`; a rewarded vector
  always activates its fault; c17 has all three cases (detected, activated but blocked, never
  activated); a PODEM-redundant fault gets reward 0 under every vector; advantages stay finite when
  every reward is equal;
- **checkpoints:** `load_start` refuses a missing file, a wrong md5, a non-gatesmix recipe and an
  unexpected weight; the committed start has the recorded md5, best step and parameter count; a
  Stage 10 snapshot round-trips into the Stage 7 evaluator with identical weights and logits;
- **KL constraint:** zero with zero gradient at the start; a larger weight holds the policy closer;
- **reproducible initialisation and pairing:** both arms collate exactly the same faults in the same
  minibatches; two CPU runs of either arm from the same seed have bit-identical parameters, optimizer
  state and logs, and a different seed differs; the warm-up makes no policy update in either arm;
- **evaluation is read-only:** monitoring and Stage 7's scorer change neither the weights, the
  reference copy nor the optimizer state.

Stage 10 + Stage 5 PPO tests on the box: 40 passed (one earlier run failed on a hash helper that could
not view a 0-dimensional Adam step tensor as bytes; fixed in 4a2a628, then 40 / 40). **Full suite on the box after all Stage 10 changes: 1,098 passed, 2 failed, 1 skipped (13 min 31 s,
Yosys 0.69+274).** The two failures are the known `test_depth_matches_the_iscas85_sweep[c432-nand-41]`
and `[c432-gates-27]`: ABC's mapping changed between Yosys nightlies 0.69+24 and 0.69+59 (Stage 7
section 1), and the expected depths were not changed to make them pass. The skip is, as in Stages 8
and 9, presumably Stage 7's vocab-data isolation test, whose data was not rebuilt. Stage 9 ended at
1,084 passed; Stage 10 adds 16 tests.

Engineering notes:

- **Every checkpoint is preserved.** The start is read, never written (md5 asserted before and after each
  run). Stage 10 writes only `build/stage10/` and `results/stage10/`.
- **Evaluation never trains.** `stage10_eval.py` rebuilds each policy, scores under `torch.no_grad`, and
  records the checkpoint's md5 before and after; the monitoring path is tested read-only.
- **Blind data stayed out of every choice.** `stage10_ppo.py` never loads a test set for scoring,
  `stage10_select.py` refuses to run once a Stage 10 test record exists, and `stage10_eval.py` refuses
  test / flows scoring of any Stage 10 checkpoint that `selection.json` does not list.
- **Two orchestration slips, both caught.** The audit summary first ran before the cached-reference PPO
  pair had finished (the feeder never overwrites a job file it already copied, so the job kept its old
  dependency line); a second job (`14b`) re-ran it. One merge of the box's logs conflicted with an
  unpushed local fast-forward; the box's copies were kept.

## 7. Compute and budget

One Kaggle box, 2 x T4, 4 vCPU. Box clock from 08:19:09 UTC (first probe) to the commit.

| phase | box clock (UTC) | what ran |
|---|---|---|
| setup | 08:21-08:27 | clone, PyG, Yosys, Stage 4 / 6 data |
| rebuilds | 08:27-09:20 | gates / aig flows and maps, X7, R8, V7 (needed for R8 and the gates test) |
| determinism audit | 08:31-09:15 | 4 supervised runs (10-16 min each), 8 PPO / control runs (5-13 min), R8 scoring, summary |
| pre-registration | 08:53 | protocol.md values from the audit; main jobs pushed with it (fe40a7f) |
| main runs | 08:54-10:50 | 8 runs, up to 8 at once on 4 vCPUs: 77-92 min each, 18-22 s per iteration |
| selection scoring | 10:42-10:51 | R8 of all 24 snapshots; selection.json at 10:51:00 |
| blind scoring | 10:51-10:58 | test (techmap + familiar) and gates-flow sets for 14 checkpoints + the start |
| report, full suite | 10:58-11:05 | tables.md; pytest tests/ (13.5 min); queue stopped 11:08 |

That is 2 h 39 min of box time to the tables and 2 h 49 min to the end of the full suite, inside the
5-hour budget (about 5.6 T4-hours). The budget forced no
omission: all four seed pairs ran as planned. What it did set is N = 240 iterations (Stage 5 used 400),
fixed from the audit's timing before any main run. The 4 vCPUs set the pace, not the GPUs (GPU
utilisation 30-85%): the topological encoder walks the netlist level by level, and the simulators run on
the CPU. Deterministic kernels cost 1.6x per supervised step. Per run: 191,160 exactly simulated vectors
for PPO (rollouts plus monitoring) and 52,920 for the control (monitoring only); peak GPU memory 297 MB.
Inference latency is the same for both arms (same architecture): 2-16 ms per fault batched on the
held-out circuits except c6288 (59 ms), on a T4 shared with three trainers (`tables.md` section 8).

## 8. Decision

**Advance to Stage 11, as registered, with stated limits.** PPO beats a supervised continuation that saw the
same faults with the same number of updates: +0.57 [+0.25, +0.89] points on the blind held-out circuits,
4 of 4 pairs, and +1.12 on R8. The whole gain is on gate-level netlists (+1.13), none on techmap, none on
familiar faults, and none on hard faults. It is a propagation gain, the failure mode Stage 9 said nothing
had targeted, but it is small. Deterministic training is now available and cheap enough (1.6x) to make
every future comparison exactly repeatable; Stage 11 should keep it on. Stage 11 (adversarial MARL) was not
started.

<!-- REPRODUCE-START -->
## Reproduce

```
# a Kaggle box (2 x T4), OSS CAD Suite 2026-10-10 (Yosys 0.69+274), from prototype/
# job queue as in Stage 8 / 9: box/worker.sh with Q=/kaggle/working/q10 LOG=/kaggle/working/logs10;
# box/feeder10.sh feeds box/jobs10/*.job from main, box/pusher10.sh pushes results to kaggle-xfer,
# box/mon10.sh logs load / memory / GPU
bash box/setup.sh                                          # clone, PyG 2.8.1, Yosys, Stage 4 / 6 data
# rebuilds: box/jobs10/0[0-7]*.job (gates / aig flows and maps, X7, R8, V7, maps)
F="--head independent --loss care --surrogate 0.1 --surrogate-sim cpu --surrogate-one-circuit"
PYTHONHASHSEED=0 python scripts/stage10_train.py --det off -- $F --steps 5000 --eval-every 50 --snapshots 250 --stop-at 250 --seed 2 --tag _offA  # offB, onA, onB
PYTHONHASHSEED=0 python scripts/stage10_ppo.py --arm ppo --seed 0 --iters 20 --snapshots 10,20 --eval-every 10 --det on --tag _aud2A    # audit pairs
python scripts/stage10_eval.py --mode r8 --rep techmap --only '^(s10a/|s8/)'                           # and --rep gates
python scripts/stage10_audit.py                                                                     # -> audit.json
bash box/make_jobs10.sh 240 80,160,240 on                                                           # the registered main jobs
PYTHONHASHSEED=0 python scripts/stage10_ppo.py --arm ppo --seed S --iters 240 --snapshots 80,160,240 --eval-every 40 --det on   # S = 0..3
PYTHONHASHSEED=0 python scripts/stage10_ppo.py --arm sl  --seed S --iters 240 --snapshots 80,160,240 --eval-every 40 --det on
python scripts/stage10_eval.py --mode r8 --rep techmap --only '^s10/(ppo|sl)_det_240_s[0-3]_at'     # and --rep gates
python scripts/stage10_select.py --iters 240 --det                                                  # -> selection.json
python scripts/stage10_eval.py --mode test  --only '<selection ids + start>'                         # refuses anything else
python scripts/stage10_eval.py --mode flows --sets '^gates:test-circuit:' --only '<same>'
python -m pytest -q tests/
python scripts/stage10_report.py                                                                    # -> results/stage10/tables.md
```

With `--det on` on the same software stack, every run above is bit-for-bit repeatable from its seed.

## Files

* `Stage10.md` (this report), `results/stage10/tables.md` and `summary.json` (generated),
  `results/stage10/protocol.md` (pre-registration).
* `results/stage10/audit.json` (Task 1 record and the determinism audit), `selection.json`,
  `runs/*.json` (every run: per-iteration logs, monitoring, snapshot and optimizer hashes, timing),
  `{r8_techmap, r8_gates, test, flows}/*.json` (per-fault detection and activation bits),
  `audit/runs/*.json` (the supervised audit runs), `ckpt/` (all 24 main snapshots and the PPO audit
  snapshots), `logs/` (every job file, log and exit code).
* Code: `src/determinism.py`, `scripts/stage10_{train,ppo,eval,select,audit,report}.py`,
  `box/{feeder10,pusher10,mon10,make_jobs10}.sh`, `box/jobs10/`, `tests/test_stage10.py`.
<!-- REPRODUCE-END -->
