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

RESULTS_PENDING

## 1. Reproducible baseline (Task 1)

The box was a fresh Kaggle container (2 x T4, 4 vCPU, 31 GB): torch 2.10.0+cu128, CUDA 12.8,
torch_geometric 2.8.1, Python 3.12.13, Yosys 0.69+274. It cloned main at 0ce4c8e (clean apart from
untracked reference PDFs on the laptop, which no code reads) and rebuilt every dataset from scratch
with the Stage 9 build jobs (`box/jobs10/0*.job`, 31 minutes on two CPU workers).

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

TABLES_PENDING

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
not view a 0-dimensional Adam step tensor as bytes; fixed in 4a2a628, then 40 / 40). FULL_SUITE_PENDING

## 7. Compute and budget

COMPUTE_PENDING
