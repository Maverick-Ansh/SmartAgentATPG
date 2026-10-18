# Stage 11: Adversarial fault selection (a first MARL experiment)

```
generator   (circuit, fault) -> topological encoder -> PI head -> one vector       Stage 10's PPO snapshot, unchanged
adversary   4 valid training faults -> score(static features) -> pick one          a 1,243-parameter net, own optimiser
game        generator paid r = exact detection; adversary paid 1 - r on its picks   zero-sum on half of every batch
controls    A frozen | B PPO continuation (uniform faults) | D hard-fault heuristic (no learning)
judged by   exact single-fault simulation, per fault, every number                  ALWAYS
```

Stage 10 ended with a recommended PPO checkpoint and the observation that PPO's small gain did not reach
hard faults, "which is the adversary's target". Stage 11 builds the smallest adversarial system that can
test that. A second agent chooses which valid training faults the generator practises on, and is paid
for every miss. The stage then asks whether this beats simply continuing PPO with the same compute. There
is no circuit generator, no new architecture and no new data: the adversary only reweights Stage 8's
training pool.

Every generated table is in `results/stage11/tables.md` (from `scripts/stage11_report.py`, which reads only
result files). The pre-registration is `results/stage11/protocol.md`.

Labels: **[established]** = an earlier stage's committed result, quoted; **[reproduced]** = recomputed in
Stage 11 from committed files; **[new]** = measured in Stage 11 under the registered protocol;
**[exploratory]** = new but not a registered test.

## 0. The answers

"Held-out" is the 2,459 techmap faults and 2,472 gates-flow faults of the five blind ISCAS circuits
(c2670, c3540, c5315, c7552, c6288), each flow pooled. "Familiar" is the 984 unseen faults of the six ISCAS
training circuits. A = Stage 10's `ppo_det_240_s0_at160`, frozen. B = PPO continuation with uniform faults,
C = learned adversary, D = heuristic selector. B, C and D each have 4 seeds, 240 iterations and
deterministic kernels, and all start from A. Intervals are 95% t intervals over the four seeds (3 df),
paired by seed. Every Stage 11 checkpoint was scored on test only after `selection.json` was written
(17:00:03 UTC).

1. **Is the adversarial training loop correct and reproducible?** **Yes** [new].
   - Two runs from one seed are bit-identical: every snapshot hash (generator policy and optimizer,
     adversary weights and optimizer, heuristic table) and every logged number, for both selector arms.
   - The rewards are exact: the generator's matches `simulate.detects` vector by vector, and the
     adversary's is 1 - that, from the same rollouts. The two agents' updates touch only their own
     parameters, and every pool fault is a re-simulated PODEM-detected training fault (all tested).
   - Stage 10's code path still reproduces Stage 10's recorded hashes after the refactor.
   - Arm A re-scored in this container differs from Stage 10's records on 0 of 7,154 R8 faults and 0 of
     5,915 blind faults.
   - The full suite on the box: 1,112 passed, 2 failed (the two known Yosys-depth tests), 1 skipped.
2. **Does the learned adversary find difficult faults more effectively than uniform or heuristic
   selection?** **More than uniform, less than the heuristic** [new].
   - Over training, its picks were missed 13.1 points more often than the uniform half of the same
     batches: [+11.3, +14.8], 4 of 4 seeds, rising from +5 to +8 in the first quarter to +14 to +17 in the last.
     Arm B, with no selector, shows +0.4 [-0.6, +1.4].
   - The heuristic, which starts from a census of arm A on every pool fault, reaches +33.6 [+31.7, +35.5].
   - Measured by that census (which C never saw), C's picks were faults arm A detects 59% of the time
     against 72.5% for uniform picks, and twice as often faults arm A never detects (12% vs 6.7%).
   - It learned this from static features alone, mostly by moving training toward c1355 and c1908 (31%
     and 21% of its picks vs 15% and 14% of the pool). Its group entropy never fell below 0.26 nats (start
     1.39, collapse threshold 0.1).
3. **Does adversarial training beat PPO continuation at comparable compute?** **Not shown** [new]. The
   primary outcome is **C - B = +0.26 [-0.22, +0.73]** points, 3 of 4 seeds positive (+0.5, -0.1, +0.1, +0.5).
   On R8, C - B is +0.15 [-0.60, +0.90], and on the final iterates without selection it is +0.05
   [-0.71, +0.80]. By the registered rule this is "not shown". The compute is matched: same iterations,
   faults, simulated vectors and policy updates. C cost 6% more wall clock per iteration, because its
   picks lean to larger circuits.
4. **Does any gain transfer to unseen circuits and both synthesis flows?** **No** [new].
   - Against arm A on the held-out circuits, no trained arm improves: B -0.88 / +0.11, C -0.87 / +0.62,
     D +0.13 / +0.16 (techmap / gates), every interval including 0.
   - No per-circuit C - B interval excludes 0, in either flow.
   - The heuristic's secondary D - B = +0.53 [+0.10, +0.97] (4 of 4) comes from the techmap flow, where B
     fell below A and D did not. It vanishes without selection (final iterates +0.02 [-1.21, +1.25]), so
     it is a selection effect, not a robust gain [exploratory].
5. **Does the generator retain previously learned capabilities?** **Yes, with churn** [new].
   - Familiar faults *improve* for every trained arm: +2.0 (B), +3.0 (C), +2.2 (D) over A, all
     intervals above 0. C - B there is +0.91 [-0.21, +2.04].
   - On the held-out circuits each arm keeps 90-94% of the faults A detects and gains 4.5-6% of those A
     misses, so the net change is near zero. Activation and detection among activated faults on the
     held-out circuits do not move, and no collapse flag fired.
   - The KL to the supervised reference rose from 0.56 to 0.66-0.89 nats per fault, comparable to
     Stage 10's 0.59-0.72.
6. **Are improvements concentrated on hard faults or particular circuit families?** **No improvement
   reaches hard held-out faults.**
   - With selection, every trained arm sits below A on hard techmap faults: A 9.3%, B 5.8%, C 5.5%,
     D 6.2%. On hard gates-flow faults all are near 2%.
   - Without selection, C - B on hard techmap faults is +3.04 [+1.92, +4.15] (C 7.3 vs B 4.3, still
     below A). That is a single cell among many secondary comparisons and is labelled [exploratory].
   - The only consistent gain is in-distribution: familiar faults, detected-among-activated 74.2 -> 77.5
     (C), i.e. better propagation on circuits the generator has seen.
7. **Is the adversarial MARL approach ready for a larger multi-seed experiment?** **Not in this form.**
   - The loop is correct, reproducible, cheap (+6% wall clock) and stable, and the adversary does what
     it is paid to do.
   - But pushing harder on faults *of the training circuits* sharpens the generator on those circuits and
     does not move transfer. That repeats the finding of Stages 6-10, that the bottleneck is the training
     distribution of circuits, not the choice of faults within it.
   - A bigger multi-seed run of this game would most likely measure a +0.0 to +0.5 point effect more
     precisely. Section 8 gives the experiment the evidence points to instead.

## 1. Baseline and protocol audit (Task 1)

The box was a fresh Kaggle container (2 x T4, 4 vCPU, 31 GB): torch 2.10.0+cu128, CUDA 12.8, the Stage 10
stack. Its first image had no GPU and no GitHub secret, so it was switched to GPU T4 x2 with the secret attached
before anything ran. It cloned main and rebuilt every dataset from scratch with Stage 10's build jobs
(`box/jobs11/0*.job`, 13:36-14:13 UTC, 37 minutes).

| item | value |
|---|---|
| arm A / generator start | `results/stage10/ckpt/ppo_det_240_s0_at160.pt`, Stage 10's validation-best PPO snapshot (R8 R 50.9) |
| md5 | `b1112bfbb4c1b37239a855167303277d`, equal to Stage 10's report |
| policy weight hash | `f2f0bac900a9fd9f...`, equal to Stage 10's run record for iteration 160 |
| KL reference | `results/stage8/ckpt/independent_care_sur0.1_1c_5000_s2_enc-topo_data-gatesmix.pt`, md5 `25936abf...` |
| R8 techmap re-score | **0 of 3,572 faults differ** from Stage 10's committed record **[reproduced]** |
| R8 gates re-score | **0 of 3,582 faults differ** **[reproduced]** |
| Stage 10 code path | Stage 10's deterministic 20-iteration PPO audit run, re-run through the refactored `stage10_ppo.update`: policy hashes `025cdeb5...` at 10 and `f6ce2fa4...` at 20, **equal to Stage 10's record** |
| pool | 15,656 faults, 58 circuits, sha256 `60b9490fe41a8612...`; every target re-simulated and detecting |
| split hashes, versions | `results/stage11/audit.json` (sha256 over sorted fault keys of the pool, validation, R8, test and gates-flow sets) |

The split, the evaluation sets, the scorer and the selection rule are Stage 10's, unchanged.
Blind test circuits and their results took no part in adversary training, reward shaping, checkpoint
selection or any hyperparameter. The one hyperparameter set in Stage 11, the adversary's learning rate,
came from training-data dynamics by a rule committed before its pilots finished (section 3).
Randomness is fully seeded: the groups and shuffles come from `Random(30000 + 1000 s + it)`, the
generator's samples from a CUDA generator seeded `3000 + s`, the adversary's init from `40000 + s`
(inside `fork_rng`), and its choices from a CPU generator seeded `4000 + s`.

## 2. The adversarial game (Task 2)

**Players.** The generator is Stage 10's policy: the topological encoder and PI head, a Bernoulli
distribution over a whole primary-input vector, and Stage 10's detached critic. It is initialised from
`ppo_det_240_s0_at160`, both policy and critic. The adversary is a new, separate network
(`src/adversary.py:AdversaryNet`). It computes score(f) = MLP(features of f) + bias(circuit of f), with one
hidden layer of 32 tanh units. The output layer and the circuit biases start at exactly zero, so the
untrained adversary chooses uniformly. Its features are static. Every one of them is computed once from the
netlist and the fault, before training: the fault site's structural columns, the stuck value, stem or branch,
the fan-in and fan-out cone sizes, the share of PIs in the fan-in cone and of POs in the fan-out cone, and
the circuit size. It never sees the generator's activations, the census or any difficulty label.

**One iteration** (`scripts/stage11_marl.py:iteration`):

1. 64 slots. Each slot gets a group of 4 distinct faults drawn uniformly from the training pool.
2. Slots 0-31 take member 0 of their group, a plain uniform draw. In slots 32-63 the selector picks one
   member. Arm C's adversary samples it from softmax(score). Arm B takes member 0 there too, so B is uniform
   sampling. Arm D takes the member with the lowest recent detection rate.
3. The generator update is `stage10_ppo.update`, unchanged. Each fault gets 8 sampled vectors plus the
   deterministic one, the reward is exact, and the loss is PPO-clip 0.2 + entropy 0.01 + 0.1 x KL to the
   supervised gatesmix start, with Adam at 3e-5.
4. Arm C: each selected slot k pays the adversary R_k = 1 - (share of its 8 sampled vectors that detected
   the fault). The adversary makes one REINFORCE step on -(R_k - b_k) log q(pick_k | group_k), minus 0.01
   times the group entropy. The baseline b_k is the mean R of the other 31 selected slots (leave-one-out, so
   the estimate stays unbiased). Arm D: the rate of every rolled-out fault overwrites its table entry.

**Rewards.** The generator earns r in {0, 1} per sampled vector: 1 if and only if the faulty circuit
differs from the good one at some primary output. The adversary earns 1 - r on its own picks, averaged over
the same samples. On the selected half of the batch the game is therefore exactly zero-sum: the adversary
gains what the generator misses. The uniform half is outside the game. It keeps half of every batch on the
training distribution, which guards against forgetting and keeps both agents' gradients on familiar ground.

**Why this is stable enough for a first experiment.**

- *Only valid actions.* The pool is Stage 8's gatesmix training list: 15,656 faults that PODEM detected.
  Every run re-simulates every pool target vector and asserts it detects its fault. Every run also asserts
  the pool shares no fault with the familiar validation or test sets and no circuit with the held-out ISCAS
  circuits or R8. An untestable or aborted fault cannot be chosen because it is not in the pool. Pressure
  toward "impossible" targets is therefore handled by construction, from PODEM's verified labels.
- *Bounded pressure.* A fault can be picked only from inside a group of 4. On the selected slots its rate
  is at most 4 times uniform, and over the whole batch at most 2.5 times uniform, whatever the adversary
  learns. The adversary can reshape the training distribution but cannot concentrate it on a handful of
  faults.
- *No extra simulation, no reward hacking surface.* The adversary's reward comes from the generator's own
  exact rollouts of the picked faults. It cannot be paid for a simulator failure, because a vector that
  fails to simulate raises rather than scoring 0. It cannot be paid for an invalid input, because the
  generator always emits a full 0/1 vector over the circuit's PIs. Unpicked candidates are never simulated.
- *Exact gradients, separate parameters.* Each selected slot is one categorical choice with an exact
  log-probability. The two agents have disjoint parameters and optimisers. The generator's loss reaches no
  adversary weight, and the adversary's loss reaches no generator weight (tested).
- *A learning-rate rule fixed before seeing its outcome* (protocol). See section 3.

**The heuristic control (arm D)** is not learned and is labelled as such. Its table starts from arm A's
census: arm A's sample-detection rate on every pool fault, 8 samples each. In each group it picks the
member with the lowest rate. After each rollout, the observed rate replaces that fault's entry. D therefore
uses information that C does not have: a census of all 15,656 faults, which cost 211 s once. D separates
the benefit of training on hard faults from the benefit of learning which faults are hard.

## 3. The minimum viable loop and the pilot (Task 3)

Before any main run, the tests in section 6 passed on the box: 53 Stage 11 + Stage 10 + Stage 5 tests, and then
the real-pool test once every dataset was built. Seven short deterministic runs from seed 0 then exercised the
whole cycle on the real data: the adversary chooses a valid training fault, the generator emits a
full-length 0/1 vector, exact simulation scores it, both agents get their reward, both update, and snapshots
save and reload. All numbers are in `results/stage11/audit.json`; tables in `tables.md` section 2.

| pilot (30 iterations unless noted) | replay of the same seed | selected - uniform miss, mean over iterations | adversary entropy, first -> last |
|---|---|---|---|
| B, uniform (both halves uniform) | (deterministic in Stage 10) | +0.020 (se 0.017): no selection, as it should be | - |
| C, learned adversary, lr 1e-2 | **bit-identical**: every snapshot hash (policy, optimizer, adversary, adversary optimizer) and every logged number | **+0.095 (se 0.021)** | 1.386 -> 0.635 nats |
| D, heuristic | **bit-identical**, heuristic table hash included | **+0.351 (se 0.018)** | 0 (greedy, not learned) |
| C at lr 3e-3, 40 iterations | | +0.025 (se 0.015) | 1.386 -> 1.072 (mean over 36-40: 1.102) |
| C at lr 1e-3, 40 iterations | | -0.009 (se 0.012): nothing learned yet | 1.386 -> 1.376 (1.378) |

The learned adversary at lr 1e-2 found harder faults within 30 iterations. Its scores ranked random-logic
generated circuits and c1355 (the XOR-rich error-correction circuit) highest, and c17 and the priority
encoders lowest. But its entropy was falling toward collapse, which section 2 explains: Adam moves every one
of its 1,243 parameters by about lr per step, so the spread of the scores grows with lr times the parameter
count, whatever the signal. The fix was registered before its outcome was known (commit f26d85a, 14:11 UTC):
**the largest of {3e-3, 1e-3} whose mean group entropy over iterations 36-40 is at least 1.0 nats**. That
rule chose **3e-3**. This is the only Stage 11 hyperparameter, and it was fixed from training-data dynamics only.

## 4. The controlled experiment (Task 4)

Pre-registered in `results/stage11/protocol.md` (commits ceb1bfd and d8eaf84, written after the pilot and before any main
run took a step).

| | A | B, PPO continuation | C, learned adversary | D, heuristic |
|---|---|---|---|---|
| start | Stage 10 `ppo_det_240_s0_at160`, frozen | same, policy + critic | same | same |
| faults per iteration | - | 64 uniform | 32 uniform + 32 picked by the adversary | 32 uniform + 32 lowest-rate picks |
| groups, uniform half, shuffles | - | from `Random(30000 + 1000 s + it)` | identical to B's | identical to B's |
| generator objective | - | PPO-clip on exact detection, entropy 0.01, KL to the gatesmix start 0.1 | same | same |
| selector | - | - | REINFORCE on 1 - detection, lr 3e-3, entropy 0.01 | arm A's census, then the latest observation |
| iterations / policy updates | - | 240 / 1,920 | 240 / 1,920 | 240 / 1,920 |
| snapshots, selection | - | 80, 160, 240; best R8 R | same | same |
| seeds | - | 0, 1, 2, 3 | 0, 1, 2, 3 | 0, 1, 2, 3 |
| determinism | - | on | on | on |

Compute is matched in iterations, faults, simulated vectors and policy updates. All 12 runs trained
at the same time on one box. A seed's three arms differ only in the 32 selected slots of each batch.

## 5. Results (Task 5)

Every number below is in `results/stage11/tables.md` (sections 3-8), generated from the result files.

**Training** (`tables.md` section 3). All twelve runs made 1,920 policy updates, except D seed 2 with 1,918
(one KL early stop). No run raised a collapse flag. The training reward is the rate over the whole batch,
so it reflects what each selector feeds the generator:

- B (uniform) rose 0.72-0.74 -> 0.74.
- C fell 0.70-0.71 -> 0.66-0.67, as the adversary learned to pick harder faults.
- D held near 0.56-0.58: its half of every batch was missed about 60% of the time throughout.

So D's generator trained on the hardest diet and C's on a harder one than B's, with the uniform half
identical in all three. Familiar-validation detection on the 300-fault monitoring sample moved within its
noise (66-70%) in every arm. The KL to the supervised reference rose from 0.56 to 0.66-0.89 nats per
fault, and the entropy per PI fell from 0.179 to 0.156-0.174.

**The adversary at work** (section 3, second and third tables):

| | B, uniform | C, learned adversary | D, heuristic |
|---|---|---|---|
| selected - uniform miss, over training [95% t over seeds] | +0.4 [-0.6, +1.4] | **+13.1 [+11.3, +14.8]** | +33.6 [+31.7, +35.5] |
| first -> last quarter | ~0 | +5..+8 -> +14..+17 | +34 -> +31 |
| arm A's census rate on the picks (uniform half: 72.5) | 72.4-73.1 | 58.6-59.8 | 35.2-36.6 |
| picks that arm A never detects (uniform half: 6.3-6.8%) | 6.4-6.8% | 11.9-12.6% | 22.1-24.1% |
| distinct faults among 7,680 picks | ~6,100 | ~5,300 | ~4,900 |
| largest number of picks of one fault | 4-5 | 6-8 | 7-8 |
| KL(selected circuit mix \|\| pool) | 0.003-0.005 | 0.19-0.23 | 0.15-0.17 |
| top circuits among picks (pool share) | as the pool | c1355 31% (15%), c1908 21-22% (14%) | c1355 28% (15%), c1908 16% (14%), c499 11-12% (5%) |

The learned adversary found what the heuristic finds, about 40% as strongly, without ever seeing a
difficulty label. Its main lever was circuit choice. It moved training toward c1355 (arm A's census rate
49%, the second hardest circuit in the pool after c499 at 37%) and c1908 (68%, below the pool's 73%).
These are XOR-rich error-correction circuits; c499 and c1355 compute the same function. The heuristic
leaned on c499 and c1355. The 4-member groups kept it
from concentrating: no fault was picked more than 8 times in 7,680 picks.

**Selection** (section 4, validation only, written 17:00:03 UTC before any Stage 11 test record existed).
B chose iterations 80, 80, 80, 160. C chose 160, 160, 80, 240. D chose 240, 160, 80, 80. All 36 snapshots
score R8 R 49.7-51.2, around arm A's 50.9. On validation, 240 more iterations moved no arm clearly
off arm A.

**Validation at the selected snapshots** (section 5):

| set | A | B | C | D | C - B [95% t] (per seed) | D - B | C - D |
|---|---|---|---|---|---|---|---|
| R8 techmap | 47.6 | 47.4 +- 0.5 | 47.7 +- 0.7 | 47.8 +- 0.4 | +0.28 [-1.38, +1.93] (+0.9, +1.0, +0.4, -1.2) | +0.31 | -0.03 |
| R8 gates | 54.2 | 53.9 +- 0.4 | 53.9 +- 0.4 | 53.8 +- 0.3 | +0.03 [-0.40, +0.45] | -0.15 | +0.17 |
| R (mean) | 50.9 | 50.7 | 50.8 | 50.8 | +0.15 [-0.60, +0.90] (+0.6, +0.4, +0.2, -0.5) | +0.08 | +0.07 |

**Blind test** (section 6):

| set | faults | A | B | C | D | C - B [95% t] | two-level bootstrap |
|---|---|---|---|---|---|---|---|
| held-out techmap | 2,459 | 38.6 | 37.7 +- 0.6 | 37.7 +- 0.6 | 38.7 +- 0.6 | +0.01 [-1.59, +1.61] | +0.01 [-0.98, +0.97] |
| held-out gates | 2,472 | 45.3 | 45.4 +- 0.5 | 45.9 +- 0.9 | 45.4 +- 0.7 | +0.51 [-0.82, +1.83] | +0.51 [-0.46, +1.69] |
| **primary: mean of the two** | | 41.9 | 41.5 | 41.8 | 42.1 | **+0.26 [-0.22, +0.73]** | |
| familiar unseen faults | 984 | 64.6 | 66.7 +- 0.5 | 67.6 +- 0.6 | 66.8 +- 0.7 | +0.91 [-0.21, +2.04] | +0.91 [-0.20, +2.11] |

Secondary contrasts on the primary outcome: **D - B = +0.53 [+0.10, +0.97]** (+0.9, +0.4, +0.2, +0.6) and
C - D = -0.28 [-0.60, +0.05]. Per flow, D - B is +1.02 [-0.34, +2.37] on techmap (two-level bootstrap
[+0.06, +2.07]) and +0.05 on gates. C - D is -1.01 [-1.67, -0.34] on techmap and +0.46 [+0.11, +0.80] on gates.
Per seed, McNemar tests are significant in both directions (for example C - B on techmap: +1.1, p 0.011
in one seed and -1.3, p 0.01 in another). The arms differ fault by fault, but not consistently.

Per circuit, no C - B interval excludes 0 in either flow. The largest are c5315 techmap +1.76 [-2.88, +6.39]
and c6288 techmap -1.70 [-7.20, +3.80]. c7552, the propagation-bound circuit, moves by -0.15 (techmap)
and +0.05 (gates). c6288, the activation-bound multiplier, moves by -1.70 and +0.65.

**Against arm A** (fixed checkpoint, so the interval covers run spread only):

| set | B - A | C - A | D - A |
|---|---|---|---|
| held-out techmap | -0.88 [-1.88, +0.11] | -0.87 [-1.85, +0.10] | +0.13 [-0.80, +1.07] |
| held-out gates | +0.11 [-0.76, +0.98] | +0.62 [-0.80, +2.04] | +0.16 [-0.92, +1.24] |
| familiar unseen faults | **+2.03 [+1.27, +2.79]** | **+2.95 [+2.04, +3.85]** | **+2.16 [+1.02, +3.30]** |

Continuing PPO for 240 iterations, with or without an adversary, improves the familiar circuits by 2-3
points. It leaves the unseen circuits where arm A had them. This is Stage 10's pattern again, now with
arm A rather than the supervised start as the baseline.

**By difficulty** (held-out, p_rand from Stage 7's prand.json). Hard faults (p_rand < 1%): techmap A 9.3,
B 5.8 +- 1.8, C 5.5 +- 1.8, D 6.2 +- 2.9; gates A 2.0, B 2.3, C 2.5, D 2.2. Every contrast includes 0. Over the
whole batch the heuristic trained on about twice the uniform share of never-detected pool faults, yet did
not improve the hard held-out faults. The one interval clear of 0 is C - B on gates p_rand >= 10%, +0.65 [+0.26, +1.03]. Familiar
hard faults (115): A 67.0, B 69.3, C 71.7, D 74.1, all contrasts including 0.

**Activation and propagation.** On the held-out circuits activation stays at 72-73% (techmap) and 78%
(gates), and detection among activated faults at 52-53% and 58-59%, in every arm. On familiar faults
activation is unchanged (87%) and detection among activated rises from 74.2 (A) to 76.6 (B), 77.5 (C) and
76.9 (D). Continued training improves propagation on circuits the generator knows and nowhere else.

**Retention against arm A** (held-out). Each arm keeps 90-93% of the faults A detects on techmap and 93-95%
on gates, and newly detects 4.5-6% of those A misses. That is 61-93 of A's detected faults lost
per run, on average, against a similar number gained. On familiar faults retention is 96-97% and the gain 12-15%.

**Secondary, final iterates without selection** (section 7): C - B = +0.05 [-0.71, +0.80] (2 of 4
positive), D - B = +0.02 [-1.21, +1.25], C - D = +0.02 [-0.77, +0.81]. Familiar faults: B +2.74, C +3.20,
D +2.77 over A. One exploratory cell stands out: hard techmap faults, C 7.3 vs B 4.3, C - B = +3.04
[+1.92, +4.15]. It is not seen at the selected checkpoints (-0.30) and is one of many secondary cells.

**Arm A's blind records** re-scored after selection equal Stage 10's committed records for the same
checkpoint on every fault: 0 of 3,443 test faults and 0 of 2,472 gates-flow faults differ **[reproduced]**.

**Latency** (section 8). The architecture is unchanged (22,673 parameters), so every arm has arm A's
cost. On a T4 shared with the test-suite job: 1.6-5.8 ms per fault batched (64 faults of one circuit) on the
held-out circuits except c6288 (19.8 ms); 45-105 ms one fault at a time (c6288 392-400 ms).

## 6. Tests and engineering (Task 6)

`tests/test_stage11.py` (14 tests) covers:

- **valid fault selection:** the pool refuses an untestable (PODEM-redundant) fault, a duplicate, a
  validation / test fault key and a held-out circuit; every pool target is re-simulated, and a target
  replaced by a non-detecting vector makes verification fail; every selector picks inside its own group;
  the three arms share the uniform half exactly; the untrained adversary is uniform (entropy log 4, all
  scores 0); the heuristic picks the lowest rate, ties to the earlier member, and follows new observations;
- **exact reward:** every rolled-out vector's reward equals `simulate.detects`; the adversary's reward
  equals 1 - the sample detection rate of each selected slot from the same rollout, and the logged miss
  rate equals it;
- **update separation:** an adversary step leaves the generator's weights and optimizer state untouched; a
  generator step leaves the adversary's weights, gradients and optimizer state untouched; the two
  optimisers share no parameter;
- **checkpoints:** `load_gen_start` refuses a missing file, a wrong md5, a non-PPO or wrong-run checkpoint
  and a critic with a missing weight; the committed start loads with Stage 10's recorded policy hash;
  Stage 11 snapshots (both selector arms) round-trip into the Stage 7 evaluator with identical logits and
  carry the adversary's weights / the heuristic table's hash;
- **no validation / test fault in the pool** (box only, needs every build): the real 15,656-fault pool
  shares no fault key with any validation, R8, test or gates-flow set, and no circuit with any held-out or
  R8 set;
- **deterministic replay:** a short episode sequence of each arm replays bit for bit on the CPU
  (generator weights and optimizer state, adversary weights and optimizer state, heuristic table, every
  logged number and every selection), and a different seed differs.

**Test outcomes on the box.** Before any main run: the Stage 11 + Stage 10 + Stage 5 PPO tests, 53 passed
(13:57, 51 s), and then the real-pool test, 1 passed (14:15, after the last build). After selection: **the full
suite, 1,112 passed, 2 failed, 1 skipped (17 min 18 s, Yosys 0.69+274)**. The two failures are the known
`test_depth_matches_the_iscas85_sweep[c432-nand-41]` and `[c432-gates-27]`. ABC's mapping changed between
Yosys nightlies 0.69+24 and 0.69+59 (Stage 7, section 1), and the expected depths were not changed to make
them pass. The skip is, as in Stages 8-10, presumably Stage 7's vocab-data isolation test, whose data was not
rebuilt. Stage 10 ended at 1,098 passed; Stage 11 adds 14 tests.

Engineering notes:

- **Every checkpoint is preserved.** Arm A and the KL reference are read, never written: their md5s are
  asserted before and after each run. Stage 11 writes only `build/stage11/` and `results/stage11/`.
  `results/stage11/ckpt/` holds all 36 main snapshots and the pilot snapshots.
- **Evaluation never trains.** `stage11_eval.py` rebuilds each policy, scores it under `torch.no_grad`, and
  records the checkpoint's md5 before and after. It refuses test / flows scoring of any Stage 11 checkpoint
  that `selection.json` does not list, and `stage11_select.py` refuses to run once a Stage 11 test record
  exists.
- **One refactor of earlier code.** `stage10_ppo.iteration` became draw + `update`, so Stage 11 can hand it
  the selected faults. The RNG order is unchanged, which the Stage 10 regression run proves to the hash.
- **Box workflow.** The job queue (workers by pattern, dependencies by `.done` files, `|| exit 1` plus a
  traceback / OOM scan) and a pusher to the throwaway `kaggle-xfer` branch carried the whole stage. Each
  payload was merged into main as it landed. The box's HEAD stayed at the clone commit (c536af6, recorded as
  `commit` in `audit.json`), because the feeder checks out code paths from main without moving HEAD. The
  training code the main runs used is main's `stage11_marl.py` / `src/adversary.py` as of 9e3a504, unchanged
  since.

## 7. Compute and budget

One Kaggle box, 2 x T4, 4 vCPU, 31 GB. Box clock from 13:36 UTC (the first job) to the commit.

| phase | box clock (UTC) | what ran |
|---|---|---|
| setup | 13:36-13:43 | clone, PyG, Yosys, Stage 4 / 6 data |
| rebuilds | 13:43-14:13 | Stage 10's build jobs (gates / aig flows and maps, X7, R8, V7, maps), two CPU workers |
| tests | 13:43-13:46, 13:57-13:58, 14:14-14:15 | Stage 10 + 5 PPO tests on this stack; Stage 11 tests; the real-pool test |
| audit | 13:58-14:04 | arm A on R8 (both flows); the Stage 10 regression run |
| census | 14:01-14:06 | arm A on all 15,656 pool faults (211 s of scoring) |
| pilots | 14:01-14:21 | 30-iteration pairs of C and D, one B, the two learning-rate pilots; audit |
| registration | 14:11, 14:21-14:22 | lr rule (f26d85a); protocol + main jobs (ceb1bfd, d8eaf84) |
| main runs | 14:22-16:52 | 12 runs at once on 4 vCPUs: 136-146 min each, 33-35 s per iteration |
| selection scoring | 16:52-17:00 | R8 of all 36 snapshots, 8 shards; selection.json |
| blind scoring | 17:00-17:10 | test and gates-flow sets for the selected and final checkpoints and arm A |
| report, full suite | 17:00-17:18 | latency, tables.md, pytest tests/ |

The tables were done at 17:11, 3 h 35 min after the first job, and the full suite at 17:18 (3 h 42 min). That is inside the
5-hour planning target (about 7.5 T4-hours of box time).

- **Inspection and validation** ran from the moment the box had GPUs (about 13:34) to the main runs
  (14:22), 48 minutes against the 45-minute target. The box first came up without an accelerator or the
  GitHub secret and was switched before anything ran. The extra minutes went to the two learning-rate
  pilots that the first adversary pilot made necessary.
- **The main runs** took 2 h 30 min, slower than the pilot predicted. Twelve trainers on 4 vCPUs ran at
  33-35 s per iteration (1-minute load 11.5, GPUs 65-70% busy, peak 4.3 GB per GPU, 11.6 GB of RAM
  free at the lowest). The evaluation and tests still had 1 h 44 min of budget left when training ended.
  They used about 25 minutes.
- **Nothing was dropped**: all 4 seeds of all 3 trained arms ran to 240 iterations as registered.
- **Per run:** 199,256 exactly simulated vectors (rollouts plus monitoring), 297 MB peak GPU memory, and 6-7
  minutes of monitoring. The census for arm D cost 211 s once.
- **Two slips, both caught:**
  - The first census and pilot jobs crashed on a loader detail (the held-out sets are a dict); the fix went
    out and the jobs re-ran before anything depended on them.
  - The protocol commit that carried the main jobs (ceb1bfd) still had the learning rate as a placeholder,
    because an over-strict placeholder check aborted the edit. The value 3e-3 was already in the job files.
    The protocol text was filled 31 s later (d8eaf84), while the runs were loading data and before any of
    them took a training step.
- **Relay and laptop:** the notebook relay stalled once for about 8 minutes (15:35-15:43) and the laptop's
  wait timer was reaped once for low memory. The job queue and the pusher made both irrelevant.

## 8. Decision and the next experiment

**As registered: "not shown."** The learned adversary did not beat compute-matched PPO continuation on the
blind held-out circuits: C - B = +0.26 [-0.22, +0.73], 3 of 4 seeds positive, R8 +0.15 [-0.60, +0.90]. The
result is kept as measured. Nothing was re-run, re-selected or re-tuned after the blind scores existed.

What the stage established:

1. **A correct, reproducible two-agent loop.** The adversary picks only verified-testable training faults,
   both agents get exact rewards, their updates are separated, and every run replays bit for bit from its
   seed. It costs 6% wall clock over plain PPO.
2. **The adversary does its job.** It raises the miss rate of the faults it feeds the generator by 13 points
   over uniform, from static features alone, without collapsing. A census-driven heuristic does 2.5 times
   as much.
3. **Neither hard-example source moves transfer.** Uniform, adversarial and heuristic selection all give the
   same held-out detection as the frozen start, and the same +2 to +3 points on familiar faults. The
   heuristic's selected half held 3.5 times the uniform share of faults arm A never detects (about twice
   over the whole batch), and hard held-out faults still did not improve. D - B = +0.53 [+0.10, +0.97] at the selected checkpoints did not survive
   the no-selection check (+0.02).

The evidence points away from a bigger version of this game. Reweighting faults *within* the 58 training
circuits changes what the generator rehearses on circuits it already knows, which is where every arm
gained. The held-out failures (c6288's never-activated faults, c7552's blocked propagation, Stage 9) live in
circuits whose structure is not in the pool, so no choice of training fault reaches them.

The next experiment the evidence supports keeps the adversary but changes its action space from faults to
circuits:
- let it choose among circuit families and sizes, starting with Stage 7's X7 families, which raised held-out
  detection when added uniformly (Stage 7);
- measure, as here, whether its picks track R8 and held-out gains.

That is a stage of its own and is not started. Two exploratory leads from this stage should be re-tested
there as registered secondaries rather than believed now:
- C's +0.91 [-0.21, +2.04] over B on familiar faults;
- C's +3.04 on hard techmap faults at the final iterates.

Stage 11 stops here. Stage 12 is not started.

<!-- REPRODUCE-START -->
## Reproduce

```
# a Kaggle box (2 x T4, GPU T4 x2 accelerator, GITHUB_TOKEN secret attached), OSS CAD Suite 2026-10-10, from prototype/
# job queue: box/worker.sh with Q=/kaggle/working/q11 LOG=/kaggle/working/logs11 (2 build workers '^0', 4 general,
# 2 pilot '^15_', 8 main '^2'); box/feeder11.sh feeds box/jobs11/*.job from main, box/pusher11.sh pushes results to
# kaggle-xfer, box/mon11.sh logs load / memory / GPU
bash box/setup.sh                                          # clone, PyG 2.8.1, Yosys, Stage 4 / 6 data
# rebuilds: box/jobs11/0[0-7]*.job (Stage 10's: gates / aig flows and maps, X7, R8, V7, maps)
python -m pytest -q tests/test_stage11.py tests/test_stage10.py tests/test_ppo_atpg.py
PYTHONHASHSEED=0 python scripts/stage11_census.py --samples 8 --det on                        # arm D's table
PYTHONHASHSEED=0 python scripts/stage10_ppo.py --arm ppo --seed 0 --iters 20 --snapshots 10,20 --eval-every 10 --det on --tag _s11rep
STAGE7_VERIFY=1 python scripts/stage11_eval.py --mode r8 --rep techmap --only '^s10/'        # and --rep gates (arm A)
PYTHONHASHSEED=0 python scripts/stage11_marl.py --arm adv --seed 0 --iters 30 --snapshots 15,30 --eval-every 15 --det on --tag _pilA   # pilots
python scripts/stage11_audit.py                                                              # -> audit.json
bash box/make_jobs11.sh 240 80,160,240 "0 1 2 3" 3e-3                                        # the registered main jobs
PYTHONHASHSEED=0 python scripts/stage11_marl.py --arm ARM --seed S --iters 240 --snapshots 80,160,240 --eval-every 48 --det on [--adv-lr 3e-3]
python scripts/stage11_eval.py --mode r8 --rep techmap --only '^s11/(ppo|adv|heur)_det_240_s[0-9]+_at'   # and --rep gates
python scripts/stage11_select.py --iters 240 --seeds 0 1 2 3 --det                            # -> selection.json
python scripts/stage11_eval.py --mode test  --only '<selection ids + arm A>'                  # refuses anything else
python scripts/stage11_eval.py --mode flows --sets '^gates:test-circuit:' --only '<same>'
python scripts/stage6_latency.py --run A=... C=... --out results/stage11/latency.json
python scripts/stage11_report.py                                                             # -> results/stage11/tables.md
python -m pytest -q tests/
```

With `--det on` on the same software stack, every training run above is bit-for-bit repeatable from its seed.

## Files

* `Stage11.md` (this report), `results/stage11/tables.md` and `summary.json` (generated),
  `results/stage11/protocol.md` (pre-registration).
* `results/stage11/audit.json` (Task 1 record, Stage 10 regression, split hashes, pilot pairs), `census.json`
  (arm A on every pool fault), `selection.json`, `runs/*.json` (every run: per-iteration logs with every
  selection, monitoring, snapshot / optimizer / adversary hashes, timing), `{r8_techmap, r8_gates, test,
  flows}/*.json` (per-fault detection and activation bits), `latency.json`, `ckpt/` (every Stage 11 snapshot,
  with the adversary's weights in arm C's), `logs/` (every job file, log and exit code, the monitor),
  `repro/` (the Stage 10 regression run).
* Code: `src/adversary.py`, `scripts/stage11_{marl,census,eval,select,audit,report}.py`, the
  `stage10_ppo.update` split, `box/{feeder11,pusher11,mon11,make_jobs11}.sh`, `box/jobs11/`,
  `tests/test_stage11.py`.
<!-- REPRODUCE-END -->
