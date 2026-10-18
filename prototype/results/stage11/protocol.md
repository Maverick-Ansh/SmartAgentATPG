# Stage 11 pre-registration: adversarial fault selection vs PPO continuation

Written after the Task 1 audit and the Task 3 pilot, before any main Stage 11 run took a step.
Values marked PILOT were fixed from the pilot (`results/stage11/audit.json`). No Stage 11 checkpoint
had been scored on any test set, and no blind number was looked at for any choice below.

## Start and reference

- **Generator start (arm A, and the initialisation of B, C, D):** `results/stage10/ckpt/ppo_det_240_s0_at160.pt`,
  md5 `b1112bfbb4c1b37239a855167303277d`, Stage 10's validation-best PPO snapshot. Policy and critic are
  loaded strictly (`scripts/stage11_marl.py:load_gen_start`); the md5 is checked before and after every run.
- **KL reference:** Stage 10's own, the supervised gatesmix seed-2 checkpoint
  (`results/stage8/ckpt/independent_care_sur0.1_1c_5000_s2_enc-topo_data-gatesmix.pt`, md5 `25936abf...`).
  So arm B is the Stage 10 PPO objective, continued unchanged, from where Stage 10 selected it.

## The game (src/adversary.py)

Every iteration draws 64 slots, each a group of 4 distinct faults drawn uniformly from the training pool
(Stage 8's gatesmix list, 15,656 PODEM-detected faults, 58 circuits). Slots 0-31 take the first member of
their group (a uniform draw). Slots 32-63 are the game:

| arm | slots 32-63 | learned? |
|---|---|---|
| A | (no training) | - |
| B, PPO continuation | the first member (uniform) | - |
| C, learned adversary | one member sampled from softmax(score), score = MLP(static fault features) + circuit bias | yes, REINFORCE |
| D, heuristic | the member with the lowest recent sample-detection rate (table from arm A's census, overwritten by each rollout), ties to the first | no |

- **Generator reward** (all arms): r = 1 iff the sampled vector detects the fault, by exact simulation
  (`ExactReward`), 8 samples + the deterministic vector per fault. Generator update: `stage10_ppo.update`
  unchanged (PPO-clip 0.2, entropy 0.01, KL to the reference 0.1, Adam 3e-5, 4 epochs x 2 minibatches, KL
  early stop at 0.075). The critic is loaded with the policy, so there is no critic warm-up.
- **Adversary reward** (arm C): R = 1 - (sample detection rate of its pick), from the same rollouts.
  On the selected slots the game is zero-sum: the adversary is paid exactly what the generator misses.
  Update: REINFORCE on each slot's categorical choice, leave-one-out baseline, entropy bonus 0.01, Adam
  at learning rate **3e-3** (by the rule below), gradient clip 1.0, one step per iteration.
  The adversary sees only static features (site structure, polarity, stem/branch, cone sizes, circuit
  size, circuit identity); it never sees the census, the generator's activations or any label.
- **Adversary learning rate, rule fixed before the learning-rate pilots finished** (commit of this line):
  at 1e-2 the 30-iteration pilot's mean group entropy fell from 1.386 (uniform over 4) to 1.05 nats by
  iteration 15 and 0.70 by iteration 20, on course to the 0.1-nat collapse threshold long before 240
  iterations (Adam moves each of the net's ~1.3k parameters by about lr per step, so the score scale
  grows with lr times the parameter count, whatever the signal). Two 40-iteration pilots at 3e-3 and
  1e-3 (seed 0, training data only) decide: **the largest of {3e-3, 1e-3} whose mean group entropy over
  iterations 36-40 is at least 1.0 nats**; if neither is, 1e-3. Nothing else changes.
  **Outcome:** 3e-3 gave 1.102 nats (1.386 -> 1.072 at iteration 40; selected - uniform miss +0.025, se
  0.015), 1e-3 gave 1.378 (no visible learning: -0.009, se 0.012). **3e-3 is used.**
- **Valid actions only.** The pool holds only PODEM-detected faults whose target vector re-simulates as
  detecting (checked at load in every run), and is asserted disjoint from the familiar validation faults,
  the familiar test faults, the five held-out ISCAS circuits and the 18 R8 circuits. Untestable and aborted
  faults are never in the pool, so neither selector can choose an impossible target.
- **Bounded pressure.** A fault is selectable only inside its group, so its selection rate is at most 4x
  uniform on the selected slots and at most 2.5x uniform over the whole batch, whatever the adversary learns.

Pairing: iteration `it` of seed `s` draws its groups and its minibatch shuffles from
`random.Random(30000 + 1000 s + it)`, identically in B, C and D, so for a seed the three arms share
every group, the uniform half of every batch and every shuffle; they differ only in slots 32-63. Compute is
matched in iterations, faults per iteration, simulated vectors and policy updates (unless a KL early stop
fires; every stop is logged). Arm C adds a 1-2k-parameter net; arm D adds a one-time census (reported).

## Runs

Seeds: **0, 1, 2, 3** (12 runs, all at once on the one box). Iterations per run: **N = 240** (Stage 10's
count; 64 x 240 = 15,360 fault visits, about one pass over the pool), snapshots at **80, 160, 240**,
monitoring every 48 iterations. Determinism on (`src/determinism.configure("on")`, PYTHONHASHSEED=0). If
fewer seeds finish, the result is labelled exploratory.

PILOT facts this was fixed from (box clock 14:00-14:30 UTC, 2026-10-18; `results/stage11/audit.json`):
- arm A re-scored on R8 in this container: 0 of 3,572 techmap and 0 of 3,582 gates faults differ from
  Stage 10's committed record; its policy hash equals Stage 10's run record (`f2f0bac9...`);
- Stage 10's deterministic 20-iteration PPO audit run, re-run through the refactored `stage10_ppo.update`,
  reproduces Stage 10's recorded policy hashes at iterations 10 and 20 (`025cdeb5...`, `f6ce2fa4...`);
- the 30-iteration adversary and heuristic pilots, each run twice from seed 0: every snapshot hash
  (generator policy and optimizer, adversary weights and optimizer, heuristic table) and every logged
  number identical; the real 15,656-fault pool passed the no-validation / no-test-fault test;
- pilot speed 18 s per iteration with about 9 jobs sharing the 4 vCPUs (Stage 10: 18-22 s with 8 trainers),
  so 12 trainers are expected at 25-30 s per iteration, about 2 h for N = 240, leaving the evaluation and
  the report inside the 5-hour budget (box clock started 13:36 UTC);
- the adversary at lr 1e-2 did find harder faults: its picks' miss rate exceeded the uniform half's by
  +0.095 (se 0.021) over 30 iterations, preferring random-logic generated circuits and c1355, avoiding c17
  and the priority encoders; the heuristic's by +0.351 (se 0.018); uniform-vs-uniform in arm B +0.020
  (se 0.017);
- census of arm A on the pool: deterministic detection 73.4%, 6.7% of pool faults missed by all 8 samples,
  49.5% hit by all 8.

## Selection (validation only)

`scripts/stage11_select.py`: per run, the snapshot with the highest R = mean over techmap and gates of R8's
macro detection, ties to the earlier iteration (Stage 10's rule). Arm A is not a candidate.
`selection.json` is written before any Stage 11 checkpoint is scored on a test set; `stage11_eval.py`
refuses test / flows scoring of any Stage 11 checkpoint not listed in it. Each run's final iterate is
scored too, as the registered no-selection secondary.

## Outcomes

Unit of replication = seed. For arms X, Y of the same seed, D_s = detection(X_s) - detection(Y_s) on the
pooled faults of a set; reported as the mean over seeds with a 95% t interval, the per-seed values, Stage 9's
two-level bootstrap and per-seed exact McNemar tests.

- **Primary:** C - B on the five blind held-out ISCAS circuits (c2670, c3540, c5315, c7552, c6288), pooled,
  averaged over the techmap flow (test mode) and the gates flow (flows mode, `gates:` sets).
- **Secondary:** D - B (hard-example mining without learning) and C - D (learning beyond the heuristic) on the
  same outcome; each flow alone; per circuit (c7552 and c6288 called out); hard faults (p_rand < 1%), 1-10%,
  >= 10%; the familiar unseen faults; each arm against A; retention (share of A's detected faults still
  detected) and gains; activation vs detection among activated faults; final iterates.
- **Adversary (Q2):** selected-slot minus uniform-slot miss rate over training, per arm, 95% t over seeds;
  arm A's census difficulty of the selected faults (analysis only); concentration (distinct faults,
  share of repeated picks, KL of the selected circuit mix from the pool's).
- **Health:** KL to the reference, entropy, saturation, one-sample detection on familiar validation;
  Stage 5's collapse rule; adversary collapse = mean group entropy below 0.1 nats.

## Decision rule (applied once, to the primary outcome)

- **Adversarial training beats PPO continuation:** mean C - B > 0 with the 95% t interval above 0, C - B > 0
  on R8 R, and at least 3 of 4 seeds positive (all seeds if fewer than 4 ran).
- **Not shown:** mean C - B > 0 but the interval includes 0, or validation disagrees.
- **No gain:** mean C - B <= 0.

D - B decides, secondarily, whether hard-example mining alone helps; C - D whether the learned adversary adds
anything beyond it. Blind scores are never used to change the configuration, the selection or this rule.
