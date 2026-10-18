# Stage 12 pre-registration: adversarial circuit selection vs uniform and heuristic circuit sampling

Written before any Stage 12 pilot or main run took a step. Values marked PILOT are fixed later by the
rules below, which are committed here first. No Stage 12 checkpoint has been scored on any set, and no
blind number will be looked at for any choice below.

## Hypothesis

An adversary that chooses which training **circuits** the generator practises on (rather than which faults,
Stage 11) can expose structural weaknesses and improve detection on **unseen** circuits more than uniform
circuit sampling and more than a hard-circuit heuristic. This is a hypothesis to test, not an assumed result.

## Start, reference, pool

- **Generator start (all arms):** `results/stage10/ckpt/ppo_det_240_s0_at160.pt`, md5
  `b1112bfbb4c1b37239a855167303277d` (Stage 10's validation-best PPO snapshot = Stage 11's arm A). Policy and
  critic loaded strictly (Stage 11's `load_gen_start`), md5 checked before and after every run. Called **Z**
  below, and scored frozen as the common reference.
- **KL reference:** Stage 10's, the supervised gatesmix seed-2 checkpoint (md5 `25936abf...`).
- **Pool:** Stage 8's **x7gm** training list: gatesmix (6 ISCAS training circuits + the 26 Stage 6 generated
  circuits in techmap and gates flows) plus every detected example of the 24 **X7** circuits (Stage 7's eight
  training-only structural families). 23,898 PODEM-detected faults, 82 circuits, 17 families (`iscas85`, 8
  `syn_*`, 8 `x7_*`), checked against Stage 8's record. Every target is re-simulated at load. The pool is
  asserted disjoint from the familiar validation and test faults, the five held-out ISCAS circuits, the 18 R8
  circuits, Stage 6's generated validation circuits and Stage 7's V7 circuits.
  The generator start never trained on X7; every arm sees the same pool.

## The game (src/circuit_adversary.py, scripts/stage12_marl.py)

Every iteration has 64 slots. Slots 0-31: a fault drawn uniformly from the whole pool (the anchor, shared by
all arms). Slots 32-63: the arm's **selector draws a circuit** c_k (independent draws from its distribution q,
own generator seeded 4000 + seed), and the slot takes the pool fault members[c_k][floor(u_k n_c)], where u_k
is a uniform number every arm shares. Iteration `it` of seed `s` draws the anchor faults, the u's and the
minibatch shuffles from `random.Random(50000 + 1000 s + it)`, so a seed's arms differ only in which circuits
the selected half comes from.

| arm | q over the 82 circuits | learned? |
|---|---|---|
| **A**, uniform circuits | 1/82 each | - |
| **B**, heuristic | softmax(m_c / 0.1), m_c = the circuit's recent miss rate, with the safeguards | no |
| **C**, learned adversary | softmax(MLP(features of c)), with the safeguards | yes, REINFORCE |

- **Generator** (all arms): Stage 10's PPO update unchanged (exact reward, 8 samples + the deterministic vector
  per fault, PPO-clip 0.2, entropy 0.01, KL to the reference 0.1, Adam 3e-5, KL early stop).
- **Recent miss m_c** (all arms; B selects with it, C sees it, A only logs it): initialised from a census of Z on
  every pool fault (8 samples, mean over the circuit's pool faults), then updated after every iteration from
  every slot of that circuit: m_c += 0.1 (miss of the slot - m_c), slot order. Training rollouts only.
- **Adversary reward** (arm C): R_k = 1 - p_k if p_k > 0, else 0, where p_k is the share of the 8 sampled
  vectors that detect slot k's fault. It is paid the generator's misses (zero-sum) on faults the generator
  solves at least once, and nothing for a fault it cannot solve: in expectation (1 - p) - (1 - p)^8, zero at
  p = 0 and 1, peak near p = 0.25. This is the difficulty window written into the objective.
- **Adversary update:** REINFORCE over the 32 selected slots, leave-one-out baseline, minus 0.01 x entropy(q),
  Adam at the PILOT learning rate, gradient clip 1.0, one step per iteration. Features: z-scored static
  structure (log nodes, gates, PIs, POs, depth; XOR, NAND/NOR, AND/OR, NOT/BUF shares; mean fan-in; fan-out
  stem share; log pool faults), flow, family one-hot, the centred recent miss m_c and log(82 x recent
  selection share). Output layer zero-initialised, so the untrained adversary draws exactly like arm A
  (tested).
- **Safeguards (arms B and C; Task 4):** *window*: a circuit whose recent detection 1 - m_c is below 0.05 is
  not eligible for the selected half (it stays in the anchor half); if fewer than 8 are eligible, all are.
  *floor*: q = 0.75 softmax + 0.25 uniform over eligible circuits, so every eligible circuit, family and size
  keeps at least 0.25/82 of the selected picks. *cap*: no circuit's probability above 1/8 (water-filling).

## Pilots and the rules they feed (fixed now)

Seven pilots from seed 0, determinism on, training dynamics and throughput only: A; B; B without safeguards;
C at lr 1e-2; C at lr 3e-3; C at lr 1e-2 without safeguards; and a 10-iteration replay of C at lr 1e-2
(bit-identity check against the 40-iteration pilot's iteration-10 snapshot and logs).

1. **Adversary learning rate:** the larger of {1e-2, 3e-3} whose mean q-entropy over pilot iterations 31-40
   (with safeguards) is at least **3.3 nats** (uniform over 82 = 4.41); if neither is, 1e-3.
2. **Floor and cap kept** for B and C in the main runs if either no-safeguard pilot (B, or C at 1e-2), over
   iterations 31-40, puts more than half of its selected picks on 5 or fewer circuits, or has q-entropy below
   2.5 nats, or gives some family zero selected picks over iterations 21-40. Otherwise both are dropped
   (eps 0, no cap) for B and C. The window is kept either way (it has no effect unless a circuit's recent
   detection falls below 5%); whether it ever bound is reported.
3. **Iterations N = 240** (Stage 10/11's count), fixed. *Amendment, 18:16 UTC, before any pilot started:* the
   first version of this rule shrank N to {200, 160, 120} if the pilot throughput projected past the 5 h
   budget. The user then confirmed compute is sufficient and asked for the full experiment, so N is fixed at
   240 with all 4 seeds; the projection is still computed and recorded, and any overrun of the 5 h target is
   reported. Snapshots at 80, 160, 240; monitoring every 48.

**PILOT outcomes** (box clock 18:27-18:52 UTC, `results/stage12/audit.json`, applied mechanically by
`scripts/stage12_audit.py` at 18:52; written here before any main run took a step):
- Rule 1: mean q-entropy over iterations 31-40 was 3.725 nats at lr 1e-2 and 4.369 at 3e-3 -> **lr 1e-2**.
- Rule 2: B without safeguards put 54.4% of its picks in iterations 31-40 on 5 circuits (q-entropy 2.92, no family
  without picks); C at 1e-2 without safeguards 37.2% (3.33 nats). B triggers the rule -> **floor and cap kept** for
  B and C. The window bound in no pilot iteration (no circuit's recent detection fell below 5%).
- Rule 3: N = 240 (amendment). Pilot wall 28.0-31.6 s per iteration with 6-7 trainers on 4 vCPUs, projecting
  4.6 h for the 12 main runs with the 1.15 margin, so the stage is expected to end past the 5 h target; reported.
- Task 1 checks in the same audit: Z md5 and policy hash equal to Stage 10's record; Z's R8 re-score differs from
  Stage 11's committed record on 0 of 3,572 techmap and 0 of 3,582 gates faults; Stage 11's PPO baseline re-run
  for 20 deterministic iterations equals Stage 11's record in every logged number; the 10-iteration replay of C at
  1e-2 is bit-identical to the 40-iteration pilot at iteration 10 (policy, optimizer, selector state, adversary
  optimizer, every logged number); the real pool passed the no-validation / no-test test.

## Runs

Seeds **0, 1, 2, 3**: 12 runs (A, B, C x 4), all at once on the one box, determinism on. Compute is matched in
iterations, faults per iteration, simulated vectors and policy updates (KL early stops logged). If fewer runs
finish within the budget, the result is labelled exploratory and the missing runs are reported.

## Selection (validation only)

`scripts/stage12_select.py`: per run, the snapshot with the highest R = mean over techmap and gates of R8's
macro detection, ties to the earlier iteration (Stage 10/11's rule). Z is not a candidate. `selection.json` is
written before any Stage 12 checkpoint is scored on a test set (or V7); `stage12_eval.py` refuses test / flows
/ V7 scoring of anything not listed in it. Each run's final iterate is scored too (no-selection secondary).

## Outcomes

Unit of replication = seed. For arms X, Y of the same seed, D_s = detection(X_s) - detection(Y_s) on the pooled
faults of a set: mean over seeds with a 95% t interval (3 df), per-seed values, Stage 9's two-level bootstrap.

- **Primary (Q1):** **C - A** on the five blind held-out ISCAS circuits (c2670, c3540, c5315, c7552, c6288),
  pooled, mean of the techmap flow (test mode) and the gates flow (flows mode, `gates:` sets).
- **Co-primary (Q2):** **C - B** on the same outcome.
- **Secondary:** B - A; each flow alone; c7552 and c6288 separately and per circuit; hard faults (p_rand < 1%),
  1-10%, >= 10%; the familiar unseen faults (forgetting, Q3: unseen vs familiar); each arm against Z; retention
  and gains against Z; activation vs detection among activated; final iterates; R8 per flow and per circuit;
  V7 per family and per flow (analysis only); per size and depth of the evaluation circuits.
- **Selection behaviour (Q5):** per-family and per-size shares of the selected picks over training, q-entropy,
  effective number of circuits, cap / window bindings, selected-minus-anchor miss rate, Z's census difficulty of
  the picks.
- **Health:** KL to the reference, entropy, one-sample detection on familiar validation; collapse flags.

## Decision rules (applied once)

For each of C - A (Q1) and C - B (Q2):
- **Shown:** mean > 0 with the 95% t interval above 0, the same contrast > 0 on R8 R, and at least 3 of 4 seeds
  positive (all seeds if fewer ran).
- **Not shown:** mean > 0 but the interval includes 0, or validation disagrees.
- **No gain:** mean <= 0.

Q3 (unseen, not only familiar) is answered by the held-out contrast against the familiar one. Q7 (keep it?):
adversarial circuit selection is recommended for the final prototype only if Q1 is "shown". Blind scores are
never used to change the configuration, the selection or these rules.
