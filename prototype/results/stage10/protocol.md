# Stage 10 pre-registration: PPO vs supervised continuation from gatesmix seed 2

Written before any main (non-audit) Stage 10 run took a step. The determinism audit (Task 2)
had finished and the values marked AUDIT below were filled in from it; nothing from any test
set had been scored by Stage 10.

## Start

`results/stage8/ckpt/independent_care_sur0.1_1c_5000_s2_enc-topo_data-gatesmix.pt`, md5
`25936abf256f919da9bf1a936d207a77` (Stage 9's registered recommendation, chosen on validation
only). Loaded strictly by `scripts/stage10_ppo.py:load_start`; its md5 is checked before and
after every run.

## Arms (scripts/stage10_ppo.py)

Both arms: Adam, policy lr 3e-5, gradient clip 1.0, KL(pi || start) weight 0.1 (summed over a
fault's PIs, averaged over faults), 64 training faults per iteration, 4 epochs over minibatches
of 32 faults, the first 10 iterations make no policy update. These are Stage 5's validated
settings (Stage5.md section 4), not re-tuned. Training data: Stage 8's gatesmix list (15,656
PODEM-detected examples, 58 circuits; asserted equal to Stage 8's record).

- **A, PPO:** 8 sampled vectors per fault plus the deterministic one, all simulated exactly
  (reward 1 iff the fault is detected at a primary output), advantage r - V standardised over the
  batch, PPO-clip 0.2, entropy bonus 0.01 on the joint vector entropy, critic lr 1e-3 (critic input
  detached), epochs stop early if the approximate KL to the rollout policy exceeds 0.075.
- **B, supervised continuation:** the gatesmix objective, care-bit BCE + 0.1 x soft detection
  surrogate (CPU soft simulator, one circuit per minibatch), on the same faults.

Pairing: iteration `it` of seed `s` draws its faults and shuffles its minibatches from its own
stream `random.Random(20000 + 1000 s + it)`, so both arms of a seed see exactly the same faults in
the same minibatches, and make the same number of policy updates (unless arm A's KL early stop
fires; every early stop is logged). Compute is matched in policy updates and training examples,
not in seconds; wall clock is reported per run.

Seeds 0, 1, 2, 3 (four pairs). Iterations per run: **N = 240** (64 x 240 = 15,360 fault visits, about
one pass over the training list; 230 x 8 = 1,840 policy updates per run); snapshots at **80, 160, 240**;
monitoring every 40 iterations. Determinism mode: **on** (`src/determinism.configure("on")`,
PYTHONHASHSEED=0).

AUDIT facts this was fixed from (box clock 08:53 UTC, 2026-10-18): the gatesmix trainer with
determinism on gave bit-identical loss / validation numbers at every logged step to 250 (two runs),
with PyTorch's defaults the two runs differed from step 50 on (validation detection 34.3 vs 32.0 at
step 250); determinism cost 1.6x per supervised step (15.8-16.1 vs 10.0 min for 250 steps, four runs
sharing the box). Two default-mode PPO runs had identical weights after the 10 critic-only
iterations and different weights after 10 policy-update iterations. PPO iterations took 9-19 s with
builds and audit runs sharing the 4 vCPUs. N was set so that eight runs finish inside the 5-hour box
budget with the evaluation and the report; Stage 5 used 400 iterations. One change after the audit
runs: the frozen start's logits are computed once per iteration for all 64 faults instead of once per
minibatch (same function, fewer passes); the deterministic PPO audit is repeated with that code.

## Selection (validation only)

`scripts/stage10_select.py`: per run, the snapshot with the highest R = mean over techmap and
gates of R8's macro detection (Stage 8 / 9's `R`), ties to the earlier iteration. The start is
not a candidate. `selection.json` is written before any Stage 10 checkpoint is scored on a test
set; `stage10_eval.py` refuses test / flows scoring of any Stage 10 checkpoint that is not in it.
The final iterate of each run is scored too, as a registered secondary (no-selection) analysis.

## Outcomes

Unit of replication = seed pair. For every pair, D_s = detection(A_s) - detection(B_s) on the
pooled faults of a set. Reported: mean D over the four pairs with a 95% t interval over pairs
(3 df), per-pair values, a two-level bootstrap (runs within arm and faults resampled, Stage 9's
`two_level_test`), and per-pair exact McNemar tests (fault level, secondary).

- **Primary:** the five blind held-out ISCAS circuits (c2670, c3540, c5315, c7552, c6288),
  pooled, averaged over the techmap flow (test mode) and the gates flow (flows mode, `gates:`
  sets).
- **Validation (selection metric, reported):** R8 R at the selected snapshots, A vs B.
- **Secondary:** each flow alone; per circuit (c7552 and c6288 called out); hard faults
  (p_rand < 1%, Stage 7's prand.json), 1-10%, >= 10%; the familiar unseen faults (test-fault);
  each arm against the start; final iterates; KL to the start, entropy, saturation, reward and
  the one-sample detection rate over training; wall clock and latency.

## Decision rule (applied once, to the primary outcome)

- **Advance to Stage 11:** mean D > 0 with the 95% t interval above 0, D > 0 on R8, and at least
  3 of 4 pairs positive on the primary outcome.
- **Iterate on PPO:** mean D > 0 but the interval includes 0, or validation disagrees.
- **No RL gain:** mean D <= 0, or a gain only on the familiar faults.

Blind scores are never used to change the configuration, the selection or this rule.
