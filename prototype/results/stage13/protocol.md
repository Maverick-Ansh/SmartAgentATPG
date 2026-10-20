# Stage 13 protocol (written 2026-10-20 ~05:35 UTC, BEFORE any confirmation-circuit run)

## Why a protocol

The first pass (tag `main`) ran 9 methods on the development circuits c432, c1355, c1908,
c6288, c7552, and I looked at the results. After looking I added variants (M2t, M3b, Sb)
and two classical controls (R1, SC). Picking the variant that looks best on the same
faults would leak, so the variants are frozen here and judged on circuits nobody has
looked at in this stage.

## Frozen configuration

* PODEM budget: 200 backtracks (PODEM's own unit; a flip of a decision = one backtrack),
  60 s wall-clock safety timeout per PODEM run (counts as ABORTED).
* tau = 0.1 (dead zone), flip budget B = 32 relevant single flips (33 candidates), B_fast = 10.
* Checkpoint `results/stage10/ckpt/ppo_det_240_s0_at160.pt` (md5 b1112bfb...), the Stage 10
  validation-selected PPO model (Z), inference on CPU, 1 thread, one forward per fault.
* Fault lists: `build/stage4/<c>.pt` from `scripts/stage4_build.py` (all faults of c499 / c880;
  the fixed seed-0 sample of 500 for c2670 / c3540 / c5315). Nothing excluded.
* Methods: M0, M1, R1, SC, M2, M2b, M2t, M2r, M3, M3b, S, Sb (definitions in
  `scripts/stage13_bench.py`).

## Confirmation set

c499, c880 (model training circuits, not used in this stage's development) and c2670,
c3540, c5315 (circuits the model never saw). Tag `conf`.

## Registered hypotheses (confirmation set, pooled, paired on the same faults)

* H1 coverage: Sb DETECTS more faults than M0 (gain > loss, exact McNemar p < 0.05).
* H2 versus classical: Sb DETECTS more faults than SC, its non-neural twin (same fast
  phase, same 33 simulations, SCOAP PODEM with the same remaining budget); McNemar p < 0.05.
* H3 runtime: Sb's summed end-to-end time is no more than 1.10 x M0's (inference included).
* H4 model, not mechanism: M2b's (gain - loss) over M0 is larger than M2r's.

The confirmation set has few M0-hard faults (the Stage 4 build at 2000 backtracks aborted
20 / 0 / 4 / 16 / 1 of them), so H1 and H2 can fail for lack of power; that will be
reported as "not shown", not as "refuted".

## Also run (descriptive, dev circuits)

* `dev2`: M2t, M3b, Sb, R1, SC on the dev circuits (post-hoc, reported as such).
* `b2000`: M0, M1, M2b, Sb, SC at 2000 backtracks on the faults M0 aborted at 200 on the dev
  circuits: does more classical budget close the gap?

## Addendum A (written ~05:55 UTC 2026-10-20, after the `conf` results, BEFORE any run below)

The confirmation set showed the gain concentrated on the model's training circuits; on the
three unseen circuits Sb vs SC was 5 vs 1 (p = 0.22), too few hard faults to decide. Sampling
more faults cannot fix that cheaply (R8 aborts 8 of 3,600 sampled faults), so this screen
uses EVERY fault of the unseen circuits:

* circuits: all faults of c2670, c3540, c5315, c6288, c7552 (held-out ISCAS-85, techmap) and
  all faults of the 18 R8 full-scan cores (techmap). The model never trained on any of them.
  R8 was used to SELECT checkpoints in Stages 8-10 (Z included), so R8 is unseen by training
  but not blind to selection; it is reported separately.
* every fault is screened by M0 with 10 backtracks (record `FAST`). That is exactly the first
  phase of S, Sb and SC and the first 10 backtracks of M0@200, so on a fault the screen
  resolves those four methods return the screen's result. M0@200, S, Sb, SC then run on
  the unresolved faults only (tag `u_iscas`, `u_r8`); all else frozen as above.
* H5: pooled over all unseen faults, Sb detects more than SC (McNemar p < 0.05).
* H6: pooled over all unseen faults, Sb detects more than M0@200 (McNemar p < 0.05).
* Both are also reported per family (ISCAS held-out, R8) and per circuit.
