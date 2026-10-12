# Stage 5 — Exact-reward PPO fine-tuning of direct neural ATPG

```
(circuit, fault) -> HGATEncoder (Stage 3.5, K = 32, shared, input injection) -> head     model F, loaded as saved
                 -> logits z, one per PI ;  a_i ~ Bernoulli(sigmoid z_i)                   one whole vector = one action
                 -> simulate.simulate_words: does the faulty circuit differ at a PO?       reward 1 / 0, exact
                 -> PPO-clip on log pi(a) = sum_i log pi(a_i), baseline = critic           one-step contextual bandit
judged by simulate.detects on held-out faults, deterministic vector AND sampled vectors     ALWAYS
```

Stage 4.5 left model F (care-bit loss + 0.1 x a soft detection surrogate) at 60.9% exact
detection on unseen faults of the training circuits, 51.9% on hard faults and 27 to 28% on
unseen circuits, with most training-circuit failures one PI flip from detecting. This
stage asks whether fine-tuning F on the **exact** detection outcome, as a one-step
contextual bandit trained with PPO, improves on it. No multi-step environment, no
adversarial fault agent, no RLHF or preference model, no new encoder, no search or
classical fallback inside the policy.

## 0. The answers

Three seeds throughout (PPO seed s starts from F seed s). Checkpoints are selected on
validation only; every test number was computed once, after selection. Paired per-fault
tests: exact McNemar for detected / not detected, paired t-test for detection
probabilities, 95% CIs from a paired bootstrap over faults. "Points" are percentage
points of exact detection.

1. **Did exact-reward PPO improve deterministic fault detection over model F?** Yes, on
   unseen faults of the training circuits, modestly and reproducibly: **60.9 -> 63.8%,
   +2.8 points (95% CI +1.6 to +4.1), every seed positive (+2.6, +4.2, +1.7), McNemar
   p = 2e-6**, confirmed on test after validation-only selection. A compute-matched
   supervised continuation of F (same start, steps, learning rate, KL anchor and
   selection, F's own objective) gets +0.9 of that, so **about +2.0 (CI +0.7 to +3.2, p
   = 0.001) is attributable to the exact reward**, with one seed of three at +0.1. That
   is about 40% of the size of Stage 4.5's surrogate gain, and it is concentrated on
   c1355 and c499, where F was weakest (sections 6, 9).
2. **Did stochastic sampling improve detection?** PPO's *sampled* policy improved a lot:
   one sampled vector 55.4 -> 60.9% (+5.5, CI +4.9 to +6.2, every seed). But one sample
   is still not better than a deterministic vector: it equals F's deterministic vector
   on average (60.9 vs 60.9) and stays below PPO's own (63.8), and far below on hard
   faults (39.5 vs 52.8). Sampling 32 vectors and keeping one the simulator confirms (a
   search, reported as one) reaches 94.5%, but PPO **lowers** it (F 95.8%, -1.3, p =
   0.0007) because it trades diversity for sharpness (section 7).
3. **Did it improve hard-fault detection?** The deterministic vector: no (51.9 -> 52.8,
   +0.9, n.s.; per seed -1.7, -1.7, +6.1). The sampled policy: yes (30.2 -> 39.5, +9.3,
   every seed). Without the KL anchor to F, deterministic hard-fault detection falls
   (-4.9 against the anchored PPO, p = 0.012) (sections 8, 10).
4. **Did it convert near misses into detections?** Some, and only near misses. 16 to 26%
   of F's distance-1 failures (one PI flip from detecting, verified by simulation) on
   training-circuit faults become detections; failures 2 or more flips away almost
   never do (5 of 261). PPO also creates new near misses: 31 to 46 of F's detections per
   seed become misses, nearly all one flip away. Net +17 to +41 faults per seed.
   Failures that never excite the fault are untouched. On unseen circuits conversions
   and new misses cancel (section 11).
5. **Did the supervised model's knowledge collapse or remain useful?** It remained. The
   anchored policy stayed within 0.27 to 0.87 nats per fault of F, changed 1.5 to 2.1%
   of the deterministic bits, lowered entropy by 16 to 24% over the run, never tripped the collapse
   rule, and kept F's level on unseen circuits. The cost is diversity: best-of-M fell 1 to
   4 points. Without the anchor the policy drifted to 1.5 to 6.9 nats per fault and lost
   hard faults, still without collapsing (sections 10, 12).
6. **Did generalisation to unseen circuits improve?** No. Deterministic: similar-scale
   circuits -1.5 points (p = 0.0009, every seed; the supervised control does not lose
   here, so the loss is PPO's), larger circuits +0.2 (n.s.); one sampled vector +0.2 /
   -0.3 (n.s.); best-of-32 -3.5 / -3.8. On unseen circuits sampling from F or PPO is worse
   than sampling uniformly at random (best-of-32 58 to 60% vs 75 to 86%). Stage 4.5's
   transfer limitation is unchanged (section 8).
7. **Is PPO worth keeping in the proposed MARL-HGAT pipeline?** As an optional
   fine-tuning step, yes; as the next lever, no. For it: it optimises the exact outcome,
   beats a matched supervised continuation by about 2 points on familiar circuits, lifts
   the sampled policy by 5.5 points (9.3 on hard faults), and is cheap (the exact reward
   is under 3% of an iteration; about 25 minutes per seed on a shared T4). Against it: the
   deterministic gain is small next to what the surrogate gave, does not reach hard
   faults, slightly hurts the similar-scale unseen circuits, and the method sharpens a
   distribution whose diversity is what makes sample-and-verify strong. Half of the
   unseen-circuit failures never excite the fault; a reward on the training circuits
   cannot reach that. **The bottleneck is transfer, which is a representation and data
   problem (more and more varied training circuits, the Stage 3.5 depth wall), not an
   objective problem.** Do not build the adversarial fault agent on this yet.

**Success criterion.** A reproducible improvement in exact validation detection over F
with test confirmation after selection: **met, narrowly, for faults of the training
circuits** (validation 60.8 -> 63.3; test +2.8, about +2.0 of it beyond a matched
control); **not met** for hard faults (deterministic) or unseen circuits. Model F is
preserved untouched as the best supervised model; the PPO checkpoints are saved
separately (`results/stage5/ckpt/ppo_critic_400_s*_kl0.1_bestdet.pt`).

## 1. The starting point: model F, exactly as saved

Model F is Stage 4.5's best validated baseline: independent per-PI head, care-bit
BCE + 0.1 x detection surrogate (CPU soft simulator, one circuit per step), 5,000
steps, Adam 2e-3, batch 64. Encoder: Stage 3.5's `num_steps=32, shared_weights=True,
input_injection=True`, DRIVE + JUSTIFY, hidden 32 per relation; 14,449 parameters
(encoder 10,224, head 4,225). PI order = ascending node id (`podem.pi_order`), graph
representation = Stage 2's, both untouched.

| F seed | checkpoint (never modified) | md5 | best step | test-fault det |
|---|---|---|---|---|
| 0 | `results/stage45/ckpt/independent_care_sur0.1_1c_5000_s0.pt` | `df6040fa730a06cb1257fff644efdfe8` | 4,250 | 59.65% |
| 1 | `results/stage45/ckpt/independent_care_sur0.1_1c_5000_s1.pt` | `1f4eee55991e6768da190a2bd5563598` | 5,000 | 63.62% |
| 2 | `results/stage45/ckpt/independent_care_sur0.1_1c_5000_s2.pt` | `757d52eec4e609a0a8e36ec59ae12b0b` | 3,250 | 59.45% |

**Loading.** `stage5_ppo.load_f` refuses a missing file (`FileNotFoundError`), a
checkpoint whose arguments are not model F's (`ValueError`), and any missing or
unexpected weight (`load_state_dict(strict=True)` raises); there is no code path that
builds a fresh model when loading fails (tested, section 14). Every run records the
checkpoint's md5 before and after and asserts it unchanged; PPO checkpoints are written
to `build/stage5/ckpt/<run>/` and `results/stage5/ckpt/`, never over F's.

**Reproduction check.** The dataset was rebuilt on the box with Stage 4.5's exact
commands (`stage4_build.py`, c1355 at backtrack limit 200); every circuit's detected-fault
counts equal Stage 4.5's (c1355: 3,014 detected / 452 aborted). The trainer asserts
Stage 4.5's split sizes (7,838 / 973 / 984; held-out 490 / 480 / 498 / 492 / 499) and
refuses anything else. Re-scoring all three F checkpoints with the unchanged Stage 4.5
evaluator (`stage45_train.evaluate`) on the T4 gives **per-fault detection bits
identical to the stored Stage 4.5 results** on the test-fault set and on all five
held-out circuits, for every seed (`eval_F_s*.json` vs
`results/stage45/independent_care_sur0.1_1c_5000_s*.json`; a CPU re-score of seed 0
is a test, section 14). F's validation detection through the Stage 5 path (iteration 0
of every run) equals the stored value (59.2% for seed 0).

## 2. The bandit

**Context:** one (circuit, fault) example of Stage 4's training split (PODEM-detected
faults of c17, c432, c499, c880, c1355, c1908, split 80/10/10 by fault site, seed 0).
**Action:** one complete PI vector. **Episode:** one simulation. Nothing is sequential,
so there is no environment state, no discounting, no bootstrapping and no GAE.

**Policy distribution.** The head's logit z_i per PI defines p_i = sigmoid(z_i) and an
independent Bernoulli per PI; a vector is sampled bit by bit, a_i ~ Bernoulli(p_i),
and its log-probability is the sum over that example's PIs only,

    log pi(a) = sum_{i in PIs of this example} [ a_i log p_i + (1 - a_i) log(1 - p_i) ]

computed as `a * logsigmoid(z) + (1 - a) * logsigmoid(-z)` and summed with
`index_add_` over the batch's `pi_graph` index, so two circuits in one batch never
share a sum (tested with c17's 5 PIs next to a 3-PI circuit). Probabilities are never
logged; logits are clamped to +-20 (p within 2e-9 of 0 or 1) in the PPO distribution so
the log-probability of an unlikely bit is finite (-20, not -inf) and its gradient is
too (tested at logits +-1e4). **Deterministic evaluation is unchanged:**
`vector_policy.decode`, threshold sigmoid(z) >= 0.5, the same function Stage 4.5
scored with.

**Reward.** r = 1 if the target fault is detected (good and faulty circuit differ at
some primary output), else 0, from `simulate.simulate_words`, the bit-parallel form of
the Stage 2 simulator that Stage 4.5's failure analysis already uses: all vectors of
all faults of one circuit share one good-circuit pass, and each fault gets one faulty
pass over its own vectors (column k = vector k). `ExactReward` is tested vector by
vector against `simulate.detects` on c17 (every fault, random vector counts), on a
batch that mixes two circuits, and on a hand-worked c17 fault (section 14). No
surrogate is used in PPO, and the simulator is not differentiated: the gradient
reaches the policy only through log pi(a).

**Untestable faults.** Stage 4 keeps only faults PODEM detected (a cube re-simulated
under 0- and 1-fill) in any split; faults PODEM proved redundant (untestable) or
abandoned (aborted, status unknown) are in no split and no denominator. Stage 5 keeps
that rule: the trainer asserts every training, validation and test example is
`detected`. Redundant faults: 2 in c1908 and 14 among the held-out samples (table in
section 13). They are reported, never scored as policy failures; a test builds
`y = a | (a & b)`, checks PODEM marks the AND-output stuck-at-0 redundant, that no
vector at all gets reward on it, and that it is in no split. PODEM-aborted faults are
scored separately as a side set (section 13), outside every denominator.

## 3. The PPO implementation (`src/ppo_atpg.py`, `scripts/stage5_ppo.py`)

One iteration:

1. draw 64 training faults (`random.Random(2000 + seed)`), collate them into one
   disjoint graph, one forward pass -> z (PI logits) and V (critic) per fault
2. sample K = 8 vectors per fault (`torch.Generator`, seed 3000 + seed) and add the
   deterministic vector as a 9th column; simulate all of them exactly
3. advantage A = r - V(fault) (critic value at rollout time, as a probability),
   standardised over the batch's 512 (sample, fault) pairs
4. 4 epochs over minibatches of 32 faults (all 8 samples of a fault stay together;
   each minibatch re-collates only its own faults' PIs), loss

       L = -E[min(rho A, clip(rho, 0.8, 1.2) A)]  -  0.01 E[H(pi(.|f))]  +  0.1 E[KL(pi || pi_F)]  +  BCE(V, mean r)
       rho = exp(log pi_new(a) - log pi_old(a))      (whole-vector ratio)
       H   = sum over the fault's PIs of the Bernoulli entropy (the joint vector's entropy)
       KL  = sum over the fault's PIs of KL(Bernoulli(p_i) || Bernoulli(p_i^F)), F frozen

   Adam (policy lr 3e-5, critic lr 1e-3), gradient norm clipped to 1.0 separately for
   the policy and the critic; epochs stop early if the approximate KL to the rollout
   policy exceeds 1.5 x 0.05 (it never did in the main runs, section 12)
5. the first 10 iterations train only the critic (policy weights untouched, tested)

**Critic.** `ValueHead`: an MLP (256 -> 64 -> 1) on the encoder's node embeddings
**detached**: the fault-site embedding, the mean and max of the PI embeddings, and the
mean over all nodes of the graph. It predicts P(a sampled vector detects) as a logit,
trained with BCE against the fraction of the fault's 8 samples that detected. Because
its input is detached, its loss sends no gradient into the encoder or the head (tested:
every policy gradient is zero after the value loss), so it cannot change what the
policy does; and the policy loss sends none into the critic (tested).

**KL anchor to F.** A Bernoulli KL to the frozen model F, summed per fault, weight
0.1. This is the "conservative fine-tuning" lever; it does not change the reward. It was
chosen on validation (section 4), and the run without it is reported as an ablation
(section 10).

**Collapse detection.** `CollapseRule`, checked at every evaluation: mean per-PI
entropy below 0.02 nats, more than 98% of PI probabilities outside [1e-3, 1 - 1e-3], or
validation deterministic detection more than 10 points below F's. Flags are recorded
(and can stop a run with `--stop-on-collapse`).

**Evaluation during training** (every 25 iterations and at iteration 0, which is F
itself): on all 973 validation faults, the deterministic vector's exact detection, the
single-sample detection probability estimated from 16 samples per fault (fixed sampling
seed 777, the same stream at every evaluation), best-of-16, the same on the 111 hard
validation faults (p_rand < 1%), mean entropy, saturation, mean KL to F per fault and
the share of deterministic bits that differ from F's; plus deterministic and sampled
detection on a fixed sample of 300 **training** faults (to separate fitting the
training faults from generalising). A checkpoint is written at each evaluation.

**Selection, validation only.** `select_best` keeps the checkpoint with the highest
validation deterministic detection (ties: validation sampled detection, then the
earlier iteration), and separately the one with the highest validation sampled
detection; iteration 0 (F itself) is a candidate, so "PPO never beat F on validation"
selects F. It raises if the history it is given carries any test or held-out key. The
trainer never evaluates a test set (`--no-final`); every test number below comes from
`scripts/stage5_eval.py`, run once per selected checkpoint after training.

**Seeds.** PPO seed s starts from F seed s (so seed-to-seed variance includes F's),
sets Python / NumPy / torch seeds, the fault-draw stream, the sampling generator and
the critic's initialisation. On CPU a run is bit-for-bit reproducible (tested); on the
T4, `index_add_` / `scatter_reduce` in the encoder use atomics, so GPU runs are
reproducible only up to floating-point summation order.

## 4. Pilot and configuration sweep (seed 0, validation only)

**Pilot** (`--pilot`: 30 iterations, F seed 0, no test set): the loop, the reward
accounting and the selection ran end to end; one rollout (64 faults x 9 vectors) took
0.09 s forward, 0.05 s simulation, 1.3 s update on one T4. At lr 1e-4 the policy moved
fast: after 20 policy updates the mean KL to F was 0.8 nats per fault, 3% of the
deterministic bits had changed, and validation deterministic detection went 59.2 ->
57.7% (hard 41.4 -> 32.4%) while single-sample detection barely moved (54.9 -> 55.8%).
That pointed at a smaller step and a leash, so a short sweep came first.

**Sweep** (`results/stage5/training.md`, generated): seed 0, 200 iterations, all
validation. lr 1e-4 was stopped at iteration 45 after the same drift (KL 1.41, hard
41.4 -> 34.2%).

| run | lr | KL-to-F weight | best val det (iter) | val det at 200 | val one-sample at 200 | val hard det at 200 | KL to F at 200 |
|---|---|---|---|---|---|---|---|
| F (iteration 0) | | | 59.2 | | 54.9 | 41.4 | 0 |
| sw_lr1e-5 | 1e-5 | 0 | 60.9 (160) | 60.7 | 57.3 | 42.3 | 0.72 |
| sw_lr3e-5 | 3e-5 | 0 | 61.6 (200) | 61.6 | 58.7 | 35.1 | 2.56 |
| sw_lr3e-5_kl0.1 | 3e-5 | 0.1 | 61.2 (100) | 60.0 | 57.7 | 42.3 | 0.33 |

**Rule, fixed before reading the result:** take the setting with the highest best
validation deterministic detection; if the candidates are within one validation
standard error (about 1.6 points on 973 faults), take the one that moved least from F.
All three are within 0.7 points, so the KL-anchored setting (lr 3e-5, KL weight 0.1:
KL 0.33 vs 0.72 / 2.56, hard faults kept) is the main configuration. Without the anchor
the policy kept drifting (KL still rising at 2.56) and lost 6 points of validation hard
faults; that variant is run on three seeds as an ablation (section 10).

## 5. Main experiment

Three seeds, PPO seed s from F seed s, 400 iterations each (64 faults x 8 samples per
iteration: 25,600 training-fault visits, 3.3 passes over the 7,838 training faults;
3,120 policy updates), the configuration of sections 3 and 4, validation every 25
iterations. Plus a **frozen-encoder diagnostic** (seed 0, same configuration, only the
head and the critic train; labelled "frozen" everywhere). Four runs shared the two T4s.

| run | val det: F -> selected (iter) | val one-sample: F -> selected | val hard det: F -> selected | KL to F (selected) | det bits changed vs F | collapse flags | train min |
|---|---|---|---|---|---|---|---|
| seed 0, bestdet | 59.2 -> 62.5 (100) | 54.9 -> 57.2 | 41.4 -> 40.5 | 0.27 | 1.5% | none | 28.1 |
| seed 0, bestsample | | 54.9 -> 58.9 (350) | 41.4 -> 45.9 | 0.45 | 2.1% | | |
| seed 1, both | 64.3 -> 66.2 (400) | 54.5 -> 62.0 (400) | 46.8 -> 47.7 | 0.87 | 2.1% | none | 24.9 |
| seed 2, bestdet | 59.0 -> 61.2 (250) | 52.6 -> 56.8 | 42.3 -> 50.5 | 0.43 | 1.9% | none | 28.1 |
| seed 2, bestsample | | 52.6 -> 57.9 (400) | 42.3 -> 50.5 | 0.51 | 2.9% | | |
| frozen encoder, seed 0 | 59.2 -> 59.5 (350) | 54.9 -> 56.2 (325) | 41.4 -> 44.1 | 0.09 | 1.0% | none | 18.3 |

The selected validation numbers are maxima over 17 noisy evaluations and so are biased
upward; the test sets below are the confirmation. Full curves:
`results/stage5/training.md`.

## 6. Results: every system under one protocol

`scripts/stage5_eval.py` scores every system on Stage 4.5's sets after selection; tables
generated by `scripts/stage5_compare.py` (-> `results/stage5/tables.md`,
`comparisons.md`). Detection %, mean +- sd over the three paired seeds. Sets:
**test-fault** = 984 unseen faults (unseen sites) of the training circuits; **hard** =
the 115 of them a uniform random vector detects with probability below 1%;
**similar** = c2670 + c3540 (970 faults); **larger** = c5315 + c7552 + c6288 (1,489).
M = 32 sampled vectors per fault, sampling seed fixed for every model.

| system | seeds | test-fault | hard | similar | larger | val |
|---|---|---|---|---|---|---|
| A, F, deterministic vector | 0,1,2 | 60.9 ± 2.3 | 51.9 ± 5.3 | 27.8 ± 3.0 | 26.8 ± 1.4 | 60.8 ± 3.0 |
| A', F, one sampled vector | 0,1,2 | 55.4 ± 1.3 | 30.2 ± 0.1 | 26.9 ± 2.4 | 27.1 ± 1.5 | 53.9 ± 1.6 |
| A+, F, best of 32 samples (search) | 0,1,2 | 95.8 ± 1.0 | 85.8 ± 8.1 | 58.0 ± 2.2 | 59.7 ± 5.6 | 95.2 ± 0.3 |
| **B, PPO, deterministic vector** | 0,1,2 | 63.8 ± 3.5 | 52.8 ± 9.2 | 26.4 ± 3.2 | 26.9 ± 2.2 | 63.3 ± 2.6 |
| **C, PPO, one sampled vector** | 0,1,2 | 60.9 ± 2.3 | 39.5 ± 6.6 | 27.1 ± 2.4 | 26.8 ± 1.6 | 59.6 ± 2.3 |
| C+, PPO, best of 32 samples (search) | 0,1,2 | 94.5 ± 0.9 | 84.3 ± 6.1 | 54.5 ± 2.7 | 55.9 ± 7.2 | 94.0 ± 2.0 |
| control: supervised continuation, deterministic | 0,1,2 | 61.8 ± 1.8 | 52.5 ± 10.2 | 27.5 ± 3.0 | 27.2 ± 1.4 | 62.1 ± 2.7 |
| control: supervised continuation, one sampled vector | 0,1,2 | 55.8 ± 0.9 | 30.6 ± 1.4 | 26.8 ± 2.4 | 27.2 ± 1.3 | 54.5 ± 1.1 |
| ablation: PPO without KL anchor, deterministic | 0,1,2 | 63.5 ± 1.9 | 47.8 ± 8.3 | 27.0 ± 2.0 | 27.8 ± 2.4 | 64.4 ± 2.4 |
| ablation: PPO without KL anchor, one sampled vector | 0,1,2 | 62.5 ± 2.2 | 41.7 ± 7.3 | 26.7 ± 1.8 | 27.6 ± 1.7 | 62.0 ± 2.1 |
| diagnostic: PPO, frozen encoder, deterministic | 0 | 60.2 | 45.2 | 28.2 | 27.6 | 59.5 |
| diagnostic: PPO, frozen encoder, one sampled vector | 0 | 57.5 | 32.3 | 27.2 | 28.4 | 56.3 |
| D, random, one vector | - | 18.9 | 0.3 | 16.6 | 22.8 | 18.2 |
| D+, random, best of 32 (search) | - | 81.1 | 7.8 | 74.9 | 86.2 | 82.0 |

**E, PODEM**, is 100% on every set by construction (the sets are the faults it found a
test for); it is the reference that produced the training targets, it is not a
competitor here in speed or in generalisation, and nothing in this table says the
neural policy is competitive with it. Its redundant / aborted faults are in section 13.

### Paired: PPO deterministic (B) vs F deterministic (A)

| set | n | per-seed diff | mean diff | 95% CI | test |
|---|---|---|---|---|---|
| test-fault | 984 | +2.6, +4.2, +1.7 | +2.8 | [+1.6, +4.1] | b/c 197/113, McNemar p = 2.1e-06 |
| hard | 115 | -1.7, -1.7, +6.1 | +0.9 | [-2.9, +4.6] | b/c 21/18, McNemar p = 0.75 |
| held-out similar scale | 970 | -2.0, -1.0, -1.4 | -1.5 | [-2.3, -0.6] | b/c 60/103, McNemar p = 0.00094 |
| held-out larger | 1489 | +1.1, -1.2, +0.6 | +0.2 | [-0.6, +1.0] | b/c 163/156, McNemar p = 0.74 |

On unseen faults of the training circuits, PPO's deterministic vector detects **2.8
points more than F's** (95% CI +1.6 to +4.1), every seed positive, 197 faults gained
against 113 lost. That is the primary metric and it is confirmed on test after
validation-only selection; section 9 attributes about 2.0 of the 2.8 points to the exact
reward and the rest to fine-tuning plus selection. It is small: about 40% of the Stage 4.5 jump from
adding the surrogate (F vs C5, +7.0), and the gains are concentrated in c1355 (+9.3,
+5.0, +2.3 per seed) and c499 (seed 1: 36 -> 54%): the same XOR-built error-correcting
function in two netlists, and the training circuits where F was weakest (30 to 52%
against 62 to 100% elsewhere). Hard faults: +0.9,
not significant. Similar-scale unseen circuits: **-1.5**, every seed negative (p =
0.0009), mostly on c2670 (-2.9, -1.4, -1.5) and less on c3540 (-1.0, -0.6, -1.5).

### Paired: PPO sampled (C) vs F sampled (A')

| set | n | per-seed diff | mean diff | 95% CI | test |
|---|---|---|---|---|---|
| test-fault | 984 | +4.0, +7.4, +5.2 | +5.5 | [+4.9, +6.2] | paired t p = 4e-54, Wilcoxon p = 2.8e-53 |
| hard | 115 | +3.4, +8.2, +16.4 | +9.3 | [+6.8, +11.9] | paired t p = 2.9e-10, Wilcoxon p = 1.1e-09 |
| held-out similar scale | 970 | +0.4, +0.1, +0.2 | +0.2 | [-0.1, +0.5] | paired t p = 0.18, Wilcoxon p = 0.095 |
| held-out larger | 1489 | -0.1, -0.5, -0.2 | -0.3 | [-0.5, +0.0] | paired t p = 0.063, Wilcoxon p = 0.00082 |

The sampled policy is where PPO's objective acts, and there the effect is large and
uniform: **+5.5 points** for one sampled vector on test faults (every seed, CI +4.9 to
+6.2), **+9.3 points on hard faults**, nothing on unseen circuits.

## 7. Sampled vs deterministic, and best-of-M as a search

PPO one sampled vector (C) vs F's deterministic vector (A):

| set | n | per-seed diff | mean diff | 95% CI | test |
|---|---|---|---|---|---|
| test-fault | 984 | +0.5, -0.1, -0.3 | +0.0 | [-1.2, +1.3] | paired t p = 0.97, Wilcoxon p = 0.9 |
| hard | 115 | -12.6, -14.6, -10.0 | -12.4 | [-17.0, -7.9] | paired t p = 5.8e-07, Wilcoxon p = 2.5e-06 |
| held-out similar scale | 970 | -0.4, -1.5, -0.2 | -0.7 | [-1.5, +0.1] | paired t p = 0.093, Wilcoxon p = 0.5 |
| held-out larger | 1489 | +0.3, -0.9, +0.8 | +0.1 | [-0.7, +0.8] | paired t p = 0.88, Wilcoxon p = 0.076 |

Best of 32, PPO (C+) vs F (A+):

| set | n | per-seed diff | mean diff | 95% CI | test |
|---|---|---|---|---|---|
| test-fault | 984 | +0.2, -3.2, -1.0 | -1.3 | [-2.1, -0.5] | b/c 44/83, McNemar p = 0.00068 |
| hard | 115 | +0.9, -4.3, -0.9 | -1.4 | [-4.6, +1.7] | b/c 11/16, McNemar p = 0.44 |
| held-out similar scale | 970 | -2.1, -4.2, -4.2 | -3.5 | [-4.4, -2.6] | b/c 46/148, McNemar p = 1.1e-13 |
| held-out larger | 1489 | -1.8, -6.1, -3.4 | -3.8 | [-4.6, -2.9] | b/c 82/250, McNemar p = 6.8e-21 |

Best of 32, F (A+) vs random (D+):

| set | n | per-seed diff | mean diff | 95% CI | test |
|---|---|---|---|---|---|
| test-fault | 984 | +13.6, +15.4, +15.0 | +14.7 | [+12.3, +17.1] | b/c 493/59, McNemar p = 2.7e-86 |
| hard | 115 | +68.7, +83.5, +81.7 | +78.0 | [+71.3, +84.1] | b/c 270/1, McNemar p = 1.4e-79 |
| held-out similar scale | 970 | -16.5, -14.9, -19.3 | -16.9 | [-19.4, -14.5] | b/c 137/629, McNemar p = 4.3e-76 |
| held-out larger | 1489 | -20.1, -28.5, -30.9 | -26.5 | [-28.5, -24.4] | b/c 167/1351, McNemar p = 2.3e-230 |

* **One sampled PPO vector is exactly as good as F's deterministic vector on average**
  (60.9 vs 60.9, CI -1.2 to +1.3) but 12.4 points worse on hard faults: PPO raised the
  sampled policy to the level of F's mode, not beyond it, and on the faults where only a
  narrow set of vectors works, sampling still costs a lot.
* **Best of 32 sampled vectors, checked by the simulator, is a search** (32 exact
  simulations per fault) and is reported as one. F's distribution already contains a
  detecting vector for 95.8% of unseen faults of the training circuits and 85.8% of the
  hard ones (random vectors: 81.1% and 7.8%). PPO **lowers** best-of-32 (-1.3 test
  faults, -3.5 / -3.8 on unseen circuits): it trades diversity for sharpness, as the
  entropy curves say (section 12).
* On unseen circuits, best-of-32 from F's distribution is **worse than 32 uniform random
  vectors** (58.0 vs 74.9 similar, 59.7 vs 86.2 larger): there the model is confidently
  wrong, and sampling from it explores less than guessing. PPO makes this worse.

## 8. Hard faults and unseen circuits

**Hard faults** (115 test faults, random detection < 1%): deterministic 51.9 (F) -> 52.8
(PPO), +0.9 with per-seed differences of -1.7, -1.7, +6.1 (n.s.); one sampled vector
30.2 -> 39.5 (+9.3, every seed). PPO did not improve the deterministic answer on hard
faults; it made the distribution put more mass on their detecting vectors.

**Unseen circuits.** Deterministic: similar scale 27.8 -> 26.4 (-1.5, p = 0.0009),
larger 26.8 -> 26.9 (n.s.); sampled: +0.2 / -0.3 (n.s.); best-of-32 down 3.5 / 3.8.
Against one random vector PPO is still +9.7 / +4.2 points, as F was. **Stage 4.5's
transfer limitation is unchanged**: half of the unseen-circuit failures never excite
the fault, half need several PIs changed (section 11), and an exact reward on the
training circuits does not reach either.

## 9. Is the gain the exact reward? A compute-matched supervised control

The +2.8 could come from *any* further fine-tuning of F followed by validation
selection, not from the exact reward. `scripts/stage5_sl_control.py` continues F (seed
s) with **F's own objective** (care-bit BCE + 0.1 x the CPU one-circuit surrogate) and
matches PPO on everything else: same start, same KL-to-F anchor (0.1), Adam at 3e-5,
gradient clip 1.0, 3,200 updates of 32 training faults (PPO: 3,120 updates of 32), the
same validation path every 200 updates and the same validation-only selection.

| | KL to F at the selected checkpoint | val det: F -> selected (update) |
|---|---|---|
| control, seed 0 | 0.013 | 59.2 -> 60.9 (1,600) |
| control, seed 1 | 0.014 | 64.3 -> 65.2 (2,600) |
| control, seed 2 | 0.048 | 59.0 -> 60.2 (3,200) |
| PPO, seeds 0 / 1 / 2 | 0.27 / 0.87 / 0.43 | see section 5 |

Test-fault detection, mean +- sd over seeds: control 61.8 +- 1.8 deterministic, 55.8 +-
0.9 one sampled vector; PPO 63.8 +- 3.5 and 60.9 +- 2.3; F 60.9 +- 2.3 and 55.4 +- 1.3.
Paired, deterministic vector (`comparisons.md`; per-seed differences in brackets after
the p-value):

| comparison | test-fault | hard | similar | larger |
|---|---|---|---|---|
| control - F | **+0.9** [+0.3, +1.5], p = 0.006 (+0.8, +0.2, +1.6) | +0.6, n.s. | -0.3, n.s. | +0.5, p = 0.07 |
| PPO - control | **+2.0** [+0.7, +3.2], p = 0.001 (+1.8, +4.0, +0.1) | +0.3, n.s. | **-1.1** [-2.0, -0.2], p = 0.014 | -0.3, n.s. |

Three things follow.
1. The control hardly moves (KL to F 0.01 to 0.05, against 0.27 to 0.87 for PPO): F's
   own objective is already near its optimum, so the same number of updates travels
   much less far. Yet its validation detection still wanders by about +-1.5 points, and
   the selected checkpoint is +0.9 to +1.7 above F on validation and +0.9 on test. That
   is the size of "a little more fine-tuning + picking the best of 17 noisy validation
   points".
2. **About two of PPO's 2.8 points on training-circuit faults are attributable to the
   exact reward** (PPO beats the control by +2.0, CI +0.7 to +3.2; but one seed of three
   is only +0.1). The sampled-policy gain (+5.5 over F, +5.1 over the control) is
   entirely PPO's: the control leaves sampling where F had it.
3. **The similar-scale loss is PPO's own**: the control does not have it (-0.3, n.s.),
   and PPO is 1.1 points below the control there. Fitting the exact reward on the
   training circuits costs a little transfer.

The control was matched on updates, not on distance moved; a control pushed as far from
F as PPO (a higher learning rate) was not run.

## 10. Ablations: the KL anchor and the frozen encoder

**No KL anchor** (lr 3e-5, KL weight 0, three seeds, otherwise identical; selected at
iterations 100 / 350 / 400): the policy drifts much further (KL to F 1.45 / 5.58 / 6.25
nats per fault at the selected checkpoints, 2.9 to 6.9 at iteration 400; no collapse
flag).

| deterministic vector, paired | test-fault | hard | similar | larger |
|---|---|---|---|---|
| no anchor - F | +2.6 [+1.0, +4.2], p = 0.0005 | -4.1 [-9.6, +1.2], p = 0.087 | -0.8, n.s. | +1.1 [+0.0, +2.1], p = 0.046 |
| no anchor - anchored PPO | -0.3, n.s. | **-4.9** [-8.4, -1.4], p = 0.012 (-0.9, -8.7, -5.2) | +0.7, n.s. | +0.9, p = 0.057 |

One sampled vector: 62.5 +- 2.2 on test faults (anchored 60.9, F 55.4), hard 41.7
(anchored 39.5, F 30.2). So the anchor does not buy average detection; it **protects the
deterministic answer on hard faults** and keeps the policy within about 0.5 nats of F,
while dropping it gives a sharper sampled policy and a hint of gain on the larger unseen
circuits.

**Frozen encoder** (seed 0, head and critic only): KL to F 0.09, test-fault
deterministic +0.5 vs F (n.s.) and -2.1 vs the end-to-end PPO of the same seed (p =
0.017), one sampled vector 57.5 vs F's 56.2. Fine-tuning only the head barely changes
anything: PPO's effect needs the encoder to move.

## 11. Near misses: converted, or moved?

`scripts/stage5_failures.py` (-> `results/stage5/failures_ppo_kl0.1_s*.json`). For F
and PPO (seed-paired, the validation-selected deterministic checkpoint), every failing
deterministic vector is classified by exact simulation: excited or not; the smallest
number of PI flips that makes that same vector detect, found exhaustively (1: some
single flip detects; 2: no single flip, some pair does, all pairs simulated in
bit-parallel passes; >= 3: no pair either). On unseen circuits the pair search was
skipped (233 PIs on c2670 means 27,000 pairs per failure): "2+" there means no single
flip detects. The flip distance is tested against brute force on c17. "Not excited" is a
separate axis: the distances partition the failures, and a not-excited failure also has
a distance.

Unseen faults of the training circuits (984 per seed):

| seed | F failures: not excited / distance 1 / 2 / >= 3 | PPO failures: not excited / 1 / 2 / >= 3 | both / only F / only PPO / neither detect | F's distance-1 misses PPO detects | F's distance-2 / >= 3 misses PPO detects | F's detections PPO loses (their distance) |
|---|---|---|---|---|---|---|
| 0 | 397: 138 / 319 / 68 / 10 | 371: 137 / 286 / 72 / 13 | 541 / 46 / 72 / 325 | 71 of 319 (22%) | 1 of 68 / 0 of 10 | 46 (44 at distance 1) |
| 1 | 358: 138 / 285 / 64 / 9 | 317: 136 / 251 / 53 / 13 | 590 / 36 / 77 / 281 | 75 of 285 (26%) | 2 of 64 / 0 of 9 | 36 (36 at distance 1) |
| 2 | 399: 186 / 289 / 89 / 21 | 382: 184 / 276 / 88 / 18 | 554 / 31 / 48 / 351 | 46 of 289 (16%) | 2 of 89 / 0 of 21 | 31 (30 at distance 1) |

On F's distance-1 misses the single-sample detection probability rose from 0.26 to
0.31 (seed 0), 0.24 to 0.29 (seed 1), 0.27 to 0.29 (seed 2).

Unseen circuits (2,459 per seed):

| seed | F failures: not excited / distance 1 / 2+ | PPO failures: not excited / 1 / 2+ | only F / only PPO | F's distance-1 misses PPO detects | F's 2+ misses PPO detects | lost |
|---|---|---|---|---|---|---|
| 0 | 1,765: 976 / 837 / 928 | 1,768: 953 / 842 / 926 | 98 / 95 | 90 of 837 (11%) | 5 of 928 | 98 |
| 1 | 1,768: 986 / 707 / 1,061 | 1,796: 987 / 690 / 1,106 | 99 / 71 | 67 of 707 (9%) | 4 of 1,061 | 99 |
| 2 | 1,839: 998 / 724 / 1,115 | 1,844: 1,001 / 758 / 1,086 | 62 / 57 | 55 of 724 (8%) | 2 of 1,115 | 62 |

So PPO **does convert near misses, and only near misses**: 16 to 26% of F's distance-1
failures on training-circuit faults become detections, distance 2 or more almost never
(5 of 261 over three seeds). It also **moves** them: 31 to 46 of F's detections per seed
become new misses, nearly all one flip away. The net is +17 to +41 faults per seed on
training-circuit faults (the +2.8 points), and zero or negative on unseen circuits,
where conversions (8 to 11%) and new misses cancel (net -3, -28, -5 faults). The
number of failures that never excite the fault barely changes (138 -> 137, 138 -> 136,
186 -> 184 on training-circuit faults; about 1,000 per seed on unseen circuits, before
and after): PPO does not reduce excitation failures.

## 12. Training dynamics: what PPO actually changed

Per main seed (`results/stage5/ppo_critic_400_s*_kl0.1.json`; per-iteration logs and
25-iteration windows in `training.md`):

| quantity | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| sampled training reward, first -> last 25 iterations | 0.563 -> 0.619 | 0.573 -> 0.651 | 0.553 -> 0.601 |
| deterministic-vector training reward, first -> last 25 | 0.610 -> 0.624 | 0.671 -> 0.702 | 0.614 -> 0.652 |
| faults whose 8 samples all detect, first -> last 25 | 0.31 -> 0.37 | 0.31 -> 0.38 | 0.31 -> 0.34 |
| faults with mixed outcomes (the only ones with signal), first -> last 25 | 0.58 -> 0.53 | 0.59 -> 0.49 | 0.57 -> 0.52 |
| approximate KL per update (mean / max) | 0.0039 / 0.016 | 0.0039 / 0.011 | 0.0033 / 0.010 |
| clip fraction (mean) | 0.045 | 0.046 | 0.039 |
| largest whole-vector ratio seen | 3.47 | 4.65 | 3.61 |
| policy gradient norm before clipping (mean) | 17.2 | 19.0 | 15.7 |
| validation entropy per PI, F -> last | 0.154 -> 0.130 | 0.150 -> 0.114 | 0.198 -> 0.163 |
| validation PI probabilities saturated (outside [1e-3, 1 - 1e-3]), F -> last | 0.38 -> 0.45 | 0.35 -> 0.45 | 0.12 -> 0.24 |
| validation best-of-16, F -> last | 93.2 -> 92.5 | 92.5 -> 88.2 | 91.5 -> 91.6 |
| 300 training faults: deterministic det, F -> last | 64.7 -> 66.0 | 69.7 -> 70.7 | 63.3 -> 64.3 |
| 300 training faults: one-sample det, F -> last | 57.7 -> 62.6 | 58.4 -> 64.7 | 54.9 -> 61.7 |

Reward sparsity was never the problem: F's samples already detect about 55% of the
time, 87 to 89% of training faults get at least one detecting sample out of 8 (per
iteration: 72 to 100%), and about half the faults have mixed outcomes. The KL early stop never fired (no epoch was cut),
no collapse flag was raised, and entropy fell slowly. What PPO did is what its objective
asks: it raised the probability of the sampled vector detecting, on training and
validation faults alike (one-sample +4 to +7 points on both), by sharpening the
distribution (entropy down, saturation up, best-of-M down on seed 1). The deterministic
vector moved much less, on training faults as well as on validation: PPO is not
over-fitting the training faults' modes, it is sharpening around them.

The frozen-encoder diagnostic (head and critic only) moved the policy one third as far
(KL 0.09) and changed nothing measurable (section 10): whatever PPO gains, it gains by
changing the encoder.

## 13. Untestable and abandoned faults

PODEM's verdicts on every fault the Stage 4 dataset considered (`eval_podem.json`;
training circuits: all faults; held-out: a fixed 500-fault sample):

| circuit | detected (in the sets) | redundant (proved untestable) | aborted (unknown) | PODEM s / fault |
|---|---|---|---|---|
| c17 | 46 | 0 | 0 | 0.004 |
| c432 | 1,063 | 0 | 37 | 0.044 |
| c499 | 982 | 0 | 20 | 0.028 |
| c880 | 1,930 | 0 | 0 | 0.016 |
| c1355 | 3,014 | 0 | 452 (limit 200) | 0.046 |
| c1908 | 2,760 | 2 | 38 | 0.041 |
| c2670 | 490 | 6 | 4 | 0.050 |
| c3540 | 480 | 4 | 16 | 0.105 |
| c5315 | 498 | 1 | 1 | 0.085 |
| c7552 | 492 | 3 | 5 | 0.108 |
| c6288 | 499 | 0 | 1 | 0.131 |

Redundant faults (16) are in no set and no denominator. **Side set: the 574 aborted
faults** (status unknown, never trained on, never in a denominator). The deterministic
vector detects some of them, i.e. finds tests PODEM gave up on:

| aborted faults detected (deterministic vector) | F s0 -> PPO s0 | F s1 -> PPO s1 | F s2 -> PPO s2 |
|---|---|---|---|
| c1355 (452, backtrack limit 200) | 178 -> 122 | 180 -> 102 | 152 -> 164 |
| c1908 (38) | 4 -> 7 | 3 -> 4 | 8 -> 18 |
| c499 (20) / c432 (37) | 16 / 4 -> 16 / 4 | 12 / 10 -> 16 / 10 | 16 / 10 -> 16 / 9 |
| best of 32 samples, c1355 | 310 -> 302 | 326 -> 315 | 313 -> 311 |

So model F already detects about a third of c1355's aborted faults with one vector, and
two thirds with 32 sampled ones. Caveat: c1355 ran at backtrack limit 200 (2,000 took
minutes per fault), so these are faults a weakened PODEM abandoned, not proven-hard
ones. On the other circuits (limit 2,000) the picture differs by circuit: most of c499's
20 are detected (12 to 16), few of c432's and c1908's (3 to 18 of 37 / 38), and almost
none of the held-out circuits' 27. PPO
loses part of this on two of three seeds (the distribution it sharpened is tuned to the
detected faults it trained on).

## 14. Tests

New in this stage (all run on the Kaggle box):

| file | covers |
|---|---|
| `tests/test_ppo_atpg.py` (26) | Bernoulli sampling matches p and is fixed by the generator; summed log-probability exact against a float64 hand sum and `torch.distributions`; per-example sums with variable PI counts (c17's 5 PIs next to a 3-PI circuit: flipping one example's bits never moves another's log-prob; `split_vectors` hands each example its own PIs; node pooling per example); finite log-prob / entropy / KL / gradients at logits +-1e4 (clamped to -20, not -inf); entropy = the Bernoulli entropy; KL = `torch` KL and 0 against itself; **reward = `simulate.detects` vector by vector** (c17 every fault, two circuits in one call); **hand-checkable c17 fault** (published 6-NAND c17, G1 stuck-at-0: G1 = G3 = G6 = 1 detects through G10 -> G22, G1 = 0 does not; worked out in the docstring); **untestable fault** (`y = a \| (a & b)`: PODEM says redundant, no vector of the exhaustive set gets reward, it is in no split); advantage = r - V and its standardisation (no NaN when all equal); **PPO clipping by hand** (ratios 1.5 / 0.5 with A = +-1: values and zero gradient exactly where clipped); critic gradients never reach the policy; policy gradients reach every policy weight and not the critic; the wrapper's logits equal the Stage 4.5 policy's and the Stage 4.5 evaluator gives the same answer on it; `decode` unchanged; `load_f` restores F exactly and refuses missing / non-F / incomplete checkpoints (no silent fresh model); PPO checkpoints round-trip into the Stage 4.5 loader; training reproducible from the seed (identical weights and logs; another seed differs); an iteration updates the policy, critic warm-up leaves it untouched; collapse rule and a deliberately saturated policy flagged; selection on validation only (and refuses test / held-out keys); **model F re-scored on CPU reproduces its stored Stage 4.5 test-fault detection bits**; flip distance = brute force on c17 |
| `tests/test_stage45_followups.py` (5) | the Stage 4.5 changes that never had a full test run: the one-circuit surrogate scores only the first example's circuit, is unbiased over that draw (rotation average = full-batch loss), and returns its loss on the logits' device when simulated on the CPU (GPU test); the failure script's `--ckpt` on a preserved Stage 4 checkpoint and on model F reproduces the stored failure tables |

Full suite on the Kaggle box (Yosys 0.69), before and after Stage 5:

| commit | what | result |
|---|---|---|
| `4e6cc0a` (end of Stage 4.5) | the whole existing suite, fresh box, rebuilt data | **958 passed, 2 failed** (`results/stage5/logs/tests_pre.txt`) |
| `5d1a7cd` (all Stage 5 code and tests) | the whole suite, incl. the 31 new tests and the two slow failure-script reruns | **989 passed, 2 failed** in 9 min (`logs/tests_post.txt`) |

The 2 failures are the same two both times, explained below. Every Stage 5 test and both
Stage 4.5 follow-up checks pass, including the two that re-run the failure script on
preserved checkpoints and match the stored Stage 4.5 reports.

**The two known Yosys failures.** `test_probes.py::test_depth_matches_the_iscas85_sweep`
pins logic depths from `results/iscas85_sweep.md`, which was generated with Yosys
0.68+120 (the laptop's OSS CAD Suite 2026-08-22). The box's suite is 2026-10-11 with Yosys
0.69+274. Same commit, same tests, two Yosys builds on the same box
(`YOSYS=` override, each with its own bundled `yosys-abc`): **0.69: c432 `nand` and
`gates` fail (gates depth 28 instead of 27); 0.68: all 4 pass.** The two flows that fail
are the ones that run `abc`; `techmap` (no abc, used by every Stage 4 / 4.5 / 5
experiment) passes under both. So this is the `abc` in the newer toolchain restructuring
c432 differently, an environment dependence, not a regression; the expected values were
left unchanged. The test is environment-dependent (it pins numbers produced by one
Yosys build); this report records that, and the test itself is untouched.

## 15. Limits

* **What is and is not controlled.** PPO's deterministic gain is compared with F as
  saved and with a compute-matched supervised continuation (section 9). It is not
  compared with every other way of spending the same compute (longer SL with a new
  schedule, E + F, larger heads).
* **One configuration**, chosen on one seed's validation curve among three settings,
  400 iterations; no learning-rate schedule, K = 8 samples, critic baseline. Other
  baselines (leave-one-out), more samples per fault or longer runs were not tried.
* **Selection noise.** Validation detection on 973 faults has a standard error of about
  1.6 points and the selected checkpoint is the maximum of 17 evaluations; the test sets
  are the confirmation and are reported in full.
* **GPU non-determinism.** Encoder aggregation uses atomics; reruns on the T4 match up to
  summation order (CPU runs are bit-exact, tested).
* **As in Stages 4 / 4.5:** uncollapsed `techmap` fault lists, PODEM-aborted faults
  outside every denominator, one deterministic vector per fault, no test-set compaction
  or coverage, held-out circuits sampled at 500 faults.
* **Hard subset is small** (115 test faults); its per-seed differences swing by up to 11
  points.
* **Timing** of training is on a shared machine (four runs at once); latency is measured
  on an idle device (section 16).

## 16. Cost

**Training** (four runs sharing 2 x T4 and 4 vCPU, so shared-machine times): a main
run took 24.9 to 28.1 min for 400 iterations, 2.2 to 2.4 min of it validation; 3.4 to
3.8 s per iteration = forward 0.18 to 0.25 s + exact simulation of 576 vectors 0.09 s +
update 3.1 to 3.5 s (8 forward / backward passes over 32 faults with K = 32 encoder
steps, plus the frozen reference's forward for the KL). Alone on one T4 the pilot ran at
1.5 s per iteration. No anchor: 30.5 to 34.3 min; frozen encoder 18.3 min; supervised
control 35 to 38 min for 3,200 updates (sharing the machine with six other jobs). Each
PPO run simulated 598,297 vectors for rewards and validation. The reward is never the
bottleneck: simulation is under 3% of an iteration.

**Exact simulator throughput** (one CPU core, bit-parallel `simulate_words`, 64 faults
x 32 random vectors per circuit, `latency_cuda.json`):

| | c17 | c432 | c499 | c880 | c1355 | c1908 | c2670 | c3540 | c5315 | c7552 | c6288 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| nodes (techmap) | 19 | 325 | 273 | 567 | 993 | 797 | 1,414 | 1,475 | 2,714 | 3,609 | 4,496 |
| vectors / s | 6.0 M | 56.9 k | 65.8 k | 37.5 k | 27.1 k | 32.6 k | 12.0 k | 16.7 k | 8.4 k | 6.5 k | 7.0 k |

**Inference on an idle T4** (`scripts/stage5_latency.py`, same faults for both models),
ms per fault: one fault at a time / per fault in a batch of up to 64 faults of one
circuit / per fault for 32 sampled vectors **plus their exact simulation** (sample and
verify):

| model | c17 | c432 | c499 | c880 | c1355 | c1908 | c2670 | c3540 | c5315 | c7552 | c6288 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| F | 48.9 / 7.8 / 14.4 | 47.7 / 1.3 / 1.7 | 49.5 / 1.0 / 1.4 | 49.4 / 1.5 / 2.2 | 48.5 / 2.1 / 3.2 | 47.3 / 1.7 / 2.7 | 48.3 / 2.8 / 5.5 | 49.2 / 3.1 / 5.1 | 48.5 / 5.7 / 9.5 | 48.2 / 7.4 / 12.6 | 47.9 / 9.2 / 13.9 |
| PPO (s0, bestdet) | 46.9 / 7.9 / 8.2 | 49.1 / 1.1 / 1.5 | 47.9 / 0.9 / 1.3 | 47.7 / 1.5 / 2.4 | 47.7 / 2.1 / 3.3 | 47.8 / 1.7 / 2.7 | 48.4 / 2.8 / 5.3 | 48.5 / 3.2 / 5.1 | 47.5 / 5.6 / 9.5 | 47.7 / 7.4 / 12.1 | 48.9 / 9.1 / 13.6 |

PPO is the same 14,449-parameter network as F and costs the same at inference (the
differences are timing noise; c17 has only 9 test faults, so its batched numbers are
per-call overhead). **PPO is not faster than F**: nothing in this stage changes
inference cost. One fault at a time both are launch-bound at about 48 ms on every
circuit; batched, 1 to 9 ms per fault; sample-and-verify with 32 vectors, 1.3 to 14 ms
per fault. PODEM on the same box took 0.004 to 0.131 s per fault (pure Python, one
core, section 13): batched direct synthesis is cheaper per fault than this PODEM on
these circuits, but it detects 61 to 64% of what PODEM detects on training-circuit
faults and about 27% on unseen circuits.

## 17. Reproduce

```bash
# data (as Stage 4.5)
python scripts/stage4_build.py --jobs 3 --circuits c17 c432 c499 c880 c1908 c2670 c3540 c5315 c7552 c6288
python scripts/stage4_build.py --jobs 1 --circuits c1355 --limit 200
# pilot and sweep (seed 0, validation only)
python scripts/stage5_ppo.py --seed 0 --pilot --no-final
python scripts/stage5_ppo.py --seed 0 --iters 200 --eval-every 20 --no-final --lr 1e-5 --tag _sw_lr1e-5
python scripts/stage5_ppo.py --seed 0 --iters 200 --eval-every 20 --no-final --lr 3e-5 --tag _sw_lr3e-5
python scripts/stage5_ppo.py --seed 0 --iters 200 --eval-every 20 --no-final --lr 3e-5 --kl-ref 0.1 --tag _sw_lr3e-5_kl0.1
# main runs, diagnostic, ablation, control
for s in 0 1 2; do
  python scripts/stage5_ppo.py --seed $s --iters 400 --eval-every 25 --lr 3e-5 --kl-ref 0.1 --no-final --tag _kl0.1
  python scripts/stage5_ppo.py --seed $s --iters 400 --eval-every 25 --lr 3e-5 --kl-ref 0 --no-final --tag _noanchor
  python scripts/stage5_sl_control.py --seed $s
done
python scripts/stage5_ppo.py --seed 0 --iters 400 --eval-every 25 --lr 3e-5 --kl-ref 0.1 --no-final --freeze-encoder --tag _kl0.1
# evaluation after selection (one protocol for every system), near misses, cost, tables
for s in 0 1 2; do
  python scripts/stage5_eval.py --name F_s$s --ckpt results/stage45/ckpt/independent_care_sur0.1_1c_5000_s$s.pt
  for k in bestdet bestsample; do
    python scripts/stage5_eval.py --name ppo_kl0.1_s${s}_$k --ckpt results/stage5/ckpt/ppo_critic_400_s${s}_kl0.1_$k.pt
    python scripts/stage5_eval.py --name ppo_noanchor_s${s}_$k --ckpt results/stage5/ckpt/ppo_critic_400_s${s}_noanchor_$k.pt
    python scripts/stage5_eval.py --name slctl_s${s}_$k --ckpt results/stage5/ckpt/slcontrol_3200_s${s}_$k.pt
  done
  python scripts/stage5_failures.py --seed $s --ppo ppo_kl0.1 --ckpt results/stage5/ckpt/ppo_critic_400_s${s}_kl0.1_bestdet.pt
done
python scripts/stage5_eval.py --random && python scripts/stage5_eval.py --podem
python scripts/stage5_latency.py --device cuda:0 --ckpts F=results/stage45/ckpt/independent_care_sur0.1_1c_5000_s0.pt \
       PPO=results/stage5/ckpt/ppo_critic_400_s0_kl0.1_bestdet.pt          # idle machine only
python scripts/stage5_compare.py --ppo ppo_kl0.1 --extra slctl ppo_noanchor ppo_frozen_kl0.1
python scripts/stage5_report.py > results/stage5/training.md
python -m pytest tests/
```

One Kaggle machine (4 vCPU, 2 x T4, torch 2.10 + cu128, PyG from pip, Yosys 0.69 from the
OSS CAD Suite 2026-10-11), several runs at a time through background job lanes; results
were force-pushed to a throwaway branch every 10 minutes and copied into the repository.

## 18. Files

| path | what it is |
|---|---|
| `src/ppo_atpg.py` | Bernoulli whole-vector policy (log-prob, entropy, KL, sampling), `ExactReward`, critic, `PPOPolicy`, advantage, PPO-clip loss, collapse rule, validation-only selection |
| `scripts/stage5_ppo.py` | the trainer: strict F loading, rollouts, PPO updates, validation curve, checkpoints, selection |
| `scripts/stage5_eval.py` | one evaluation protocol for every system (deterministic via Stage 4.5's evaluator, M sampled vectors, random, PODEM, aborted side set) |
| `scripts/stage5_sl_control.py` | the compute-matched supervised continuation of F |
| `scripts/stage5_compare.py` | main table and paired comparisons (McNemar, paired bootstrap, paired t / Wilcoxon) |
| `scripts/stage5_failures.py` | exact near-miss analysis (flip distance 1 / 2 / >= 3, F -> PPO transitions) |
| `scripts/stage5_latency.py`, `stage5_report.py` | idle-device cost; training-side tables |
| `results/stage5/*.json`, `*.md` | every run, evaluation, failure analysis and generated table |
| `results/stage5/ckpt/` | the selected PPO / control checkpoints (bestdet, bestsample), with critic |
| `tests/test_ppo_atpg.py`, `tests/test_stage45_followups.py` | Stage 5 tests |

Model F's checkpoints in `results/stage45/ckpt/` are untouched (md5 in section 1).
Stage 5 stops here: no adversarial fault agent, no later stage.
