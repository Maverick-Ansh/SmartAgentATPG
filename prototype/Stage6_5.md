# Stage 6.5: Strengthen and validate the CA baseline

```
(circuit, fault) -> topological encoder -> PI head -> one vector        CA, unchanged (Stage 6)
A  train CA 10,000 steps instead of 5,000                                 same data, loss, selection
B  rebuild every netlist with two other Yosys flows (aig, gates)         same faults? only where provable
C  every single-PI flip of every failing vector, by exact simulation      which failures are 1 bit away
D  CA + bounded single-flip search, counted in simulator calls            search, reported apart from CA
E  CA's own Bernoulli output: 1 / best-of-8 / best-of-32 samples          vs the same number of random vectors
judged by simulate.detects (exact, two-valued, single fault) on the fixed Stage 6 sets   ALWAYS
```

Stage 6 made CA the neural baseline. CA is the topological encoder with the independent
per-input head, trained on the six ISCAS training circuits plus 26 generated circuits. It
detects 37.9% of the sampled faults of the five held-out circuits, against 27.2% for
model F. This stage asks whether that number is solid and where it can go. Does CA
improve with more training? Does it survive a change of synthesis flow? How close are its
failures to success? Does cheap search or sampling on top of it beat the same number of
random vectors? No adversarial agent was built and no PPO was run. Every model number
below is the network's own deterministic vector unless a column says search or sampling.

Every generated table is in `results/stage6_5/tables.md`, written by
`scripts/stage65_report.py`, which reads only result files. This document quotes it.

## 0. The answers

Three seeds everywhere. "Points" are percentage points of exact detection. "Held-out"
means the 2,459 sampled faults of c2670, c3540, c5315, c7552 and c6288 pooled. "Familiar"
means the 984 unseen faults of the six ISCAS training circuits. "Hard" means faults that
one uniform random vector detects with probability below 1% (247 held-out faults, 115
familiar). Paired tests are per fault: a 95% bootstrap interval of the seed-averaged
difference, and an exact McNemar test over seed-matched pairs. In "b/c", b counts faults
only the first system detects and c faults only the second detects.

1. **Does longer CA training help?** Yes, by a small and real amount, but not in the way
   validation suggests. CA trained 10,000 steps and chosen by the fixed validation rule
   reaches **41.4% held-out against 37.9% (+3.5, CI +2.2 to +4.7, p = 7e-9)** and **67.8%
   familiar against 62.8% (+5.0, CI +3.3 to +6.7)**. Validation chose 10,000 steps for all
   three seeds. But held-out detection does not grow with training. The snapshot at 2,500
   steps of the same runs scores **43.3%** held-out, the best of any point, while familiar
   detection there is only 55.3%. From 2,500 to 10,000 steps familiar detection rises 12.5
   points and held-out falls 1.9. Neither validation signal the protocol owns tracks
   transfer: the familiar validation set moves with familiar detection, and the generated
   validation circuits sit at 77 to 79% for every checkpoint. Held-out hard faults do not
   improve (7.0% at 5,000 steps, 4.7% at 10,000). Training takes twice as long.
2. **Is CA robust to synthesis-flow changes?** To the AND-inverter flow, yes. To the
   multi-gate flow, no. On the same logical faults (primary-input stems and primary-output
   lines of the held-out circuits, the only faults with a provable correspondence),
   techmap-trained CA detects **71.0% on techmap netlists and 72.1% on aig netlists**
   (+1.1, CI 0.0 to +2.3). On gates netlists it detects **57.7% (-13.2, CI -14.7 to
   -11.8)**, while F loses only 2.4 points, so CA's lead over F shrinks from +12.9 to +2.1.
   On each flow's own sampled faults the picture is the same: CA leads F by 8.1 points on
   aig netlists and is level with it on gates netlists (25.4 against 25.9). The likeliest
   reason is the gate vocabulary: 54% of the gates in the held-out gates netlists are NAND
   or NOR cells, and no training netlist contains either, because the techmap flow writes
   NAND as AND plus NOT and NOR as OR plus NOT. Trained inside the aig flow, CA again
   leads F by **14.2 points** (45.1 against 31.0 on aig's held-out faults). One more thing breaks under re-synthesis:
   familiar-circuit detection drops from 62.8% to 29.5% on aig netlists and 33.6% on gates
   netlists, while held-out detection does not drop on aig netlists. CA's familiar score
   rests on the exact netlists it was trained on.
3. **How many failures are genuinely one bit away from detection?** For CA, **57.8% of
   held-out failures** (2,645 of 4,578, three seeds pooled) become detected by flipping
   one primary input. Every flip was checked by exact simulation, and 24.9% of failures
   have exactly one such flip. On familiar circuits the share is 80.4%. It ranges from
   34.0% on c7552 to 92.3% on c6288. For F it is 42.2%, for CA at 10,000 steps 55.0%.
   These are real detections, but on held-out circuits they are not special: the
   neighbours of CA's vector hold no more detecting vectors than random vectors do (answer
   4).
4. **Can bounded refinement exploit these near misses cost-effectively?** Only on faults
   random vectors find hard. The budget B* = 32 flips was fixed on validation by a rule
   written before any test number was read. On held-out faults, CA plus up to 32 flips
   reaches **68.7%** at 14.3 simulator calls per fault. Spending the same budget on random
   vectors after CA's vector reaches **84.1% at 9.5 calls (refinement 15.3 points worse,
   CI -16.7 to -14.0)**. On familiar faults the two tie (92.6 against 91.5%, +1.1, CI -0.6
   to +2.7), with refinement needing fewer calls (4.7 against 5.9). Refinement wins on hard
   faults: familiar hard 89.6% against 67.2% for random vectors. On held-out hard faults
   it is slightly ahead (18.9 against 15.8%, 247 faults, not tested). Flipping inputs in the fault's cone first beats flipping the least
   confident inputs first, which beats a random flip order, at every budget.
5. **Does stochastic sampling improve CA under a fair budget?** Not on held-out faults
   overall. One sample from CA's Bernoulli outputs detects 37.6% against 37.9% for the
   deterministic vector. The best of 32 samples detects **80.3% against 81.4% for 32 random
   vectors** (-1.1, CI -2.4 to +0.2), at slightly fewer calls (9.8 against 11.1). Sampling
   beats random vectors where random vectors are weak: **held-out hard faults 21.1% against
   8.9% (+12.1, CI +7.7 to +16.5, p = 7e-12)** and familiar faults 98.1% against 80.8%. CA
   at 10,000 steps is a sharper distribution and samples worse (-4.7 against random on
   held-out).
6. **Which version should remain the primary neural baseline?** **CA trained 10,000 steps
   and chosen by validation** (three seeds, `build/stage65/techmap/ckpt/..._10000_s*`,
   copied to `results/stage6_5/ckpt/`). It is better on the primary metric (+3.5 held-out,
   CI +2.2 to +4.7), on familiar faults (+5.0) and on aig netlists (+2.1 on aig's own
   faults, +1.1 on mapped faults). It is no better on gates netlists (-0.2), no better on
   hard faults, and a worse sampler. Stage 6's 5,000-step CA stays the reference that every
   Stage 6 number was measured against.
7. **Is there enough evidence to justify PPO fine-tuning of CA or an adversarial agent?**
   Not for PPO. For an adversary, the evidence points that way but does not yet justify
   building one before two cheaper steps (section 9). Against PPO: the validation signal
   does not track transfer, so an RL run would have no trustworthy selection signal. CA's
   own samples find held-out detections no faster than random vectors, so exploration from
   the policy starts no better than random search. Stage 5's PPO did not move held-out
   detection. What the evidence does point at is the training distribution: transfer fails
   where the netlists differ from training (re-synthesized familiar circuits, unseen gate
   types), and the generated validation circuits are saturated at 79%. An agent that
   proposes harder and more varied circuits attacks that directly. It should wait for a
   validation set that tracks transfer, without which its gains could not be selected
   either.

## 1. Baselines reproduced

`scripts/stage65_repro.py` reloads all nine Stage 6 checkpoints (F, C and CA, three seeds
each) and re-scores them on Stage 6's fixed sets. Every per-fault detection bit matches
Stage 6's failure files and run files: 0 mismatches for all nine models, on both Kaggle
boxes. The recomputed means equal the reported ones to the printed digit (F 27.2 / 60.9,
C 30.3 / 68.8, CA 37.9 / 62.8, CA held-out hard 7.0).

| model | checkpoint md5 | best step | held-out | familiar | held-out hard |
|---|---|---|---|---|---|
| CA s0 | f58de773b26fb8f54191fe96672991d1 | 5000 | 36.9 | 61.3 | 6.9 |
| CA s1 | b2494250528f9f3c74f7855e1da959cb | 3750 | 40.1 | 64.0 | 4.5 |
| CA s2 | 3d5d9f3b6566fe48c7e787a05ebde187 | 4750 | 36.8 | 63.1 | 9.7 |

F and C hashes are in `results/stage6_5/repro.json`. Versions: Yosys 0.69+274 (OSS CAD
Suite 2026-10-10, the build Stage 6 used), torch 2.10.0+cu128, PyG 2.8.1, Python 3.12.13,
Tesla T4. Isolation holds: no test key or wire site appears in training or validation,
and no held-out or generated validation circuit is among the 32 training circuits.

Scoring on the GPU is not bit-identical from load to load. `scripts/stage65_determinism.py`
scored three checkpoints five times on the GPU and twice on the CPU over every Stage 6 set
and validation (about 6,300 faults each). For CA seed 0, two of the four repeat GPU
scorings changed one output bit of one fault, and that fault's detection with it. CA seed
1 and F seed 0 never changed a detection. Probabilities differed by at most 8e-6 between
GPU loads and by at most 4e-5 between GPU and CPU. Summing on a GPU uses atomic adds whose
order is not fixed, so a probability within rounding of 0.5 can land on either side. The
effect is at most one fault in 6,300 (0.02 points). It fits the one repeat difference the
first box's reproduction saw (CA seed 0, c7552).

The work ran on two Kaggle boxes. The first died after about five hours with three
trainers three quarters done. Everything it had finished was kept
(`results/stage6_5/logs_run1/`). The second box rebuilt every dataset with the same
commands, and the rebuild is identical: the reproduction gives 0 mismatches again, the
10,000-step checkpoints re-score to the same detection on every set, and the aig flow's
build and fault-map files match field for field except timings. The aig CA seed 0
trained on the first box is therefore reused. One second-box trainer (F in aig, seed 1)
trained to the end and saved its checkpoint, then ran out of GPU memory in the latency
probe, with three jobs sharing one T4. Its run file was rebuilt from the saved checkpoint
(`stage45_train.py --eval-only`), and the rebuilt evaluation equals the one the dead run
printed, digit for digit.

## 2. Experiment A: CA trained longer

The 10,000-step runs use CA's recipe unchanged except the step count, so the cosine
schedule spans 10,000 steps. Snapshots at 2,500, 5,000 and 7,500 steps keep both the
best-on-validation weights so far (what stopping there would ship) and the raw weights.
`scripts/stage65_curve.py` scores every snapshot with one evaluator.

| set (%) | 5k (Stage 6) | 10k@2500 | 10k@5000 | 10k@7500 | 10k@10000 |
|---|---|---|---|---|---|
| held-out | 37.9 ± 1.9 | **43.3 ± 1.1** | 41.4 ± 3.4 | 41.4 ± 2.6 | 41.4 ± 2.9 |
| c2670 | 40.1 | 49.8 | 44.4 | 43.9 | 44.1 |
| c3540 | 27.5 | 31.6 | 35.3 | 32.8 | 33.1 |
| c5315 | 45.6 | 52.7 | 49.7 | 52.1 | 51.6 |
| c7552 | 26.6 | 30.9 | 29.7 | 29.2 | 29.8 |
| c6288 | 49.4 | 51.2 | 47.4 | 48.3 | 48.0 |
| held-out hard | 7.0 ± 2.6 | 5.4 ± 1.6 | 4.7 ± 1.3 | 5.3 ± 3.2 | 4.7 ± 3.6 |
| familiar | 62.8 ± 1.4 | 55.3 ± 2.3 | 64.2 ± 3.5 | 67.0 ± 1.7 | **67.8 ± 2.5** |
| validation (973 faults) | 63.4 ± 3.8 | 55.3 ± 2.1 | 63.7 ± 3.1 | 67.1 ± 0.8 | 67.9 ± 1.5 |
| generated validation circuits | 78.3 ± 0.5 | 77.4 ± 0.6 | 79.0 ± 0.3 | 79.1 ± 0.4 | 79.4 ± 0.4 |
| familiar cube match | 36.5 | 31.0 | 37.5 | 39.3 | 42.1 |
| held-out care-bit accuracy | 61.9 | 64.4 | 64.7 | 65.3 | 65.3 |

The macro average over the five held-out circuits is 37.8% at 5,000 steps and 41.3% at
10,000, within 0.1 point of the pooled number. Per seed, the shipped 10,000-step model
scores 39.0, 40.7 and 44.6% held-out, against 42.0, 43.8 and 44.2% at 2,500 steps. The
2,500-step point is the best or within 0.4 points in every seed, and the protocol cannot
see it: validation detection there is 8 to 13 points below the final value in each seed.
Choosing it by its held-out score would be selecting on the test set, so the shipped
model stays the validation-selected one.

What the extra steps buy is better imitation of PODEM on circuits CA has seen. Cube match
on familiar faults rises from 36.5 to 42.1% and care-bit accuracy from 93.0 to 94.1%. On
held-out circuits care-bit accuracy rises only from 61.9 to 65.3%. The validation loss
rises from 0.53 at 2,500 steps to 0.79 at 10,000 while validation detection rises, so the
network grows more confident on the bits it gets wrong. Gradient norms average about 1.0,
with rare spikes that clipping cuts to 1.0 (the largest, 129, in the 250 steps before step
3,250 of seed 2). The share of clipped steps falls from 50% early in training to 22% at
the end.

Every 10,000-step snapshot beats the 5,000-step run on held-out, including the snapshot at
step 5,000, which has seen exactly as many examples. At that step the two runs differ only
in the learning-rate schedule: the 5,000-step run has annealed to zero, the 10,000-step run
is at half its peak rate. This suggests the held-out gain comes from the schedule more
than from extra passes over the data. It is an observation over three seeds, not a tested
claim.

## 3. Experiment C: one-bit near misses

For every fault CA's deterministic vector misses, `scripts/stage65_eval.py` flips each
primary input in turn (PI order fixed by `podem.pi_order`) and simulates the fault
exactly. A "fix" is a flip that makes the vector detect the fault.

| set | failures | at least 1 fix | exactly 1 | 2 or 3 | 4 or more | never activated |
|---|---|---|---|---|---|---|
| familiar | 1,098 | 80.4 | 10.5 | 14.9 | 55.0 | 37.8 |
| c2670 | 880 | 54.4 | 26.5 | 19.4 | 8.5 | 28.9 |
| c3540 | 1,044 | 52.5 | 24.1 | 17.7 | 10.6 | 33.7 |
| c5315 | 812 | 67.6 | 26.8 | 28.3 | 12.4 | 48.4 |
| c7552 | 1,084 | 34.0 | 12.4 | 10.1 | 11.5 | 39.9 |
| c6288 | 758 | 92.3 | 39.8 | 34.2 | 18.3 | 69.4 |
| held-out | 4,578 | **57.8** | 24.9 | 20.9 | 12.0 | 42.8 |

The counts match Stage 6's `one_flip` counts exactly (18 of 18 set and seed pairs).

Where the fixes are: 58.9% of detecting flips change an input in the fan-in cone of the
fault site, an input that can change whether the fault is activated. 74.3% change an input
PODEM's test cares about. The median fix is 6 gates from the site. The network's
confidence does not point at the fix. The median detecting flip is on an input the network
is fairly sure of (|p - 0.5| = 0.34), and the best fix is among the 4 least confident
inputs for only 20% of near misses. Activation does not separate the groups either: a
failure that never activates the fault is about as likely to have a one-flip fix (59.2%)
as one that does (56.7%). The 42% of held-out failures with no single fix get 12.6 of
PODEM's care bits wrong on average, against 7.7 for near misses.

## 4. Experiment D: bounded single-flip refinement

`src/refine.py` takes CA's vector and simulates it. If it misses, it tries up to B single
flips in a fixed order and stops at the first that detects. Each simulation is one
simulator call, so a fault costs between 1 and 1 + B calls. There are three orders:
"relevant" (inputs in the fan-in cones of the fault site and of the gates it feeds, then
the rest), "confidence" (least confident input first) and "random". The refined vector is
a search result and is always reported apart from CA's own vector.

B* was chosen on the selection pool (the 973 validation faults plus the six generated
validation circuits), never on a test set. The rule, fixed in `stage65_report.py` before
any test number was read, takes the smallest B whose pooled detection is within 0.5 points
of trying every input. For CA that is B* = 32 (95.8%, the same as every input).

Held-out detection, mean calls per fault in brackets:

| B | CA only | CA + flips, relevant | CA + flips, random order | CA + B random vectors | 1 + B random vectors | best of 1 + B samples |
|---|---|---|---|---|---|---|
| 1 | 37.9 | 40.6 (1.6) | 39.5 (1.6) | 47.4 (1.6) | 33.5 (1.8) | 48.0 (1.6) |
| 4 | 37.9 | 47.2 (3.3) | 42.9 (3.4) | 62.2 (3.0) | 53.0 (3.6) | 62.6 (3.0) |
| 8 | 37.9 | 53.1 (5.3) | 46.3 (5.6) | 70.4 (4.4) | 64.1 (5.2) | 69.6 (4.4) |
| 16 | 37.9 | 60.5 (8.8) | 51.8 (9.7) | 77.1 (6.5) | 73.0 (7.7) | 75.8 (6.5) |
| 32 | 37.9 | **68.7 (14.3)** | 59.5 (16.8) | **84.1 (9.5)** | 81.9 (11.3) | |
| all | 37.9 | 73.8 (32.0) | 73.8 (60.1) | | | |

Familiar detection:

| B | CA only | CA + flips, relevant | CA + flips, random order | CA + B random vectors | 1 + B random vectors | best of 1 + B samples |
|---|---|---|---|---|---|---|
| 1 | 62.8 | 75.0 (1.4) | 69.9 (1.4) | 67.9 (1.4) | 31.5 (1.8) | 70.4 (1.4) |
| 4 | 62.8 | 83.8 (2.0) | 78.2 (2.2) | 76.4 (2.2) | 49.8 (3.6) | 83.9 (2.1) |
| 8 | 62.8 | 87.2 (2.6) | 82.7 (3.0) | 82.4 (3.1) | 62.4 (5.4) | 90.8 (2.7) |
| 32 | 62.8 | **92.6 (4.7)** | 91.9 (5.8) | 91.5 (5.9) | 81.0 (11.6) | |

At B* = 32, refined against the same budget of random vectors spent after CA's vector:

| set | CA only | CA + refine | calls | refine - CA only | CA + random vectors | refine - random vectors | hard: CA only | hard: refine | hard: random vectors |
|---|---|---|---|---|---|---|---|---|---|
| c2670 | 40.1 | 62.2 | 15.7 | +22.1 | 79.3 | -17.0 | 9.0 | 16.1 | 11.4 |
| c3540 | 27.5 | 64.1 | 16.4 | +36.6 | 75.6 | -11.5 | 6.3 | 26.6 | 24.2 |
| c5315 | 45.6 | 76.0 | 11.8 | +30.4 | 87.5 | -11.4 | 14.5 | 31.9 | 26.1 |
| c7552 | 26.6 | 44.6 | 20.7 | +18.0 | 77.7 | -33.1 | 1.8 | 6.1 | 5.5 |
| c6288 | 49.4 | 96.1 | 7.1 | +46.8 | 99.7 | -3.6 | | | |
| held-out | 37.9 | 68.7 | 14.3 | +30.8 [+29.5, +32.1] | 84.1 | **-15.3 [-16.7, -14.0]** | 7.0 | 18.9 | 15.8 |
| familiar | 62.8 | 92.6 | 4.7 | +29.8 [+27.6, +32.0] | 91.5 | +1.1 [-0.6, +2.7] | 63.5 | **89.6** | 67.2 |

The pattern is the same for F and for the 10,000-step CA (tables.md). Refinement against
random vectors at B* is -32.1 points for F and -16.4 for CA at 10,000 steps on held-out
faults, and +1.2 and +0.8 (both not significant) on familiar faults. The reason is
visible in the first rows. One random vector detects 18.7% of familiar faults but 20.4% of
held-out faults, and CA's vector is usually close to a test on familiar circuits but not
on held-out ones. Near misses only pay where random vectors are weak.

Refinement itself is cheap: 13 to 36 ms per failing fault at B = 32 on one CPU core with
bit-parallel exact simulation, excluding the network's forward pass.

## 5. Experiment E: sampled vectors

CA's head outputs an independent probability p_i for every primary input, and Stage 5
already samples from it with one Bernoulli(p_i) draw per input. That is a real
distribution, so it is used as is. Its mean entropy on held-out faults is 0.36 nats per
input, against a maximum of 0.69, and 40% of inputs have p between 0.2 and 0.8. Samples
come from a fixed seed per fault (`EVAL_SEED = 777`) and random vectors from a fixed
stream per fault, so every number is reproducible.

| set | deterministic | 1 sample | best of 8 | random 8 | best of 32 | random 32 | best 32 - random 32 (paired) |
|---|---|---|---|---|---|---|---|
| c2670 | 40.1 | 41.1 | 64.7 | 58.2 | 73.7 | 75.9 | -2.2 [-4.9, +0.6] |
| c3540 | 27.5 | 27.2 | 59.9 | 49.4 | 73.0 | 72.3 | +0.7 [-2.7, +4.2] |
| c5315 | 45.6 | 42.4 | 73.7 | 55.6 | 85.7 | 81.9 | +3.8 [+0.5, +7.2] |
| c7552 | 26.6 | 28.7 | 54.6 | 56.5 | 71.1 | 76.6 | -5.5 [-8.6, -2.3] |
| c6288 | 49.4 | 48.0 | 88.6 | 89.8 | 97.3 | 99.6 | -2.3 [-3.3, -1.3] |
| held-out | 37.9 | 37.6 | 68.4 | 62.0 | 80.3 | 81.4 | -1.1 [-2.4, +0.2] |
| held-out hard | 7.0 | 2.2 | 11.2 | 1.6 | 21.1 | 8.9 | **+12.1 [+7.7, +16.5]** |
| familiar | 62.8 | 58.9 | 89.5 | 59.8 | 98.1 | 80.8 | **+17.3 [+14.9, +19.6]** |

Best of 8 beats 8 random vectors on held-out faults (68.4 against 62.0), but the advantage
is gone by 32. Sampling helps where random vectors are weak, on hard faults and on the
circuits CA was trained on. F samples far worse than random on held-out faults (-22.4), and
CA at 10,000 steps worse than CA at 5,000 (-4.7). A more confident network has lower
entropy (0.27 nats for CA at 10,000 steps, 0.24 for F), so its samples cover fewer
distinct vectors.

## 6. Experiment B: synthesis-flow robustness

Two flows were added on top of Stage 4's techmap flow, with the same Yosys build
(`src/yosys_parser.py`):

* **aig**: `abc -g AND`, every gate an AND or a NOT.
* **gates**: `abc -g AND,OR,NAND,NOR,XOR,XNOR`, a small multi-gate cell library.

`scripts/stage65_flow_build.py` rebuilds all 43 circuits (the 11 ISCAS circuits and 32
generated ones) in each flow. Each netlist was checked against its `.bench` file on 4,096
random patterns and every output agreed in every circuit. PODEM then labels each flow's
own faults with Stage 4's sampling rule. The flows change the netlists a lot. c499 has
273 techmap nodes, 1,063 in aig and 256 in gates. c6288 goes from depth 240 to 175 in aig
and 74 in gates.

**Which faults can be compared.** A fault is a stuck-at on a wire of one netlist. After
re-synthesis most internal wires no longer exist, or exist with a different function.
`scripts/stage65_flow_internal.py` accounts for every techmap gate of the five held-out
circuits. In aig, 60 to 68% of the gate names are gone, and of the names kept only 22 to
103 per circuit still compute the same function. So internal faults are not assumed to
correspond. `scripts/stage65_flow_map.py` maps only primary-input stems and primary-output
lines, whose correspondence follows from the two netlists being equivalent. That gives
2,093 logical faults (2,091 for gates) of the five held-out circuits that PODEM detects in
both netlists. Their detection signatures agree in both netlists on 2,048 random vectors
(0 mismatches). These "mapped" faults are easier than the sampled ones (58 to 75%
detection against 27 to 41%), but they are the same faults on both sides, so they are the
only fair cross-flow comparison.

Same logical faults (mapped), detection %:

| model (trained on) | on techmap | on aig | on gates |
|---|---|---|---|
| F (techmap) | 58.0 ± 2.4 | 63.8 ± 3.0 | 55.6 ± 0.2 |
| CA (techmap) | 71.0 ± 4.4 | 72.1 ± 2.3 | **57.7 ± 2.4** |
| CA 10k (techmap) | 75.1 ± 0.9 | 73.2 ± 2.4 | 56.2 ± 2.0 |
| F (aig) | 54.8 ± 3.5 | 62.8 ± 3.5 | 54.5 ± 2.5 |
| CA (aig) | 67.5 ± 1.0 | 75.1 ± 1.4 | 63.4 ± 0.4 |

| paired difference (mapped faults) | points [95% CI], b/c, p |
|---|---|
| CA tm on aig - CA tm on tm | +1.1 [-0.0, +2.3], 728/658, p 0.06 |
| CA tm on gates - CA tm on tm | **-13.2 [-14.7, -11.8]**, 413/1244, p 1e-96 |
| F tm on gates - F tm on tm | -2.4 [-3.6, -1.2], 568/719, p 3e-05 |
| CA10k tm on gates - CA10k tm on tm | -19.0 [-20.7, -17.3], 373/1566, p 3e-173 |
| CA tm - F tm, on techmap / aig / gates | +12.9 / +8.2 / +2.1 |
| CA aig on aig - CA tm on tm | +4.1 [+2.9, +5.4], 832/572, p 4e-12 |
| CA aig on tm - CA tm on tm | -3.5 [-4.8, -2.2], 522/741, p 8e-10 |

Each flow's own sampled faults (different faults in each column, so compare models within
a row):

| trained on | evaluated on | held-out F | held-out CA | CA - F | familiar F | familiar CA |
|---|---|---|---|---|---|---|
| techmap | techmap | 27.2 | 37.9 | +10.8 [+9.3, +12.3] | 60.9 | 62.8 |
| techmap | aig | 29.8 | 37.9 | +8.1 [+6.8, +9.4] | 26.0 | 29.5 |
| techmap | gates | 25.9 | 25.4 | -0.4 [-1.8, +0.9] | 29.8 | 33.6 |
| aig | aig | 31.0 | 45.1 | **+14.2 [+12.7, +15.6]** | 45.3 | 45.9 |
| aig | techmap | 25.0 | 33.0 | +8.0 [+6.6, +9.3] | 31.9 | 39.5 |
| aig | gates | 26.6 | 31.9 | +5.3 [+4.1, +6.6] | 32.8 | 28.2 |

Three findings.

* **CA survives the AND-inverter flow.** On the same logical faults its detection does
  not change (71.0 to 72.1%), and on aig's own faults its held-out detection equals the
  techmap number (37.9%). Trained and selected inside the aig flow, CA leads F by 14.2
  points on held-out faults, more than in techmap.
* **CA does not survive the gates flow.** On the same faults it loses 13.2 points, the
  10,000-step model 19.0, and F only 2.4. CA's lead over F falls to +2.1 on mapped faults
  and to zero on gates' own faults. The likeliest reason is the gate vocabulary. In the
  held-out gates netlists 54% of the gates are NAND or NOR cells (from 41% in c7552 to 65%
  in c6288), and no training netlist contains either: the techmap flow writes NAND as AND
  plus NOT and NOR as OR plus NOT (c6288, all NOR in its `.bench` file, becomes 2,081 OR
  and 2,095 NOT gates). The one-hot type features for NAND and NOR were therefore never
  active in training. This explanation fits the numbers but was not isolated by an
  experiment. A CA trained in aig, which
  has seen far more varied structure, keeps more on gates netlists (63.4% on mapped
  faults, +5.3 over F on gates' own faults).
* **Familiar-circuit scores do not transfer across flows.** Techmap-trained CA detects
  62.8% of familiar faults on techmap netlists and about 30% on aig and gates netlists of
  the same circuits. Its held-out score does not drop on aig netlists at all. The familiar
  score therefore measures, in large part, the exact netlists CA was trained on. This is
  the same signal that fails to track transfer in Experiment A.

## 7. Cost

| | F | CA (5k) | CA (10k) |
|---|---|---|---|
| parameters (head) | 14,449 (4,225) | 22,673 (4,225) | 22,673 (4,225) |
| training, techmap (box of its stage) | 45 to 54 min (Stage 4.5) | 110 to 118 min (Stage 6) | 204 to 208 min |
| training in aig (this stage's box) | 101 to 102 min | 114 to 142 min | |
| one fault, ms (c2670 / c5315 / c6288) | 44.7 / 46.4 / 45.9 | 43.4 / 98.6 / 368.1 | 44.9 / 100.4 / 362.0 |
| batched, ms per fault (same) | 2.6 / 5.2 / 8.4 | 1.7 / 4.7 / 18.1 | 1.5 / 4.6 / 18.3 |
| simulator calls per held-out fault | 1 | 1 | 1 |

Latency is on an idle T4 (`results/stage6_5/latency.json`). The topological encoder sweeps
the netlist level by level, so its single-fault latency grows with depth: c6288, 240
levels deep, takes 368 ms. Batching hides most of it. Search adds simulator calls, not
network calls. Per held-out fault: refinement at B* = 32 costs 14.3 calls and 13 to 36 ms
of CPU time on failing faults, best of 32 samples costs 9.8 calls, and 32 random vectors
after CA's vector cost 9.5 calls.

## 8. Tests and the two Yosys depth tests

The full suite on the box: **1,039 passed, 2 failed** (25 minutes, Yosys 0.69+274, commit
0184af8). Two later edits came after that run: the report's table layout, and
`stage45_train.py --eval-only` with an out-of-memory guard around the shared-GPU latency
probe (the default training path is unchanged). Both ran on the box afterwards, the first
by producing `tables.md` and the second by reproducing a run's evaluation exactly
(section 1). The two failures are the known ones, `test_depth_matches_the_iscas85_sweep[c432-nand-41]` and
`[c432-gates-27]`. `scripts/stage65_yosys_versions.py` ran the depth probe and the four
depth tests under six Yosys builds:

| Yosys | c432 techmap depth | c432 nand depth | c432 gates depth | depth tests |
|---|---|---|---|---|
| 0.68+120 (2026-08-22) | 51 | 41 | 27 | 4 of 4 pass |
| 0.69+260 (2026-10-08) | 51 | 45 | 28 | nand and gates fail |
| 0.69+272 (2026-10-09) | 51 | 45 | 28 | nand and gates fail |
| 0.69+274 (2026-10-10) | 51 | 45 | 28 | nand and gates fail |
| 0.69+276 (2026-10-12) | 51 | 45 | 28 | nand and gates fail |
| 0.69+286 (2026-10-13) | 51 | 45 | 28 | nand and gates fail |

The expected values (41 and 27) come from the Stage 3 sweep, made with a 0.68 build, and
they still hold there. Every 0.69 build tested maps c432 to a deeper NAND netlist and a
deeper gates netlist. The techmap flow every model uses is unaffected (51 in all builds).
The expected values were not changed. Note that the gates flow of Experiment B was built
with 0.69+274, so its netlists are the deeper 0.69 ones.

New tests (`tests/test_stage65.py`, 30 tests, all pass) cover longer-training checkpoint
loading and snapshots, deterministic checkpoint re-scoring, flow configuration and the
equivalence check, fault-mapping correctness, single-flip candidates and PI order, exact
detection as the reward, the simulator-call budget, CA-only and refined accounting kept
apart, sampled-vector reproducibility, and held-out isolation.

## 9. Limits and what to do next

* **No validation signal tracks transfer.** Experiment A's best held-out checkpoint is
  invisible to both validation sets. This is the most important limit of the protocol. It
  caps what any longer or different training can be shown to gain, and any RL run would
  inherit it.
* **The refinement budget came from circuits where refinement is easy.** The selection
  pool is familiar and generated circuits, where single flips saturate by B = 32. The rule
  could not know that refinement loses to random vectors on held-out circuits. It was
  fixed in advance and is not changed after the fact.
* **Cross-flow comparisons of the same faults cover only primary-input stems and
  primary-output lines.** These are easier than internal faults. Internal faults have no
  provable correspondence and are compared only through each flow's own sampled faults.
* **The hard-fault set is small** (247 held-out faults over three seeds), so its intervals
  are wide.
* **The near-miss count says how many failures a single flip fixes. It does not say
  whether CA's vector is closer to a test than a random failing vector would be.**
  Experiment D answers the cost question with the random-vector baseline instead.
* **Two flows and one Yosys build.** The gates result may depend on the cell library, and
  0.69 builds produce deeper NAND and gates netlists than 0.68 builds.
* **Training times are from a shared box** (four to six jobs on two T4s) and are
  comparable only within this stage.

The most informative next step is not PPO and not yet an adversary. It is a validation
set that tracks transfer, for example held-out-like generated circuits that are larger
than any training circuit, or the training circuits rebuilt in another flow, checked
against the 24 learning-curve checkpoints already scored here. The second step is
training on netlists from several flows and cell libraries, since the gates flow shows a
structural gap that more steps on techmap netlists do not close. An adversarial circuit
generator is the natural third step once a selection signal exists that could tell
whether it helps.

## Protocol

Everything Stage 6 fixed stays fixed: the data split (Stage 4's split by wire site, seed
0), the five held-out circuits and their sampled faults, the 26 generated training
circuits and 6 generated validation circuits, F's loss (care-bit BCE plus 0.1 times the
soft detection surrogate), Adam at 2e-3 with 100 warm-up steps and a cosine schedule,
batch 64, gradient clip 1.0, evaluation every 250 steps on the fixed 300-fault validation
sample, and the best validation detection kept. The metric is exact detection by
`simulate.detects`. Paired tests are per fault: a 95% bootstrap interval (10,000
resamples) of the seed-averaged difference and an exact McNemar test pooled over
seed-matched pairs.

Selection never reads a test set.

* Training budget (A): per seed, the checkpoint with the higher detection on the full
  validation set (973 faults of the six ISCAS training circuits). Ties go to 5,000.
* Refinement budget (D): fixed on the selection pool (validation plus the six generated
  validation circuits) by a rule written into `scripts/stage65_report.py` before any test
  number was read. It takes the smallest B whose pooled selection detection is within 0.5
  points of exhaustive refinement.
* Nothing in C or E is selected at all.
* Experiment B's flow models (F and CA trained in aig) are selected on the aig flow's own
  validation faults, the same rule as their techmap counterparts.

## Reproduce

```
# on a box with the OSS CAD Suite 2026-10-10 (Yosys 0.69+274) on PATH, from prototype/
python scripts/stage4_build.py --jobs 3 --circuits c17 c432 c499 c880 c1908 c2670 c3540 c5315 c7552 c6288
python scripts/stage4_build.py --jobs 1 --circuits c1355 --limit 200
python scripts/stage6_build.py --jobs 4 --faults 400 --limit 200
python scripts/stage65_repro.py                                    # section 1
F="--head independent --loss care --surrogate 0.1 --surrogate-sim cpu --surrogate-one-circuit"
python scripts/stage65_train.py --encoder topo --data syn -- $F --steps 10000 --snapshots 2500,5000,7500 --seed S
python scripts/stage65_curve.py --seed S                           # A
python scripts/stage65_flow_build.py --flow aig --jobs 2           # B data (also --flow gates)
python scripts/stage65_flow_map.py --flow aig --jobs 2             # B mapped faults
python scripts/stage65_flow_internal.py --flow aig                 # B internal-net accounting
python scripts/stage65_train.py --flow aig --encoder topo --data syn  -- $F --steps 5000 --seed S   # CA in aig
python scripts/stage65_train.py --flow aig --encoder hgat --data orig -- $F --steps 5000 --seed S   # F in aig
python scripts/stage65_eval.py --random-only [--flow aig --mapped aig]
python scripts/stage65_eval.py --run CA_s0=... CA_s1=... CA_s2=...  # C, D, E
python scripts/stage65_eval.py --flow aig --mapped aig --no-search --tag _onaig --run ...       # cross-flow
python scripts/stage65_eval.py --flow techmap --mapped aig --sets mapped:c2670 ... --no-search --tag _maptm --run ...
python scripts/stage65_eval.py --flow techmap --mapped aig --no-search --tag _ontm --run ...
python scripts/stage65_determinism.py --run CA_s0=... --reps 5
python scripts/stage65_yosys_versions.py /path/to/*/oss-cad-suite/bin/yosys
python scripts/stage6_latency.py --run ... --out results/stage6_5/latency.json   # idle GPU
python scripts/stage65_report.py                                   # every table
```

## Files

* `results/stage6_5/tables.md`, `summary.json`: every table, generated.
* `results/stage6_5/ckpt/`: the 10,000-step CA (three seeds, with the 2,500 / 5,000 / 7,500
  snapshots) and F and CA trained in aig (three seeds each).
* `results/stage6_5/*.json`: run files, curves, search records (`search_*`), random-vector
  baselines (`random_*`), flow builds and maps (`flow_*`), reproduction (`repro.json`,
  `repro_run2.json`), determinism, Yosys sweep, latency.
* `results/stage6_5/logs/` (second box) and `logs_run1/` (first box): every job's output.
* `scripts/stage65_*.py`, `src/refine.py`, `tests/test_stage65.py`.
