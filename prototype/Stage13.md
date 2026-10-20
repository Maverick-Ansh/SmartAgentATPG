# Stage 13 — SmartPODEM: neural-guided classical PODEM

## 0. The answer

**Yes, on circuits the model was trained on; not shown on circuits it has never seen.**

The question was whether our existing neural test-vector model can make classical PODEM
find tests with less search or in less time without giving up correctness. The best
system, **Sb**, works like this. Plain PODEM runs first with 10 backtracks. Only the faults
it leaves open pay for one forward pass of the model. The model's vector and up to 32
single-bit flips of it are simulated exactly. Then PODEM runs with the model steering its
backtrace, using the rest of the same 200-backtrack budget. Results:

* **Coverage, development circuits** (c432, c1355, c1908, c6288, c7552, 8,366 faults, nothing
  excluded): PODEM 92.59% -> Sb **99.64%**. Fault by fault: 590 faults gained, **0 lost**
  (McNemar p = 5e-178). Its classical twin SC, which gets the same fast phase, the same 33
  simulations and SCOAP PODEM, reaches 97.50%.
* **Same or lower end-to-end time, inference included**: 195.9 s against PODEM's 213.1 s
  (0.92x). The median and P95 per fault are 15.9 / 79.8 ms against 15.6 / 111.4 ms. Only 688
  of the 8,366 faults ever ran the model.
* **Pre-registered confirmation** on five circuits nobody had looked at in this stage (c499,
  c880, c2670, c3540, c5315; 4,432 faults). All four hypotheses held: Sb vs PODEM +42 / -3
  (p = 9e-10), Sb vs SC +33 / -1 (p = 4e-9), time 1.05x PODEM (limit 1.10x), and the model's
  guidance beats the same mechanism driven by random numbers.
* **The faults that matter most.** 529 development faults that PODEM could not solve when the
  training data was built, even with up to 2,000 backtracks. So these were never training
  targets. PODEM at 200 solves 0% of them, SCOAP PODEM 56.9%, neural backtrace 94.7%.
  On the 615 faults PODEM aborts at 200, Sb at 200 backtracks (590 solved) beats every
  classical method given **2,000** (SC 542, SCOAP 534, PODEM 82).
* **Correctness**: 0 faults where one method said DETECTED and another PROVEN_UNTESTABLE,
  0 vectors that failed exact simulation, and 0 UNRESOLVED outcomes over every run of this
  stage. The unguided class reproduces the repository's PODEM bit for bit.

**The limit: circuits the model has never seen. There the neural part adds nothing.** A
second registered test (addendum A) used EVERY fault of all 23 unseen circuits: the five
held-out ISCAS-85 circuits and the 18 R8 full-scan cores, 178,024 faults. Sb still beats
PODEM (+537 / -53, p = 8e-102). But its classical twin SC beats Sb: Sb-only 131, SC-only 176
(p = 0.012, H5 not shown). SC is also faster (8,105 s against 8,678 s). It goes the same way in
both families (ISCAS 68 / 85, R8 63 / 91). On unseen c7552 the model's own vector detects only
24% of faults, against 90% on c432. Always-on guidance (M2b) even loses 26 faults that PODEM
solves in 1 to 4 backtracks. The selective design keeps those losses at 0, because those
faults never reach the model.

**Verdict: Outcome B (mixed).** Neural guidance inside PODEM is a real, large win on the hard
faults of circuits the model was trained on. Used selectively it costs nothing in runtime.
Always-on, it is 4 to 7x slower (inference is ~86 ms per fault on one CPU thread, against
PODEM's ~16 ms median) and it hurts on unseen circuits. On unseen circuits, the selective
design is significantly worse than the same pipeline with SCOAP instead of the model. The
bottleneck is the same as in Stages 6 to 12: transfer to new circuits. The practical form is
RSb (exploratory): random patterns, then 10 PODEM backtracks, then the model. On the model's
circuits it reaches 99.73% at 0.48x PODEM's time, against 97.70% for random + SCOAP.

### 0.1 How to reproduce

On a box with the repository, PyG 2.8.1 and Yosys (`box/setup.sh` / `box/stage13_queue.sh` show
the exact commands; Kaggle 2 x T4, 4 vCPU, everything on CPU):

```
python scripts/stage4_build.py --jobs 3 --circuits c17 c432 c499 c880 c1908 c6288 c7552 c2670 c3540 c5315
python scripts/stage4_build.py --jobs 1 --circuits c1355 --limit 200
python -m pytest -q tests/test_hybrid_podem.py                      # 50 tests
bash box/stage13_jobs.sh main                                        # 9 methods, dev circuits
bash box/stage13_jobs.sh dev3 --methods M0 M1 R R1 SC M2b M3b S Sb   # single-pass runtimes
JOBLIST="c880 0/2
c880 1/2
c499 0/1
c2670 0/1
c3540 0/1
c5315 0/1" bash box/stage13_jobs.sh conf --methods M0 M1 R1 SC M2 M2b M2t M2r M3 M3b S Sb
python scripts/stage13_report.py --tag dev3        # -> results/stage13/tables_dev3.md
python scripts/stage13_hypotheses.py               # -> results/stage13/hypotheses.md
```

One benchmark process per job, `torch.set_num_threads(1)`, 4 processes on the 4 vCPUs.
`box/stage13_queue*.sh` hold every other run of this stage verbatim (dev2, b2000, the second
checkpoint, tau, the unseen-circuit screen).

## 3. Results

Budget 200 backtracks unless stated. "Coverage" = DETECTED / all faults of the set (aborted and
untestable faults stay in the denominator). Untestable faults were proven only by exhaustive
search (5 in the dev set, 9 in the confirmation set, the same for every method). Runtimes are
compared only within one pass (one tag). Passes ran under different CPU load (the first pass
shared the CPU with the test suite for its first 11 minutes).

### 3.1 Development circuits, single pass (`dev3`; M2, M12, M2r, M3, M2t from `main` / `dev2`)

| method | what | detected | coverage % | aborted | vs M0 gained / lost | total s | median ms | P95 ms |
|---|---|---|---|---|---|---|---|---|
| M0 | PODEM | 7,746 | 92.59 | 615 | | 213.1 | 15.6 | 111.4 |
| M1 | SCOAP PODEM | 8,050 | 96.22 | 311 | 312 / 8 | 170.8 | 13.9 | 58.0 |
| R | 33 random, then M0 | 7,959 | 95.14 | 402 | 213 / 0 | 114.4 | 4.0 | 46.8 |
| R1 | 33 random, then M1 | 8,156 | 97.49 | 205 | 411 / 1 | **85.9** | 3.9 | 30.0 |
| SC | M0@10, 33 random, M1 | 8,157 | 97.50 | 204 | 411 / 0 | 170.3 | 15.5 | 53.9 |
| M2 | neural polarity | 8,055 | 96.28 | 306 | 332 / 23 | (main) | | |
| M12 | SCOAP + neural polarity | 8,202 | 98.04 | 159 | 498 / 42 | (main) | | |
| M2r | random-p control | 7,688 | 91.90 | 673 | 268 / 326 | (main) | | |
| M2b | neural polarity + backtrace | 8,303 | 99.25 | 58 | 583 / 26 | 869.2 | 81.8 | 394.0 |
| M2t | neural backtrace only | 8,231 | 98.39 | 130 | 498 / 13 | (dev2) | | |
| M3 | shot + flips, then M2 | 8,301 | 99.22 | 60 | 578 / 23 | (main) | | |
| M3b | shot + flips, then M2b | 8,310 | 99.33 | 51 | 590 / 26 | 801.6 | 72.1 | 372.3 |
| S | M0@10, then M3 | 8,324 | 99.50 | 37 | 578 / 0 | 199.3 | 16.0 | 80.0 |
| **Sb** | M0@10, then M3b | **8,336** | **99.64** | **25** | **590 / 0** | 195.9 | 15.9 | 79.8 |

Per circuit, faults PODEM aborts at 200 that the method detects / faults PODEM detects that the
method does not (`main`, `dev2`):

| circuit | M0 aborted | M1 | R1 | SC | M2 | M2t | M2b | M2r | M3b | S | Sb |
|---|---|---|---|---|---|---|---|---|---|---|---|
| c432 | 109 | 0 / 0 | 58 / 0 | 58 / 0 | 90 / 0 | 82 / 1 | 90 / 0 | 46 / 58 | 93 / 0 | 93 / 0 | 93 / 0 |
| c1355 | 452 | 270 / 0 | 306 / 0 | 306 / 0 | 202 / 4 | 378 / 0 | 448 / 0 | 192 / 181 | 448 / 0 | 436 / 0 | 448 / 0 |
| c1908 | 46 | 39 / 1 | 41 / 1 | 41 / 0 | 37 / 0 | 34 / 6 | 39 / 0 | 26 / 66 | 43 / 0 | 43 / 0 | 43 / 0 |
| c6288 (unseen) | 3 | 3 / 7 | 3 / 0 | 3 / 0 | 1 / 0 | 3 / 1 | 3 / 0 | 1 / 10 | 3 / 0 | 3 / 0 | 3 / 0 |
| c7552 (unseen) | 5 | 0 / 0 | 3 / 0 | 3 / 0 | 2 / 19 | 1 / 5 | 3 / 26 | 3 / 11 | 3 / 26 | 3 / 0 | 3 / 0 |

SCOAP cannot help on c432 at all (0 of 109). c432 is where polarity alone already does the
work (90 of 109).

### 3.2 Where the gain lives: hard faults and the training-split view

Hard = PODEM aborted or needed more than 10 backtracks (688 dev faults):

| | M0 | M1 | R | R1 / SC | M2r | M2 | M2t | M12 | M3 | S | M2b | M3b / Sb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hard coverage % | 10.6 | 56.0 | 41.6 | 70.3 | 48.7 | 58.9 | 83.0 | 82.9 | 94.6 | 94.6 | 95.4 | **96.4** |
| hard, mean / P95 backtracks | 184 / 201 | 100 / 201 | 120 / 201 | 67-75 / 201 | 108 / 201 | 85 / 201 | 36 / 201 | 39 / 201 | 11 / 201 | 22 / 201 | 12 / 36 | 8 / 6 (M3b), 18 / 17 (Sb) |

The model was trained (Stages 4 to 10) on PODEM's vectors for 80% of the fault SITES of c432,
c1355 and c1908. Split view (coverage %, `main`):

| split | n | M0 | M1 | R | M2r | M2 | M12 | M2b | M3 | S |
|---|---|---|---|---|---|---|---|---|---|---|
| train sites | 5,471 | 98.72 | 98.83 | 99.60 | 95.01 | 99.84 | 99.82 | 99.93 | 99.89 | 99.96 |
| val sites | 682 | 99.27 | 99.27 | 99.71 | 95.01 | 100 | 100 | 100 | 100 | 100 |
| test sites (never trained) | 684 | 99.27 | 99.42 | 99.27 | 94.01 | 100 | 100 | 100 | 100 | 100 |
| **never a target** (PODEM aborted at build) | 529 | **0.00** | 56.90 | 29.49 | 42.91 | 48.02 | 79.02 | **94.71** | 93.38 | 93.38 |
| unseen circuits (c6288, c7552) | 1,000 | 98.90 | 98.50 | 99.50 | 97.20 | 97.30 | 95.70 | 96.90 | 97.60 | 99.50 |

So the big win is on faults that were never training targets, in circuits that were. It is not
memorised vectors. On c1355 only 72 of M2b's 448 gains are detected by the model's vector
itself. The rest take PODEM a median of 3 backtracks from the model's starting point.

### 3.3 Confirmation circuits (pre-registered, `conf`, 4,432 faults)

| method | coverage % | aborted | vs M0 gained / lost | total s |
|---|---|---|---|---|
| M0 | 98.44 | 60 | | 34.5 |
| M1 | 98.08 | 76 | 1 / 17 | 36.0 |
| R1 | 98.47 | 59 | 10 / 9 | **24.8** |
| SC | 98.60 | 53 | 10 / 3 | 34.2 |
| M2 | 98.85 | 42 | 31 / 13 | 246.1 |
| M2b | 98.87 | 41 | 38 / 19 | 246.0 |
| M2t | 98.83 | 43 | 34 / 17 | 244.5 |
| M2r | 96.64 | 140 | 17 / 97 | 45.5 |
| M3 | 99.10 | 31 | 41 / 12 | 237.5 |
| M3b | 99.21 | 26 | 42 / 8 | 237.3 |
| S | 99.30 | 22 | 41 / 3 | 36.6 |
| **Sb** | **99.32** | **21** | **42 / 3** | 36.1 |

Registered hypotheses (`results/stage13/protocol.md`, `results/stage13/hypotheses.md`):

| | measurement | verdict |
|---|---|---|
| H1 Sb > M0 | +42 / -3, p = 8.7e-10 | CONFIRMED |
| H2 Sb > SC | +33 / -1, p = 4.1e-9 | CONFIRMED |
| H3 Sb time <= 1.10 x M0 | 36.1 / 34.5 s = 1.05 x | CONFIRMED |
| H4 M2b net gain > M2r's | +19 vs -80 | CONFIRMED |

Split by circuit family, Sb vs SC: the model's training circuits c499 / c880 **+28 / -0**
(p = 7e-9). Unseen c2670 / c3540 / c5315 **+5 / -1 (p = 0.22)**. The registered pooled result
holds, but the unseen part of it is not significant on its own.

### 3.3a Addendum A: every fault of the 23 unseen circuits (registered before running)

Every fault of c2670, c3540, c5315, c6288, c7552 and of the 18 R8 full-scan cores: 178,024
faults. Each was screened by PODEM with 10 backtracks. That is exactly the first phase of S, Sb
and SC and the first 10 backtracks of M0@200, so all four methods return the screen's result on
the 174,627 faults it resolves. M0@200, S, Sb and SC then ran on the 3,397 it left open. The
equivalence was checked directly: c1355's first 150 faults through the screen reproduce the full
runs' status AND backtrack count for all four methods, 0 mismatches. 0 contradictions and
0 unresolved outcomes here either.

| set | M0@200 | SC | S | Sb | Sb vs SC | Sb vs M0 |
|---|---|---|---|---|---|---|
| all 23 unseen, 178,024 faults: coverage % | 98.573 | **98.870** | 98.811 | 98.845 | 131 / **176** (p = 0.012) | 537 / 53 |
| end-to-end s | 8,171.9 | **8,105.0** | 8,708.4 | 8,677.8 | | |
| ISCAS-85 held-out, 48,714 faults: coverage % | 98.419 | 99.095 | 98.980 | 99.060 | 68 / 85 (p = 0.20) | 347 / 35 |
| R8, 129,310 faults: coverage % | 98.630 | 98.785 | 98.747 | 98.763 | 63 / 91 (p = 0.029) | 190 / 18 |

* **H5 (Sb > SC): NOT SHOWN.** The difference is significant in the OTHER direction: the
  classical selective flow detects 45 more faults and is 7% faster.
* **H6 (Sb > M0@200): CONFIRMED** (+537 / -53, p = 8e-102). But SC gets more (+566 / -37), so this
  gain is the selective structure plus extra search, not the model.
* Per circuit (Sb-only / SC-only): c3540 46 / 52, c7552 18 / 22, c6288 0 / 3, r8_b14 34 / 76,
  r8_b04 12 / 1, r8_s15850 1 / 9. The model helps on a few circuits and hurts on others. No
  family-level win. Full per-circuit table in `results/stage13/hypotheses.md`.
* Sb proves fewer faults untestable within budget (1,030 against 1,086 for SC). A search steered
  toward a detecting vector takes longer to EXHAUST the tree when no such vector exists.

### 3.4 More budget for the classical methods (`b2000`)

The 615 dev faults PODEM aborts at 200, rerun at **2,000** backtracks:

| | M0 | M1 | SC | M2b | Sb |
|---|---|---|---|---|---|
| detected at 2,000 | 82 (13.3%) | 534 (86.8%) | 542 (88.1%) | 588 (95.6%) | 592 (96.3%) |
| total s | 652.1 | 133.2 | 111.8 | 70.6 | 69.7 |

Sb at 200 backtracks already detects 590 of these. Ten times the budget does not let any
classical method catch it, and PODEM itself gains almost nothing (c1355: 0 of 452).

### 3.5 Robustness

* **Second checkpoint.** The supervised gatesmix seed-2 model that Z was fine-tuned from
  (`results/stage8/ckpt/..._s2_enc-topo_data-gatesmix.pt`, md5 25936abf) on the 610 dev hard
  faults gives Sb 584 against Z's 587, M3b 584 / 587, M2b 547 / 580, M2 480 / 330. On all 500
  faults of unseen c7552 it repeats Z's pattern exactly: M2 / M2b / M3b lose 18 to 19 faults
  that PODEM solves, while Sb gains 3 and loses 0.
* **tau** (dead zone) 0.0 / 0.1 / 0.25 on the 615 dev hard faults: Sb 590 / 590 / 590,
  M3b 590 / 590 / 590, M2b 584 / 583 / 575, M2 285 / 332 / 373. The neural backtrace is
  insensitive to tau. Polarity-only guidance is fragile.

### 3.6 Why it works, and why it fails on unseen circuits

* **The active ingredient is the backtrace, not the polarity.** Polarity alone (M2) solves 58.9%
  of hard faults, backtrace alone (M2t) 83.0%, both together (M2b) 95.4%. PODEM's level rule
  picks among a gate's X inputs blindly, and on XOR-rich reconvergent logic (c1355 is c499 with
  every XOR expanded into NANDs) that leads it into conflicts it can only undo one backtrack at a
  time. The model's vector is one globally consistent assignment that nearly detects the
  fault. Steering the backtrace toward it, and letting implication and backtracking repair the
  few wrong bits, solves 448 of the 452 faults PODEM aborts on c1355, in a median of 3 backtracks.
* **It is the model, not the mechanism.** The same mechanism driven by a uniform random p (M2r)
  is worse than PODEM (dev 268 gained / 326 lost; confirmation 17 / 97). A random vector is
  also "one consistent assignment", so the information has to come from the model.
* **Unseen circuits.** On c7552 (unseen) the model's vector detects 24% of faults, against 90% on
  c432 and 45% on c1355. On the 26 faults always-on M2b loses there, PODEM needed 1 to 4
  backtracks, and the model's vector detects none of them. Pulling the search toward a wrong
  vector costs the whole budget. Polarity is the main culprit (backtrace-only M2t recovers 22
  of 26). Sb never shows the model these faults: PODEM solves them within its first 10 backtracks.
* **Runtime.** Inference is one forward pass per fault, about 86 ms on one CPU thread for the dev
  circuits (47 ms for the confirmation circuits). A T4 was slower (70 ms against 46 ms on
  c1355) because the topological encoder is launch-bound. That is 5x PODEM's median per-fault
  time, so always-on guidance is 4 to 7x slower end to end, whatever it saves in search. Sb pays
  it on 8% of dev faults and 2.4% of confirmation faults.

### 3.7 Exploratory: random patterns first (RSb, no registered test)

Every production ATPG flow starts with cheap random patterns, and random + SCOAP (R1) is the
fastest method in every pass. RSb = R1's 33 random vectors, then Sb. One pass (`x_rsb`), dev +
confirmation fault lists:

| circuits | method | coverage % | total s | median / P95 ms | forward passes |
|---|---|---|---|---|---|
| model-training (c432, c1355, c1908, c499, c880; 10,298 faults) | M0 | 93.74 | 188.4 | 10.1 / 89.8 | 0 |
| | R1 | 97.70 | **78.0** | 3.7 / 23.6 | 0 |
| | Sb | 99.72 | 166.3 | 10.1 / 75.6 | 731 |
| | **RSb** | **99.73** | 90.2 | 3.7 / 29.2 | 480 |
| unseen (500-fault samples of 5 circuits; 2,500 faults) | M0 | 98.24 | 65.0 | | |
| | R1 | 98.36 | **37.8** | | |
| | Sb | 98.76 | 70.8 | | |
| | RSb | 98.76 | 40.5 | | |

On the model's circuits RSb is +209 / -0 against R1 (p = 2e-63), equal to Sb, at 1.16x R1's time
and 0.48x PODEM's. On the unseen samples it is +11 / -1 against R1 (p = 0.006). But addendum A says
the unseen-circuit comparison that matters is against SC-style classical search, and there the
model lost. Treat RSb as the recommended shape for a known circuit, not as a transfer result.

## 4. Limitations

* **Transfer.** The gain is shown on circuits the model was trained on (on faults it never
  trained on). On the 23 circuits it never saw, the classical twin is significantly better
  (addendum A: 131 / 176, p = 0.012).
* **Familiar-circuit caveat.** "Trained on the circuit" means the model saw PODEM's vectors for
  80% of that circuit's fault sites. The 529 never-a-target faults are new faults, not new
  circuits. That is still a realistic use (fine-tune on a design's easy faults, then solve its
  hard ones), but it is not what the unseen-circuit numbers show.
* **One budget unit.** All budgets count backtracks. Wall-clock timeouts (60 s, 120 s at 2,000)
  never fired.
* **Python PODEM.** The PODEM is this repository's Python implementation (~16 ms median per
  fault). A production C++ ATPG is 10 to 100x faster per fault, so the fixed ~50-90 ms of
  inference would weigh more there. The selective design is the only form that survives that,
  and it should be re-measured against a compiled engine.
* **ISCAS-85 techmap only** for the coverage claims, uncollapsed faults (stem + branch),
  sampled 500-fault lists on the large held-out circuits (except the addendum, which uses every
  fault). Flows other than techmap (gates, native cells) were not run in this stage.
* **Post-hoc variants.** M2t, M3b, Sb, R1 and SC were added after looking at the dev results.
  They were then frozen and judged on the confirmation circuits. RSb was added after that and has
  no registered test.
* **Runtimes** are single-thread CPU on a shared 4-vCPU box. They compare methods within a pass,
  not absolute speed.

## 5. Next step

The single most valuable next step is **transfer to unseen circuits**, not RL on top of this.
Within a known circuit the guided search already finds almost everything the budget allows
(99.6%). On a new circuit the model's vector is right too rarely to steer by. Two concrete
options. (a) Make "known" cheap: fine-tune the vector model on a new design's own easy faults
(PODEM solves 98% of them within 10 backtracks, so the labels are free), then run Sb on that
design's hard faults. This turns the transfer problem into a per-design adaptation problem, and
Stage 13's harness already measures it end to end. (b) Gate the guidance by the model's own
reliability: estimate on a design's first few hundred faults how often the model's vector
detects, and switch the neural backtrace off where it is low. An RL fine-tune with PODEM's
backtrack count as the reward only makes sense after one of these, since RL in Stages 5 / 10 to 12
did not move transfer either.

## 6. Remaining issues

* Full suite on the box: 1,169 passed, 6 failed, 5 skipped. None of the failures touch Stage 13
  code. 2 are the known Yosys 0.69 depth tests (c432 nand / gates). 4 needed data the box had not
  built yet. After building the held-out Stage 4 lists, the re-run passed 3 of those 4 plus all
  50 Stage 13 tests (85 passed). The last one
  (`test_stage65::test_heldout_sets_never_share_faults_with_training`) needs the Stage 6
  synthetic-circuit build (`build/stage6/synth/*.pt`), which this stage never needed.
* `--all-faults` on a model-training circuit needs the Stage 4 builds (it computes the training
  split from them).
* The bench computes the neural prediction for every fault even for the selective methods, and
  charges it only on escalation. That is the right accounting but wastes wall time while
  benchmarking. A Stage-13 accounting bug (Sb charged inference on non-escalated faults) was
  found while reading the first tables. It was fixed in a60eadf, and the report zeroes those terms
  on the affected records, which is exact because total_ms is a plain sum. Detection outcomes
  were never affected.

## 1. What was built

`src/hybrid_podem.py` (new), `scripts/stage13_bench.py`, `scripts/stage13_report.py`,
`tests/test_hybrid_podem.py` (50 tests), `box/stage13_{jobs,queue}.sh`, `box/pusher13.sh`.
No existing file was changed.

### 1.1 The repository as found (audit)

The task description named several things that do not exist under those names. What
the code actually has:

| asked for | actually in the repo |
|---|---|
| `Podem.solve`, `_search`, `_budget_exhausted` | `Podem.run(fault, backtrack_limit)`: one loop. It returns `"aborted"` the moment `backtracks > limit`, before any branch is skipped, and returns `"redundant"` only when the decision stack empties. So budget exhaustion cannot reach the "redundant" return, at any limit including 0. No flag was needed; tests pin it (limit 0 and 1, every config). |
| `bitparallel.fault_simulate_words` | `simulate.detect_lanes` (one fault + one vector per bit lane, exact) and `ppo_atpg.ExactReward` |
| `dataset.build_circuit_cache` | `vector_data.circuit_tensors` (structural features, edges, PI mask; asserts PI rows are in `podem.pi_order`) |
| `collect_circuit_samples` | `vector_data.build_examples` (keeps aborted / redundant faults with their status; trainers drop them) |
| `prototype/checkpoints/*.pt` | `results/stage*/ckpt/*.pt`; none of `stage7_gatesmix_s42_best.pt`, `stage10_det_s1_ppo.pt`, `stage6_5_ca10k_step2500.pt` exists |

PODEM internals (`src/podem.py`): values are (good, faulty) pairs over {0, 1, X}
(five-valued D-calculus without the names). Objective: excite the site, else the D-frontier
gate (filtered by an X-path to a PO) closest to a PO (`olevel`), sensitised through its
lowest-level X side input (`_sensitise`). `_backtrace` walks the objective to a PI:
AND w=1 / OR w=0 pick the HIGHEST-level X input, the other cases the LOWEST; XOR/XNOR take
the lowest-level X input and the value that makes the parity right (no controlling value,
so level is the only tie-breaker). `_assign` = event-driven three-valued implication.
Backtracking flips the most recent unflipped decision. Fault collapsing is not done
(uncollapsed stem + branch faults), and the budget unit is backtracks.

The checkpoint used: `results/stage10/ckpt/ppo_det_240_s0_at160.pt` (Z), the Stage 10
validation-selected PPO model, which Stages 11 and 12 used as the frozen anchor. It is a
`VectorPolicy(TopoHGATEncoder)`: 31 input columns (26 structural + 5 fault columns from
`IndicatorFaultEncoder`), 64-wide forward-then-backward topological sweeps, a shared
per-PI head. It loads strictly with `scripts/stage6_train.load_policy`.

### 1.2 SmartPODEM

`GuidedPodem(Podem)` overrides only the decision. `run`, `_assign`, `eval3`, the
D-frontier, the X-path check and the backtracking loop are the parent's code, so:

* PODEM's flip-on-backtrack still tries the other value after a preferred value fails;
* no branch is removed, nothing is pruned beyond PODEM's two sound rules;
* "untestable" still requires the whole PI decision tree exhausted within budget;
* a DETECTED outcome needs the cube's 0-fill AND 1-fill to detect under `detect_lanes`.

Why reordering cannot change the answer: PODEM decides only on primary inputs. Any rule
that picks some unassigned PI and tries both values enumerates the same tree of PI
assignments, cut only where implication alone proves the objective impossible. Order
changes how fast the answer comes, or whether it comes within the budget, never what it is.
The run checked this empirically: 0 faults where one method said DETECTED and another
PROVEN_UNTESTABLE.

Guidance knobs, each separately switchable:

* **polarity** (M2): the backtrace picks the PI as usual; the model decides the first value
  if confident (p >= 0.5 + tau -> 1, p <= 0.5 - tau -> 0), else PODEM's backtraced value.
* **neural backtrace** (M2b, M2t): the model's own vector v = (p >= 0.5) is simulated once,
  exactly, in the good circuit (no probability propagation, no independence assumption).
  At each gate on the backtrace path, among the X inputs PODEM may choose from, prefer the
  one whose value under v already equals the value the backtrace needs; ties by PODEM's
  level rule. Same gate rules (hardest = max, easiest = min), only the key changes.
* **SCOAP** (M1, non-neural baseline): CC0/CC1 (Goldstein) replace the level as the key in
  the backtrace and in `_sensitise`'s side-input order.
* **pre-search** (M3, M3b, S, Sb): before PODEM, the model's vector plus up to 32 single
  flips over the PIs that can affect detection (least confident first; `refine.py`'s
  `relevant` order), judged exactly in one bit-parallel pass.
* **selective** (S, Sb): plain PODEM with 10 backtracks first; only unresolved faults pay
  for inference, pre-search and the guided PODEM with the REST of the same 200-backtrack budget.

Inference is one forward pass per fault on CPU (1 thread), with the circuit tensors and the
topological encoder's level schedules cached per circuit. The fault columns are checked
against `dataset.to_heterodata` on the first fault of every circuit; predictions are
checked for length, finiteness and range (`validate_probs` raises, never repairs).

## 2. Methods compared

| id | what | budget |
|---|---|---|
| M0 | PODEM as in the repo (level backtrace) | 200 bt |
| M1 | SCOAP PODEM | 200 bt |
| M2 | neural polarity, tau 0.1 | 200 bt |
| M2b | neural polarity + neural backtrace | 200 bt |
| M2t | neural backtrace only (post-hoc ablation) | 200 bt |
| M12 | SCOAP backtrace + neural polarity | 200 bt |
| M2r | M2b's mechanism with uniform random p (control) | 200 bt |
| M3 | neural vector + 32 flips, then M2 | 33 sims + 200 bt |
| M3b | neural vector + 32 flips, then M2b (post-hoc) | 33 sims + 200 bt |
| R | 33 random vectors, then M0 (control) | 33 sims + 200 bt |
| R1 | 33 random vectors, then M1 (classical one-shot) | 33 sims + 200 bt |
| S | M0@10, then M3 with the rest | 200 bt total + 33 sims on escalation |
| Sb | M0@10, then M3b with the rest (post-hoc) | same |
| SC | M0@10, then 33 random vectors, then M1 with the rest (classical twin of Sb) | same |
