# Stage 14 — SmartPODEM: SCOAP-aware neural backtrace and per-circuit adaptation

## 0. The answer

**Verdict: Mixed under the original registration; positive on coverage at a matched search
budget after an independent, pre-registered confirmation; not positive on end-to-end runtime.**

Stage 13 ended with neural-guided PODEM losing to its classical twin SC on circuits the model had
never seen (131 / 176, p = 0.012). Stage 14 fixed one handicap, added per-circuit adaptation from
the faults the cheap screen already solves, and tested it twice.

1. **Techmap set** (Stage 13's 3,397 unseen escalated faults, protocol registered before running):
   * **H1 confirmed.** Giving the neural backtrace SCOAP tie-breaking and SCOAP side-input order
     (Sbs) beats Stage 13's Sb 103 / 43 (p = 7e-7). It erases Stage 13's loss to SC (now 141 / 126,
     p = 0.39).
   * **H2 confirmed.** Fine-tuning the model for 300 steps on the circuit's own screen-solved faults
     (Sba) beats the same mechanism with the frozen model 186 / 105 (p = 2e-6). On the hard faults the
     model's own vector now detects 11.2% instead of 5.5%.
   * **H3 (the primary) not shown.** Sbsa vs SC 117 / 100 (p = 0.28). The runtime rule held without
     adaptation (1.09x SC) and narrowly failed with it (2.08x, limit 2.0x).
2. **Confirmation on new netlists** (the gates-flow netlists of the same 23 circuits: 103,164 new
   faults, 2,190 escalated; hypotheses registered before the screen ran, Bonferroni p < 0.0167):
   * **C2 confirmed.** At 66 exact simulations each, adapted SmartPODEM's pre-search (33 random +
     33 adapted-model vectors, then SCOAP-guided neural PODEM) beats the classical flow (66 random
     vectors, then SCOAP PODEM): **178 / 74, p = 5e-11** (techmap discovery: 80 / 46, p = 0.003).
   * **C3 confirmed.** Strictly adapted SmartPODEM (no adaptation fault on any wire that also
     carries a hard fault) beats SC at Stage 13's exact budget: **198 / 145, p = 0.005**
     (techmap: 169 / 77, p = 4e-9).
   * C1 (Sba vs SC) 208 / 164, p = 0.026: not confirmed.
   * H1 and H2 replicate there (Sbs vs Sb 106 / 71, p = 0.01; Sba vs Sb 197 / 134, p = 6e-4), and the
     original primary's method wins on the new netlists (Sbsa vs SC 201 / 114, p = 1e-6).
3. **Cost.** Search + inference stays within 1.09x (techmap) to 1.16x (gates) of SC. Adaptation
   (data + 300 steps + selection, all on one shared 4-vCPU / 2 x T4 box) costs 5,500 to 8,300 s per
   set of 17 or 18 circuits, which makes the whole flow 2.1x (techmap) to 3.4x (gates) SC's time. The coverage
   win is real; the time to get it is not yet competitive.
4. **Correctness** held everywhere: 0 DETECTED-vs-PROVEN_UNTESTABLE contradictions, 0 UNRESOLVED,
   every DETECTED cube passed exact 0-fill and 1-fill simulation, and Stage 14's reruns of Sb and SC
   reproduced Stage 13 fault for fault (3,397 unseen + 688 dev, status and search identical).

In coverage terms (whole circuits, 178,024 techmap faults): SC 98.870%, Sba_strict 98.921%, SbsaX
98.922%. On the gates netlists (103,164 faults): SC 99.313%, SCX 99.342%, Sbsa_strict 99.412%,
SbsaX 99.443%. The differences are a few hundredths to a tenth of a percent of all faults, because the
screen already settles 98% of faults for every method. They are concentrated in the 1 to 2% of hard
faults, where they are large (SbsaX detects 1,735 of 2,190 gates-flow hard faults, SCX 1,631).

## 1. What was built

All Stage 14 code is new or an opt-in extension. Stage 13's methods are unchanged, and that was
checked fault by fault (section 1.3).

* `src/hybrid_podem.py`: three new guidance knobs on `GuidedPodem.set_guidance`, each
  defaulting to Stage 13's behaviour.
  * `tie_break="level" | "scoap"`: what breaks ties between X inputs the model scores the same.
    Stage 13's `_cost_agree` returned `(model disagrees, level)`, so SCOAP was never consulted
    once the neural backtrace was on.
  * `sensitise="auto" | "level" | "scoap"`: the side-input order in `_sensitise`. In Stage 13,
    `_sensitise` used SCOAP only on a SCOAP PODEM, and `set_guidance` refused the neural
    backtrace on a SCOAP PODEM. So Sb always used the level order.
  * `hard="repair" | "agree"`: the key `max()` sees on the hard gates (AND needing 1, OR
    needing 0, where every input must be set). Stage 13 used one key for `min()` and `max()`.
    Under `max()` that key puts the inputs the model sets WRONG first (fail first). "repair"
    keeps that. "agree" puts the inputs the model already sets right first.
  Neural guidance on a SCOAP PODEM now works, but only if `tie_break="scoap"` is named
  explicitly, so the old "not combinable" test still holds for the old call.
* `scripts/stage14_bench.py`: reruns methods on exactly Stage 13's escalated faults (same `idx`),
  re-checks the M0@10 screen per fault, and evaluates the model only on faults that escalate.
  This fixes the Stage 13 wall-time waste noted in Stage13.md section 6.
* `scripts/stage14_adapt.py`: per-circuit adaptation from the screen's own cubes (section 2.2).
* `scripts/stage14_report.py`: every table in this report, from the per-fault JSONL.
* `tests/test_hybrid_podem.py`: 3 new configurations in every Stage 13 correctness test
  (exhaustive testability, budget exhaustion never untestable, known redundant faults) plus 5
  new tests: a frozen copy of Stage 13's Sb walk must give identical status, vector, decisions
  and backtracks; the two code paths to Sbs agree and differ from Sb; the hard rule and the
  SCOAP tie-break pick the inputs they should on hand-built circuits; knob validation.
* `box/stage14_{jobs,adapt_lane}.sh`, `box/{pusher,mon}14.sh`, `results/stage14/protocol.md`.

## 2. Methods

### 2.1 Fault sets and budgets

Budget 200 backtracks, fast limit 10, 32 flips, tau 0.1, 60 s wall-clock timeout per search, as
in Stage 13. One process per job, `torch.set_num_threads(1)`, inference on CPU.

* **Unseen set**: the 3,397 faults of the 23 unseen circuits (the 5 held-out ISCAS-85 circuits
  and the 18 R8 cores) that the M0@10 screen leaves open, out of 178,024 faults (Stage 13
  addendum A). On every other fault, every selective method returns the screen's result, so this
  set carries every possible difference between M0@200, SC, Sb and the Stage 14 methods. Six R8
  cores have no escalated fault at all.
* **Dev set** (Phase 1 choices only): the 688 escalated faults of Stage 13's dev lists.

### 2.2 Zero-leakage adaptation

For one circuit:

1. **Partition** by Stage 13's screen records: escalated faults (screen ABORTED) are the
   evaluation set; faults the screen DETECTED are the adaptation pool. PROVEN_UNTESTABLE faults
   are in neither.
2. **Split the pool by wire** (node + branch), 90 / 10 into adapt_train / adapt_val (seed 0),
   then sample at most 4,000 / 400 faults. No escalated fault is in either part, and the two
   parts share no wire (asserted).
3. **Cubes**: PODEM@10 is re-run on the sampled faults. Each must reproduce Stage 13's screen
   record (status, backtrack count and 0-filled vector), and its cube must pass exact 0-fill and
   1-fill simulation. Target = the 0-filled cube, care = the bits PODEM assigned. In a real flow
   these cubes come out of the screen for free. Their re-derivation is still charged to
   adaptation time here.
4. **Fine-tune** Z with Stage 4.5's `vector_loss` on care bits: AdamW lr 3e-4, weight decay 0,
   batch 32, 300 steps, gradient clip 1.0, deterministic CUDA kernels.
5. **Select** on adapt_val only: every 50 steps (step 0 = Z itself), 1-shot exact detection,
   ties by care-BCE. If no snapshot beats Z, Z is kept.
6. **Gate data** on adapt_val: 1-shot and 33-lane detection of Z and of the adapted model, and
   the 33-lane rate of SC's random vectors (the registered gate).

Nothing about an escalated fault is read except its index. One polarity of a wire can be in the
pool while the other escalates. Training on it is legitimate in a real flow, but two stricter
views are reported: the site-disjoint subset of escalated faults, and a strict ablation that
removes every such wire from the pool.

### 2.3 Methods compared

| id | what |
|---|---|
| M0 | PODEM, 200 backtracks (Stage 13 records) |
| SC | M0@10 -> 33 random vectors -> SCOAP PODEM with the rest (classical twin) |
| Sb | M0@10 -> model vector + 32 flips -> PODEM with neural polarity + neural backtrace, level tie-break (Stage 13) |
| Sbs | Sb on SCOAP PODEM: SCOAP tie-break + SCOAP side inputs, hard rule frozen on dev |
| Sba | Sb's mechanism with the circuit's adapted model |
| Sbsa | Sbs's mechanism with the circuit's adapted model |
| Sbsa_gated | per circuit: Sbsa if the adapted model's adapt_val 33-lane rate >= random's, else SC |
| SbsX, SbsaX | extended pre-search, 33 random + 33 model vectors (66 simulations, NOT budget-matched) |

## 3. Results on the techmap set (registered H1 to H3)

### 3.1 Phase 1 on the dev set (choosing the hard-gate rule)

688 dev escalated faults. Stage 14's rerun of Sb reproduces Stage 13's dev3 pass on all 688
(status, backtracks and decisions identical), with the real checkpoint.

| method | detected (of 688) | dev coverage % |
|---|---|---|
| M0 | 73 | 92.59 |
| SC | 484 | 97.50 |
| Sb (Stage 13 = Stage 14 rerun) | 663 | 99.64 |
| Sb_a (hard = agree) | 658 | 99.58 |
| Sbs_r (SCOAP tie-break + side inputs, repair) | 662 | 99.63 |
| Sbs_a (the same, agree) | 660 | 99.61 |

"repair" beat "agree" in both mechanisms, so it was frozen. On dev the SCOAP fix changes nothing
(Sbs_r vs Sb 0 / 1): Sb already solves 663 of 688 there, so the dev set cannot show it.

### 3.2 Unseen circuits: the registered hypotheses

3,397 escalated faults of 178,024. Stage 14's reruns of SC and Sb reproduce Stage 13 on all
3,397 (0 status and 0 search mismatches). Whole-circuit coverage = the screen's 174,627 resolved
faults + the escalated faults each method detects.

| method | escalated detected | coverage % (178,024 faults) |
|---|---|---|
| M0@200 | 1,457 | 98.573 |
| Sb (Stage 13) | 1,941 | 98.845 |
| SC (classical twin) | 1,986 | 98.870 |
| **Sbs** | 2,001 | 98.878 |
| Sbsa | 2,003 | 98.879 |
| **Sba** | **2,022** | **98.890** |
| SCX (66 random, then SCOAP PODEM) | 2,045 | 98.903 |
| SbsX (33 random + 33 Z vectors) | 2,066 | 98.915 |
| **SbsaX** (33 random + 33 adapted vectors) | **2,079** | **98.922** |

| | measurement | verdict |
|---|---|---|
| H1 Sbs > Sb | Sbs-only 103, Sb-only 43, p = 7.4e-7 | **CONFIRMED** |
| H2 Sba > Sb | 186 / 105, p = 2.4e-6 | **CONFIRMED** |
| H3 Sbsa > SC (primary) | 117 / 100, p = 0.28 | NOT SHOWN |
| H3t-a Sbsa search + inference <= 1.10 x SC | 9,155 / 8,397 s = 1.09 x | holds |
| H3t-b Sbsa end to end incl. adaptation <= 2.0 x SC | 17,477 / 8,397 s = 2.08 x | fails |

Registered verdict: **Mixed** (H3 not confirmed; H1 and H2 confirmed).

### 3.3 What the techmap run showed beyond the registered tests

* **The SCOAP fix (H1) is the reason Stage 13 lost to SC.** Sbs against SC is 141 / 126
  (p = 0.39): Stage 13's significant loss (Sb vs SC 131 / 176) is gone, and Sbs is numerically ahead.
* **Adaptation helps where Z was weakest, but SCOAP and adaptation do not stack.** With the adapted
  model, the plain level tie-break is better than SCOAP: Sba vs Sbsa 39 / 20 (p = 0.018). Sba vs SC is
  131 / 95 (p = 0.02, a registered secondary, not the primary). So the primary was the wrong one of
  the two adapted variants. That cannot be fixed after the fact, which is why addendum B exists.
* **The adapted model is better on exactly the faults it never saw.** On the escalated faults, the
  model's own vector detects 5.5% (Z) -> 11.2% (adapted); vector + 32 flips 24.6% -> 36.4%.
* **Family split.** On the 18 R8 cores every neural variant beats SC: Sbs 69 / 38 (p = 0.004), Sba
  55 / 24 (p = 6e-4), Sbsa 47 / 23 (p = 0.006). On the five ISCAS-85 circuits none does (Sba 76 / 71,
  Sbsa 70 / 77).
* **Extended pre-search (not budget-matched to SC, exploratory).** 33 more random vectors alone add
  59 faults (SCX vs SC 59 / 0). At the same 66 simulations, the adapted model's 33 vectors beat 33
  more random ones: SbsaX vs SCX 80 / 46 (p = 0.003); Z's do not (SbsX vs SCX 94 / 73, p = 0.12).
* **Gate.** The registered gate sent c6288 and c7552 to SC. On c7552 that was the wrong call (Sbsa
  21 / 13 vs SC there), so Sbsa_gated (96 / 79 vs SC, p = 0.23) is no better than Sbsa.
* **Site-disjoint subset** (2,439 escalated faults whose wire never appears in the adaptation train
  sample): Sba vs Sb 147 / 87 (p = 1e-4), Sba vs SC 100 / 74 (p = 0.058). Same direction as the full
  set, slightly weaker.
* **Where the gains are.** r8_b04 (Sbs 20 / 0 vs SC), r8_b14 (Sba vs Sb 82 / 37), c7552 (Sba vs SC
  21 / 13), c3540 (Sba vs SC 50 / 46). SC keeps r8_s15850 (9 / 2) and c6288 (4 / 0 vs Sba).
* **Strict ablation (registered secondary): better, for an unknown reason.** Adapting without any
  wire that also carries an escalated fault gives Sba_strict 2,078 and Sbsa_strict 2,068 detected
  (vs SC 169 / 77, p = 4e-9, and 157 / 75, p = 8e-8; ISCAS-85 alone 90 / 61, p = 0.022). No search
  timed out in any pass. The gain is not where "same-wire negative transfer" would put it: on
  escalated faults whose wire was in the train sample, detection moves 0.634 -> 0.639; on the
  site-disjoint ones 0.580 -> 0.601. So either the strict pool is genuinely better (it drops the easy
  polarity of hard wires), or this is run-to-run variance of a single adaptation draw per circuit.
  Only one seed was run, so the two cannot be told apart here. It went into the confirmation as C3.

## 4. Confirmation on new netlists (addenda B and C)

The techmap run picked its winners after seeing the data, so they were re-tested on faults nobody
had touched: the `gates` flow netlists (Yosys abc onto NAND / NOR / XNOR cells; Z's training data
already contains this flow) of the same 23 unseen circuits. Addendum B (C1, C2) was committed
before the gates screen ran. Addendum C (C3) was committed after the techmap strict ablation and the
gates screen counts, but before any gates-flow method result was read. The adaptation recipe and
every method were unchanged. Caveat: the circuits compute the same functions as the techmap ones, so
this replicates on new netlists and new faults, not on new designs.

Screen: 103,164 faults, 100,854 detected, 120 proven untestable, **2,190 escalated** (r8_b14 1,203,
c6288 272, c3540 189, c7552 146, 14 more circuits with 1 to 72).

| method | escalated detected (of 2,190) | coverage % (103,164 faults) |
|---|---|---|
| Sb (Z) | 1,582 | 99.294 |
| SC | 1,601 | 99.313 |
| Sbs | 1,617 | 99.328 |
| SCX (66 random) | 1,631 | 99.342 |
| Sba | 1,645 | 99.355 |
| Sba_strict | 1,654 | 99.364 |
| Sbsa_gated | 1,662 | 99.372 |
| Sbsa | 1,688 | 99.397 |
| Sbsa_strict | 1,703 | 99.412 |
| **SbsaX** (33 random + 33 adapted) | **1,735** | **99.443** |

| | measurement | verdict (p < 0.0167) |
|---|---|---|
| C1 Sba > SC | 208 / 164, p = 0.026 | not confirmed |
| C2 SbsaX > SCX | **178 / 74, p = 4.6e-11** | **CONFIRMED** |
| C3 Sba_strict > SC | **198 / 145, p = 0.0049** | **CONFIRMED** |

Secondary, gates flow: Sbs vs Sb 106 / 71 (p = 0.01, H1 replicates), Sba vs Sb 197 / 134
(p = 6e-4, H2 replicates), Sbsa vs SC 201 / 114 (p = 1e-6), Sbsa_strict vs SC 188 / 86 (p = 7e-10),
Sbsa_gated vs SC 153 / 92 (p = 1e-4). By family: on ISCAS-85 every adapted variant beats SC (Sba
72 / 34, p = 3e-4); on R8 only the SCOAP tie-break variants do (Sbsa 129 / 80, p = 9e-4; Sba 136 / 130).
On the techmap set it was the other way round (R8 won, ISCAS did not). Which tie-break suits the
adapted model also flipped: Sba beat Sbsa on techmap (39 / 20), Sbsa beats Sba on gates (99 / 56).
So that choice is circuit-dependent noise. The statements that held on both sets are: H1, H2,
adapted pre-search vectors beat random ones at equal count, and strict adaptation beats SC.

## 5. Runtime accounting

All times are single-thread CPU per process on one shared Kaggle box (4 vCPU, 2 x T4), so they
compare methods within one pass. Whole circuits = the M0@10 screen over every fault (common to all
selective methods) + the escalated part. Adaptation = cube re-derivation and verification + 300
optimiser steps + snapshot selection + gate statistics, for every circuit with an escalated fault,
run 2 at a time on the GPUs while benches shared the CPUs. The cube re-derivation (2,029 s on
techmap) would be free in a real flow, because the screen already produced the cubes. It is charged
anyway.

| set | pass | method | search + inference s | x SC | + adaptation s | end to end x SC |
|---|---|---|---|---|---|---|
| techmap | p3u | SC | 8,397 | 1.00 | 0 | 1.00 |
| techmap | p3u | Sba | 9,062 | 1.08 | 8,321 | 2.07 |
| techmap | p3u | Sbsa | 9,155 | 1.09 | 8,321 | 2.08 |
| techmap | p3u | SbsaX | 9,127 | 1.09 | 8,321 | 2.08 |
| techmap | p3s | Sba_strict | 8,850 | (no SC in this pass) | 6,732 | ~1.86 against p3u's SC |
| gates | g3 | SC | 2,485 | 1.00 | 0 | 1.00 |
| gates | g3 | Sba | 2,894 | 1.16 | 5,452 | 3.36 |
| gates | g3 | Sbsa | 2,864 | 1.15 | 5,452 | 3.35 |
| gates | g3 | SbsaX | 2,837 | 1.14 | 5,452 | 3.34 |

Per fault, techmap adaptation adds 47 ms on top of SC's 47 ms (8,321 s over 178,024 faults). Most of
it is the two deep circuits (c6288 1,480 s, r8_b14 1,482 s) plus fixed per-circuit overhead on tiny
circuits (r8_s641: 111 s of adaptation for 6 hard faults). Model inference is not the cost: the
guided searches run within 1.16x of SC including every forward pass.

## 6. Limitations and negative results

* **The registered primary failed.** H3 (Sbsa > SC on techmap) was not shown, and H3t-b failed
  (2.08x). The positive coverage claims (C2, C3) come from the confirmation, on new netlists of the
  same circuits, not on new designs.
* **One adaptation draw per circuit.** Every adapted result uses seed 0. The strict ablation's
  techmap win was not explained by its intended mechanism (section 3.3) and could partly be
  draw-to-draw variance. C3 replicating on gates makes "strict is at least as good as the recipe"
  more credible, not proven. Seed variance of adaptation was not measured.
* **Runtime.** With adaptation the flow is 2x to 3.4x SC end to end. Fewer steps, no determinism
  mode (1.6x training cost, Stage 10), skipping tiny circuits and reusing the screen's cubes would cut
  it. None of that was tested.
* **The gate did not help.** The registered adapt_val gate sent c6288 and c7552 to SC on techmap,
  wrongly on c7552, so Sbsa_gated was never better than Sbsa.
* **SCOAP vs level tie-break for an adapted model is not settled** (it flipped between the sets).
* **Extended pre-search is a different budget.** SbsX, SbsaX and SCX use 66 simulations, SC 33.
  C2 compares like with like (SbsaX vs SCX). SbsaX vs SC (201 / 67 on gates) is not budget-matched.
* **Python PODEM.** As in Stage 13, a compiled ATPG engine is 10 to 100x faster per fault, which
  would make both the fixed inference cost and the adaptation cost weigh more.
* **Dev-set overlap.** c6288 and c7552 (23 dev escalated faults) are also in the unseen set. Every
  techmap conclusion holds without them (`results/stage14/tables.md`).
* **Commit hygiene.** Commit 14cd36e is titled as a report fix but also added every Stage 14 result
  file (they had been staged by the results checkout). Nothing in it is wrong; the message undersells it.

## 7. Reproduce

On a box with the repository, PyG 2.8.1 and Yosys (`box/stage14_*.sh` hold the exact commands):

```
python -m pytest -q tests/test_hybrid_podem.py                          # 73 tests
# Phase 1, dev (Stage 13 dev3 fault lists)
JOBLIST="c1355 0/3 iscas85 ..." bash box/stage14_jobs.sh p1dev dev3 Sb Sb_a Sbs_r Sbs_a
# techmap unseen set (Stage 13 addendum A screen records)
JOBLIST="<circuit> <shard> <source>" bash box/stage14_jobs.sh p1u auto SC Sb Sbs SbsX
bash box/stage14_adapt_lane.sh <gpu> "<circuit>:<source> ..."            # [--strict]
JOBLIST="<circuit> <shard> <source> results/stage14/ckpt/<c>.pt" bash box/stage14_jobs.sh p3u auto SC Sba Sbsa SbsaX
JOBLIST=... bash box/stage14_jobs.sh p3s auto Sba Sbsa                   # strict checkpoints
JOBLIST=... bash box/stage14_jobs.sh p4x auto SCX
# gates confirmation
python scripts/stage14_screen.py --circuit <c> --source <src> --flow gates --shard i/n
bash box/stage14_adapt_lane.sh <gpu> "<c>:<src> ..." --flow gates --records stage14 --screen-tag gates [--strict]
EXTRA="--flow gates --records stage14" JOBLIST=... bash box/stage14_jobs.sh g1 gates SC SCX Sb Sbs
EXTRA="--flow gates --records stage14" JOBLIST=... bash box/stage14_jobs.sh g3 gates SC Sba Sbsa SbsaX
EXTRA="--flow gates --records stage14" JOBLIST=... bash box/stage14_jobs.sh g3s gates Sba Sbsa
python scripts/stage14_report.py                                         # -> results/stage14/tables.md, summary.json
```

The exact job lists are in `results/stage14/logs/joblist_*.txt`. Adaptation runs with deterministic
CUDA kernels, so a rerun on a T4 should reproduce the checkpoints bit for bit (not re-checked here).

## 8. Files and checkpoints

* Per-fault records: `results/stage14/runs/<tag>/*.jsonl.gz` (p1dev, p1u, p3u, p3s, p4x, g1, g3,
  g3s) and the gates screen `results/stage14/screen/gates/*.jsonl.gz`. Every record pairs by
  (circuit, idx) with Stage 13's records or with the gates screen.
* Adaptation logs and selection histories: `results/stage14/adapt/<circuit>[_strict][_gates].json`.
* Tables: `results/stage14/tables.md`; machine-readable: `results/stage14/summary.json`.
* Protocol and addenda B, C: `results/stage14/protocol.md`. Box logs: `results/stage14/logs/`.
* Base checkpoint Z: `results/stage10/ckpt/ppo_det_240_s0_at160.pt`, md5
  `b1112bfbb4c1b37239a855167303277d`.
* 70 adapted checkpoints: `results/stage14/ckpt/<circuit>[_strict][_gates].pt`, every md5 in
  `results/stage14/ckpt/md5.txt`. The 17 techmap recipe checkpoints:

| circuit | md5 | circuit | md5 |
|---|---|---|---|
| c2670 | 2314c7269014a9df5a1a90b19c3c7d89 | r8_b14 | 9e0514d2dc81a7e8a898121c63c1885f |
| c3540 | 298465b9863f54b57473272da16649dc | r8_s1196 | 2b1811a9557860eb925de3be5d6866bd |
| c5315 | 20ae4f287d0a59aee02d8bcc39b411b8 | r8_s13207 | 942e583967ca7893517e0aa5d1d82a1e |
| c6288 | 8e912b2524d6e107d53cd1ce856006b3 | r8_s1423 | 79822d5a1b0bd80eca47167703509877 |
| c7552 | 1b20669a5e521fd0ffc2675ce279b283 | r8_s15850 | fd777117609b155e9776de1e9ba3e751 |
| r8_b04 | 84cde567d9ae62611703a0c60d77ac9f | r8_s5378 | aec2b158f9f10c91f13ec3cad3b80801 |
| r8_b07 | ee821c834acbb63f890801fd7eca2407 | r8_s641 | d56b099d5d0513aa3c65677127de8147 |
| r8_b11 | 08f63387a8101d9829a4585372d7e446 | r8_s9234 | be608c1f7c22d99cab50be22e9ad715f |
| r8_b12 | 3db86fec3ba5f368965586665902baf4 | | |

## 9. Next step

The coverage question now has a confirmed yes; the open question is cost. In order: (a) measure
adaptation seed variance (3 seeds on the techmap set) so the strict-vs-recipe difference has an
error bar; (b) cut adaptation time (reuse the screen's cubes, 100 steps, no determinism mode, skip
circuits with fewer than ~20 hard faults) and re-test C2 and C3 under a registered runtime limit;
(c) a new-design test (ITC'99 b15 / b17, ISCAS-89 s35932 / s38417) once the cost is down.
