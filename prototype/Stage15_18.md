# Stages 15 to 18 — fast adaptation, seed stability, new designs, final benchmark

## 0. The answer

Starting point: Stage 14 (`b4d7388`). Protocol `results/stage15_18/protocol.md` (`e2ba273`, registered
before any Stage 15-18 result), addendum A (the Stage 15 recipe, `1e3238a`) and addendum B (the Stage 17
bench sample, `43f9d2b`), each committed before the results it governs.

1. **Cost: halfway.** The new data path reproduces Stage 14's adapted checkpoints bit for bit and cuts
   example preparation from 125-412 s to 4-6 s per circuit. Dropping deterministic kernels, Stage 14's
   seven validation passes and the unused gate statistics, and skipping circuits with fewer than 34 hard
   faults, cut adaptation 2.3x on the development circuits and 4.2x on the gates suite, with no coverage
   loss (seed 0's full search matches Stage 14's slow recipe: 2,074 / 2,073 vs 2,078 / 2,068). End to
   end the adapted flow is now 1.5x to 1.7x SC (Stage 14: 1.9x to 3.4x). The registered target
   (<= 1.35x to 1.5x) was **not** met: 300 launch-bound training steps are the floor, and 100 steps
   lose ~97 hard faults on c6288 / c3540.
2. **Stability: yes.** With three independent adaptation seeds, on the 23-circuit unseen suite (both
   flows, 5,587 hard faults), Sbsa_strict beats SC (345 / 168 majority vote, p = 4e-15), SbsaX_strict
   beats SCX (282 / 90, p = 4e-24) and Sba_strict beats SC (364 / 228, p = 3e-8), each significantly in
   **every** seed, and across circuits (Wilcoxon p = 0.015 / 0.00056 / 0.028; circuit-cluster bootstrap
   intervals above 0). Seed spread is 5 to 46 faults, a third to a sixth of the gap. The one soft spot:
   Sbsa_strict on techmap alone misses p < 0.05 in seed 1 (0.12).
3. **Generalization: yes for the adapted pipeline, no for the frozen model.** On four genuinely new
   designs (ITC'99 b15_1 and b17, ISCAS-89 s35932 and s38417, up to 50,281 nodes, both flows), the
   registered primaries **N1** (Sbsa_strict > SC: 291 / 192, p = 7.7e-6, every seed) and **N2**
   (SbsaX_strict > SCX: 283 / 174, p = 3.9e-7, every seed, 6 of 6 informative design-flows) are
   **confirmed**; **N3** (frozen Sbs > SC: 245 / 284) is **not**. Whole-design coverage rises 0.3 to 0.8
   points. The gain lives in the ITC'99 designs (b15_1 both flows, b17 techmap); on s38417 adaptation
   is flat to slightly negative and on s35932 every method finds the same faults.

Correctness held throughout: 103,721 Stage 15-17 method records, 0 UNRESOLVED, 0
DETECTED-vs-PROVEN_UNTESTABLE contradictions, every DETECTED cube verified by exact 0-fill and 1-fill
simulation (pre-search hits are full vectors, verified by exact simulation), the reused SC / SCX records
reproduced on all 5,442 adapted-circuit faults, and the search memo matched unmemoised runs exactly.

## 1. What was built

All Stage 15-18 code is new or an opt-in extension; every Stage 13 / 14 method runs unchanged.

* `src/hybrid_podem.py`: `SolveResult.care`, the cube's care mask (one char per PI in `pi_order`,
  DETECTED only). The search already produced it; Stage 14 dropped it and had to re-run PODEM to
  rebuild adaptation targets. The 73 Stage 13 / 14 tests pass with it.
* `scripts/stage15_adapt.py`: Stage 14's adaptation with each source of waste switchable: cubes read
  from the screen record or a validated cache (`build/stage15/adapt_cache/<c>_<flow>_<strict>.pt`,
  rejected when circuit, netlist md5, screen md5, fast limit, strict or data version differ), features
  encoded only for faults the pre-drawn batch sequence touches, `--det on|off`, `--steps`,
  `--eval-at`, `--max-val`, gate statistics only with `--compute-gate`. Batches are drawn in Stage 14's
  order, so Stage 14's recipe is reproducible through it (checked: bit-exact, section 2).
* `scripts/stage15_bench.py`: Stage 14's bench for any circuit and screen, plus M0 and an exact
  search memo. Methods that differ only in their pre-search (SbsaX / Sbsa, SCX / SC, SbsX / Sbs)
  run the same escalation search, so the second one reuses the first one's result and is charged
  its measured time. Checked against Stage 14's unmemoised records: 244 gates faults x 5 methods,
  0 differences in status, backtracks, decisions or vector.
* `scripts/stage15_screen.py` (screen with care masks and a registered fault sample),
  `scripts/stage15_proxy.py` (the adapted model's own pre-search on escalated faults),
  `scripts/stage15_common.py` (circuits, screens, the Stage 17 sample), `scripts/stage15_make_jobs.py`,
  `scripts/stage15_ablation_report.py`, `scripts/stage17_designs.py`, `scripts/stage18_report.py`.
* `src/new17.py`: the four new designs (section 4).
* Box: `box/q15_worker.sh` (job queue with `# needs:` dependencies), `box/feeder15.sh` (a job file
  pushed to main is queued on the box within a minute), `box/pusher15.sh`, `box/mon15.sh`,
  `box/box2_bootstrap15.sh`.
* `results/stage15_18/protocol.md`: the registration and addenda A (recipe) and B (Stage 17 sample).

## 2. Stage 15: adaptation cost

### 2.1 Where Stage 14's time went

Stage 14's strict adaptation cost 6,732 s on techmap (17 circuits) and 5,347 s on gates (18 circuits):
cube re-derivation by PODEM (1,477 s / 1,281 s), 300 deterministic steps (4,473 s / 3,405 s), seven
400-fault validation passes (433 s / 350 s) and gate statistics nobody used (349 s / 311 s), on every
circuit with an escalated fault, including five with fewer than 7.

### 2.2 Ablation (techmap, strict, seed 0, the six circuits with 2,333 of the 3,397 escalated faults)

| config | steps | det | val | prep s | train s | eval s | adapt s | escalated 1-shot | escalated 33-lane |
|---|---|---|---|---|---|---|---|---|---|
| L300on (Stage 14's recipe) | 300 | on | 400 | 17.8 (+965.0 PODEM cubes) | 2,958.1 | 319.3 | 3,295.2 + 305.1 gate | 290 | 984 |
| F300on | 300 | on | 150 | 19.4 | 2,968.0 | 42.7 | 3,030.2 | 294 | 976 |
| **F300off (kept)** | 300 | off | 150 | 19.2 | 1,979.2 | 21.8 | **2,020.1** | **316** | **976** |
| F100on | 100 | on | 150 | 11.8 | 1,041.0 | 41.9 | 1,094.6 | 365 | 886 |
| F100off | 100 | off | 150 | 12.6 | 645.7 | 23.0 | 681.3 | 365 | 887 |
| F50off | 50 | off | 150 | 7.4 | 323.2 | 21.6 | 352.3 | 201 | 744 |
| F25off | 25 | off | 150 | 4.6 | 162.5 | 22.2 | 189.4 | 181 | 715 |
| Z (frozen, no adaptation) | | | | | | | 0 | 139 | 640 |

(`results/stage15_18/ablation.md` has the per-circuit rows.) What it shows:

* **The new data path is exact and almost free.** L300on reproduced all six of Stage 14's strict
  checkpoints bit for bit (weights, `state_sha256`). Preparing 4,025 examples takes 4 to 6 s per circuit
  once cubes are kept, against 125 s (c6288) to 412 s (r8_b14) for Stage 14's PODEM re-derivation.
* **Determinism is a pure cost.** Off vs on at 300 steps: 1.50x faster training (1,979 vs 2,968 s),
  same 33-lane detection (976 vs 976).
* **Steps are not.** 100 steps is 3x cheaper again but finds 97 to 98 fewer escalated faults with its
  33 vectors than Stage 14's recipe, almost all on c6288 (471 -> 405) and c3540 (167 -> 137); on r8_b14
  and c7552 100 steps is as good as 300. 50 and 25 steps lose 240 to 270. Its higher 1-shot count (365) does not make up for it: the 33
  vectors are what the search sees.
* The registered rule (cheapest config within 23 faults of L300on on both measures) kept **F300off**.
  Adaptation per circuit fell 2.26x on these six (4,565 s with cube rebuild and gate statistics ->
  2,020 s). The 4x-8x target was not reached: training steps are the floor, and they are
  launch-bound (sequential topological sweeps), so they do not shrink with batch size or GPU speed.

### 2.3 Selective adaptation

K_min = 34 escalated faults (registered from Stage 14's techmap gain of 0.030 extra detections per
escalated fault: adapt only where at least one fault is expected). 13 techmap and 10 gates circuits
are adapted; the other circuits run the frozen twin at zero adaptation cost.

### 2.4 Runtime with the kept recipe (Stage 16, all 23 circuits, 3 seeds)

Single-thread CPU per process, 4 processes on 4 vCPUs (adaptation launch-bound on a T4 next to the
benches). End to end = M0@10 screen over every fault + adaptation + escalated search and inference.

| set | SC end to end s | adaptation s (seeds 0 / 1 / 2) | Sbsa_strict end to end x SC | Stage 14 (strict, same convention) |
|---|---|---|---|---|
| techmap (178,024 faults) | 8,473 | 4,483 / 3,650 / 4,852 | 1.60 / 1.51 / 1.66 | ~1.9 |
| gates (103,164 faults) | 2,393 | 1,318 / 1,172 / 1,326 | 1.66 / 1.61 / 1.68 | 3.35 |

Search + inference alone stays at 1.6x to 1.8x SC's escalated search (one forward pass and a guided
search per hard fault), which is small next to the screen. Adaptation on gates fell 4.2x (5,347 s ->
1,272 s mean), on techmap 1.5x (6,732 s -> 4,328 s; techmap has the deep circuits, c6288 at 240 levels
and r8_b14, where 300 steps cost 600 to 700 s each). **Cost verdict: halfway.** The end-to-end
overhead fell from 3.35x to 1.65x on gates and from ~1.9x to ~1.6x on techmap, but the registered
target of <= 1.35x to 1.50x SC was reached only by seed 1 on techmap (1.51x), not by the recipe.

## 3. Stage 16: three adaptation seeds

Seeds 0, 1, 2 (each changes the wire split, the train / val sample and the batch order), the F300off
recipe, strict, both flows. Seed-independent baselines are Stage 13 / 14's records; the seed-0 pass
re-ran SC and SCX on every adapted circuit and reproduced Stage 14 on all 3,327 techmap and 2,115
gates faults (0 status differences). The fast recipe also matches Stage 14's slow one on the full
search: seed 0 techmap Sba_strict 2,074 / Sbsa_strict 2,073 vs Stage 14's 2,078 / 2,068.

### 3.1 Detected escalated faults

| method | techmap s0 / s1 / s2 | mean +- std | gates s0 / s1 / s2 | mean +- std |
|---|---|---|---|---|
| SC | 1,986 | | 1,601 | |
| SCX | 2,045 | | 1,631 | |
| Sb | 1,941 | | 1,582 | |
| Sbs | 2,001 | | 1,617 | |
| Sba_strict | 2,074 / 2,021 / 2,044 | 2,046.3 +- 26.6 | 1,650 / 1,641 / 1,641 | 1,644.0 +- 5.2 |
| Sbsa_strict | 2,073 / 2,011 / 2,018 | 2,034.0 +- 34.0 | 1,716 / 1,691 / 1,702 | 1,703.0 +- 12.5 |
| SbsaX_strict | 2,119 / 2,089 / 2,085 | 2,097.7 +- 18.6 | 1,753 / 1,738 / 1,756 | 1,749.0 +- 9.6 |

Every adapted method is above its baseline in every seed on both flows (SbsaX_strict vs SCX's 2,045 /
1,631; the others vs SC's 1,986 / 1,601).

### 3.2 Paired tests (A-only / B-only, exact two-sided McNemar)

| A vs B | set | seed 0 | seed 1 | seed 2 | majority vote | circuits + / - / 0 | Wilcoxon p | cluster bootstrap 95% CI | verdict |
|---|---|---|---|---|---|---|---|---|---|
| Sbsa_strict vs SC | techmap | 162 / 75, p=2e-8 | 132 / 107, p=0.12 | 132 / 100, p=0.042 | 135 / 91, p=0.004 | 9 / 4 / 4 | 0.18 | [-1, 97] | mostly stable |
| | gates | 207 / 92, p=3e-11 | 210 / 120, p=8e-7 | 200 / 99, p=5e-9 | 210 / 77, p=2e-15 | 7 / 2 / 9 | 0.098 | [7, 304] | stable |
| | **pooled** | 369 / 167, p=2e-18 | 342 / 227, p=2e-6 | 332 / 199, p=9e-9 | 345 / 168, p=4e-15 | 16 / 6 / 13 | **0.015** | [37, 358] | **stable** |
| SbsaX_strict vs SCX | techmap | 115 / 41, p=3e-9 | 94 / 50, p=3e-4 | 91 / 51, p=1e-3 | 93 / 43, p=2e-5 | 10 / 2 / 5 | 0.0098 | [16, 91] | stable |
| | gates | 184 / 62, p=3e-15 | 187 / 80, p=5e-11 | 179 / 54, p=8e-17 | 189 / 47, p=2e-21 | 7 / 2 / 9 | 0.02 | [23, 304] | stable |
| | **pooled** | 299 / 103, p=3e-23 | 281 / 130, p=7e-14 | 270 / 105, p=7e-18 | 282 / 90, p=4e-24 | 17 / 4 / 14 | **0.00056** | [65, 363] | **stable** |
| Sba_strict vs SC | techmap | 168 / 80, p=2e-8 | 148 / 113, p=0.035 | 140 / 82, p=1e-4 | 149 / 86, p=5e-5 | 9 / 3 / 5 | 0.18 | [1, 139] | stable |
| | gates | 211 / 162, p=0.013 | 217 / 177, p=0.049 | 204 / 164, p=0.042 | 215 / 142, p=1e-4 | 7 / 3 / 8 | 0.15 | [-11, 178] | stable |
| | pooled | 379 / 242, p=4e-8 | 365 / 290, p=0.004 | 344 / 246, p=6e-5 | 364 / 228, p=3e-8 | 16 / 6 / 13 | 0.028 | [28, 264] | stable |
| Sbs vs SC (frozen Z) | pooled | 333 / 302, p=0.23 | | | | 11 / 8 / 16 | 0.64 | [-58, 134] | (no adaptation: no gain) |

**Stability verdict: yes.** All three adapted methods beat their classical baseline in every seed on
the pooled set and on gates, and the circuit-level tests agree on the pooled set (Wilcoxon p = 0.015
for Sbsa_strict, 0.00056 for SbsaX_strict; the circuit-cluster bootstrap interval excludes 0 for all
three). On techmap alone, Sbsa_strict misses p < 0.05 in seed 1 (0.12) and its bootstrap interval
touches 0, so the techmap win for that method is "mostly stable". The seed-to-seed spread (std 5 to 34
faults) is a third to a sixth of the gap to SC, so Stage 14's single draw was not a lucky one. Frozen
Z (Sbs) does not beat SC: the gain is the adaptation.

## 4. Stage 17: genuinely new designs

### 4.1 Designs and fault universe (registered before any screen)

Full-scan combinational cores (`real8.fullscan`: Q = DFF(D) cut, Q a pseudo-primary input, D a
pseudo-primary output; **not** sequential time-frame ATPG) of four designs no earlier stage touched,
from the Tallinn mirror R8 came from. Every netlist matched its core's `.bench` on 4,096 random
patterns at every output.

| design | suite | techmap nodes / PIs / depth / faults | gates nodes / PIs / depth / faults |
|---|---|---|---|
| b15_1 (b15 is not on the mirror; the suite's re-synthesized b15) | ITC'99 | 16,220 / 485 / 85 / 53,918 | 7,632 / 485 / 55 / 30,582 |
| b17 (three b15 cores + glue) | ITC'99 | 50,281 / 1,452 / 167 / 167,280 | 25,246 / 1,452 / 105 / 102,598 |
| s35932 | ISCAS-89 | 23,078 / 1,763 / 32 / 77,012 | 9,513 / 1,763 / 9 / 31,500 |
| s38417 | ISCAS-89 | 17,638 / 1,664 / 49 / 57,278 | 11,746 / 1,664 / 23 / 40,430 |

Screened universe: a fixed sample of 10,000 faults per design and flow (seed 17), 80,000 in all.
The largest design is 4.5x the largest unseen-suite circuit (r8_b14, 11,197 nodes).

| | b15_1 tm | b17 tm | s35932 tm | s38417 tm | b15_1 g | b17 g | s35932 g | s38417 g |
|---|---|---|---|---|---|---|---|---|
| screen detected | 8,792 | 7,858 | 8,749 | 9,715 | 8,968 | 8,620 | 9,953 | 9,779 |
| proven untestable | 8 | 3 | 264 | 13 | 1 | 21 | 0 | 0 |
| escalated | 1,200 | 2,139 | 987 | 272 | 1,031 | 1,359 | 47 | 221 |
| benched (addendum B sample) | 400 | 400 | 400 | 272 | 400 | 400 | 47 | 221 |

The new designs are much harder than the unseen suite: 7,256 of 80,000 sampled faults (9.1%) escalate,
against 1.9% (techmap) and 2.1% (gates) there. Benching all of them with ten searches each did not
fit the session, so addendum B (committed before any Stage 17 outcome was read) fixed a sample of at
most 400 escalated faults per design-flow, 2,540 in all, the same for every method and seed. All eight
design-flows pass K_min, so all are adapted (24 adaptations: F300off, seeds 0 to 2).

### 4.2 Hard-fault detection per design (sampled escalated faults detected; adapted methods seed 0 / 1 / 2)

| design-flow | benched | M0@200 | SC | SCX | Sb | Sbs | SbsX | Sba_strict | Sbsa_strict | SbsaX_strict |
|---|---|---|---|---|---|---|---|---|---|---|
| b15_1 techmap | 400 | 135 | 242 | 244 | 192 | 200 | 202 | 310 / 275 / 236 | 312 / 276 / 241 | 312 / 276 / 241 |
| b17 techmap | 400 | 194 | 239 | 241 | 252 | 245 | 250 | 268 / 248 / 271 | 260 / 250 / 262 | 264 / 255 / 264 |
| s35932 techmap | 400 | 19 | 19 | 19 | 19 | 19 | 19 | 19 / 19 / 19 | 19 / 19 / 19 | 19 / 19 / 19 |
| s38417 techmap | 272 | 200 | 248 | 250 | 251 | 256 | 256 | 250 / 249 / 245 | 247 / 248 / 248 | 253 / 252 / 253 |
| b15_1 gates | 400 | 130 | 255 | 255 | 283 | 269 | 269 | 317 / 300 / 298 | 323 / 279 / 296 | 324 / 279 / 297 |
| b17 gates | 400 | 163 | 241 | 245 | 226 | 222 | 233 | 236 / 233 / 249 | 232 / 249 / 247 | 238 / 256 / 255 |
| s35932 gates | 47 | 47 | 47 | 47 | 47 | 47 | 47 | 47 / 47 / 47 | 47 / 47 / 47 | 47 / 47 / 47 |
| s38417 gates | 221 | 139 | 209 | 209 | 206 | 203 | 210 | 206 / 204 / 208 | 204 / 204 / 200 | 211 / 210 / 207 |
| **pooled** | **2,540** | 1,027 | **1,500** | **1,510** | 1,476 | 1,461 | 1,486 | 1,653 / 1,575 / 1,573 | **1,644 / 1,572 / 1,560** | **1,668 / 1,594 / 1,583** |

### 4.3 Registered hypotheses (pooled, 2,540 faults; majority vote over seeds; Bonferroni alpha 0.0167)

| | A vs B | seed 0 | seed 1 | seed 2 | majority vote | design-flows + / - / 0 | verdict |
|---|---|---|---|---|---|---|---|
| **N1** | Sbsa_strict vs SC | 328 / 184, p=2e-10 | 290 / 218, p=0.0016 | 281 / 221, p=0.0084 | 291 / 192, p=7.7e-6 | 4 / 1 / 3 | **CONFIRMED** |
| **N2** | SbsaX_strict vs SCX | 320 / 162, p=5e-13 | 282 / 198, p=1.5e-4 | 273 / 200, p=9e-4 | 283 / 174, p=3.9e-7 | 6 / 0 / 2 (sign p 0.031) | **CONFIRMED** |
| **N3** | Sbs (frozen Z) vs SC | 245 / 284, p=0.098 | | | | 3 / 3 / 2 | **NOT CONFIRMED** |
| secondary | Sba_strict vs SC | 335 / 182, p=2e-11 | 311 / 236, p=0.0015 | 303 / 230, p=0.0018 | 314 / 206, p=2.5e-6 | 4 / 2 / 2 | stable |

Detected (of 2,540): SC 1,500, SCX 1,510, Sbs 1,461, Sbsa_strict 1,644 / 1,572 / 1,560
(1,592.0 +- 45.4), SbsaX_strict 1,668 / 1,594 / 1,583 (1,615.0 +- 46.2), Sba_strict 1,653 / 1,575 / 1,573.
Circuit-cluster bootstrap (resampling the 8 design-flows) of the majority-vote difference: Sbsa_strict
- SC [+9, +207], SbsaX_strict - SCX [+26, +212], both above 0.

What the per-design table shows, and the honest limits of N1 / N2:

* **The gain lives in the ITC'99 family.** b15_1 (both flows) and b17 techmap carry it: b15_1 gates
  Sbsa_strict 323 / 279 / 296 vs SC 255, b15_1 techmap 312 / 276 / 241 vs 242, b17 techmap 260 / 250 / 262
  vs 239. b17 gates is flat (232 / 249 / 247 vs 241). On the ISCAS-89 designs adaptation does not help:
  s38417 is flat to slightly down (techmap 247 / 248 / 248 vs 248; gates 204 / 204 / 200 vs 209), and on
  s35932 every method finds exactly the same faults (19 of 400 techmap, 47 of 47 gates; the rest look
  untestable: 264 of its screened techmap faults were already proven so).
* **Seed variance is larger on new designs** (std 45 of 2,540 vs 5 to 34 of ~2,200 to 3,400 in Stage
  16), mostly b15_1 techmap (seed 2 gains nothing there). Every seed still beats SC pooled.
* **Frozen Z does not transfer** (N3 fails, 245 / 284): on new designs the model must be adapted.

### 4.4 Coverage and runtime

Whole-sample coverage (screen detected + escalated detected, each design-flow's sample rate scaled to
its full escalated count; 40,000 screened faults per flow):

| flow | M0@200 | SC | SCX | Sbs | Sba_strict (s0 / s1 / s2) | Sbsa_strict | SbsaX_strict |
|---|---|---|---|---|---|---|---|
| techmap | 92.01 | 93.53 | 93.58 | 93.32 | 94.44 / 93.90 / 93.91 | 94.34 / 93.93 / 93.83 | 94.40 / 94.01 / 93.87 |
| gates | 95.99 | 97.63 | 97.66 | 97.54 | 97.98 / 97.84 / 97.97 | 97.98 / 97.84 / 97.92 | 98.05 / 97.92 / 98.02 |

So adaptation adds 0.3 to 0.8 points of whole-design coverage on the new designs (vs 0.02 to 0.1 on
the unseen suite), because they leave ten times more faults to the escalation.

Runtime (single-thread CPU per process; end to end = screen of the 40,000 + adaptation + search and
inference on the benched escalated faults; the search term covers the 2,540 benched faults, not all
7,256, which flatters every method's search time equally but makes adaptation weigh more):

| flow | SC end to end s | Sbsa_strict adaptation s (s0 / s1 / s2) | Sbsa_strict end to end x SC |
|---|---|---|---|
| techmap | 11,641 | 7,560 / 5,967 / 7,107 | 1.74 / 1.65 / 1.72 |
| gates | 6,495 | 2,772 / 3,491 / 3,524 | 1.47 / 1.58 / 1.59 |

The screen kept its care masks, so the one-time PODEM cube rebuild that old screens needed (4,894 s on
Stage 16 techmap, 1,880 s on gates) is 4 s on the new designs.

**N4 (registered secondary, <= 1.5x SC end to end): not met** except gates seed 0 (1.47x). b17 techmap
adaptation alone took ~3,700 s per seed (50k nodes, 167 levels, 12 s per training step).

## 5. Stage 18: master scorecard

Coverage = detected / all faults of the set (untestable and aborted stay in the denominator). Hard
faults = the faults the M0@10 screen leaves open; every difference between the selective methods
lives there. Adapted methods: mean over seeds 0 to 2. Runtime: end to end incl. screen and adaptation.

| tier | faults (hard) | M0@200 | SC | SCX | frozen Sb / Sbs | Sbsa_strict | SbsaX_strict | adapted end to end x SC |
|---|---|---|---|---|---|---|---|---|
| 1 familiar (Stage 13 dev + confirmation) | 12,798 | 94.62 | 97.88 | | Sb 99.53 | not run (Z was trained here) | | (Sb 0.92x PODEM time, Stage 13) |
| 2 unseen suite, techmap (Stage 16) | 178,024 (3,397) | 98.573 | 98.870 | 98.903 | 98.845 / 98.878 | 98.897 | 98.933 | 1.51-1.66 |
| 2 unseen suite, gates (Stage 16) | 103,164 (2,190) | | 99.313 | 99.342 | 99.294 / 99.328 | 99.412 | 99.456 | 1.61-1.68 |
| 3 new designs, techmap (Stage 17) | 40,000 sampled (4,598) | 92.01 | 93.53 | 93.58 | 93.34 / 93.32 | 94.03 | 94.10 | 1.65-1.74 |
| 3 new designs, gates (Stage 17) | 40,000 sampled (2,658) | 95.99 | 97.63 | 97.66 | 97.68 / 97.54 | 97.91 | 97.99 | 1.47-1.59 |

Hard-fault detection: tier 2 pooled SC 3,587 of 5,587 (64.2%), Sbsa_strict 3,737 (66.9%), SCX 3,676,
SbsaX_strict 3,847 (68.9%); tier 3 SC 1,500 of 2,540 (59.1%), Sbsa_strict 1,592 (62.7%), SCX 1,510,
SbsaX_strict 1,615 (63.6%). Tier 3 coverage scales each design-flow's sample rate to its escalated
count. M0 was not run on tier 2 gates. Gates SbsX exists only on the frozen-twin circuits.

## 6. Limitations and negative results

* **The runtime target was missed.** 1.5x to 1.7x SC end to end, not <= 1.35x to 1.5x. Adaptation is
  launch-bound sequential topological sweeps; on b17 techmap (167 levels) 300 steps took ~3,700 s per
  seed. The ablation shows the step count cannot be cut. Untested levers: larger batches at fewer steps
  (the cost per step barely depends on batch size), CUDA graphs, and reusing one adaptation over the
  repeated ATPG runs a design goes through.
* **Break-even.** On the unseen suite the adapted flow pays ~1,270 s (gates) to ~4,330 s (techmap) of
  adaptation for +100 (gates) to +48 (techmap) hard faults over SC with Sbsa_strict (+118 / +53 for
  SbsaX_strict over SCX): 13 to 90 s per extra detected fault. SC cannot buy those faults with its own
  search (they abort at the same 200-backtrack budget); the fair alternative, a larger classical
  backtrack budget, was not run.
* **Stage 17 benched a sample** (2,540 of 7,256 hard faults, addendum B) for compute; coverage is scaled.
  The screened universe itself is a 10,000-fault sample per design-flow (registered).
* **Designs.** b15 is replaced by b15_1 (the only b15 on the mirror), and b17 contains b15 cores, so two
  of the four designs are one family, and that family carries the gain. With 8 design-flows (6 with
  any discordant fault) the circuit-level tests are weak (N1 sign test 4 / 1, p = 0.38; N2 6 / 0,
  p = 0.031).
* **Techmap Stage 16 is partly development data**: the recipe was chosen on six techmap circuits'
  escalated faults. Gates and the new designs were not read before the recipe was frozen.
* **Infrastructure.** Box 1's Kaggle session was recycled at ~18:00 UTC (the laptop's network dropped,
  so the notebook went idle); box 2 resumed from the committed queue state (`box/box2_bootstrap15.sh`),
  which made the feature cache cold again for the remaining seeds, so warm-cache timings are not
  separable. b17 techmap adaptation hit CUDA OOM while sharing a T4 and was rerun with the same recipe
  on a GPU of its own. Adaptation times were measured with 4 processes on 4 vCPUs, so they vary by
  seed (b15_1 techmap 874 to 1,921 s).
* **Python PODEM**, as in Stages 13 and 14: a compiled engine would make both the fixed inference cost
  and adaptation weigh more.

## 7. Reproduce

On a Kaggle 2 x T4 box with the repository, PyG 2.8.1 and Yosys (OSS CAD Suite 2026-10-10):

```
python -m pytest -q tests/test_hybrid_podem.py                      # 73 tests
python scripts/stage17_designs.py                                   # N17 cores, synthesis, equivalence
bash box/stage15_ablation_lane.sh 0 "r8_b14 c7552 c3540 r8_b04"     # Stage 15 ablation (lane 1: c6288 r8_s15850)
python scripts/stage15_proxy.py --circuit <c> --label <name>=<ckpt> ... --out abl_<c>
python scripts/stage15_ablation_report.py                           # -> results/stage15_18/ablation.md
python scripts/stage15_make_jobs.py s16 --recipe "--steps 300 --det off --max-val 150 --eval-at 0,final"
python scripts/stage15_make_jobs.py s17 --recipe "--steps 300 --det off --max-val 150 --eval-at 0,final"
bash box/q15_worker.sh w1 &   # x4, plus box/feeder15.sh: runs every box/jobs15/*.job
python scripts/stage18_report.py                                    # -> results/stage15_18/tables.md, summary.json
```

Every job that ran is a file in `box/jobs15/`; the queue logs are `results/stage15_18/logs_box*/worker.txt`.

## 8. Files

* Protocol and addenda: `results/stage15_18/protocol.md`. Designs: `results/stage15_18/designs.json`,
  `circuits/new17/`. Ablation: `results/stage15_18/ablation.{md,json}`, `proxy/`.
* Screens (with care masks): `results/stage15_18/screen/<flow>/n17_*.jsonl.gz`.
* Per-fault records: `results/stage15_18/runs/<tag>/*.jsonl.gz` (chk_memo, s16_s0..2, s16_frozen,
  n17cap_base, n17cap_base2, n17cap_s0..2; n17_base holds two uncapped shards the report does not use).
* Adaptation logs and checkpoints: `results/stage15_18/{adapt,ckpt}/<tag>/` (abl_*, s16, n17), md5 lists
  in `ckpt/s16/md5.txt` and `ckpt/n17/md5.txt`. Anchor Z: `results/stage10/ckpt/ppo_det_240_s0_at160.pt`
  (md5 `b1112bfbb4c1b37239a855167303277d`).
* Tables: `results/stage15_18/tables.md`; machine-readable `summary.json`. Box logs: `logs_box1/`, `logs_box2/`.

