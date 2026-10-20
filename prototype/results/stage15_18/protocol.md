# Stages 15 to 18: protocol (registered before any result of these stages)

Starting commit: `b4d7388` (Stage 14 report). Box: Kaggle, 2 x Tesla T4, 4 vCPU, the same Yosys
build (OSS CAD Suite 2026-10-10) as Stages 13 and 14. Anchor checkpoint for every adaptation:
Z = `results/stage10/ckpt/ppo_det_240_s0_at160.pt` (md5 `b1112bfbb4c1b37239a855167303277d`).

Written while the Stage 15 ablation's first adaptation runs were starting and before any of
them finished, before any Stage 17 screen, and before any Stage 15-18 search result.

## Stage 15: fast adaptation

**Ablation.** Techmap netlists, strict wire-disjoint adaptation, seed 0, on the six circuits that
hold 69% of the techmap escalated faults: c3540, c6288, c7552, r8_b04, r8_b14, r8_s15850
(2,333 of 3,397). Configurations (`box/stage15_ablation_lane.sh`):

| id | steps | determinism | adapt_val | snapshots selection sees |
|---|---|---|---|---|
| L300on | 300 | on | 400 | 0, 50, ..., 300 (Stage 14's recipe exactly, incl. gate statistics) |
| F300on | 300 | on | 150 | 0, final |
| F300off | 300 | off | 150 | 0, final |
| F100on | 100 | on | 150 | 0, final |
| F100off | 100 | off | 150 | 0, final |
| F50off | 50 | off | 150 | 0, final |
| F25off | 25 | off | 150 | 0, final |

All: lr 3e-4, batch 32, max_train 4,000, AdamW, clip 1.0, care-bit loss, selection by adapt_val
1-shot detection then care-BCE, Z kept if nothing beats it. Cubes come from the screen record or
the validated cache (fast configs); only faults the run touches are encoded.

Measured per run: adapt_prep / train / eval / gate seconds, and on the circuit's escalated faults
(`scripts/stage15_proxy.py`) the adapted model's own pre-search: 1-shot detection and 33-lane
detection (model vector + 32 flips), the first thing Sba / Sbsa do with the model. The full guided
search is run only for the configuration kept. Because the proxy reads techmap escalated faults,
the techmap set is the development set of Stage 15; the gates netlists and the new designs are not
read until the recipe is frozen.

L300on must reproduce Stage 14's strict checkpoints (`results/stage14/ckpt/<c>_strict.pt`) bit for
bit; that checks that the new data path (cubes from cache, lazy encoding) changes nothing.

**Selection rule (fixed now).** Among the six F configurations, keep the one with the smallest total
adaptation time (prep + train + eval, summed over the six circuits) whose pooled 33-lane escalated
detection is at least L300on's minus 23 faults (1% of 2,333) AND whose pooled 1-shot detection is at
least L300on's minus 23. If none qualifies, keep F300off. Ties in time (within 5%) go to more steps.

**Selective adaptation (fixed now, from Stage 14's techmap discovery numbers only).** Strict
adaptation's gain over its frozen twin on the techmap escalated faults was Sba_strict - Sb =
2,078 - 1,941 = 137 and Sbsa_strict - Sbs = 2,068 - 2,001 = 67 faults out of 3,397, i.e.
Delta = (137 + 67) / (2 x 3,397) = 0.030 extra detections per escalated fault. Adapting a circuit is
worth its fixed cost only if it is expected to buy at least one fault: n_escalated x Delta >= 1, so
**K_min = ceil(1 / 0.030) = 34**. A circuit is adapted iff n_escalated >= 34 AND its strict pool has
at least 500 faults. Otherwise every adapted method runs its frozen twin with Z (Sba -> Sb,
Sbsa -> Sbs, SbsaX -> SbsX) and adaptation time is 0. Both quantities are known after the screen,
before any method runs.

Unseen-suite circuits this selects (screen counts from Stage 13 addendum A / Stage 14 addendum B):

* techmap (13 adapted): c2670 66, c3540 346, c5315 85, c6288 489, c7552 343, r8_b04 112, r8_b07 78,
  r8_b11 327, r8_b14 696, r8_s13207 92, r8_s1423 37, r8_s15850 347, r8_s9234 309.
  Frozen twin: r8_b12 30, r8_s1196 24, r8_s5378 10, r8_s641 6 (and the six cores with none).
* gates (10 adapted): c3540 189, c6288 272, c7552 146, r8_b04 55, r8_b07 34, r8_b12 46, r8_b14 1,203,
  r8_s13207 48, r8_s15850 50, r8_s9234 72. Frozen twin: c2670 3, c5315 17, r8_b11 17, r8_s1196 30,
  r8_s1423 4, r8_s1488 1, r8_s5378 1, r8_s641 2.

**Runtime accounting.** screen_ms (M0@10 over every screened fault, common to all selective
methods), adapt_prep_ms, adapt_train_ms, adapt_eval_ms, search_inference_ms (escalated faults:
screen re-check + pre-search + inference + guided PODEM + verification), total_e2e_ms = the sum.
Ratios are reported against SC both with the screen in both numerator and denominator (end to end)
and in Stage 14's convention. Legacy cube re-derivation (old screens kept no care mask) is reported
separately and is not part of the pipeline's time.

## Stage 16: three adaptation seeds

Seeds 0, 1, 2 (each changes the 90/10 wire split, the train / val sample and the batch order), the
Stage 15 recipe, strict, both flows, every circuit the K_min rule adapts. Each seed's checkpoint and
log is saved with an `_s<seed>` suffix and its md5.

Methods per seed: Sba_strict, Sbsa_strict, SbsaX_strict on every escalated fault of the 23 unseen
circuits (frozen twins where not adapted). Seed-independent baselines M0, SC, SCX, Sb, Sbs, SbsX are
reused from Stage 13 / 14 per-fault records after a reproduction check (a rerun of SC and Sbs on a
subset must match status and search counts exactly); gates SbsX, which Stage 14 did not run, is run
on the frozen-twin circuits.

Search memo (exact, `scripts/stage15_bench.py`): two methods whose escalation search is the same
call (same PODEM kind, guidance model, tie-break, hard rule and remaining budget: SbsaX and Sbsa,
SCX and SC, SbsX and Sbs) share one search when both reach it, and the record carries the measured
time of that search. Checked against Stage 14's unmemoised SbsaX records before use.

Reported per seed: detected escalated faults; McNemar (exact binomial, two-sided) A-only / B-only vs
SC (33-lane methods) and vs SCX (SbsaX_strict); mean, std, min, max over seeds; the per-fault
majority vote (detected in >= 2 of 3 seeds) vs SC / SCX; circuit-level tests over circuits with at
least one discordant fault (Wilcoxon signed-rank and sign test on per-circuit A-only minus B-only)
and a circuit-cluster bootstrap (10,000 resamples) of the pooled difference.

Stability verdict per method (fixed now): **stable** if A-only > B-only and p < 0.05 in all three
seeds; **mostly stable** if in two; otherwise **not stable**. The techmap set is partly development
data (Stage 15 chose the recipe on its proxy), so the gates set is the cleaner of the two and both
are reported separately and pooled.

## Stage 17: genuinely new designs

**Designs** (`src/new17.py`, raw files vendored in `circuits/new17/raw/`, md5 checked on build),
from https://pld.ttu.ee/~maksim/benchmarks/ (the mirror R8 came from), full-scan combinational
cores via `real8.fullscan` (Q = DFF(D) cut; not sequential ATPG):

| design | suite | raw md5 | techmap nodes / PIs / depth / faults | gates nodes / PIs / depth / faults |
|---|---|---|---|---|
| b15_1 | ITC'99 | a845771fec33e279859d13eb95a0d155 | 16,220 / 485 / 85 / 53,918 | 7,632 / 485 / 55 / 30,582 |
| b17 | ITC'99 | a94cb3de3a75dec32ad4a11d1f3b1b4c | 50,281 / 1,452 / 167 / 167,280 | 25,246 / 1,452 / 105 / 102,598 |
| s35932 | ISCAS-89 | e27fabc1205948730c376748efb66d04 | 23,078 / 1,763 / 32 / 77,012 | 9,513 / 1,763 / 9 / 31,500 |
| s38417 | ISCAS-89 | cb62c3afb7c60a2b265cb18a5fe91224 | 17,638 / 1,664 / 49 / 57,278 | 11,746 / 1,664 / 23 / 40,430 |

b15 itself is not on the mirror (HTTP 404); b15_1 is the suite's re-synthesized b15 and the only b15
there. b17 is three b15 cores plus glue, so b15_1 and b17 share a design family; both are new to
every earlier stage. b20 / b21 / b22 were excluded (copies of b14, which is in R8). Every netlist
matched its core's .bench on 4,096 random patterns at every output (`results/stage15_18/designs.json`).

**Flows**: techmap and gates (Yosys, the same scripts as Stages 13 and 14). Both are primary and pooled.

**Fault universe**: every design has more than 10,000 uncollapsed faults per flow, so each is screened
on a fixed sample of exactly 10,000 fault indices per flow,
`sorted(random.Random(17).sample(range(F), 10000))` over `fault.enumerate_faults(g)` (the header of
every screen file records F, the sample size and the md5 of the index list). Total 80,000 faults.

**Screen**: M0@10 (PODEM, level backtrace, 10 backtracks, 60 s timeout), every DETECTED cube verified
with 0-fill and 1-fill, care mask kept (`scripts/stage15_screen.py`). Escalated = screen ABORTED;
adaptation pool = screen DETECTED (strict: minus every wire carrying an escalated fault).

**Methods** (200 backtracks total, tau 0.1, 32 flips, 60 s timeout): M0@200, SC, SCX, Sb, Sbs, SbsX,
and with the Stage 15 recipe for seeds 0, 1, 2: Sba_strict, Sbsa_strict, SbsaX_strict. Same K_min rule.

**Primary hypotheses** (Bonferroni over three, alpha = 0.0167; pooled over the 4 designs x 2 flows;
majority vote over the three seeds for adapted methods, two-sided exact McNemar):

* **N1** Sbsa_strict detects more escalated faults than SC. Confirmed iff p < 0.0167 on the majority
  vote AND A-only > B-only in every seed.
* **N2** SbsaX_strict detects more than SCX (66 vs 66 simulations). Same criterion.
* **N3** Sbs (frozen Z, no adaptation) detects more than SC. Confirmed iff p < 0.0167.

**Secondary** (reported, not confirmatory): Sba_strict vs SC; adaptation gain Sbsa_strict vs Sbs;
per design and per flow; whole-sample coverage; circuit-level sign test over the 8 design-flows;
backtracks / implications; runtime **N4**: Sbsa_strict end to end (screen + adaptation + search) at
most 1.5x SC end to end on the new designs. Every DETECTED result verified by exact simulation (0-fill
and 1-fill for cubes, the full vector for pre-search hits); DETECTED-vs-PROVEN_UNTESTABLE
contradictions across methods counted and reported (must be 0).

The Stage 15 recipe enters this protocol by an addendum committed after the ablation and before any
Stage 16 search or any Stage 17 adaptation.

## Addendum A: the Stage 15 recipe (committed after the ablation, before any Stage 16 search and any Stage 17 adaptation)

The registered rule applied to `results/stage15_18/ablation.md` (techmap, strict, seed 0, 2,333 escalated
faults): L300on (Stage 14's recipe) 290 1-shot / 984 33-lane; qualifying within 23 on both: F300on (294 / 976)
and F300off (316 / 976); F100on / F100off (365 / 886-887), F50off (201 / 744), F25off (181 / 715) do not
(the 33-lane loss is concentrated on c6288 and c3540). Kept: **F300off**, the cheaper qualifier
(2,020 s vs 3,030 s summed over the six circuits).

Frozen recipe for Stages 16 and 17: strict wire-disjoint pool, 300 steps, batch 32, AdamW lr 3e-4, clip 1.0,
care-bit loss, max_train 4,000, adapt_val 150, snapshots at steps 0 and 300 (Z kept if the adapted snapshot
does not beat it on adapt_val 1-shot detection, then care-BCE), PyTorch default (non-deterministic) CUDA
kernels, no gate statistics:

    --steps 300 --det off --max-val 150 --eval-at 0,final

Seed 0 runs with a cold feature cache, seeds 1 and 2 warm. L300on reproduced all six of Stage 14's strict
checkpoints bit for bit (weights), so the new data path is exact.

## Addendum B: Stage 17 bench sample (committed before any Stage 17 adapted search and before any Stage 17 search outcome was read)

The N17 screens (registered universe: 10,000 faults per design and flow) left far more faults open than the
unseen suite: escalated b15_1 1,200 / 1,031 (techmap / gates), b17 2,139 / 1,359, s35932 987 / 47,
s38417 272 / 221; 7,256 in all. The first frozen-baseline bench shards measured 1.3 s (b15_1 gates) and
2.8 s (b15_1 techmap) per fault for two searches; the registered methods need about ten searches per fault,
which on b17 techmap alone (50k nodes) is more CPU time than the session has. So the Stage 17 benches run on
a fixed sample of **at most 400 escalated faults per design and flow** (`stage15_common.esc_cap`:
`sorted(random.Random(f"stage17:{c}:{flow}").sample(esc, 400))`, every method and seed on the same faults):
400 + 400 + 400 + 272 (techmap) and 400 + 400 + 47 + 221 (gates) = **2,540 escalated faults**.

Nothing else changes: the screen universe, adaptation (pool = all screen-detected faults of the 10,000;
every design-flow has >= 34 escalated faults and a pool >= 500, so all eight are adapted), the recipe
(addendum A), the methods and N1-N3 with their tests. Whole-sample coverage is reported by scaling each
method's detection rate on the sample to the design-flow's escalated count. Priority if time runs short:
SC / SCX / Sbs / SbsX and the three seeds of Sba / Sbsa / SbsaX first; M0 and Sb (not in N1-N3) last.

At the time of this commit, two uncapped frozen-baseline shards (tag n17_base, b15_1) had run; their
outcomes were not read, and the report does not use them. The other uncapped baseline jobs are cancelled
(`box/jobs15/01_cancel_n17_uncapped.job`).
