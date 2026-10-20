# Stage 14 protocol (registered before any unseen-circuit Stage 14 run)

Written 2026-10-20 after the Phase 1 dev pass (`p1dev`) and one adaptation timing pilot
(c3540, 100 steps; it read only that circuit's adapt_val, never an escalated fault). No
Stage 14 method has been run on an unseen-circuit escalated fault when this file is committed.

## Fault sets

* **Unseen evaluation set**: the 3,397 faults of the 23 unseen circuits (5 held-out ISCAS-85 +
  18 R8 cores) that Stage 13's M0@10 screen left open (addendum A, `results/stage13/runs/u_*`).
  On every other fault all selective methods return the screen's result, so this set carries
  every possible difference. Stage 13's M0 / SC / Sb / S records on it are reused (all
  deterministic; Stage 14 re-runs SC and Sb in the same pass and must reproduce them).
* **Dev set** (Phase 1 selection only): the 688 escalated faults of Stage 13's dev lists
  (c432, c1355, c1908, c6288, c7552). c6288 / c7552 500-fault samples overlap the unseen set
  (23 escalated faults); results are also reported without c6288 / c7552.

## Frozen choices

* **Sbs** = M0@10 -> model vector + 32 flips -> SCOAP PODEM whose backtrace prefers the X input
  the model's vector already sets right, ties by SCOAP controllability, SCOAP side-input order
  in `_sensitise`, hard-gate rule **repair** (dev: Sbs_r 662 vs Sbs_a 660; Sb 663 vs Sb_a 658).
  Neural polarity on, tau 0.1, as in Sb. Budget 200 backtracks total, fast limit 10.
* **Adaptation** (identical for every circuit, chosen before any escalated-fault result):
  start from Z (`results/stage10/ckpt/ppo_det_240_s0_at160.pt`, md5 b1112bfb...), pool = faults
  M0@10 DETECTED, split by site 90/10 (seed 0), at most 4,000 train / 400 val faults sampled,
  `vector_loss` on care bits, AdamW lr 3e-4, weight decay 0, batch 32, **300 steps**, grad clip
  1.0, deterministic CUDA. Snapshot selection every 50 steps (step 0 = Z included) by adapt_val
  1-shot exact detection, ties by adapt_val care-BCE. Every circuit with at least one escalated
  fault is adapted (17 circuits).
* **Sba** = Sb's mechanism with the adapted model. **Sbsa** = Sbs's mechanism with the adapted
  model. **Sbsa_gated** = per circuit, Sbsa if the adapted model's 33-lane detection rate on
  adapt_val >= the rate of SC's 33 random vectors on adapt_val, else SC.
* Extended pre-search variants (SbsX, SbsaX: SC's 33 random vectors, then the model's 33) are
  NOT budget-matched and are reported separately, never in a registered comparison.

## Registered hypotheses (pooled over the 3,397 unseen escalated faults; exact two-sided McNemar)

| | claim | confirmed iff |
|---|---|---|
| H1 | Sbs detects more than Sb (SCOAP tie-break + side inputs fix Stage 13's handicap) | Sbs-only > Sb-only, p < 0.05 |
| H2 | per-circuit adaptation improves the model where it matters: Sba detects more than Sb (same mechanism, adapted weights) | Sba-only > Sb-only, p < 0.05 |
| H3 (primary) | adapted SmartPODEM beats the classical twin: Sbsa detects more than SC | Sbsa-only > SC-only, p < 0.05 |
| H3t-a | search + inference time (no adaptation) of Sbsa <= 1.10 x SC's, same pass, whole circuits (screen included) | ratio <= 1.10 |
| H3t-b | end-to-end time INCLUDING adaptation (data + training + selection + gate) <= 2.0 x SC's | ratio <= 2.0 |

Secondary (reported, not registered as confirmatory): Sbs vs SC, Sba vs SC, Sbsa vs Sb,
Sbsa_gated vs SC, per-family (ISCAS / R8) and per-circuit splits, the site-disjoint subset
(escalated faults whose wire never appears in the adaptation train sample), the strict
ablation (adaptation pool without any wire that also carries an escalated fault), 1-shot /
33-lane / final detection rates of Z vs adapted models on the escalated faults.

Overall verdict: **Positive** if H3 is confirmed and H3t-b holds; **Mixed** if H3 is confirmed
but H3t-b fails, or H3 fails while H1 or H2 is confirmed; **Negative** if H1, H2 and H3 all fail.
Correctness must hold throughout: 0 DETECTED-vs-PROVEN_UNTESTABLE contradictions, 0 unverified
vectors (every DETECTED cube passes exact 0-fill and 1-fill simulation).

## Addendum B: confirmation on new netlists (registered before any gates-flow fault was screened)

Written 2026-10-20 ~11:30 UTC, after the techmap results above. There: H1 and H2 confirmed,
H3 not shown (Sbsa vs SC 117 / 100, p = 0.28), H3t-a held (1.09x), H3t-b failed (2.08x). Two
comparisons that were NOT the primary came out significant: Sba vs SC 131 / 95 (p = 0.02, a
registered secondary) and SbsaX vs SCX 80 / 46 (p = 0.003, exploratory; SCX was added after the
p1u pass). Because they were picked after seeing the data, they are only claims to be tested.

**Set.** The `gates` flow netlists (Yosys abc onto NAND / NOR / XNOR / ... cells; Z's training
data, gatesmix, contains this flow) of the same 23 unseen circuits. Every fault of every circuit
(`fault.enumerate_faults`), screened by M0@10 (`scripts/stage14_screen.py`). The faults the
screen leaves open are the evaluation set. No SmartPODEM method has ever run on a gates-flow
fault of these circuits. Caveat: the circuits are functionally the same as in the techmap set,
so this is a replication on new netlists and new faults, not on new designs.

**Methods.** Frozen, same code and settings as the techmap run: SC, SCX, Sb, Sbs, Sba, Sbsa,
SbsaX. Adaptation recipe unchanged (300 steps, lr 3e-4, ..., selection on adapt_val only), run
for every circuit with at least one escalated gates-flow fault.

**Confirmatory hypotheses** (pooled over the gates-flow escalated faults, exact two-sided
McNemar, Bonferroni over the two: each needs p < 0.025):

| | claim | confirmed iff |
|---|---|---|
| C1 | Sba detects more than SC | Sba-only > SC-only, p < 0.025 |
| C2 | SbsaX detects more than SCX (66 simulations each) | SbsaX-only > SCX-only, p < 0.025 |

Secondary (reported, not confirmatory): Sba vs Sb and Sbs vs Sb (H2 / H1 replications), Sbsa
vs SC, per family, runtime with and without adaptation.

## Addendum C: the strict ablation joins the confirmation (registered before any gates-flow method result)

Written 2026-10-20 ~11:55 UTC. Seen at this point: the techmap strict ablation (p3s), and the
gates-flow SCREEN counts (103,164 faults, 2,190 escalated). Not seen: any gates-flow method
result (g1 / g3 were running, unread).

The strict ablation (adaptation pool without any wire that also carries an escalated fault) did
better than the registered recipe: Sba_strict vs SC 169 / 77 (p = 4e-9), Sbsa_strict vs SC
157 / 75 (p = 8e-8). No search timed out in any pass. The gain is NOT concentrated on escalated
faults whose wire was in the train sample (detection 0.634 -> 0.639 there; 0.580 -> 0.601 on the
site-disjoint faults), so "same-wire negative transfer" does not explain it. The cause is open: a
better pool, or run-to-run variance of a single adaptation draw per circuit (one seed was run).

**C3**: Sba_strict detects more than SC on the gates-flow escalated faults (strict adaptation,
otherwise the frozen recipe, `--strict --flow gates`).

With C3 the confirmatory family has three tests. All three (C1, C2, C3) are judged at
**p < 0.0167** (Bonferroni over three), stricter than addendum B's 0.025 for C1 and C2.
