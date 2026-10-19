# Stage 12: Adversarial circuit selection for generalization

```
generator   (circuit, fault) -> topological encoder -> PI head -> one vector       Stage 10's PPO snapshot Z, unchanged
selector    82 training circuits -> distribution q -> 32 circuits per iteration   A uniform | B heuristic | C learned
game        generator paid r = exact detection; C paid (1 - p) if p > 0 on its picks   on half of every batch
pool        Stage 8's x7gm list: 23,898 faults, 82 circuits, 17 families incl. Stage 7's 8 X7 families
judged by   exact single-fault simulation, per fault, every number                  ALWAYS
```

Stage 11 let an adversary choose which training *faults* the generator practises on. It did its job (its picks
were missed 13 points more often than uniform picks) but held-out detection did not move, and the report
concluded that the bottleneck looked like the training distribution of *circuits*, not the choice of faults
within it. Stage 12 tests that directly. The adversary now chooses which training **circuits** the generator
practises on, from a pool that adds Stage 7's eight training-only structural families (X7) to the Stage 6
families and the six ISCAS training circuits. It is compared with uniform circuit sampling (A) and a
hard-circuit heuristic (B) at matched compute, from the same start, with paired seeds. There is no new encoder,
no circuit generator and no new data: the selector only reweights an existing training pool.

Every generated table is in `results/stage12/tables.md` (from `scripts/stage12_report.py`, which reads only
result files). The pre-registration is `results/stage12/protocol.md`.

Labels: **[established]** = an earlier stage's committed result, quoted; **[reproduced]** = recomputed in
Stage 12 from committed files; **[new]** = measured in Stage 12 under the registered protocol;
**[exploratory]** = new but not a registered test, or one cell among many secondary comparisons.

## 0. The answers

"Held-out" is the 2,459 techmap faults and 2,472 gates-flow faults of the five blind ISCAS circuits (c2670,
c3540, c5315, c7552, c6288). The primary outcome is the mean of the two flows. "Familiar" is the 984 unseen
faults of the six ISCAS training circuits. Z = Stage 10's `ppo_det_240_s0_at160`, frozen. A = uniform circuit
sampling, B = heuristic (recent miss rate), C = learned adversary. Each trained arm has 4 seeds, 240
iterations and deterministic kernels, and all start from Z. Intervals are 95% t intervals over the four seeds
(3 df), paired by seed. Every checkpoint was chosen on validation (R8) only, and `selection.json` was written
(05:56:04 UTC) before any Stage 12 checkpoint was scored on a blind set.

1. **Does learned circuit selection outperform uniform sampling?** **No. Registered verdict: "no gain"** [new].
   - Primary: **C - A = -0.16 [-1.25, +0.92]** points, per seed -0.6, -0.8, +0.7, +0.1 (2 of 4 positive).
     Techmap alone -0.64 [-2.72, +1.44], gates alone +0.31 [-1.18, +1.81].
   - On validation (R8, mean of flows) C - A is -0.00 [-0.56, +0.56]. On the final iterates, without any
     selection, it is +0.24 [-0.76, +1.24] (3 of 4 positive). Every interval includes 0 and the registered
     outcome has a negative mean.
2. **Does it outperform the heuristic difficulty curriculum?** **Not shown** [new].
   - Co-primary: **C - B = +0.02 [-0.87, +0.92]** (+0.1, -0.2, +0.7, -0.5; 2 of 4 positive). R8: +0.03
     [-0.60, +0.65]. Final iterates: +0.15 [-0.98, +1.28].
   - The gates flow alone gives C - B = +0.71 [+0.28, +1.13] (t interval above 0, two-level bootstrap
     [-0.06, +1.53]), but the techmap flow goes the other way (-0.66 [-2.19, +0.87]). The gates cell comes as
     much from B falling below A in that flow (B - A -0.39) as from C rising (C - A +0.31). It is a secondary
     cell, labelled [exploratory].
3. **Does it improve unseen-circuit detection rather than only familiar-circuit performance?** **No. Every
   gain is on familiar circuits** [new].
   - Familiar unseen faults rise for every arm over Z: +1.17 (A), +0.97 (B), +1.68 (C) at the selected
     checkpoints, +1.45 / +1.85 / +1.93 at the final iterates. C - A there is +0.51 [-0.15, +1.17].
   - On the held-out circuits no arm beats Z. Mean of the two flows: Z 41.9, A 41.7, B 41.5, C 41.5. Against Z:
     techmap -0.33 (A), -0.31 (B), -0.97 (C), gates -0.08, -0.48, +0.23, every interval including 0.
   - The same holds on validation (R8: Z 50.9, every arm 50.5) and in both of Stage 7's size groups of the
     held-out circuits (section 5.5).
4. **Does it improve hard faults or merely shift the training distribution?** **It shifts the training
   distribution. Hard held-out faults do not improve** [new].
   - Over training, B's picks were missed 11.9 points more often than the uniform anchor half of the same
     batches ([+10.6, +13.3], 4 of 4 seeds), C's 3.7 points more ([-0.3, +7.8]; +6.5, +2.0, +5.3, +1.2), A's 4.6
     points *less* (uniform over circuits over-represents small, easy circuits).
   - C maximised its own objective better than the heuristic did (mean window reward 0.230 against B's 0.220
     and A's 0.165). B chased circuits where many faults are never solved: 20% of B's picks were faults Z never
     detects in 8 samples, against 8.5-14.3% for C and 8.0-8.9% for A.
   - Hard held-out faults (p_rand < 1%), techmap: Z 9.3%, A 6.2%, B 6.1%, C 3.9% at the selected checkpoints,
     all below Z. Gates flow: all near 2%. At the final iterates: A 2.6%, B 4.5%, C 3.8% (techmap).
   - The only hard-fault gain is in-distribution: the 115 hard familiar faults, C - A = +3.91 [+1.52, +6.31]
     (selected) and +3.48 [+1.52, +5.43] (final). Activation does not move anywhere. Detection among activated
     faults rises on familiar circuits (74.2 -> 75.5-76.4) and falls slightly on held-out techmap
     (53.2 -> 51.6-52.4). This is the familiar-circuit propagation gain Stage 11 also found [exploratory].
5. **Does it maintain diversity across families and sizes?** **Yes** [new].
   - Every B and C run picked all 82 circuits. C's selection entropy fell from 4.41 nats (uniform) to 3.0-3.3
     nats at the end, i.e. 21-27 effective circuits; its lowest value in any run was 3.02 (collapse threshold:
     fewer than 5 effective circuits). B's lowest was 3.42-3.51. No collapse flag fired for selector or generator.
   - The cap (no circuit above 1/8) bound in 147-206 of the 240 iterations of every B and C run, and the largest
     single-circuit share was 8.4-11.3%. The smallest family share was 1.0-1.8%. The 5% difficulty window never
     bound: no circuit's recent detection fell below 5%.
   - Both selectors moved the mix toward large circuits (B: 58-59% of picks large against 35% under A) and B
     toward X7 (46% against 29%). In the pilot without safeguards the heuristic put 54% of its picks on five
     circuits, which is why the floor and cap were kept (registered rule).
6. **Are the results robust across seeds?** **The null result is. What the adversary learns is not** [new].
   - Primary per seed: -0.6, -0.8, +0.7, +0.1. The spread of held-out detection within one arm across seeds
     (sd 0.4-0.8 points) is as large as any difference between arms. Single seeds look significant in opposite
     directions (seed 1, techmap C - A = -2.5, McNemar p = 1.5e-5; seed 2 +0.5), so a one-seed result would mislead.
   - C found two different strategies. Seeds 0 and 2 moved toward large techmap circuits (x7_barrel64, c499,
     c1355, x7_ham57: 58-78% large, 11-33% gates flow). Seeds 1 and 3 moved toward medium-size gates-flow
     generated circuits (syn_cmp24@gates, syn_alu12@gates, syn_alu8@gates: 60-63% gates flow). The held-out outcome is
     the same either way.
   - The runs are exactly reproducible. A second box rebuilt everything from scratch and reproduced all 19
     snapshots the first box had pushed (policy, critic and selector hashes) and all 426 iteration logs it had
     written, bit for bit (section 5.7). So the seed-to-seed spread is genuine run-to-run variance, not
     numerical noise.
7. **Is adversarial circuit selection worth retaining for the final prototype?** **No, not in this form.**
   - The registered rule keeps it only if Q1 is "shown". Q1 is "no gain".
   - The loop is correct, reproducible, stable and costs nothing extra (C's runs were not slower than A's),
     and the adversary does what it is paid for. But three very different training mixes, including one that
     puts 2.5 times as many never-solved faults into training, give the same held-out detection as each other
     and as the frozen start.
   - Section 8 weighs the four candidate limitations the spec names: the selection policy, the training
     distribution, generator capacity and evaluation uncertainty. The evidence argues against the selection
     policy and bounds evaluation uncertainty to about one point. It points at the generator and its RL
     fine-tuning, which keep improving familiar circuits and leave unseen ones where they started.

## 1. Baseline, pool and protocol audit (Task 1)

Box 1 was a fresh Kaggle container (2 x T4, 4 vCPU, 31 GB): torch 2.10.0+cu128, CUDA 12.8, PyG 2.8.1, Yosys
0.69+274, the Stage 10/11 stack. It cloned main (31b2fdf) and rebuilt every dataset from scratch with Stage 11's
build jobs (`box/jobs12/0*.job`, 17:58-18:41 UTC, 2026-10-18). Box 1 stopped at 21:24 UTC during the main runs
(section 7). Box 2, the same container image, cloned main at 84ea94f on 2026-10-19 and rebuilt every dataset
again. The Task 1 checks below ran on box 1. Box 2 then reproduced box 1's results and Stage 11's blind
records for Z exactly (sections 5.7 and 6).

| item | value |
|---|---|
| Z = generator start | `results/stage10/ckpt/ppo_det_240_s0_at160.pt` (Stage 10's validation-best PPO snapshot; Stage 11's arm A) |
| md5 | `b1112bfbb4c1b37239a855167303277d`, equal to the recorded value |
| policy weight hash | `f2f0bac900a9fd9f...`, equal to Stage 10's run record for iteration 160 |
| KL reference | the supervised gatesmix seed-2 checkpoint, md5 `25936abf...` |
| Z on R8, re-scored | **0 of 3,572 techmap and 0 of 3,582 gates faults differ** from Stage 11's committed records **[reproduced]** |
| Z on the blind sets, re-scored on box 2 after selection | **0 of 3,443 test and 0 of 2,472 gates-flow faults differ** from Stage 11's records **[reproduced]** |
| Stage 11's PPO baseline | arm B (uniform faults), seed 0, re-run for 20 deterministic iterations through `stage11_marl.py`: **every logged number equal** to Stage 11's run record, iteration-0 monitor equal, same pool hash **[reproduced]** |
| pool | 23,898 faults, 82 circuits, 17 families, sha256 `3f68903f492e2ab0...`; every target re-simulated and detecting |
| exclusions | asserted disjoint from 4,416 validation / test fault keys and from 78 circuits (the 5 held-out ISCAS circuits, the 18 R8 circuits in both flows, Stage 6's 6 generated validation circuits, Stage 7's 31 V7 circuits) |

**Circuit provenance and families.** The pool is Stage 8's x7gm training list: Stage 7's gatesmix data (the six
ISCAS training circuits in techmap, the 26 Stage 6 generated circuits in techmap and in the gates flow) plus
every detected example of Stage 7's 24 X7 circuits (techmap only). X7 is the training-only structural-expansion
set Stage 7 fixed before any result: eight new families (carry-lookahead and Kogge-Stone adders, Wallace
multipliers, barrel shifters, popcounts, Hamming decoders, sorting networks, global random DAGs), three sizes
each. The generator start Z never trained on X7. Flows: 56 techmap circuits, 26 gates. Size buckets are
node-count tertiles over the 82 circuits (edges 102 and 258 nodes: 27 small, 26 medium, 29 large). Per family,
from Z's census on the pool:

| family | circuits | flows | pool faults | nodes | depth | XOR share | Z det % | Z miss % |
|---|---|---|---|---|---|---|---|---|
| iscas85 | 6 | techmap 6 | 7,838 | 19-993 | 7-54 | 0.10 | 66.4 | 29.2 |
| syn_alu | 6 | gates 3, techmap 3 | 1,119 | 76-216 | 13-29 | 0.10 | 70.5 | 23.7 |
| syn_cmp | 6 | gates 3, techmap 3 | 1,042 | 67-218 | 11-51 | 0.08 | 80.6 | 27.6 |
| syn_mult | 6 | gates 3, techmap 3 | 1,163 | 80-354 | 17-42 | 0.31 | 80.3 | 21.6 |
| syn_mux | 6 | gates 3, techmap 3 | 858 | 41-177 | 8-12 | 0.00 | 96.5 | 4.5 |
| syn_parity | 6 | gates 3, techmap 3 | 1,008 | 60-329 | 4-6 | 1.00 | 80.3 | 14.3 |
| syn_prio | 6 | gates 3, techmap 3 | 846 | 30-193 | 6-33 | 0.00 | 92.5 | 9.2 |
| syn_rand | 10 | gates 5, techmap 5 | 740 | 94-2,048 | 7-152 | 0.06 | 68.9 | 36.3 |
| syn_rca | 6 | gates 3, techmap 3 | 1,042 | 66-258 | 18-66 | 0.40 | 76.4 | 12.7 |
| x7_barrel | 3 | techmap 3 | 1,170 | 94-1,292 | 8-14 | 0.00 | 77.3 | 25.8 |
| x7_cla | 3 | techmap 3 | 1,198 | 102-602 | 10-30 | 0.21 | 59.2 | 32.5 |
| x7_ham | 3 | techmap 3 | 1,054 | 71-419 | 9-13 | 0.52 | 50.8 | 43.5 |
| x7_ksa | 3 | techmap 3 | 1,188 | 96-1,288 | 10-16 | 0.17 | 54.8 | 38.6 |
| x7_pop | 3 | techmap 3 | 852 | 30-272 | 9-20 | 0.41 | 69.1 | 24.6 |
| x7_randg | 3 | techmap 3 | 727 | 646-2,695 | 73-113 | 0.08 | 38.0 | 61.2 |
| x7_sort | 3 | techmap 3 | 1,086 | 64-544 | 7-16 | 0.00 | 56.7 | 42.6 |
| x7_wal | 3 | techmap 3 | 967 | 42-706 | 11-35 | 0.32 | 79.6 | 19.8 |

Z detects 69.2% of the pool deterministically (73.4% of Stage 11's gatesmix pool). The gap is the X7 families:
the random DAGs (38%), Hamming decoders (51%), Kogge-Stone adders (55%) and sorting networks (57%) are the
hardest families in the pool, ahead of c499 and c1355, Stage 11's hardest circuits. No circuit is below the 5%
detection window. So the pool contains real structural weaknesses for a circuit selector to find.

**Frozen before training.** Validation = R8 (both flows), Stage 10/11's selection rule. Blind test = the five
held-out ISCAS circuits in techmap (test mode) and the gates flow (flows mode), plus the familiar unseen faults.
V7 is scored after selection for the per-family analysis only. No blind number entered any choice.

## 2. The circuit-selection game (Task 2)

**Players.** The generator is Stage 10's policy, unchanged: the topological encoder, the PI head, a Bernoulli
distribution over the whole primary-input vector and Stage 10's detached critic, initialised from Z (policy and
critic). The selector is a separate object (`src/circuit_adversary.py:CircuitSelector`) with its own random
generator, and in arm C its own network and optimiser.

**One iteration** (`scripts/stage12_marl.py:iteration`):

1. 64 slots. `Random(50000 + 1000 s + it)` draws 32 faults uniformly from the whole pool (the anchor half) and one
   uniform number u_k for each of the other 32 slots.
2. The selector draws a circuit c_k for each of the 32 selected slots, independently, from its distribution q over
   the 82 pool circuits. Slot k takes the pool fault members[c_k][floor(u_k x n_c)], a uniform member of that
   circuit. A fault always comes with its own valid PODEM-detected definition: the selector chooses circuits, never
   fault definitions.
3. The generator update is `stage10_ppo.update`, unchanged: 8 sampled vectors plus the deterministic one per fault,
   exact reward, PPO-clip 0.2, entropy 0.01, KL 0.1 to the supervised gatesmix start, Adam 3e-5.
4. Arm C pays its adversary and makes one REINFORCE step. Then every arm updates its per-circuit recent miss rate
   from all 64 slots.

The same random stream then shuffles the minibatches, so a seed's three arms share the anchor half, the u's and the
shuffles. They differ only in which circuits the selected half comes from.

**The three selectors.**

| arm | q over the 82 circuits | learned? |
|---|---|---|
| A, uniform | 1/82 each | no |
| B, heuristic | softmax(m_c / 0.1), m_c = recent miss rate, with the safeguards | no |
| C, learned adversary | softmax(MLP(features of c)), with the safeguards | yes |

The recent miss rate m_c starts from Z's census on the training pool (mean over the circuit's pool faults of Z's
sample miss rate), and after each iteration moves 10% of the way toward the miss of every slot of that circuit.

**Arm C's adversary.** score(c) = MLP(features), one hidden layer of 32 tanh units, output layer zero at start, so
the untrained adversary draws exactly the circuits arm A draws (tested). Its features are training information
only: z-scored static structure (log nodes, gates, PIs, POs and depth; XOR, NAND/NOR, AND/OR and NOT/BUF shares;
mean fan-in; fan-out stem share; log number of pool faults), the flow, a family one-hot, the centred recent miss
m_c, and log(82 x recent selection share).

**Arm C's objective.** For each selected slot, R_k = 1 - p_k if p_k > 0, else 0, where p_k is the share of the 8
sampled vectors that detect the slot's fault. The adversary is paid what the generator misses, as in Stage 11, but
only on faults the generator solves at least once. In expectation R = (1 - p) - (1 - p)^8: zero for a fault the
generator always solves and zero for one it never solves, with a peak near p = 0.25. So the objective itself says
"hard but not hopeless". The update is REINFORCE over the 32 selected slots with a leave-one-out baseline, minus
0.01 times the entropy of q, Adam, gradient clip 1.0, one step per iteration. Each slot is an independent draw from
q, so the log-probabilities are exact and the gradient estimate is unbiased.

**Safeguards (arms B and C).**
- *Window:* a circuit whose recent detection rate is below 5% is not eligible for the selected half (it stays in the
  anchor half). If fewer than 8 circuits are eligible, all are.
- *Floor:* q = 0.75 softmax + 0.25 uniform over the eligible circuits. Every eligible circuit keeps at least
  0.25/82 of the selected picks, so every family and size bucket keeps a share whatever the selector learns.
- *Cap:* no circuit's probability above 1/8. The excess is spread over the others in proportion to q
  (water-filling), so q stays differentiable.

**Why the game cannot be gamed.** The pool holds only PODEM-detected faults whose targets re-simulate as detecting.
The selector picks circuits and a uniform member, so it cannot reach an invalid fault, a broken netlist or a
mismatched fault mapping. Its reward comes from the generator's own exact rollouts of the picked faults, and a
vector that fails to simulate raises instead of scoring 0. The two agents have disjoint parameters and optimisers
(tested). Validation and R8 monitoring run under no_grad on the generator only and never touch the selector
(tested).

## 3. Pilots, safeguards and the registered rules (Tasks 3-4)

Seven pilots from seed 0 (one a 10-iteration replay), all at once on box 1, 18:27-18:51 UTC, training data
only. The rules that turn them into settings were committed before any pilot started (`protocol.md`, 918e787, and
the 18:16 amendment that fixed N = 240, f082986). The outcomes were written into it before any main run took a
step (5f2a186).

| pilot run | iters | s / iter | q-entropy, first -> mean 31-40 (nats) | effective circuits 31-40 | top-5 share of picks 31-40 | selected - anchor miss, pts | familiar val det |
|---|---|---|---|---|---|---|---|
| A (uniform) | 40 | 28.0 | 4.41 -> 4.41 | 82.0 | 12.8 | -5.5 (se 1.3) | 68.0 -> 69.0 |
| B (heuristic) | 40 | 30.7 | 3.71 -> 3.76 | 42.9 | 36.6 | +8.0 (se 1.4) | 68.0 -> 67.3 |
| B, no safeguards | 40 | 31.1 | 3.21 -> 2.92 | 19.4 | 54.4 | +18.8 (se 1.7) | 68.0 -> 67.3 |
| C, lr 1e-2 | 40 | 31.6 | 4.41 -> 3.73 | 41.5 | 34.1 | +1.2 (se 1.6) | 68.0 -> 67.7 |
| C, lr 3e-3 | 40 | 28.6 | 4.41 -> 4.37 | 79.0 | 13.8 | -6.8 (se 1.2) | 68.0 -> 68.0 |
| C, lr 1e-2, no safeguards | 40 | 31.5 | 4.41 -> 3.33 | 28.1 | 37.2 | +3.8 (se 1.6) | 68.0 -> 65.7 |
| C, lr 1e-2, replay | 10 | 36.5 | 4.41 -> n/a | n/a | n/a | -3.5 (se 2.4) | 68.0 -> 67.7 |

- **The learned loop works and replays.** C at lr 1e-2, re-run for 10 iterations from the same seed, is bit-identical
  at iteration 10 (policy, optimizer, selector state, adversary optimizer, every logged number).
- **Learning rate (rule 1).** At 1e-2 the adversary moved from 82 effective circuits to 41.5 by iterations 31-40
  (3.73 nats). At 3e-3 it had barely moved (4.37). The rule picks **1e-2**.
- **Safeguards (rule 2).** Without them, the heuristic put 54.4% of its late picks on five circuits (19 effective
  circuits), which triggers the registered rule. The learned adversary without them stayed broader (28 effective,
  37% on five). So the **floor and cap stay** for B and C. The window never bound in any pilot.
- **What the selectors chose.** Both B and C leaned toward X7 (46% and 38% of picks against 28% under A) and, with
  safeguards off, toward the random DAGs and c499. Arm A's selected half was *easier* than its anchor half (-5.5
  points miss): sampling circuits uniformly over-represents small, easy generated circuits, while the fault-uniform
  anchor over-represents the large ISCAS circuits.
- **Throughput.** 28-32 s per iteration with 6-7 trainers on the 4 vCPUs, about half Stage 11's speed: the X7
  circuits are deep (random DAGs to depth 113) and the topological encoder's cost grows with depth.

## 4. The controlled experiment (Task 3)

| | Z | A, uniform circuits | B, heuristic | C, learned adversary |
|---|---|---|---|---|
| start | Stage 10's `ppo_det_240_s0_at160`, frozen | same, policy + critic | same | same |
| slots 0-31 (anchor) | - | uniform over pool faults | identical to A's | identical to A's |
| slots 32-63 | - | circuit uniform over 82 | circuit ~ softmax(recent miss / 0.1), floor 0.25, cap 1/8, window 5% | circuit ~ learned softmax, same safeguards |
| fault within circuit | - | uniform member (shared u) | same | same |
| generator objective | - | Stage 10's PPO (exact detection, KL 0.1 to the gatesmix start) | same | same |
| selector objective | - | - | none (not learned) | REINFORCE on (1 - p) 1[p > 0], entropy 0.01, Adam 1e-2 |
| iterations / snapshots | - | 240 / 80, 160, 240 | same | same |
| seeds, determinism | - | 0-3, on | same | same |

Compute is matched in iterations, faults per iteration, simulated vectors (207,498 per run) and policy updates
(1,920 per run, 1,918 in A seed 0 after one KL early stop). All 12 runs trained at once on one box. The runs that count are
box 2's (02:16-05:47 UTC); box 1's identical runs stopped at iterations 150-190 and serve only as the
reproduction reference. A seed's three arms differ only in the circuits of the selected half.

## 5. Results (Task 5)

### 5.1 What the selectors did (training rollouts only)

| arm | selected - anchor miss, mean over training [95% t] | per seed | window reward (C's pay) | Z never detects the pick (census) | q-entropy, end (nats) | X7 share | large share | gates-flow share |
|---|---|---|---|---|---|---|---|---|
| A, uniform | -4.55 [-5.58, -3.51] | -5.2, -4.1, -4.9, -3.9 | 0.165 | 8.0-8.9% | 4.41 | 29% | 35% | 31-32% |
| B, heuristic | +11.92 [+10.56, +13.29] | +11.3, +13.0, +11.1, +12.2 | 0.220 | 20.0-20.7% | 3.72-3.75 | 46% | 58-59% | 21-22% |
| C, learned | +3.73 [-0.34, +7.80] | +6.5, +2.0, +5.3, +1.2 | 0.230 | 8.5-14.3% | 3.05-3.31 | 17-39% | 30-78% | 11-63% |

- **B** behaves the same in every seed: c499 and two of the three random DAGs (x7_randg24_250_s41,
  x7_randg96_1000_s43) are its top three picks in all four, with 6-10% of its picks each. The random-DAG family gets 19.8%
  of its picks against 3.7% under A.
- **C** maximises its objective best (window reward 0.230) because it avoids faults the generator never solves,
  while B pays for them. Its picks are harder than uniform (+3.7 points miss) but much less hard than B's.
- **C's two strategies.** Seeds 0 and 2 favour large techmap circuits: x7_barrel64, c499, c1355, x7_ham57
  (58-78% large, 11-33% gates flow). Seeds 1 and 3 favour small gates-flow generated circuits: syn_cmp24@gates,
  syn_alu12@gates, syn_alu8@gates (60-63% gates flow, mostly medium-size). The per-family shares of C therefore have a seed-to-seed
  sd of 11-14 points for iscas85, syn_alu, syn_cmp and syn_rand (`tables.md` section 3).
- **Generator health.** Train reward rose in A (0.71 -> 0.74) and stayed near 0.64-0.72 in B and C, whose
  batches are harder. KL to the reference moved from 0.56 to 0.55-0.82 nats per fault (Stage 11: 0.66-0.89). Familiar
  validation detection stayed at 66.0-68.3% (start 68.0). No collapse flag fired.

### 5.2 Checkpoint selection and validation (R8)

Every snapshot's R8 R (mean of the techmap and gates macro detection) lies between 49.7 and 50.9, against Z's
50.9. The chosen iteration per run: A 240, 80, 80, 80; B 80, 240, 80, 240; C 160, 160, 240, 160 (seeds 0-3).

| set | Z | A | B | C | C - A | C - B | B - A |
|---|---|---|---|---|---|---|---|
| R8 techmap | 47.6 | 47.3 +- 0.5 | 47.1 +- 0.1 | 47.2 +- 0.4 | -0.18 [-1.43, +1.06] | +0.04 [-0.73, +0.81] | -0.22 [-0.80, +0.36] |
| R8 gates | 54.2 | 53.7 +- 0.2 | 53.9 +- 0.5 | 53.9 +- 0.2 | +0.18 [-0.20, +0.56] | +0.02 [-0.67, +0.71] | +0.16 [-0.69, +1.01] |
| R (mean of flows) | 50.9 | 50.5 +- 0.2 | 50.5 +- 0.3 | 50.5 +- 0.2 | -0.00 [-0.56, +0.56] | +0.03 [-0.60, +0.65] | -0.03 [-0.22, +0.15] |

These are the numbers selection maximised, for every arm alike, so they are optimistic. Even so, every trained
arm sits 0.4 points below the frozen start on validation. No R8 circuit has a C - A interval that excludes 0.

### 5.3 Blind test (scored after `selection.json`)

| set | faults | Z | A | B | C | C - A [95% t] | C - B [95% t] | B - A [95% t] |
|---|---|---|---|---|---|---|---|---|
| held-out techmap | 2,459 | 38.6 | 38.2 +- 0.6 | 38.2 +- 0.5 | 37.6 +- 0.8 | -0.64 [-2.72, +1.44] | -0.66 [-2.19, +0.87] | +0.02 [-1.31, +1.35] |
| held-out gates | 2,472 | 45.3 | 45.2 +- 0.8 | 44.8 +- 0.4 | 45.5 +- 0.6 | +0.31 [-1.18, +1.81] | +0.71 [+0.28, +1.13] | -0.39 [-1.94, +1.15] |
| **held-out, mean of flows** | | 41.9 | 41.7 | 41.5 | 41.5 | **-0.16 [-1.25, +0.92]** | **+0.02 [-0.87, +0.92]** | -0.19 [-1.14, +0.77] |
| familiar unseen faults | 984 | 64.6 | 65.8 +- 1.0 | 65.6 +- 0.4 | 66.3 +- 0.7 | +0.51 [-0.15, +1.17] | +0.71 [-1.04, +2.46] | -0.20 [-2.39, +1.99] |

The two-level bootstrap (faults within seeds) agrees: C - A techmap -0.64 [-1.73, +0.38], gates +0.31
[-0.71, +1.31]; C - B gates +0.71 [-0.06, +1.53].

Per circuit (`tables.md` section 6), c7552 and c6288 separately as registered:
- c7552: C - A +0.10 [-1.70, +1.90] techmap, -0.21 [-1.18, +0.76] gates. Every arm sits within 1.2 points of
  Z (24.4% techmap, 38.5% gates).
- c6288: C - A +0.10 [-1.24, +1.44] techmap, +0.25 [-3.16, +3.66] gates. Every arm within 0.6 points of Z.
- Of the 30 per-circuit contrast cells (10 circuit-flow pairs x 3 contrasts), two intervals exclude 0: c5315
  techmap C - A = -2.16 [-3.97, -0.34] and c5315 gates B - A = -1.30 [-1.91, -0.69]. Both are negative and are
  about what chance gives at this many cells [exploratory].

### 5.4 Hard faults, activation and retention

| flow | difficulty (p_rand) | faults | Z | A | B | C | C - A | C - B |
|---|---|---|---|---|---|---|---|---|
| techmap | hard (< 1%) | 247 | 9.3 | 6.2 +- 2.6 | 6.1 +- 2.0 | 3.9 +- 2.0 | -2.23 [-8.59, +4.14] | -2.13 [-5.75, +1.49] |
| techmap | 1-10% | 762 | 23.2 | 22.6 +- 0.6 | 21.7 +- 0.5 | 21.4 +- 0.9 | -1.18 [-3.28, +0.91] | -0.30 [-1.22, +0.63] |
| techmap | >= 10% | 1,450 | 51.6 | 51.9 +- 0.5 | 52.4 +- 0.8 | 51.8 +- 0.7 | -0.09 [-1.92, +1.75] | -0.60 [-2.47, +1.26] |
| gates | hard (< 1%) | 301 | 2.0 | 2.1 +- 0.2 | 2.1 +- 0.4 | 2.4 +- 0.6 | +0.33 [-0.53, +1.20] | +0.33 [-1.22, +1.89] |
| gates | 1-10% | 737 | 27.4 | 27.4 +- 2.1 | 26.3 +- 1.1 | 28.6 +- 1.4 | +1.12 [-3.24, +5.48] | +2.27 [+0.43, +4.12] |
| gates | >= 10% | 1,434 | 63.5 | 63.4 +- 0.4 | 63.3 +- 0.6 | 63.2 +- 0.3 | -0.10 [-0.60, +0.40] | -0.02 [-0.93, +0.90] |
| familiar | hard (< 1%) | 115 | 67.0 | 68.9 +- 1.9 | 71.3 +- 2.6 | 72.8 +- 2.3 | +3.91 [+1.52, +6.31] | +1.52 [-5.83, +8.88] |

- **Hard held-out faults** fall below Z in every trained arm in techmap and stay near 2% in the gates flow. The
  generator's hardest held-out failures (Stage 9: c6288's never-activated faults, c7552's blocked propagation)
  are untouched by any training mix [new].
- **Activation** (the vector excites the fault) does not move: held-out techmap 72.5% (Z) and 72.9-73.1% (arms),
  gates 78.3% and 77.8-78.1%, familiar 87.1% and 86.7-87.1%. **Detection among activated faults** moves the
  other way between seen and unseen circuits: familiar 74.2% -> 75.5% (A), 75.7% (B), 76.4% (C), held-out techmap
  53.2% -> 52.4%, 52.4%, 51.6%. Training improves propagation on circuits the generator knows.
- **Retention.** Of the held-out faults Z detects, the arms keep 89-92% (techmap) and 94% (gates) and gain
  3.8-5.3% of those Z misses, so the net change is near zero. That is churn, not forgetting: on familiar faults the arms
  keep 97% and gain 8-11%.

### 5.5 Per family and per size

**V7** (Stage 7's validation suite: the Stage 6 families at sizes never trained on, plus composition variants;
scored after selection, analysis only; V7 has no X7 circuit, since X7 is training-only):

| flow | ALL (31 circuits) Z / A / B / C | C - A | C - B | B - A |
|---|---|---|---|---|
| techmap | 75.1 / 75.3 / 74.8 / 74.8 | -0.58 [-1.35, +0.19] | -0.07 [-0.79, +0.65] | -0.51 [-1.09, +0.07] |
| gates | 69.1 / 67.9 / 68.4 / 68.8 | +0.92 [-0.08, +1.91] | +0.41 [-1.15, +1.98] | +0.50 [-1.09, +2.09] |

Of the 16 family-flow cells (`tables.md` section 6b), three C - A intervals exclude 0, pointing in opposite
directions: cmp techmap -3.72 [-7.00, -0.44], cmp gates +8.66 [+1.67, +15.64] (A fell from Z's 57.0 to 48.2, C
stayed at 56.8), mux techmap +0.32 [+0.12, +0.52]. No family improves consistently across flows [exploratory].

**Size.** Stage 7 split the held-out circuits into a similar-size group (c2670, c3540) and a larger group (c5315,
c7552, c6288; c6288 has depth 240 in techmap, the deepest netlist in the project [established]):

| group | flow | faults | Z | A | B | C | C - A | C - B |
|---|---|---|---|---|---|---|---|---|
| similar size | techmap | 970 | 37.0 | 35.3 +- 1.4 | 35.5 +- 0.5 | 34.7 +- 1.6 | -0.62 [-5.39, +4.15] | -0.82 [-4.01, +2.36] |
| larger | techmap | 1,489 | 39.6 | 40.1 +- 0.4 | 40.0 +- 0.7 | 39.5 +- 0.4 | -0.65 [-1.54, +0.23] | -0.55 [-1.33, +0.22] |
| similar size | gates | 992 | 35.8 | 36.3 +- 1.0 | 35.9 +- 0.4 | 37.3 +- 1.3 | +0.96 [-1.62, +3.53] | +1.39 [-0.54, +3.32] |
| larger | gates | 1,480 | 51.6 | 51.1 +- 0.7 | 50.8 +- 0.4 | 51.0 +- 0.3 | -0.12 [-1.49, +1.26] | +0.25 [-0.36, +0.87] |

Neither size group improves in either flow. The training-side family and size shares are in section 5.1.

### 5.6 Final iterates (no selection; secondary)

| set | Z | A | B | C | C - A | C - B | B - A |
|---|---|---|---|---|---|---|---|
| held-out techmap | 38.6 | 37.0 +- 0.7 | 38.1 +- 0.5 | 37.6 +- 0.6 | +0.63 [-0.76, +2.02] | -0.51 [-2.03, +1.01] | +1.14 [-0.60, +2.88] |
| held-out gates | 45.3 | 45.6 +- 0.5 | 44.6 +- 0.5 | 45.4 +- 0.3 | -0.15 [-0.93, +0.62] | +0.81 [-0.12, +1.74] | -0.96 [-2.47, +0.55] |
| held-out, mean of flows | 41.9 | 41.3 | 41.4 | 41.5 | +0.24 [-0.76, +1.24] | +0.15 [-0.98, +1.28] | +0.09 [-1.38, +1.55] |
| familiar unseen faults | 64.6 | 66.1 +- 0.2 | 66.5 +- 0.8 | 66.6 +- 0.6 | +0.48 [-0.54, +1.51] | +0.08 [-0.58, +0.73] | +0.41 [-0.77, +1.58] |

Without selection the order of the arms shuffles but every contrast stays inside about one point of zero. The
techmap flow drops below Z for every arm (A -1.58 [-2.65, -0.50], the only arm - Z interval below 0), while the
familiar faults rise by 1.4-1.9 points in every arm.

### 5.7 Reproducibility across two boxes

Box 1 ran the same 12 jobs from the same commit and pushed its snapshots and logs to main before it stopped.
Box 2 rebuilt every dataset from scratch on a new container and re-ran everything from iteration 0
(`scripts/stage12_crossbox.py` -> `crossbox.json`):

- **19 of 19** box-1 snapshots (iteration 80 of all 12 runs, iteration 160 of seven) have the same generator
  policy hash, critic hash and selector hash on box 2 **[new]**.
- **426 of 426** iteration log lines box 1 wrote (every logged number except timing) are equal on box 2 **[new]**.
- Box 2's re-score of Z on the blind sets equals Stage 11's records fault for fault (3,443 + 2,472).

## 6. Tests and engineering (Task 6)

`tests/test_stage12.py` (15 tests; 14 run anywhere on a toy pool of 5 circuits in 4 families and both flows, built
from c17 and mux_xor under renamed graphs; 1 needs the box's builds):

- **family and flow labels:** `syn_mult6@gates` -> `syn_mult`, `x7_randg24_250_s41` -> `x7_randg`, `c432` ->
  `iscas85`; a held-out circuit (`c2670`) has no training family and raises.
- **training-only circuit selection / valid faults:** the circuit pool's members partition the pool exactly, every
  member is a PODEM-detected fault of its own circuit, and the pool refuses a forbidden circuit or fault key. Every
  selected slot's fault is a member of the circuit the selector drew. The anchor half and the within-circuit draws
  are identical across the three arms, and the untrained adversary draws exactly arm A's circuits.
- **coverage constraints:** over 50 random logit vectors and eligibility masks, q sums to 1, never exceeds the cap,
  gives every eligible circuit at least the floor and every ineligible one 0. An extreme logit is capped and the
  excess redistributed, and an infeasible cap raises. The window masks a circuit below 5% recent detection and
  falls back to all circuits when too few remain. Arm A has no safeguard and stays exactly uniform.
- **exact reward:** every rolled-out vector's generator reward equals `simulate.detects`. The adversary's reward
  equals the window reward of each selected slot from the same rollout, and the logged miss and window reward agree.
- **parameter isolation:** an adversary step leaves the generator's weights and optimizer untouched, a generator
  step leaves the adversary's weights, gradients and optimizer untouched, and the two optimisers share no parameter.
- **no validation / test information:** validation (and R8) monitoring leaves the selector's state and optimizer
  hash unchanged. The selector's features are exactly the pool circuits' static columns plus the two training
  statistics. On the box, the real 23,898-fault pool shares no fault key with any validation, R8, test or
  gates-flow set and no circuit with the held-out ISCAS circuits, R8, V7 or Stage 6's validation circuits.
- **deterministic replay:** three iterations of each arm replay bit for bit (generator weights and optimizer, every
  logged number, selector state, adversary optimizer). Another seed differs.
- **checkpoint loading / evaluation does not modify weights:** a Stage 12 snapshot loads into the Stage 7 evaluator
  with identical logits and carries the selector's hash. Scoring it leaves the weights and the file's md5
  unchanged. The strict generator-start loader is Stage 11's, whose tests still pass.

**Results on the box.**
- Stage 12 + 11 + 10 + PPO tests, toy pools: passed on box 1 (67 tests) and on box 2 (02:09-02:12 UTC).
- The real-pool test: passed on both boxes (box 2: 03:35-03:43).
- **Full suite on box 2: 1,127 passed, 2 failed, 1 skipped** (834 s). The two failures are the known Yosys-depth
  tests, `tests/test_probes.py::test_depth_matches_the_iscas85_sweep[c432-nand-41]` and `[c432-gates-27]`: the
  installed Yosys maps c432 to a different depth than the sweep recorded. Their expected values are unchanged, as
  in Stages 10 and 11. Stage 11's suite had 1,112 passing tests; the 15 new ones account for the difference.

**Checkpoints.** All 36 Stage 12 snapshots (3 per run) are in `results/stage12/ckpt/`, each carrying its
generator policy, critic, selector state (recent miss, shares and, in arm C, the adversary's weights), the
selector hash, the run arguments and the start / reference md5s. The run records (`runs/*.json`) also hold each
snapshot's generator-optimizer and adversary-optimizer hashes. The 12 selected checkpoints:

| run | chosen iteration | file md5 | policy sha256 | selector sha256 |
|---|---|---|---|---|
| uni_det_240_s0 | 240 | `fc74f129370fca5f94c913f12056da3c` | `776ed6dd14ce22b4...` | `aca8bcb55787824a...` |
| uni_det_240_s1 | 80 | `79232fce247f3559b94b23fc802ccc28` | `01bf9af049908989...` | `adb4943bdff1191c...` |
| uni_det_240_s2 | 80 | `1a3b9937c7cfd69c4f36941e17b2fa2d` | `e1cce13d5f651881...` | `b0bc79952eae057c...` |
| uni_det_240_s3 | 80 | `d0f672316ee78228f1685f698f4defbd` | `df1d973ca47e0e08...` | `101ab0b5e8262805...` |
| heur_det_240_s0 | 80 | `f1618f2fb469095ee5b2e3a94970ebae` | `719a8921a873e7d8...` | `b888d9d78facccef...` |
| heur_det_240_s1 | 240 | `894e4afd27e0fb042296eec98e9e17f4` | `5cda0eabffea4b39...` | `336d330a050ba1c8...` |
| heur_det_240_s2 | 80 | `8a09a0de247b711ea3f1e356e877f352` | `690e23abba376d05...` | `d1c7194b140c7c02...` |
| heur_det_240_s3 | 240 | `1adb7822950e36912837e839d9d81421` | `99bcc765436c557b...` | `97fcc0fc336af5c8...` |
| adv_det_240_s0 | 160 | `068edd819b7ce21c34975f981a6c3b38` | `10bef209b609b411...` | `9e0fadee06ec1472...` |
| adv_det_240_s1 | 160 | `1398610c9d82ad07d8e03c6bf87bd705` | `9af6fbb0fa733a40...` | `9d762b4d8e58804b...` |
| adv_det_240_s2 | 240 | `e5e00eceed424c6f0c4d019c15fe9878` | `e280b969363e4a5e...` | `5b98dfa761bc5b70...` |
| adv_det_240_s3 | 160 | `c5a0dd4264020c8eddbaf605844745d2` | `1fcfd633c78b3a7d...` | `eddb76416d76ffe2...` |

**One engineering gap, found when box 1 stopped.** The snapshots hold the weights and the selector state, but not
the generator's Adam moments, the GPU generator that samples the test vectors (seeded 3000 + seed), the
adversary's Adam moments or the selector's own random generator (seeded 4000 + seed). So a run cannot resume
mid-way and stay bit-identical. Box 2 therefore re-ran every run from iteration 0, which also produced the
cross-box check in section 5.7. A full-state resume checkpoint is the fix for any later stage that trains for
hours on a preemptible box.

## 7. Compute and budget

Two Kaggle boxes, each 2 x T4, 4 vCPU, 31 GB.

| phase | box clock (UTC) | what ran |
|---|---|---|
| box 1: rebuilds | 10-18 17:58-18:41 | clone, PyG, Yosys, every Stage 10/11 build job |
| box 1: tests, census, audit | 18:11-18:52 | Stage 12 + earlier tests, the real-pool test, Z's census (145 s), Z on R8, Stage 11 baseline re-run, audit |
| box 1: pilots | 18:27-18:51 | the seven pilots; rules applied by `stage12_audit.py` at 18:52 |
| box 1: main runs | 18:56-21:24 | 12 runs at once; the box stopped at iterations 150-190 |
| box 2: rebuilds + tests | 10-19 02:00-02:17 | the builds training needs (setup, gates flow, X7, R8, gates map), Stage 12 tests |
| box 2: main runs | 02:16-05:47 | 12 runs at once: 176-204 min each, 42-50 s per iteration (the other builds and the real-pool test ran alongside until 03:43) |
| box 2: selection scoring | 05:47-05:56 | R8 of all 36 snapshots, 8 shards; `selection.json` at 05:56:04; cross-box check |
| box 2: blind scoring | 05:56-06:09 | test, gates-flow and V7 sets for the selected and final checkpoints and Z |
| box 2: report, full suite | 06:04-06:18 | latency, `tables.md`, `pytest tests/` |

- **Total box time about 7 h 45 min** (box 1 3 h 26 min, box 2 4 h 18 min), against the 5-hour planning
  target. Two reasons, both recorded before they happened or as they happened:
  - N stayed at 240 iterations with all 4 seeds after the user confirmed compute was sufficient (amendment
    before the pilots). The pilot projection already said the stage would pass 5 hours.
  - Box 1 was lost. The notebook relay stalled at about 20:58 and the session stopped at about 21:24, roughly
    26 minutes after the last cell ran. Kaggle stops a session whose kernel has run nothing for about 20 minutes,
    and the detached training jobs do not count as activity. Its training could not be resumed exactly (section
    6), so box 2 started over. On box 2 a short status cell ran every 10 minutes for the whole run.
- **Nothing was dropped**: all 4 seeds of all 3 arms ran to 240 iterations, and every registered evaluation ran.
- **One slip, caught:** box 1's first census job crashed on a loader detail (a detection-bit string summed as
  integers). The fix went out and the census re-ran (18:23-18:26) before the pilots or anything else used it.
- **The main runs** were CPU-bound: 1-minute load 13.4 on 4 vCPUs, GPUs 61-62% busy, peak 4.5 GB per GPU, 9.3 GB
  of RAM free at the lowest. Per run: 207,498 exactly simulated vectors, 1,920 policy updates, 299 MB peak GPU
  memory, 7-8.5 minutes of monitoring. Wall time per arm (mean over seeds): A 195 min, B 204 min, C 190 min. B
  is slowest because it trains on the largest circuits most often. C costs nothing extra.
- **Inference latency** is unchanged: same architecture and parameter count (22,673). On a T4, C and Z take
  52-108 ms per fault one at a time on c2670-c7552 and about 400 ms on c6288 (2-6 ms and 20 ms batched).

## 8. Decision, limitation and what it would take

**As registered: Q1 "no gain", Q2 "not shown".** The learned circuit adversary did not beat uniform circuit
sampling (C - A = -0.16 [-1.25, +0.92]) or the heuristic curriculum (C - B = +0.02 [-0.87, +0.92]) on the blind
held-out circuits, and validation agrees (R8 C - A -0.00, C - B +0.03). Adversarial circuit selection is not
recommended for the final prototype. Nothing was re-run, re-selected or re-tuned after the blind scores existed.

What the stage established:

1. **A correct, reproducible circuit-level adversarial loop.** The selector touches only verified training
   circuits and their PODEM-detected faults, rewards are exact, the agents' updates are separated, and every run
   replays bit for bit, across two independently rebuilt boxes.
2. **The selectors change the training mix substantially and safely.** The heuristic raises the miss rate of the
   selected half by 12 points and the adversary by 4, with the floor and cap keeping all 82 circuits in play.
   The adversary's two seed-dependent strategies show that the objective has several near-equivalent optima.
3. **No training mix moves transfer.** Uniform, heuristic and adversarial circuit selection give the same
   held-out detection as each other and as the frozen start, on both flows, both size groups, all difficulty bins
   and validation. All three gain 1-2 points on familiar faults.

**Where the limitation is** (the four candidates the spec names):

- **Selection policy: unlikely to be the limit.** Three selectors with very different behaviour (uniform; a
  census-driven heuristic that puts 2.5 times as many never-solved faults into training and raises the X7 share
  from 29% to 46%; a learned adversary that earns the highest window reward with two different strategies) give the same held-out result. If which circuits are
  chosen mattered at this scale, at least one of these mixes should have moved it.
- **Evaluation uncertainty: bounds the claim, does not explain it.** The primary interval is about +-1.1 points
  wide, and the three arms' held-out means lie within 0.2 points of each other. An effect of a point or more would
  very likely have shown; an effect of a few tenths cannot be excluded with 4 seeds.
- **Training distribution: not the lever *within this pool*.** The pool already contains the X7 families that
  raised held-out detection when Stage 7 added them to supervised training [established]. Here all three arms
  see them (A at the uniform 29%, B at 46%), yet PPO fine-tuning from Z gains nothing on held-out circuits. Whether
  a broader set of circuit structures would help is not tested by this stage.
- **Generator and its RL fine-tuning: the most likely limit.** Every arm improves familiar faults and their
  propagation, and none improves unseen circuits. Hard held-out faults fall below Z in every arm. The PPO update
  keeps the generator close to its supervised start (KL penalty 0.1, Adam 3e-5; KL moved only from 0.56 to
  0.55-0.82 nats per fault). This is the pattern of a generator that sharpens on what it sees and does not
  transfer, the same pattern Stages 10 and 11 found. It is an interpretation of the evidence here, not a tested
  result.

Two exploratory observations to re-test as registered secondaries, not to believe now:
- C - A on hard familiar faults, +3.91 [+1.52, +6.31] (selected) and +3.48 [+1.52, +5.43] (final);
- C - B on the gates flow, +0.71 [+0.28, +1.13] (selected) and +0.81 [-0.12, +1.74] (final).

Stage 12 stops here. No integration step and no new architecture is started.

<!-- REPRODUCE-START -->
## Reproduce

```
# a Kaggle box (2 x T4, GPU T4 x2 accelerator, GITHUB_TOKEN secret attached), OSS CAD Suite 2026-10-10, from prototype/
# job queue: box/worker.sh with Q=/kaggle/working/q12 LOG=/kaggle/working/logs12 (2 build workers '^0', 2 '^1[0-4]',
# 12 main '^20_', 6 evaluation '^2[1-6]'); box/feeder12.sh feeds box/jobs12/*.job from main, box/pusher12.sh pushes
# results to kaggle-xfer, box/mon12.sh logs load / memory / GPU. Run one short notebook cell at least every 15 min.
bash box/setup.sh                                          # clone, PyG 2.8.1, Yosys, Stage 4 / 6 data
# rebuilds: box/jobs12/0[0-7]*.job (Stage 10/11's: gates / aig flows and maps, X7, R8, V7, maps)
python -m pytest -q tests/test_stage12.py tests/test_stage11.py tests/test_stage10.py tests/test_ppo_atpg.py
PYTHONHASHSEED=0 python scripts/stage12_census.py --samples 8 --det on                        # Z on the pool
PYTHONHASHSEED=0 python scripts/stage11_marl.py --arm ppo --seed 0 --iters 20 --eval-every 48 --det on --tag _s12rep
STAGE7_VERIFY=1 python scripts/stage12_eval.py --mode r8 --rep techmap --only '^s10/'        # and --rep gates (Z)
PYTHONHASHSEED=0 python scripts/stage12_marl.py --arm adv --adv-lr 1e-2 --iters 40 --snapshots 10,20,40 --eval-every 40 --seed 0 --det on --tag _piladv1e-2   # pilots
python scripts/stage12_audit.py                                                              # -> audit.json
bash box/make_jobs12.sh 240 80,160,240 "0 1 2 3" 1e-2 1                                      # the registered main jobs
PYTHONHASHSEED=0 python scripts/stage12_marl.py --arm ARM --seed S --iters 240 --snapshots 80,160,240 --eval-every 48 --det on --safeguards 1 --adv-lr 1e-2
python scripts/stage12_eval.py --mode r8 --rep techmap --only '^s12/(uni|heur|adv)_det_240_s[0-9]+_at'   # and --rep gates
python scripts/stage12_select.py --iters 240 --seeds 0 1 2 3 --det                            # -> selection.json
python scripts/stage12_crossbox.py                                                           # box 2 vs box 1
python scripts/stage12_eval.py --mode test  --only '<selection ids + Z>'                     # refuses anything else
python scripts/stage12_eval.py --mode flows --sets '^gates:test-circuit:' --only '<same>'
python scripts/stage12_eval.py --mode v7 --rep techmap --only '<selected ids + Z>'           # and --rep gates
python scripts/stage6_latency.py --run Z=... C=... --out results/stage12/latency.json
python scripts/stage12_report.py                                                             # -> results/stage12/tables.md
python -m pytest -q tests/
```

With `--det on` on the same software stack, every training run above is bit-for-bit repeatable from its seed,
including across freshly rebuilt containers (section 5.7).

## Files

* `Stage12.md` (this report), `results/stage12/tables.md` and `summary.json` (generated),
  `results/stage12/protocol.md` (pre-registration, amendment and pilot outcomes).
* `results/stage12/audit.json` (Task 1 record, Stage 11 regression, split hashes, pilot rules), `census.json`
  (Z on every pool fault, per-circuit structure), `selection.json`, `crossbox.json`, `runs/*.json` (every run:
  per-iteration logs with every selection and selector statistic, monitoring, snapshot / optimizer / selector /
  adversary-optimizer hashes, timing), `{r8_techmap, r8_gates, test, flows, v7_techmap, v7_gates}/*.json`
  (per-fault detection and activation bits), `latency.json`, `ckpt/` (every Stage 12 snapshot), `logs/` (box 2:
  every job file, log and exit code, the monitor), `logs_box1/` and `ckpt_box1/` (box 1's logs and the snapshots
  it pushed before it stopped, including the pilots'), `repro/` (the Stage 11 regression run).
* Code: `src/circuit_adversary.py`, `scripts/stage12_{marl,census,eval,select,audit,report,crossbox}.py`,
  `box/{feeder12,pusher12,mon12,make_jobs12,box2_bootstrap12}.sh`, `box/jobs12/`, `tests/test_stage12.py`.
<!-- REPRODUCE-END -->
