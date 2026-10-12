# Stage 6 — Generalization to unseen circuits: data, encoder, head

```
(circuit, fault) -> encoder -> one embedding per node -> PI head -> one test vector     unchanged contract
                    HGAT K=32 (F) | HGAT K=64 | topological sweeps (new)              Experiment C
                    head: independent per-PI MLP (F) | PI-interaction (Stage 4.5 E)   Experiment D
                    trained on 6 ISCAS circuits (F) | + 26 generated circuits          Experiment A
judged by simulate.detects on the 5 held-out ISCAS-85 circuits, deterministic vector    ALWAYS
```

Stage 5 left model F at 60.9% exact detection on unseen faults of the six training
circuits and 27% on the five held-out circuits (random vectors 20%). PPO did not move
the held-out number. This stage asks which of three factors limits transfer: the
training distribution, the encoder, or the PI head. Each is changed alone, with F's
loss, optimiser, budget (5,000 steps), batch sampler, validation-only checkpoint
selection and evaluator held fixed. No adversarial agent and no new PPO.

## 0. The answers

Three seeds per arm unless marked. "Points" are percentage points of exact detection.
Checkpoints are chosen on the validation faults of the training circuits only. Each
test number was computed once, after selection. Paired tests are per fault: a 95%
paired bootstrap CI over faults of the seed-averaged difference, and an exact McNemar
test pooled over seed-matched pairs. "Held-out" means the 2,459 faults of c2670,
c3540, c5315, c7552 and c6288 pooled ("micro"); the macro mean over the five circuits
is within 0.1 point of it everywhere (section 8).

1. **Does more circuit diversity improve transfer?** Yes, and it is the largest lever
   found. Adding 26 generated circuits (7,818 extra examples from 8 fixed families) at
   the same 5,000 steps: held-out **27.2 -> 34.2% (+7.0, CI +5.8 to +8.2, p = 2e-32)**,
   every held-out circuit up (c5315 +15.3). The size-matched control (Am: the same
   number of training examples as F, half ISCAS and half generated) does just as well,
   **34.2% (+7.1, CI +5.8 to +8.3)**. So the gain comes from structural diversity, not
   from more examples. With F's HGAT encoder the price at a fixed budget is that unseen
   faults of the familiar circuits drop **60.9 -> 52.0% (-8.9)**, because each ISCAS
   example is seen about half as often. With the topological encoder (CA, answer 4)
   that price disappears (section 3).
2. **What fraction of failures never activates the fault?** For F, **55% of held-out
   failures** (40% of all held-out faults). By circuit: 46% (c2670) to 59% (c7552) and
   **73% on c6288**. The other 45% activate the fault but the effect dies early: on
   average it covers 18% of the way from the site to an output, and 3% on c6288. 42% of
   held-out failures are one PI flip from detecting. Better data or a better encoder
   alone lowers never-activated faults from 40% of all held-out faults to 34-35%. The
   two together (CA) bring it to **27%** (43% of CA's failures), and 58% of CA's
   remaining failures are one PI flip away. No failure has a wrongly set care PI beyond
   32 hops of the site (section 4).
3. **Does the topological-order encoder improve unseen-circuit detection?** Modestly,
   and with a large seed spread. Held-out **27.2 -> 30.3% (+3.1, CI +2.0 to +4.3, p =
   4e-8)**, mostly on the larger circuits (+4.1); the similar-size pair is +1.6, n.s.
   Per seed the held-out number is 27.1, 34.6 and 29.2 (c5315 15.7 to 36.1). Its clearer
   effect is on the familiar circuits: unseen faults **60.9 -> 68.8% (+7.9, p = 1e-18)**
   and hard faults **51.9 -> 67.5% (+15.7)**, where F's recurrent encoder only works at
   exactly K = 32. Cost: 1.6x the parameters (22.7k vs 14.4k) and about 1.6x the
   training time (section 5).
4. **Is the main bottleneck the encoder, the PI head or the training distribution?**
   The **training distribution** first (+7 to +10 points on held-out), the **encoder**
   second (+3), the **PI head not at all** (the interaction head: -0.6, n.s.; it hurts
   the similar-size circuits, -3.1). The first two are not alternatives: **the
   topological encoder trained on the generated data (CA) reaches 37.9 ± 1.9%
   held-out, +10.8 (CI +9.3 to +12.3, p = 1e-60)**. That is more than either change
   alone (+3.1, +7.0), and every held-out circuit improves (c2670 +5.9, c3540 +6.2,
   c5315 +23.8, c7552 +9.8, c6288 +7.9). It also keeps the familiar circuits (62.8%,
   +1.9) that the data alone loses with the HGAT encoder. The encoder seems to matter
   most once the training circuits are varied enough for a depth-free receptive field
   to learn something general (section 8).
5. **Which architecture should be the new baseline?** **CA**: the topological
   encoder with F's independent PI head, trained on the six ISCAS circuits plus the 26
   generated ones, with F's loss and budget. It is the best on every held-out circuit
   and on held-out hard faults (0.9 -> 7.0%), and above F on the familiar circuits
   (62.8 vs 60.9; only C without the extra data is higher there, at 68.8). It costs
   1.6x the parameters (22.7k), about 2x the training time per step, and inference
   latency that grows with depth: on an idle T4, one fault at a time on c6288 takes
   402 ms against F's 48 ms, and 20 vs 8 ms per fault batched. On the other held-out
   circuits it is within 2x of F. The K = 64 recurrent encoder and the interaction head
   are not worth their cost. Checkpoints: `results/stage6/ckpt/
   independent_care_sur0.1_1c_5000_s{0,1,2}_enc-topo_data-syn.pt`.
6. **Is there enough evidence to start the adversarial agent?** **No.** The best
   held-out number is 37.9% (CA), against 20% for one random vector and 100% for PODEM, and
   faults that random vectors almost never detect (p_rand < 1%) are still at 1 to 7% on
   held-out circuits for every model. An adversary that picks hard faults would be
   training against a policy that does not yet transfer. The clearest lever this stage
   found is *which circuits* the model trains on, so a generator of training circuits
   (or of circuit-fault pairs) is the more promising use of an adversary. That is a
   design question for the next stage, not a result of this one.
7. **What remains unsolved on the largest circuits?** c7552 stays at 17 to 27% (random
   16.5%; CA 26.6). c6288 (the 16x16 multiplier, depth 240) stays at 39 to 49% (random
   37.5%; CA 49.4): 69 to 73% of its failures never activate the fault, and those that
   do die after 2 to 3% of the path to an output. Hard faults on held-out circuits
   remain essentially undetected (0.9% for F, 7.0% for CA). c6288 is now a near-miss
   problem: 92% of CA's c6288 failures are one PI flip from detecting (48% for F). The
   activation condition is almost right, but not exactly, and one deterministic vector
   gets no second try. No model is close to PODEM on these circuits (section 9).

## 1. Baselines, frozen and reproduced

Nothing was retrained or overwritten. Every baseline checkpoint was hashed and
re-scored on the Kaggle box (2x T4, Yosys 0.69+274, the same box image as Stage 5) by
`scripts/stage6_failures.py`, which runs Stage 4.5's predictor and the Stage 2
simulator (`simulate.detects`). Its per-fault detection bits were compared with the
ones stored in Stage 4.5 / Stage 5 results.

| baseline | checkpoint | md5 | stored det_bits vs re-scored |
|---|---|---|---|
| F seed 0 | `results/stage45/ckpt/independent_care_sur0.1_1c_5000_s0.pt` | df6040fa730a06cb1257fff644efdfe8 | identical on all 6 sets |
| F seed 1 | `..._s1.pt` | 1f4eee55991e6768da190a2bd5563598 | identical |
| F seed 2 | `..._s2.pt` | 757d52eec4e609a0a8e36ec59ae12b0b | identical |
| PPO seed 0 | `results/stage5/ckpt/ppo_critic_400_s0_kl0.1_bestdet.pt` | b7c44848a92c0f22451b840af0891e5f | identical |
| PPO seed 1 | `..._s1_kl0.1_bestdet.pt` | 688fc8ab361bf4146940ae2ada58bb03 | identical |
| PPO seed 2 | `..._s2_kl0.1_bestdet.pt` | c56d4eec8b6c30fae7803bbc921cec62 | identical |
| E seed 0 (PI-interaction, care loss) | `results/stage45/ckpt/interaction_care_5000_s0.pt` | b96ffc0870e3f79e0f3e5dee130e45e7 | identical |
| E seed 1 | `..._s1.pt` | 140b0a4bd001bcaecb7d7a877f38f058 | identical |

"Identical" means 0 mismatching faults out of 984 test faults and 2,459 held-out faults
per model. Stage 4.5's E checkpoints use the care loss without the surrogate, so they
are not F's loss. The Stage 6 comparison B below trains the same interaction head with
F's exact loss instead.

Configuration of F, kept for every new arm: care-bit BCE + 0.1 x soft-detection
surrogate (CPU soft simulator, one circuit per step), 5,000 steps, batch 64, Adam lr
2e-3, 100-step warm-up then cosine, gradient clip 1.0, evaluation every 250 steps on a
fixed 300-fault validation sample, best validation detection kept (ties by validation
loss). Data: Stage 4's split by wire site (seed 0), 7,838 train / 973 validation / 984
test faults on c17, c432, c499, c880, c1355, c1908 (techmap flow). Held out: 490 / 480
/ 498 / 492 / 499 PODEM-detected faults of c2670, c3540, c5315, c7552, c6288. PI order
is `podem.pi_order` (ascending node id) everywhere, and the run asserts it.

## 2. Data and protocol audit (`scripts/stage6_audit.py`, `results/stage6/audit.md`)

* **Split hygiene.** Train/val/test fault keys and wire sites are pairwise disjoint (0,
  0, 0 overlaps). No held-out circuit and no generated validation circuit is in any
  training set.
* **Targets.** All 12,254 PODEM targets (every split and every held-out set) were
  re-simulated with `simulate.detects`: 0 fail.
* **Untestable faults.** PODEM-redundant and aborted faults carry no target and are in
  no denominator, identically for every model (e.g. c1355: 452 aborted at limit 200;
  held-out circuits: 1 to 16 aborted, 0 to 6 redundant per 500 sampled).
* **Same faults, same order.** Every model is scored on the same lists in the same
  order (det_bits lengths are asserted equal in `stage6_compare.py`).
* **Equivalence leakage (new finding).** The site split keeps SA0 and SA1 of one wire
  together, but it does not keep *equivalent* faults on neighbouring wires together
  (for example, an AND input stuck-at-0 is equivalent to its output stuck-at-0). For
  each training-circuit fault I computed which of 1,024 random vectors plus every
  PODEM target of that circuit detect it. **729 of the 984 test faults (74%) have a
  training fault with exactly the same detection signature**: c1355 90%, c1908 77%,
  c880 73%, c432 62%, c499 32%. That pattern set can only over-count equivalence, so
  74% is an upper bound. It did not inflate F: F scores **63.1%** on the 255 test faults
  *without* a twin, against 60.9% on all of them. All models are reported on that
  subset too (section 8). The "unseen faults of training circuits" number should
  still be read as near-in-distribution, not as transfer.

Circuit audit (excerpt; the full table with fan-in/out and cone statistics for all 43
circuits is `results/stage6/audit.md`):

| circuit | role | nodes | PI | PO | depth | XOR share | median cone | median cone depth |
|---|---|---|---|---|---|---|---|---|
| c432 | train | 325 | 36 | 7 | 51 | 0.06 | 209 | 45 |
| c499 | train | 273 | 41 | 32 | 16 | 0.52 | 130 | 16 |
| c880 | train | 567 | 60 | 26 | 41 | 0 | 79 | 26 |
| c1355 | train | 993 | 41 | 32 | 44 | 0 | 414 | 44 |
| c1908 | train | 797 | 33 | 25 | 54 | 0 | 386 | 48 |
| c2670 | held out | 1,414 | 233 | 140 | 28 | 0 | 58 | 22 |
| c3540 | held out | 1,475 | 50 | 22 | 60 | 0 | 254 | 49 |
| c5315 | held out | 2,714 | 178 | 123 | 63 | 0 | 70 | 24 |
| c7552 | held out | 3,609 | 207 | 108 | 52 | 0 | 82 | 26 |
| c6288 | held out | 4,496 | 32 | 32 | 240 | 0 | 1,244 | 222 |

What the six training circuits do *not* cover: any circuit with more than 60 PIs (three
held-out circuits have 178 to 233), more than 32 POs (three have 108 to 140), depth
beyond 54, and a fan-out stem with more than 19 readers (c7552 has 115). c6288's
median fault cone (1,244 nodes, 222 levels) is 3x the largest training cone.

## 3. Experiment A — circuit diversity

**The generated circuits** (`src/synth_circuits.py`). The repository holds only the 11
ISCAS-85 circuits, so "more circuits" had to mean generated ones. Eight families were
fixed before any result was seen: ripple-carry adders, array multipliers,
magnitude/equality comparators, multiplexer + decoder trees, overlapping XOR parity
groups, 4-operation ALU slices, priority encoders and layered random logic. There are
32 circuits in all, 26 for training and 6 for validation only (`VALIDATION`, one per
family kind). Every one is an ISCAS `.bench` file that goes through exactly the Stage 2
path (`bench_to_verilog` -> Yosys techmap -> `build_graph`). The adder, multiplier and
comparator are checked against integer arithmetic in the tests. The training set spans
39 to 2,048 nodes, 8 to 65 PIs, 3 to 157 POs, depth 4 to 152, and XOR share 0 to 1.
Two families overlap held-out circuits *by kind*: c6288 is a 16x16 array multiplier
(the largest generated one is 8x8) and c2670 to c7552 contain ALUs and comparators (the
largest generated ALU has 12 bits). No held-out netlist is used.

**PODEM targets** (`scripts/stage6_build.py`): Stage 4's builder unchanged (every
target re-simulated under 0- and 1-fill), at most 400 sampled faults per circuit and
backtrack limit 200. 7,818 training examples. **Extra cost: 328 CPU-seconds for the
training circuits plus 88 for the validation ones**, against 382 s for the six ISCAS
training circuits. That is +86%, and under 4 minutes of wall time on 2 processes. The
layered random circuits are the expensive ones: 98 to 109 s each, with 19 to 41% of
their sampled faults aborted and up to 64% redundant. Those faults are dropped exactly
as in Stage 4.

**Arms** (`scripts/stage6_train.py --data ...`, F's architecture, loss and 5,000 steps):

* **A** `syn`: F's 7,838 ISCAS examples + all 7,818 generated (15,656), 3 seeds.
* **Am** `matched`: 7,838 examples, half ISCAS (3,919 sampled) and half generated
  (3,919). This is the same example count and the same steps as F, so any change is
  diversity alone. 3 seeds.
* **CA** `syn` with the topological encoder (section 8), 3 seeds.
* A at 10,000 steps (how much of A's familiar-circuit loss is budget) was queued and
  then dropped for time (section 12).

| set (exact detection %) | random | F | A | Am | A - F (paired) | Am - F (paired) |
|---|---|---|---|---|---|---|
| unseen faults, training circuits | 18.9 | 60.9 ± 2.3 | 52.0 ± 1.8 | 52.9 ± 0.6 | -8.9 [-11.0, -6.8] | -8.0 [-10.1, -6.0] |
| c2670 | 18.9 | 34.2 ± 2.0 | 38.1 ± 3.7 | 40.7 ± 10.5 | +3.9 [+1.3, +6.5] | +6.5 [+3.7, +9.2] |
| c3540 | 14.3 | 21.3 ± 4.2 | 25.7 ± 1.5 | 24.0 ± 3.4 | +4.4 [+1.7, +7.1] | +2.7 [+0.1, +5.3] |
| c5315 | 14.2 | 21.8 ± 4.0 | 37.1 ± 1.6 | 39.4 ± 7.1 | +15.3 [+12.6, +18.2] | +17.6 [+14.6, +20.7] |
| c7552 | 16.5 | 16.8 ± 1.0 | 22.7 ± 2.3 | 24.0 ± 1.0 | +5.9 [+3.3, +8.5] | +7.2 [+4.6, +9.8] |
| c6288 | 37.5 | 41.5 ± 4.2 | 46.8 ± 6.4 | 42.7 ± 3.0 | +5.3 [+2.9, +7.7] | +1.2 [-1.2, +3.6] |
| **held-out (all faults)** | 20.3 | **27.2 ± 1.7** | **34.2 ± 2.1** | **34.2 ± 3.6** | **+7.0 [+5.8, +8.2]**, p = 2e-32 | **+7.1 [+5.8, +8.3]**, p = 1e-33 |
| held-out hard (p_rand < 1%) | 0.3 | 0.9 ± 1.6 | 2.4 ± 1.4 | 3.2 ± 2.8 | +1.5 [+0.3, +2.7] | +2.3 [+0.9, +3.9] |
| generated validation circuits (macro) | 27.6 | 41.4 | 77.4 | 77.7 | | |

A's seeds are 36.5, 33.6 and 32.4 on held-out, against F's 28.2, 28.1 and 25.2: every
seed pair improves. Am (37.1, 30.2, 35.4) reaches the same mean with half of A's
examples and half of F's ISCAS examples. So the extra examples are not what transfers;
the generated structure is. The generated validation circuits (never trained on, but
in-family) show the same thing more strongly: 41% -> 77%.

The familiar-circuit drop is a budget effect at fixed steps. A and Am both see each
ISCAS training fault about half as often as F does, and their validation detection
(the selection signal, on ISCAS faults) peaks lower (0.49 to 0.56 against F's
0.6+). The drop is not only from losing memorised twins: on the no-twin subset A is
also 10 points down (53.1 vs 63.1). How much a larger budget would recover was not
measured. But the loss is not inherent to the data: CA, the topological encoder on
exactly A's training set, is at 62.8% on the familiar circuits (section 8).

## 4. Experiment B — why vectors fail (`scripts/stage6_failures.py`, `results/stage6/failure_tables.md`)

Every failing deterministic vector of every model was simulated exactly
(two-valued, single fault):

1. **not activated**: the faulted net already carries the stuck value;
2. **activated, not propagated**: no PO differs. `reach` measures how far the effect
   travelled: 1 - (fewest edges from a node carrying it to a PO) / (that distance from
   the site);
3. **PI assignment**: an overlay on 1 and 2. Flipping ONE PI makes the vector detect,
   checked for all PIs at once bit-parallel. In exact single-fault simulation every
   failure is either 1 or 2, so "3" counts how many of them a single wrong PI explains;
4. **unresolved**: no reference cube. There are 0, because every evaluated fault is
   PODEM-detected.

Against PODEM's verified cube, the script also records the number of care bits set
wrong (the PI changes needed to reach the reference) and their hop distance from the
site.

| model (3 seeds pooled) | held-out failures | not activated | not propagated | 1 PI flip from detecting | mean reach (not prop.) |
|---|---|---|---|---|---|
| F | 5,372 | **55%** | 45% | 42% | 0.18 |
| PPO | 5,408 | 54% | 46% | 42% | 0.19 |
| B (interaction head) | 5,414 | 54% | 46% | 37% | 0.21 |
| C (topological) | 5,140 | 50% | 50% | 48% | 0.24 |
| A (generated data) | 4,857 | 51% | 49% | 46% | 0.21 |
| Am (size-matched) | 4,851 | 51% | 49% | 45% | 0.23 |
| K64 (1 seed) | 1,741 | 53% | 47% | 34% | 0.19 |
| **CA (topological + generated)** | **4,578** | **43%** | 57% | **58%** | 0.29 |

Per circuit for F: not activated 46% (c2670), 48% (c3540), 51% (c5315), 59% (c7552),
**73% (c6288)**. On the *familiar* circuits it is 40%, with 77% one flip away.

By structure, over held-out faults (detection % / never-activated % of all faults, F ->
A):

* **stuck-at value:** SA0 25 / 47 -> 37 / 34; SA1 29 / 33 -> 31 / 33. Most of the
  data gain is on SA0 faults, and it comes from activating them.
* **wire:** stem 32 / 42 -> 38 / 36; branch 21 / 38 -> 29 / 30. Branch faults are the
  harder ones for every model.
* **site gate type:** OR sites have the most activation failures (54% of OR-site
  faults for F), then AND 45% and NOT 46%. PI sites have about 0% (one PI sets them),
  and detection there is 44 -> 51%.
* **cone depth** (quartiles): F 32.7 / 18.6 / 21.5 / 36.3%, not monotone. The deepest
  quartile is mostly c6288, which random vectors already detect at 37.5%. **Depth is
  not what separates easy from hard here**: circuit identity is (section 9).
* **farthest care PI:** detection falls steadily with the distance from the site to
  the farthest PI PODEM had to set. F: 47.5% (0 to 5 hops), 27.4%, 23.5%, 19.5% (9 to
  21 hops).

The four questions:

* *Are larger circuits failing mainly because of depth?* No. c6288 is the deepest and
  has the highest detection. c7552 is shallower (52) than c3540 (60) and is the worst.
  Failures grow with the number of PIs that must be set jointly, not with level count.
  No failure has a wrongly set care PI beyond 32 undirected hops of the site (the
  farthest care PI is at most 21 hops away), so F's K = 32 receptive field is never the
  binding limit *in hop count*. The directed path along which an activation condition
  must be justified is much longer (median cone depth 22 to 222), and that is what
  the topological encoder targets.
* *Gate types or families?* OR-site and branch faults. The c7552 family (wide fan-out,
  up to 115 readers per stem) is the worst circuit for every model.
* *Does diversity reduce activation failures?* Yes, in absolute terms: never-activated
  faults go from 40% of held-out faults (F) to 34% (A). As a share of the remaining
  failures it barely moves (55% -> 51%). With the topological encoder on the same
  data (CA) it falls to 27% of all held-out faults (43% of failures). On c7552 it goes
  from 59% to 40% of failures.
* *Representation or PI assignment?* Both, roughly half each. Half the failures never
  activate the fault, a representation-level miss of the justification problem; 42 to
  54% are one PI flip from success, an assignment-level miss. The flip share is higher
  for the better models, so improvements first turn wrong pictures into near misses.

Representative failures (F seed 0) are listed at the end of
`results/stage6/failure_tables.md`. Per-failure rows for every model and set are in
`results/stage6/failures_<model>_s<seed>.json`.

## 5. Experiment C — a topological-order encoder (`src/topo_encoder.py`)

The recurrent HGAT moves information one edge per step, all nodes in lock-step, K = 32
times. The candidate visits a combinational DAG in topological order instead:

```
H0 = P x                                                   same input projection idea
forward sweep over DRIVE (driver -> reader), level l = 1 .. max:
    for every node v at longest-path level l (all its drivers are already final):
        e_uv  = LeakyReLU(a_t . W h_v + a_n . W h_u + a_p . phi(t_v, t_u))     Stage 3 logit
        m_v   = ELU( sum_u softmax_u(e_uv) W h_u )
        h_v  <- LayerNorm(h_v + m_v + H0_v)                                    Stage 3.5 update
backward sweep over JUSTIFY (reader -> driver): the same with its own W, a, phi, LN,
    ordered by longest path to a node without readers (every reader final first)
```

After one round, every node has heard its whole fan-in cone (forward). Every node,
including every PI, has then heard its whole fan-out cone *as the forward sweep left
it* (backward), whatever the depth. The DRIVE and JUSTIFY edge sets, node features
(including the fault bits) and node types are exactly F's, and the output width is
64, so F's PI head reads it with no adapter. A PI is level 0 in the forward sweep
(keeps H0) and is updated backward. A PO is updated last forward and is a source of the
backward sweep. A stem attends over all its readers. A reader with two pins on one net
gets one message per edge. The levels are computed per batch on the CPU from the
batch's own edge_index (Kahn peeling, numpy), so variable sizes and PyG-style disjoint
batches need nothing special, and a cycle raises. Cost: two sweeps of (depth)
sequential steps each, O(N + E) arithmetic. That is about 2 x 54 small steps on a
training batch and 2 x 240 on c6288.

Tests (`tests/test_stage6.py`) cover: longest-path levels, parallel edges, cycle
rejection, schedule order (every source final before use), reach past K = 32 on a
100-node chain, sources unchanged forward and sinks unchanged backward, a stem hearing
every reader, batch = parts, permutation equivariance, variable sizes and rounds,
gradient into every parameter, and rejection of wrong relations.

| set | F (HGAT K=32) | C (topological) | C - F (paired) |
|---|---|---|---|
| unseen faults, training circuits | 60.9 ± 2.3 | **68.8 ± 1.7** | **+7.9 [+6.0, +9.8]**, p = 1e-18 |
| ... hard (p_rand < 1%) | 51.9 ± 5.3 | **67.5 ± 7.0** | **+15.7 [+7.2, +24.1]** |
| ... without a training twin | 63.1 ± 1.8 | 68.6 ± 6.5 | +5.5 [+2.1, +8.9] |
| held-out similar (c2670, c3540) | 27.8 ± 3.0 | 29.5 ± 5.0 | +1.6 [-0.2, +3.4], n.s. |
| held-out larger (c5315, c7552, c6288) | 26.8 ± 1.4 | 30.9 ± 4.6 | +4.1 [+2.6, +5.6] |
| **held-out (all)** | **27.2 ± 1.7** | **30.3 ± 3.9** | **+3.1 [+2.0, +4.3]**, p = 4e-8 |
| generated validation circuits (macro) | 41.4 | 46.6 | |

Seed by seed, C beats F on the familiar circuits every time (67.4, 70.6, 68.5 vs 59.7,
63.6, 59.5). On the held-out circuits it is mixed: 27.1, 34.6, 29.2 vs 28.2, 28.1, 25.2.
The spread comes mostly from c5315 (15.7 / 36.1 / 19.1). The held-out gain grows with
cone depth (by quartile: +1.1, +1.9, +3.7, +5.8 points), which is what a depth-free
receptive field should do. Parameters 22,673 vs 14,449; training 835 to 958 ms/step vs
543 to 648 on the same shared T4s (1.5x). Inference latency on an idle T4
(`results/stage6/latency.json`, Stage 4.5's timer): one fault at a time, F takes 48 to
50 ms on every circuit (it is launch-bound: 32 fixed steps). The topological encoder
takes 49 to 109 ms, and **397 ms on c6288** (2 sweeps x 240 levels). Batched (64 faults
of one circuit), per fault: 1.7 to 6.1 ms against F's 2.6 to 6.7 ms on c2670 to c7552,
but 20.4 against 8.3 ms on c6288. Latency scales with depth, not with K.

## 6. Experiment D — encoder vs PI head

Same data, loss, budget and selection; one factor at a time:

| arm | encoder | head | held-out (all) | unseen faults, training circuits | params |
|---|---|---|---|---|---|
| A = F | HGAT K=32 | independent | 27.2 ± 1.7 | 60.9 ± 2.3 | 14,449 |
| B | HGAT K=32 | PI-interaction | 26.6 ± 2.3 (-0.6, n.s.) | 60.3 ± 4.2 (-0.6, n.s.) | 22,001 |
| C | topological | independent | 30.3 ± 3.9 (+3.1) | 68.8 ± 1.7 (+7.9) | 22,673 |
| D | topological | PI-interaction | not run | | |

B is Stage 4.5's PI-interaction head (PI embeddings attend to each other before the
per-PI MLP), now trained with F's exact loss. It does not help: held-out -0.6 (CI -1.6
to +0.4), the similar-size pair -3.1 (p = 0.0004), larger circuits +1.1 (n.s.).
Hard-fault detection on familiar circuits swings from 32% to 70% across seeds. Stage
4.5's +4.7 for this head was on familiar-circuit faults with the care loss alone. With
the surrogate in the loss it is gone. **D was not run**: the plan made it conditional
on the earlier experiments justifying it, and B gave no evidence that coordinating
PIs helps transfer. The PI head is not the bottleneck.

## 7. Experiment E — depth sensitivity

**The recurrent encoder at other K** (`scripts/stage6_ksweep.py`, F's three seeds,
inference only, same weights; diagnostic, never used for selection):

| K at inference | 8 | 16 | 24 | 28 | **32** | 36 | 40 | 48 | 64 |
|---|---|---|---|---|---|---|---|---|---|
| validation (mean of 3) | 28 | 30 | 34 | 44 | **61** | 43 | 33 | 30 | 30 |
| unseen faults, training circuits | 26 | 31 | 35 | 47 | **61** | 45 | 33 | 32 | 30 |
| held-out macro | 28 | 26 | 26 | 26 | **27** | 28 | 26 | 26 | 26 |

F only works at exactly the K it was trained at, on the familiar circuits: four steps
either way costs 15 to 20 points. On the held-out circuits the curve is **flat at 24 to
29% for every K from 8 to 64**. Whatever F does on unseen circuits, it does not use the
32-step computation that makes it work on familiar ones. That computation is fitted
to the training circuits' propagation dynamics and does not carry over.

**Larger K, trained** (`--encoder hgat64`: the same shared block run 64 steps, F's
loss and budget, one seed): held-out 29.2% (F seed 0: 28.2; paired vs F's three seeds
+2.0, CI +0.7 to +3.4, McNemar p = 0.34), familiar circuits 61.1% (+0.2), hard
familiar-circuit faults 37.4% (-14.5). It costs 1.8x the step time (970 ms) and twice
F's latency (97 ms per fault). **Doubling the recurrent reach buys nothing reliable.**
What the topological encoder adds is not just more hops.

**Topological encoder:** information from any node reaches any PI in one round,
whatever the depth. Compute scales as O(N + E) and latency as O(depth) sequential
steps, so there is no K to tune and no train/inference mismatch to have.

**Where the gains are**, held-out paired difference vs F by quartile of each feature
(points; `results/stage6/tables.md`):

| feature (quartiles, low -> high) | C (topological) | A (generated data) | CA (both) | K64 (1 seed) |
|---|---|---|---|---|
| fault-cone depth | +1.1, +1.9, +3.7, **+5.8** | +7.2, +7.9, +7.3, +5.6 | +15.2, +9.2, +11.6, +7.6 | +3.2, -0.1, +3.7, +1.5 |
| site level | +7.2, +2.9, +0.7, +2.2 | +9.6, +10.0, +4.6, +4.4 | +16.0, +12.9, +9.1, +5.8 | +3.8, +0.8, +1.3, +2.2 |
| farthest care PI (hops) | **+12.4**, +2.7, +0.8, +0.8 | +13.8, +6.5, +7.4, +3.3 | +20.4, +14.0, +10.1, +3.4 | +6.1, +2.2, +0.7, +0.9 |
| circuit nodes (c2670 / c3540 / c5315 / c7552 + c6288) | +0.3, +3.0, +1.8, +5.3 | +3.9, +4.4, +15.3, +5.6 | +5.9, +6.2, +23.8, +8.8 | +1.7, +6.2, -2.3, +2.4 |

The two levers act differently. The encoder's gain rises with cone depth and with
circuit size, as expected from a depth-free receptive field. The data's gain is broad
and largest where the needed PIs are close to the site, and its deepest-cone gain is
the smallest. CA is above both at every quartile of every feature. But no gain is
large on faults whose care PIs are 9 to 21 hops from the site: that quartile stays at
20 to 23% for every model (F 19.5, CA 23.0). Requirements spread over many distant PIs
are the open problem.

## 8. All systems, one protocol

Exact detection %, mean ± sd over 3 seeds (K64: 1 seed). Generated by
`scripts/stage6_compare.py` (`results/stage6/tables.md` has every set, paired test and
cost row).

| set | random | F | PPO | B | C | A | Am | K64 | **CA** |
|---|---|---|---|---|---|---|---|---|---|
| unseen faults, training circuits | 18.9 | 60.9 ± 2.3 | 63.8 ± 3.5 | 60.3 ± 4.2 | **68.8 ± 1.7** | 52.0 ± 1.8 | 52.9 ± 0.6 | 61.1 | 62.8 ± 1.4 |
| ... no training twin | 21.6 | 63.1 ± 1.8 | 67.1 ± 3.2 | 60.8 ± 3.4 | **68.6 ± 6.5** | 53.1 ± 2.0 | 55.3 ± 1.0 | 58.0 | 63.5 ± 1.0 |
| ... hard (p_rand < 1%) | 0.3 | 51.9 ± 5.3 | 52.8 ± 9.2 | 50.4 ± 19.2 | **67.5 ± 7.0** | 42.0 ± 2.2 | 48.7 ± 3.0 | 37.4 | 63.5 ± 7.1 |
| c2670 | 18.9 | 34.2 ± 2.0 | 32.3 ± 2.4 | 29.8 ± 4.2 | 34.5 ± 6.0 | 38.1 ± 3.7 | **40.7 ± 10.5** | 35.9 | 40.1 ± 2.1 |
| c3540 | 14.3 | 21.3 ± 4.2 | 20.3 ± 4.6 | 19.7 ± 3.2 | 24.3 ± 4.3 | 25.7 ± 1.5 | 24.0 ± 3.4 | 27.5 | **27.5 ± 6.0** |
| c5315 | 14.2 | 21.8 ± 4.0 | 21.0 ± 3.6 | 19.6 ± 0.9 | 23.6 ± 11.0 | 37.1 ± 1.6 | 39.4 ± 7.1 | 19.5 | **45.6 ± 2.9** |
| c7552 | 16.5 | 16.8 ± 1.0 | 16.9 ± 0.9 | 19.6 ± 2.8 | 21.5 ± 1.3 | 22.7 ± 2.3 | 24.0 ± 1.0 | 18.9 | **26.6 ± 4.6** |
| c6288 | 37.5 | 41.5 ± 4.2 | 42.7 ± 4.4 | 44.0 ± 3.9 | 47.4 ± 4.4 | 46.8 ± 6.4 | 42.7 ± 3.0 | 44.1 | **49.4 ± 2.9** |
| held-out similar (c2670, c3540) | 16.6 | 27.8 ± 3.0 | 26.4 ± 3.2 | 24.8 ± 3.6 | 29.5 ± 5.0 | 32.0 ± 2.0 | 32.4 ± 6.9 | 31.8 | **33.9 ± 3.1** |
| held-out larger (c5315, c7552, c6288) | 22.8 | 26.8 ± 1.4 | 26.9 ± 2.2 | 27.8 ± 2.5 | 30.9 ± 4.6 | 35.6 ± 2.2 | 35.4 ± 1.5 | 27.5 | **40.6 ± 2.1** |
| **held-out micro (all 2,459 faults)** | 20.3 | 27.2 ± 1.7 | 26.7 ± 1.6 | 26.6 ± 2.3 | 30.3 ± 3.9 | 34.2 ± 2.1 | 34.2 ± 3.6 | 29.2 | **37.9 ± 1.9** |
| held-out macro (mean of 5 circuits) | 20.3 | 27.1 ± 1.7 | 26.6 ± 1.6 | 26.5 ± 2.3 | 30.3 ± 3.9 | 34.1 ± 2.1 | 34.2 ± 3.6 | 29.2 | **37.8 ± 1.9** |
| held-out hard (p_rand < 1%) | 0.3 | 0.9 ± 1.6 | 1.1 ± 1.5 | 1.2 ± 0.7 | 1.3 ± 1.6 | 2.4 ± 1.4 | 3.2 ± 2.8 | 1.2 | **7.0 ± 2.6** |
| generated validation circuits (macro) | 27.6 | 41.4 | 41.3 | 39.8 | 46.6 | 77.4 | 77.7 | 42.4 | **78.3** |

PODEM detects 100% of every set by construction (they hold only PODEM-detected faults).
Its redundant and aborted faults are counted in section 2 and are in no denominator.

Paired against F (seed-averaged per-fault difference, points [95% bootstrap CI];
McNemar b / c pooled over seed-matched pairs):

| set | C | A | Am | **CA** |
|---|---|---|---|---|
| unseen faults, training circuits | +7.9 [+6.0, +9.8], p 1e-18 | -8.9 [-11.0, -6.8] | -8.0 [-10.1, -6.0] | +1.9 [-0.0, +3.8], 379/323, p 0.04 |
| held-out similar | +1.6 [-0.2, +3.4], n.s. | +4.1 [+2.2, +6.0] | +4.6 [+2.7, +6.5] | **+6.0 [+4.1, +8.0]**, p 3e-10 |
| held-out larger | +4.1 [+2.6, +5.6] | +8.8 [+7.3, +10.3] | +8.7 [+7.1, +10.2] | **+13.8 [+11.7, +16.0]**, p 5e-55 |
| **held-out micro** | +3.1 [+2.0, +4.3], p 4e-8 | +7.0 [+5.8, +8.2], p 2e-32 | +7.1 [+5.8, +8.3], p 1e-33 | **+10.8 [+9.3, +12.3], 1583/789, p 1e-60** |
| held-out hard | +0.4 [-0.7, +1.6] | +1.5 [+0.3, +2.7] | +2.3 [+0.9, +3.9] | **+6.1 [+4.0, +8.1]**, 51/6 |

Per seed, CA's held-out micro is 36.9, 40.1 and 36.8 (F 28.2, 28.1, 25.2). Its worst
seed beats every F seed by 8.6 points, and its sd (1.9) is half of C's (3.9). The
generated data steadies the topological encoder. CA against A, its data-matched
control, is +3.7 on held-out and +10.8 on the familiar circuits. CA against C, its
encoder-matched control, is +7.6 on held-out and -6.0 on the familiar circuits (C's
68.8 is the best familiar-circuit number of the stage). PPO and B are within 1 point of
F on held-out, and B is worse on the similar-size pair (-3.1, p 4e-4).

## 9. The largest circuits

| circuit | nodes / PIs / depth | random | F | CA | CA failures: not activated / 1 PI flip / mean reach |
|---|---|---|---|---|---|
| c5315 | 2,714 / 178 / 63 | 14.2 | 21.8 | **45.6** (+23.8) | 48% / 68% / 0.23 |
| c7552 | 3,609 / 207 / 52 | 16.5 | 16.8 | 26.6 (+9.8) | 40% / 34% / 0.36 |
| c6288 | 4,496 / 32 / 240 | 37.5 | 41.5 | 49.4 (+7.9) | 69% / **92%** / 0.02 |

* **c5315** is where diversity pays most (+15 for A, +24 for CA). It is ALU and
  selector logic with 178 PIs, the kind of structure the generated ALUs and muxes
  exercise and the six ISCAS training circuits (at most 60 PIs) do not.
* **c7552** is still the worst held-out circuit: 26.6% against random 16.5%. Its
  failures are now mostly propagation failures (60%), with the longest mean reach
  (0.36), and only a third are a single flip away. Its very wide fan-out (one stem
  feeds 115 readers) and 207 PIs mean many side inputs must be set at once, and no
  model gets them jointly right.
* **c6288** improves the least relative to random (49.4 vs 37.5). 69% of CA's failures
  never activate the fault, and those that do die immediately (reach 0.02). But 92% of
  them are one PI flip from detecting, so the model's activation condition is almost
  right and a single bit decides it. A deterministic one-shot vector cannot recover
  that bit. Stage 5's sample-and-verify numbers say a small search would. Under this
  stage's protocol (one deterministic vector) it stays unsolved.
* **Hard faults** (p_rand < 1%) on the held-out circuits: 0.9% for F, 7.0% for CA (51
  gained, 6 lost, p 6e-10). Better, but these are exactly the faults ATPG exists for,
  and they remain essentially unsolved.

## 10. Cost

| model | params | ms / training step (shared T4s) | training min (5,000 steps) | idle-T4 latency, one fault: c2670 / c6288 | batched per fault: c2670 / c6288 |
|---|---|---|---|---|---|
| F | 14,449 | 543-648 | 45-54 | 48.5 / 48.0 ms | 2.6 / 8.3 ms |
| B | 22,001 | 526-557 | 44-46 | 50.1 / 49.2 ms | 2.6 / 8.4 ms |
| C | 22,673 | 835-958 | 70-80 | 48.5 / 397 ms | 2.0 / 20.4 ms |
| A, Am | 14,449 | 337-603 | 28-50 | as F | as F |
| K64 | 14,449 | 970 | 81 | 96.6 / 96.7 ms | 5.7 / 17.0 ms |
| **CA** | 22,673 | 1,316-1,411 | 110-118 | 49.6 / 402 ms | 1.7 / 20.5 ms |

Step times are on two T4s shared by up to four training jobs plus analysis processes
on 4 vCPUs, so compare them only as ratios. CA's steps were measured with four
topological and HGAT jobs running together. The topological encoder's step is about
1.6x F's under the same load (C vs F, started together). PODEM for the generated
circuits: 416 CPU-seconds one-off (section 3). The whole stage (13 new runs plus 3
B seeds, evaluations, analysis) took about 5 hours of one 2x T4 box.

## 11. Tests

`tests/test_stage6.py` adds 20 tests: the topological encoder (levels, cycles,
schedule order, reach past K = 32, PI/PO handling, fan-out, batching, permutation
equivariance, variable sizes, gradient flow, interface checks, parameter budget), the
generated circuits (multiplier, adder and comparator against integer arithmetic,
determinism, disjointness from ISCAS, acyclic and parseable), and the trainer wiring.
The wiring test asserts that `--encoder hgat` builds exactly Stage 4.5's model (same
parameters and initial weights, and model F's checkpoint loads strictly) and that the
run tag records encoder and data. Checkpoint compatibility, deterministic PI order and
exact-simulator scoring of every earlier stage's checkpoints are shown by the
bit-exact reproduction in section 1. The split, target and leakage checks are in the
audit (section 2).

Full suite on the box (Yosys 0.69+274) at commit 59f7a72: **1,009 passed, 2 failed**
in 27 min. The two failures are `test_depth_matches_the_iscas85_sweep[c432-nand-41]`
and `[c432-gates-27]`, the same two as Stage 5. Investigated, not edited: with the
Yosys 0.68+120 build (the laptop's, 2026-08-22) on the same box and commit, all four
depth-sweep cases pass. `abc` in 0.69 maps c432 to a different depth under the
`nand` and `gates` flows, so the expected values belong to the 0.68 synthesis. That is
an environment dependence of the Stage 3 probe tests. The Stage 4 to 6 data use the
`techmap` flow, which does not run `abc`, so they are not affected. During
development, one new test failed because of a bug in the test itself: it read gradients
through `h.sum()`, and a LayerNorm row always sums to the same constant, so the gradient
is exactly zero. The tests now read through a fixed random projection.

## 12. Limits

* One synthesis flow (techmap), as in every earlier stage; the generated circuits go
  through the same flow, so this measures transfer across circuits, not across flows.
* The generated families were fixed in advance, but two overlap held-out circuits by
  kind (multiplier, ALU/comparator). Am's c6288 result (+1.2, n.s., while c5315 gains
  +17.6) shows the multiplier family is not simply being copied. The generated circuits are also smaller than the
  held-out ones (at most 2,048 nodes and 65 PIs).
* The budget is fixed at 5,000 steps for every arm. Arms with more data see each
  ISCAS example less often, so their familiar-circuit loss is partly a budget artefact.
  A run of A at 10,000 steps to measure this was queued and then dropped for time. CA
  shows the loss is not inherent to the data.
* Selection is on validation faults of the six ISCAS training circuits, exactly as
  for F. That signal does not measure transfer: A and Am select at a lower validation
  score than F and transfer better. A transfer-oriented selection set (for example the
  generated validation circuits) would be a protocol change, and is left for the next
  stage.
* Seed spread is large for the topological encoder trained on ISCAS only (held-out sd
  3.9 points, c5315 sd 11) and for Am (sd 3.6). CA's is 1.9. Three seeds are enough to
  see the means move but not to rank close arms (A vs Am). K64 has one seed.
* Not run: D (topological encoder + interaction head: B gave no reason to), CA with
  the interaction head, multi-K training of the recurrent encoder, a second synthesis
  flow, and sampled-vector / best-of-M evaluation of the new models (Stage 5's protocol
  for the stochastic policy). The c6288 near-miss share suggests the last is worth
  doing.
* The equivalence audit uses a detection signature over 1,024 random vectors plus
  every PODEM target, an upper bound on true equivalence. It is not a proof.
* Training times are on T4s shared by up to four jobs and four analysis processes on
  4 vCPUs. Use them as ratios, not absolutes.

## 13. Reproduce

```
# on a box with Yosys (OSS CAD Suite) on PATH, from prototype/
python scripts/stage4_build.py --jobs 3 ...                       # Stage 4 data (see Stage4_5.md section 14)
python scripts/stage6_build.py --jobs 2 --faults 400 --limit 200  # generated circuits + PODEM targets
python scripts/stage6_audit.py                                    # sections 2-3
F="--head independent --loss care --surrogate 0.1 --surrogate-sim cpu --surrogate-one-circuit --steps 5000"
python scripts/stage6_train.py --encoder topo --data orig    -- $F --seed S   # C
python scripts/stage6_train.py --encoder hgat --data syn     -- $F --seed S   # A
python scripts/stage6_train.py --encoder hgat --data matched -- $F --seed S   # Am
python scripts/stage6_train.py --encoder topo --data syn     -- $F --seed S   # CA
python scripts/stage6_train.py --encoder hgat64 --data orig  -- $F --seed 0   # K64
python scripts/stage45_train.py --head interaction --loss care --surrogate 0.1 --surrogate-sim cpu \
    --surrogate-one-circuit --steps 5000 --seed S                            # B
python scripts/stage6_failures.py --run NAME=ckpt ...        # Experiment B + generated validation circuits
python scripts/stage6_ksweep.py --run F_s0=... F_s1=... F_s2=...
python scripts/stage6_latency.py --run NAME=ckpt ...         # idle GPU
python scripts/stage6_compare.py && python scripts/stage6_failure_tables.py
```

Seeds 0, 1, 2 everywhere. Model seed s sets `torch.manual_seed(s)` and the batch
sampler `random.Random(1000 + s)`, exactly as in Stage 4.5. The data seed is fixed at 0
(split, fault sampling, the matched subsample). Stage 6 checkpoints are in
`results/stage6/ckpt/` and per-run JSONs (args, history, per-fault det_bits, latency)
in `results/stage6/`. B's are in `results/stage45/` under
`interaction_care_sur0.1_1c_5000_s*`, because B is a Stage 4.5 trainer run.

## 14. Files

* `src/topo_encoder.py` the topological encoder; `src/synth_circuits.py` the
  generated families; `src/circuit_stats.py` depth / cone / fault features.
* `scripts/stage6_{build,train,audit,failures,failure_tables,ksweep,latency,compare}.py`.
* `tests/test_stage6.py`.
* `results/stage6/`: `audit.{json,md}`, `synth_build.json`, `tables.md` +
  `comparisons.json`, `failure_tables.md` + `failure_summary.json`,
  `failures_<model>_s<seed>.json`, `fault_features.json`, `ksweep.json`,
  `latency.json`, per-run JSONs, `ckpt/`. `circuits/synth/*.bench` are the 32
  generated circuits.
