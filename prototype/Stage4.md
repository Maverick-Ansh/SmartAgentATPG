# Stage 4 — Direct test-vector synthesis (supervised)

```
HeteroData(G, fault)      Stage 2, unchanged
        |
HGATEncoder, K = 32       Stage 3.5, frozen ARCHITECTURE (weights trained here):
        |                 one shared block, input injection, DRIVE + JUSTIFY
H  [N, 64]
        |
H[is_pi]  [num_PI, 64]    PI rows in ascending node id  (= podem.pi_order)
        |
shared MLP 64 -> 64 -> 1  the same weights for every PI   (src/vector_policy.py)
        |
logits [num_PI] -> sigmoid -> >= 0.5 -> one bit per PI
```

The question of this stage: **given (circuit, fault), can the Stage 3.5
representation directly emit a primary-input vector that detects the fault?**
No search, no PODEM in the forward pass, no sampling, no PPO, no adversary, no
reward. PODEM is the offline teacher; the Stage 2 fault simulator is the judge.

## 0. The answer

**Partly.** On faults it has never seen, in the circuits it was trained on, the
policy's one deterministic vector detects **42.6 +- 1.9%** of faults (hgat, full
loss, 3 seeds; **48.1 +- 3.9%** with the care-bit loss, 3 seeds), against **18.9%** for a uniformly random
vector and 21.8% / 22.3% for the same model with the graph removed or left
untrained. On faults that random vectors almost never detect (p_rand < 1%) it
detects 14.8% against 0.3% (seed 0). Every ablation that cuts fault information off from
the PI rows (no-graph, drive-only, untrained encoder) falls to the level of a
constant vector, so the gain is the *learned*, JUSTIFY-carried representation.

On circuits it has never seen it is much weaker: pooled 26.3 +- 0.3% against 20.3%
for random and 23.5 +- 0.3% for the no-graph model (a learned constant vector), so only
about 3 points come from the graph there; clearly above chance on c2670, c3540 and c6288, at chance on c5315 and
c7552. PODEM detects 100% of every fault scored here (by construction they are
the faults PODEM solved). So the Stage 3.5 representation **does** support
direct synthesis at a meaningful rate on unseen faults, but it does **not** yet
show structural ATPG behaviour that transfers across circuits, and it is far
from a usable test generator. Section 10 locates the limits: not memorisation
(train 44.6% vs test 42.6%, 3 seeds), partly the supervised target (care-bit loss: cube match 31 vs 23%, detection +5.5 points, about two standard errors;
half the detected faults are detected by vectors that are not PODEM's), partly
the independent per-PI head, and the decay of accuracy with distance from the
site. Not the receptive field as such: no needed PI is beyond K = 32 hops.

Mean +- sd over seeds is in the tables below (each row says how many seeds
finished); the narrative numbers are seed 0 unless a seed is named.

## 1. Architecture

`VectorPolicy(stage35_encoder(31))`: the encoder is
`HGATEncoder(in_dim=31, hidden=32, num_steps=32, shared_weights=True,
input_injection=True)` (10,224 parameters, exactly the Stage 3.5 block) and the
head is `Linear(64, 64) -> GELU -> Linear(64, 1)` (4,225 parameters), 14,449
in all. Both are trained jointly; "freeze the architecture" froze the design,
not the weights. The 31 input columns are Stage 2's 26 structural features plus
its 5 fault columns (`fault_present, fault_sa0, fault_sa1, in_fanin_cone,
in_fanout_cone`), built by `dataset.to_heterodata` for every example.

* **Dynamic PI count.** The head is applied row by row to `H[is_pi]`, so the
  same 14,449 weights emit 5 bits for c17 and 233 for c2670. Tested on 3 and 5
  PI circuits and run on 32 to 233 PI circuits.
* **PI order.** A PI's bit is read back by identity, never by position in
  PyG's arrays. `podem.pi_order(g)` (ascending node id) is the order of the
  PI rows in the HeteroData; `circuit_tensors` asserts it.
* **Training mode** returns logits; `vector_loss` is BCE per PI bit, averaged
  within each (circuit, fault) example and then over examples, so a 233-PI
  example weighs the same as a 5-PI one. **Evaluation mode** is
  `decode(logits) = (sigmoid(logits) >= 0.5)`.
* **Ablation encoders** keep the PI embedding 64 wide: a one-relation encoder
  gets `hidden=64` in its one relation (same parameter count to within the
  8-entry phi table), and `no-graph` is the same block over an empty edge set.

## 2. The teacher: PODEM (`src/podem.py`)

Written for this stage over `CircuitGraph`, so it needs no format conversion
and handles every cell type the simulator knows (the ISCAS-85 `techmap` graphs
are AND / OR / NOT / XOR / BUF / PO). ATALANTA crashes on this machine (Stage 1
notes), so it could not serve.

* Values are (good, faulty) pairs over {0, 1, X}: the five-valued D-calculus.
  The fault is injected exactly as `simulate.simulate` injects it, on the
  poisoned edges, so "detected" means the same thing in teacher and judge.
* Decisions only on PIs; objective = excite the site, else the D-frontier
  gate closest to an output (filtered by an X-path check); backtrace by logic
  level; backtrack by flipping the last unflipped decision. Both pruning rules
  are sound, so "redundant" is a proof and only "aborted" is a give-up.
* **Its output is a cube.** PIs it never assigned stayed X while three-valued
  simulation proved detection, so every completion detects. The stored target
  is the cube with don't-cares set to 0, and `care` marks the assigned bits.
* **Validation.** On every circuit small enough to enumerate (c17, c17_gates,
  mux_xor under all 5 flows, and hand-built netlists with redundant faults and
  MUX / ANDNOT / ORNOT / AOI / OAI cells) PODEM's detected / redundant verdict
  equals `simulate.is_testable` fault by fault, and every cube detects under
  every fill tried. Three-valued `eval3` equals the exhaustive answer for all
  16 cell types on all inputs. Every one of the 12,254 targets in this stage
  was re-simulated with the Stage 2 `detects` under both the 0-fill and the
  1-fill before it was accepted; the builder raises on a bad one (a test
  corrupts PODEM on purpose and checks that it does).

| circuit | nodes | PIs | POs | faults | used | detected | redundant | aborted | backtrack limit | s |
|---|---|---|---|---|---|---|---|---|---|---|
| c17 | 19 | 5 | 2 | 46 | 46 | 46 | 0 | 0 | 2000 | 0.1 |
| c432 | 325 | 36 | 7 | 1100 | 1100 | 1063 | 0 | 37 | 2000 | 49.0 |
| c499 | 273 | 41 | 32 | 1002 | 1002 | 982 | 0 | 20 | 2000 | 29.1 |
| c880 | 567 | 60 | 26 | 1930 | 1930 | 1930 | 0 | 0 | 2000 | 32.0 |
| c1355 | 993 | 41 | 32 | 3466 | 3466 | 3014 | 0 | 452 | 200 | 94.7 |
| c1908 | 797 | 33 | 25 | 2800 | 2800 | 2760 | 2 | 38 | 2000 | 120.4 |
| c2670 | 1414 | 233 | 140 | 4274 | 500 | 490 | 6 | 4 | 2000 | 25.0 |
| c3540 | 1475 | 50 | 22 | 5576 | 500 | 480 | 4 | 16 | 2000 | 56.2 |
| c5315 | 2714 | 178 | 123 | 9664 | 500 | 498 | 1 | 1 | 2000 | 43.9 |
| c6288 | 4496 | 32 | 32 | 16452 | 500 | 499 | 0 | 1 | 2000 | 67.2 |
| c7552 | 3609 | 207 | 108 | 12748 | 500 | 492 | 3 | 5 | 2000 | 56.3 |

Split sizes: {"train": 7838, "val": 973, "test_fault": 984, "c2670": 490, "c3540": 480, "c5315": 498, "c7552": 492, "c6288": 499}

Redundant and aborted faults have no target and are excluded everywhere (the
counts above). c1355 ran with a 200-backtrack limit (the XOR-as-NAND structure
made 2,000 backtracks cost minutes per aborted fault); 13% of its faults
aborted, so its training set is missing its hardest faults. The same bias
applies, much more weakly, to c432 / c499 / c1908.

## 3. Data, splits, leakage

* Flow `techmap` (net names kept, NAND = AND + NOT), uncollapsed stem and
  branch stuck-at faults, as in Stages 2 to 3.5.
* **Training circuits** c17, c432, c499, c880, c1355, c1908: every fault.
  Split 80 / 10 / 10 **by fault site** (the wire): SA0 and SA1 of one wire
  always land in the same split, so a test fault's wire was never trained on.
  7,838 train / 973 val / 984 test-fault examples.
* **Held-out circuits** c2670, c3540, c5315, c7552, c6288: 500 random faults
  each (seed 0), never seen in training, evaluated only.
* The training script asserts that no (circuit, fault) key and no site is
  shared between train / val / test, and that no held-out circuit is in train.
  Not controlled: structurally *equivalent* faults on different wires (an AND
  input SA0 and its output SA0 have the same tests) can sit on both sides of
  the split, because the fault list is not collapsed.

## 4. Training

Adam, lr 2e-3 (100-step warm-up, cosine to 0), 2,500 steps, 64 examples per
step (one disjoint batch graph), gradient clip 1.0. Every 250 steps: full
validation loss and detection on a fixed 300-fault validation sample; the
checkpoint with the best validation detection is the one evaluated. About 23
minutes per run on a T4 shared by two runs (four runs on a 4-vCPU Kaggle box,
2 x T4). Seeds change initialisation and batch order only; the splits are fixed.

## 5. Results

Detection = the generated vector, simulated by `simulate.detects`, makes the
faulty circuit differ at a primary output. Exact = equals PODEM's 0-filled
vector. Cube = agrees with PODEM on every care bit (which guarantees
detection; the scorer asserts it). Model-free references on the same faults:
a uniform random vector (expected rate over 1,024 draws), all-0, all-1.

**Per circuit: hgat, full loss (3 seed(s)), with model-free baselines**

| set | circuit | faults | detection | exact PODEM match | cube match | random | all-0 | all-1 | inference ms/fault |
|---|---|---|---|---|---|---|---|---|---|
| test-fault | c17 | 6 | 88.9 ± 9.6 | 83.3 ± 0.0 | 88.9 ± 9.6 | 38.8 | 50.0 | 33.3 | 66.4 |
| test-fault | c432 | 106 | 70.8 ± 9.8 | 54.7 ± 9.6 | 58.5 ± 8.5 | 13.1 | 26.4 | 24.5 | 66.4 |
| test-fault | c499 | 100 | 20.0 ± 2.6 | 12.0 ± 1.0 | 12.7 ± 1.5 | 19.0 | 7.0 | 15.0 | 66.4 |
| test-fault | c880 | 194 | 44.5 ± 1.8 | 12.0 ± 3.1 | 24.7 ± 3.1 | 19.5 | 13.4 | 13.4 | 66.4 |
| test-fault | c1355 | 299 | 37.6 ± 1.6 | 19.3 ± 0.8 | 20.0 ± 1.0 | 17.5 | 13.0 | 9.0 | 66.4 |
| test-fault | c1908 | 279 | 43.1 ± 2.3 | 7.5 ± 2.9 | 11.7 ± 2.0 | 21.8 | 28.0 | 26.9 | 66.4 |
| test-circuit | c2670 | 490 | 28.6 ± 0.3 | 1.9 ± 3.3 | 12.7 ± 1.4 | 18.9 | 21.8 | 17.1 | 65.2 |
| test-circuit | c3540 | 480 | 21.2 ± 3.7 | 0.1 ± 0.2 | 1.9 ± 0.8 | 14.3 | 17.3 | 11.9 | 64.0 |
| test-circuit | c5315 | 498 | 16.9 ± 3.0 | 0.0 ± 0.0 | 4.6 ± 0.7 | 14.2 | 15.7 | 11.4 | 63.6 |
| test-circuit | c7552 | 492 | 17.6 ± 0.8 | 0.7 ± 1.0 | 3.4 ± 0.5 | 16.5 | 15.4 | 11.8 | 61.6 |
| test-circuit | c6288 | 499 | 47.0 ± 2.8 | 0.1 ± 0.1 | 0.3 ± 0.1 | 37.5 | 35.9 | 34.9 | 55.9 |

**Per circuit: hgat, care loss (3 seed(s)), with model-free baselines**

| set | circuit | faults | detection | exact PODEM match | cube match | random | all-0 | all-1 | inference ms/fault |
|---|---|---|---|---|---|---|---|---|---|
| test-fault | c17 | 6 | 88.9 ± 9.6 | 50.0 ± 16.7 | 88.9 ± 9.6 | 38.8 | 50.0 | 33.3 | 71.5 |
| test-fault | c432 | 106 | 82.7 ± 1.4 | 6.3 ± 4.3 | 75.2 ± 2.9 | 13.1 | 26.4 | 24.5 | 71.5 |
| test-fault | c499 | 100 | 23.7 ± 2.9 | 2.7 ± 2.9 | 12.7 ± 1.5 | 19.0 | 7.0 | 15.0 | 71.5 |
| test-fault | c880 | 194 | 67.7 ± 11.2 | 0.0 ± 0.0 | 54.1 ± 9.8 | 19.5 | 13.4 | 13.4 | 71.5 |
| test-fault | c1355 | 299 | 32.6 ± 9.5 | 3.0 ± 3.2 | 16.7 ± 4.1 | 17.5 | 13.0 | 9.0 | 71.5 |
| test-fault | c1908 | 279 | 45.9 ± 2.6 | 0.0 ± 0.0 | 20.1 ± 3.1 | 21.8 | 28.0 | 26.9 | 71.5 |
| test-circuit | c2670 | 490 | 32.6 ± 3.0 | 0.0 ± 0.0 | 12.4 ± 0.5 | 18.9 | 21.8 | 17.1 | 72.6 |
| test-circuit | c3540 | 480 | 15.8 ± 0.8 | 0.0 ± 0.0 | 1.3 ± 0.6 | 14.3 | 17.3 | 11.9 | 73.2 |
| test-circuit | c5315 | 498 | 19.1 ± 5.3 | 0.0 ± 0.0 | 4.8 ± 0.9 | 14.2 | 15.7 | 11.4 | 67.7 |
| test-circuit | c7552 | 492 | 18.2 ± 1.0 | 0.0 ± 0.0 | 2.8 ± 0.2 | 16.5 | 15.4 | 11.8 | 68.3 |
| test-circuit | c6288 | 499 | 40.9 ± 4.0 | 0.1 ± 0.1 | 0.6 ± 0.5 | 37.5 | 35.9 | 34.9 | 66.7 |

**Per circuit: no-graph, full loss (2 seed(s)), with model-free baselines**

| set | circuit | faults | detection | exact PODEM match | cube match | random | all-0 | all-1 | inference ms/fault |
|---|---|---|---|---|---|---|---|---|---|
| test-fault | c17 | 6 | 66.7 ± 0.0 | 66.7 ± 0.0 | 66.7 ± 0.0 | 38.8 | 50.0 | 33.3 | 39.9 |
| test-fault | c432 | 106 | 29.2 ± 0.0 | 21.7 ± 0.0 | 21.7 ± 0.0 | 13.1 | 26.4 | 24.5 | 39.9 |
| test-fault | c499 | 100 | 16.0 ± 0.0 | 8.0 ± 0.0 | 8.0 ± 0.0 | 19.0 | 7.0 | 15.0 | 39.9 |
| test-fault | c880 | 194 | 15.5 ± 0.0 | 6.7 ± 0.0 | 6.7 ± 0.0 | 19.5 | 13.4 | 13.4 | 39.9 |
| test-fault | c1355 | 299 | 15.4 ± 0.0 | 13.4 ± 0.0 | 13.4 ± 0.0 | 17.5 | 13.0 | 9.0 | 39.9 |
| test-fault | c1908 | 279 | 31.5 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 21.8 | 28.0 | 26.9 | 39.9 |
| test-circuit | c2670 | 490 | 26.3 ± 0.0 | 8.4 ± 1.4 | 10.6 ± 1.7 | 18.9 | 21.8 | 17.1 | 39.9 |
| test-circuit | c3540 | 480 | 19.1 ± 0.1 | 1.0 ± 0.0 | 1.1 ± 0.1 | 14.3 | 17.3 | 11.9 | 37.2 |
| test-circuit | c5315 | 498 | 20.7 ± 2.6 | 3.7 ± 0.1 | 4.8 ± 1.4 | 14.2 | 15.7 | 11.4 | 38.7 |
| test-circuit | c7552 | 492 | 17.0 ± 0.7 | 1.9 ± 2.7 | 3.0 ± 1.1 | 16.5 | 15.4 | 11.8 | 37.1 |
| test-circuit | c6288 | 499 | 34.4 ± 2.1 | 1.0 ± 1.4 | 1.9 ± 2.7 | 37.5 | 35.9 | 34.9 | 37.5 |

**Inference latency, hgat_full_s0 on cpu (1 thread)** (idle device; one fault = collate + encoder + head + threshold)

| circuit | nodes | PIs | ms / fault, one at a time | ms / fault, batch of 64 | PODEM build ms / fault (CPU, Python, incl. validation) |
|---|---|---|---|---|---|
| c17 | 19 | 5 | 26.9 | 5.32 | 2.2 |
| c432 | 325 | 36 | 39.0 | 18.71 | 44.5 |
| c499 | 273 | 41 | 37.2 | 16.17 | 29.0 |
| c880 | 567 | 60 | 49.1 | 26.08 | 16.6 |
| c1355 | 993 | 41 | 62.2 | 43.78 | 27.3 |
| c1908 | 797 | 33 | 55.3 | 37.63 | 43.0 |
| c2670 | 1414 | 233 | 78.0 | 60.25 | 50.0 |
| c3540 | 1475 | 50 | 84.2 | 73.77 | 112.4 |
| c5315 | 2714 | 178 | 132.9 | 129.68 | 87.8 |
| c6288 | 4496 | 32 | 189.8 | 190.14 | 134.4 |
| c7552 | 3609 | 207 | 159.2 | 138.38 | 112.6 |

**Inference latency, hgat_full_s0 on Tesla T4** (idle device; one fault = collate + encoder + head + threshold)

| circuit | nodes | PIs | ms / fault, one at a time | ms / fault, batch of 64 | PODEM build ms / fault (CPU, Python, incl. validation) |
|---|---|---|---|---|---|
| c17 | 19 | 5 | 49.5 | 8.01 | 2.2 |
| c432 | 325 | 36 | 47.9 | 1.36 | 44.5 |
| c499 | 273 | 41 | 46.0 | 1.10 | 29.0 |
| c880 | 567 | 60 | 46.6 | 1.87 | 16.6 |
| c1355 | 993 | 41 | 46.6 | 2.71 | 27.3 |
| c1908 | 797 | 33 | 47.0 | 2.13 | 43.0 |
| c2670 | 1414 | 233 | 45.7 | 2.93 | 50.0 |
| c3540 | 1475 | 50 | 46.4 | 3.24 | 112.4 |
| c5315 | 2714 | 178 | 46.7 | 5.45 | 87.8 |
| c6288 | 4496 | 32 | 45.8 | 8.69 | 134.4 |
| c7552 | 3609 | 207 | 45.1 | 6.96 | 112.6 |

One fault at a time the GPU is launch-bound: about 45 ms whatever the circuit
size, because 32 propagation steps are a few hundred small kernels. Batching 64
faults of one circuit brings it to 3 to 9 ms per fault. On one CPU thread it
grows with the circuit (27 ms on c17, 190 ms on c6288). The PODEM column is this
repo's pure-Python teacher with target validation, run four processes at a
time, so the comparison is indicative only; neither side is an optimised ATPG.

## 6. Ablations

**Ablations: detection rate (%) by simulation, mean ± sd over seeds**

| | variant | loss | seeds | test-fault det | test-fault cube | held-out circuits det (pooled) | held-out excl. c6288 | val det | train det |
|---|---|---|---|---|---|---|---|---|---|
| B | hgat | full | 3 | 42.6 ± 1.9 | 22.4 ± 1.1 | 26.3 ± 0.3 | 21.1 ± 0.4 | 42.9 ± 1.9 | 44.6 ± 3.2 |
| B | hgat | care | 3 | 48.1 ± 3.9 | 31.4 ± 3.7 | 25.4 ± 1.8 | 21.4 ± 1.5 | 47.8 ± 4.4 | 48.8 ± 4.4 |
| C | drive-only | full | 1 | 21.8 | 8.9 | 23.3 | 20.2 | 21.0 | 21.4 |
| D | justify-only | full | 2 | 34.4 ± 2.9 | 12.9 ± 2.0 | 25.4 ± 1.4 | 21.0 ± 0.5 | 33.7 ± 3.2 | 36.5 ± 5.1 |
| A | no-graph | full | 2 | 21.8 ± 0.0 | 8.9 ± 0.0 | 23.5 ± 0.3 | 20.8 ± 0.9 | 21.0 ± 0.0 | 21.4 ± 0.0 |
| E | random-hgat | full | 1 | 22.3 | 9.1 | 23.3 | 20.1 | 21.7 | 22.0 |
| | random vector (expected) | | | 18.9 | | 20.3 | | | |

* **A no-graph** and **E random-hgat** sit at the level of a constant vector.
  Without message passing, or with an untrained one, the policy learns one
  default vector per circuit and does no better than guessing.
* **C drive-only is exactly A.** A primary input has no drivers, so under
  DRIVE alone no message ever reaches a PI row: its embedding is a function of
  its own features, the no-graph case. The two runs' losses agree to eight
  digits at every step. Fault information can reach a PI only along JUSTIFY.
* **D justify-only** recovers most of the gain; **B** with both relations is
  best. DRIVE still helps: a PI needs to know what the circuit *downstream*
  of its readers is doing (side inputs, the D-frontier), which is a
  JUSTIFY-then-DRIVE path.
* **B with the care loss** is the strongest variant on the training circuits.

## 7. Generalisation

**Fault generalisation** (unseen sites, training circuits) holds: test-fault,
validation and a training sample score 42.6 / 42.9 / 44.6% (hgat, full,
mean of 3 seeds), so what the policy learned carries to new sites of the same circuits
almost without loss. It is uneven by circuit: c432 82%, c1908 45%, c880 43%,
c1355 38%, c499 18% (seed 0; per-circuit table above).

**Circuit generalisation** (five circuits never trained on) is weak. Pooled
over the 2,459 held-out faults: hgat 26.3 +- 0.3% (3 seeds), justify-only 25.4%, no-graph
23.5 +- 0.3% and drive-only 23.3% (one learned default vector), random 20.3%. Seed 0: above
random on c2670 (28.6 vs 18.9), c3540 (24.8 vs 14.3) and c6288 (44.5 vs 37.5,
a multiplier far deeper than any training circuit); at random on c5315
(15.5 vs 14.2) and c7552 (17.5 vs 16.5), the two largest circuits (2.7k and
3.6k nodes, 178 and 207 PIs against at most 60 PIs in training). Exact match
with PODEM there is ~0: whatever it detects on a new circuit, it detects with
its own vectors. The care-bit loss, better on the training circuits, does not
transfer better.

## 8. Diagnostics

**PI permutation.** Every node of the graph is relabelled at random (x, types,
both edge sets, the PI mask), the policy runs, and its probabilities are read
back by PI identity. PI permutation (hgat_full_s0, 40 faults, random relabelling of every node): max |Δp| = 1.55e-06, same vector 100%, same detection result 100%; of the 12 detected, 67% still detected if the permuted rows were read in PyG order (the negative control) PI permutation (hgat_full_s1, 40 faults, random relabelling of every node): max |Δp| = 9.83e-07, same vector 100%, same detection result 100%; of the 12 detected, 58% still detected if the permuted rows were read in PyG order (the negative control) PI permutation (hgat_full_s2, 40 faults, random relabelling of every node): max |Δp| = 1.79e-06, same vector 100%, same detection result 100%; of the 16 detected, 56% still detected if the permuted rows were read in PyG order (the negative control). As a negative control, the same permuted
model's bits read in raw PyG row order (i.e. a model that trusted node order)
lose a large share of the detections. Unit tests check the same equivariance
on c17 at 3 seeds.

**Fault conditioning.** Same circuit, different faults (hgat, full loss,
seed 0; up to 300 faults per circuit):

| run | set:circuit | faults | distinct vectors | distinct PODEM targets | mean pairwise Hamming (model / PODEM) | fault-blind distinct | mean abs Δp vs blind | detection | fault-blind detection |
|---|---|---|---|---|---|---|---|---|---|
| hgat_full_s0 | test-fault:c17 | 6 | 4 | 3 | 0.307 / 0.240 | 1 | 0.177 | 100.0 | 50.0 |
| hgat_full_s0 | test-fault:c432 | 106 | 52 | 45 | 0.130 / 0.140 | 1 | 0.089 | 82.1 | 26.4 |
| hgat_full_s0 | test-fault:c499 | 100 | 27 | 59 | 0.038 / 0.115 | 1 | 0.071 | 18.0 | 7.0 |
| hgat_full_s0 | test-fault:c880 | 194 | 135 | 124 | 0.099 / 0.122 | 1 | 0.067 | 42.8 | 13.4 |
| hgat_full_s0 | test-fault:c1355 | 299 | 109 | 127 | 0.085 / 0.128 | 1 | 0.076 | 38.1 | 13.0 |
| hgat_full_s0 | test-fault:c1908 | 279 | 194 | 161 | 0.194 / 0.243 | 1 | 0.151 | 44.8 | 30.5 |
| hgat_full_s0 | c2670:c2670 | 300 | 191 | 193 | 0.021 / 0.056 | 1 | 0.020 | 27.0 | 21.0 |
| hgat_full_s0 | c3540:c3540 | 300 | 230 | 219 | 0.141 / 0.202 | 1 | 0.126 | 25.0 | 19.7 |
| hgat_full_s0 | c5315:c5315 | 300 | 267 | 229 | 0.077 / 0.055 | 1 | 0.068 | 16.3 | 16.7 |
| hgat_full_s0 | c7552:c7552 | 300 | 173 | 244 | 0.025 / 0.142 | 1 | 0.028 | 16.7 | 17.7 |
| hgat_full_s0 | c6288:c6288 | 300 | 176 | 242 | 0.197 / 0.463 | 1 | 0.222 | 45.3 | 37.7 |
| no-graph_full_s0 | test-fault:c17 | 6 | 2 | 3 | 0.067 / 0.240 | 1 | 0.047 | 66.7 | 50.0 |
| no-graph_full_s0 | test-fault:c432 | 106 | 11 | 45 | 0.007 / 0.140 | 1 | 0.021 | 29.2 | 26.4 |
| no-graph_full_s0 | test-fault:c499 | 100 | 13 | 59 | 0.007 / 0.115 | 1 | 0.024 | 16.0 | 7.0 |
| no-graph_full_s0 | test-fault:c880 | 194 | 23 | 124 | 0.005 / 0.122 | 1 | 0.011 | 15.5 | 13.4 |
| no-graph_full_s0 | test-fault:c1355 | 299 | 16 | 127 | 0.004 / 0.128 | 1 | 0.017 | 15.4 | 13.0 |
| no-graph_full_s0 | test-fault:c1908 | 279 | 15 | 161 | 0.004 / 0.243 | 1 | 0.023 | 31.5 | 28.0 |
| no-graph_full_s0 | c2670:c2670 | 300 | 36 | 193 | 0.001 / 0.056 | 1 | 0.002 | 25.0 | 20.0 |
| no-graph_full_s0 | c3540:c3540 | 300 | 19 | 219 | 0.003 / 0.202 | 1 | 0.026 | 20.7 | 19.0 |
| no-graph_full_s0 | c5315:c5315 | 300 | 31 | 229 | 0.001 / 0.055 | 1 | 0.004 | 20.7 | 17.0 |
| no-graph_full_s0 | c7552:c7552 | 300 | 9 | 244 | 0.000 / 0.142 | 1 | 0.002 | 18.0 | 17.0 |
| no-graph_full_s0 | c6288:c6288 | 300 | 10 | 242 | 0.002 / 0.463 | 1 | 0.067 | 37.7 | 37.7 |

"Fault-blind" zeroes the five fault columns and nothing else: the policy then
emits one vector per circuit (by construction), so the gap between the two
detection columns is what the fault input buys. On the training circuits it is
large (c432: 26% blind -> 82% conditioned). On held-out c5315 and c7552 it is
zero: there the vector still changes with the fault, but not usefully.

## 9. Where it fails

**hgat_full_s0: detection by fault hardness** (p_rand = share of 1,024 random vectors that detect the fault)

| set | p_rand bin | faults | model | random |
|---|---|---|---|---|
| test-fault | [0, 0.01) | 115 | 14.8 | 0.3 |
| test-fault | [0.01, 0.05) | 157 | 24.2 | 2.9 |
| test-fault | [0.05, 0.2) | 381 | 44.6 | 10.4 |
| test-fault | [0.2, 0.5) | 234 | 59.0 | 36.2 |
| test-fault | [0.5, 1.01) | 97 | 72.2 | 58.7 |
| test-circuit | [0, 0.01) | 247 | 4.5 | 0.3 |
| test-circuit | [0.01, 0.05) | 453 | 8.2 | 2.9 |
| test-circuit | [0.05, 0.2) | 730 | 14.5 | 10.7 |
| test-circuit | [0.2, 0.5) | 765 | 41.4 | 33.1 |
| test-circuit | [0.5, 1.01) | 264 | 65.5 | 58.8 |

**hgat_full_s0: by reach** (largest hop distance, DRIVE u JUSTIFY, from the site to a PI PODEM had to set; K = 32)

| set | hops | faults | model | random |
|---|---|---|---|---|
| test-fault | [0, 9) | 334 | 51.2 | 17.8 |
| test-fault | [9, 17) | 638 | 40.4 | 19.7 |
| test-fault | [17, 33) | 12 | 33.3 | 7.3 |
| test-fault | care PI beyond K | 0.0% of faults | | |
| test-circuit | [0, 9) | 1736 | 29.7 | 22.9 |
| test-circuit | [9, 17) | 709 | 17.8 | 14.3 |
| test-circuit | [17, 33) | 14 | 14.3 | 12.7 |
| test-circuit | care PI beyond K | 0.0% of faults | | |

**hgat_full_s0: same weights, different number of steps at inference** (test-fault)

| steps | 8 | 16 | 24 | 32 | 48 | 64 |
|---|---|---|---|---|---|---|
| detection | 30.6 | 29.0 | 27.5 | 44.0 | 31.6 | 30.0 |

**hgat_care_s0: detection by fault hardness** (p_rand = share of 1,024 random vectors that detect the fault)

| set | p_rand bin | faults | model | random |
|---|---|---|---|---|
| test-fault | [0, 0.01) | 115 | 22.6 | 0.3 |
| test-fault | [0.01, 0.05) | 157 | 34.4 | 2.9 |
| test-fault | [0.05, 0.2) | 381 | 35.7 | 10.4 |
| test-fault | [0.2, 0.5) | 234 | 73.9 | 36.2 |
| test-fault | [0.5, 1.01) | 97 | 83.5 | 58.7 |
| test-circuit | [0, 0.01) | 247 | 3.6 | 0.3 |
| test-circuit | [0.01, 0.05) | 453 | 3.8 | 2.9 |
| test-circuit | [0.05, 0.2) | 730 | 19.0 | 10.7 |
| test-circuit | [0.2, 0.5) | 765 | 38.6 | 33.1 |
| test-circuit | [0.5, 1.01) | 264 | 52.3 | 58.8 |

**hgat_care_s0: by reach** (largest hop distance, DRIVE u JUSTIFY, from the site to a PI PODEM had to set; K = 32)

| set | hops | faults | model | random |
|---|---|---|---|---|
| test-fault | [0, 9) | 334 | 59.6 | 17.8 |
| test-fault | [9, 17) | 638 | 42.5 | 19.7 |
| test-fault | [17, 33) | 12 | 0.0 | 7.3 |
| test-fault | care PI beyond K | 0.0% of faults | | |
| test-circuit | [0, 9) | 1736 | 26.5 | 22.9 |
| test-circuit | [9, 17) | 709 | 18.8 | 14.3 |
| test-circuit | [17, 33) | 14 | 35.7 | 12.7 |
| test-circuit | care PI beyond K | 0.0% of faults | | |

**hgat_care_s0: same weights, different number of steps at inference** (test-fault)

| steps | 8 | 16 | 24 | 32 | 48 | 64 |
|---|---|---|---|---|---|---|
| detection | 25.6 | 23.9 | 27.9 | 47.8 | 29.2 | 27.5 |


**Failure analysis (hgat_full_s0)**

| set | failed / faults | symptom | cause | count |
|---|---|---|---|---|
| test-fault | 551 / 984 | 1 does not excite the fault | 3 wrong PI assignment | 139 |
| test-fault | 551 / 984 | 1 does not excite the fault | 4 multiple-valid-vector ambiguity | 97 |
| test-fault | 551 / 984 | 2 excites but does not propagate | 3 wrong PI assignment | 212 |
| test-fault | 551 / 984 | 2 excites but does not propagate | 4 multiple-valid-vector ambiguity | 103 |
| test-circuit:c2670 | 350 / 490 | 1 does not excite the fault | 3 wrong PI assignment | 144 |
| test-circuit:c2670 | 350 / 490 | 1 does not excite the fault | 4 multiple-valid-vector ambiguity | 13 |
| test-circuit:c2670 | 350 / 490 | 2 excites but does not propagate | 3 wrong PI assignment | 179 |
| test-circuit:c2670 | 350 / 490 | 2 excites but does not propagate | 4 multiple-valid-vector ambiguity | 14 |
| test-circuit:c3540 | 361 / 480 | 1 does not excite the fault | 3 wrong PI assignment | 169 |
| test-circuit:c3540 | 361 / 480 | 1 does not excite the fault | 4 multiple-valid-vector ambiguity | 7 |
| test-circuit:c3540 | 361 / 480 | 2 excites but does not propagate | 3 wrong PI assignment | 175 |
| test-circuit:c3540 | 361 / 480 | 2 excites but does not propagate | 4 multiple-valid-vector ambiguity | 10 |
| test-circuit:c5315 | 421 / 498 | 1 does not excite the fault | 3 wrong PI assignment | 186 |
| test-circuit:c5315 | 421 / 498 | 1 does not excite the fault | 4 multiple-valid-vector ambiguity | 8 |
| test-circuit:c5315 | 421 / 498 | 2 excites but does not propagate | 3 wrong PI assignment | 208 |
| test-circuit:c5315 | 421 / 498 | 2 excites but does not propagate | 4 multiple-valid-vector ambiguity | 19 |
| test-circuit:c7552 | 406 / 492 | 1 does not excite the fault | 3 wrong PI assignment | 244 |
| test-circuit:c7552 | 406 / 492 | 1 does not excite the fault | 4 multiple-valid-vector ambiguity | 4 |
| test-circuit:c7552 | 406 / 492 | 2 excites but does not propagate | 3 wrong PI assignment | 157 |
| test-circuit:c7552 | 406 / 492 | 2 excites but does not propagate | 4 multiple-valid-vector ambiguity | 1 |
| test-circuit:c6288 | 277 / 499 | 1 does not excite the fault | 3 wrong PI assignment | 176 |
| test-circuit:c6288 | 277 / 499 | 1 does not excite the fault | 4 multiple-valid-vector ambiguity | 24 |
| test-circuit:c6288 | 277 / 499 | 2 excites but does not propagate | 3 wrong PI assignment | 68 |
| test-circuit:c6288 | 277 / 499 | 2 excites but does not propagate | 4 multiple-valid-vector ambiguity | 9 |

Representative failures:

| set | circuit | fault | symptom | cause | wrong / care bits | wrong beyond K | unsure wrong | max care-PI hops |
|---|---|---|---|---|---|---|---|---|
| test-fault | c432 | G63->G138 SA1 (branch) | 2 excites but does not propagate | 4 multiple-valid-vector ambiguity | 1 / 10 | 0 | 1 | 6 |
| test-fault | c432 | G82->n61 SA0 (branch) | 2 excites but does not propagate | 4 multiple-valid-vector ambiguity | 1 / 10 | 0 | 1 | 8 |
| test-fault | c432 | G92->n228 SA0 (branch) | 2 excites but does not propagate | 4 multiple-valid-vector ambiguity | 1 / 22 | 0 | 1 | 8 |
| test-fault | c432 | n94 SA1 (stem) | 1 does not excite the fault | 4 multiple-valid-vector ambiguity | 1 / 8 | 0 | 1 | 7 |
| test-fault | c432 | n100 SA1 (stem) | 1 does not excite the fault | 3 wrong PI assignment | 1 / 5 | 0 | 0 | 6 |
| test-fault | c432 | n167 SA1 (stem) | 1 does not excite the fault | 3 wrong PI assignment | 3 / 11 | 0 | 1 | 8 |
| test-fault | c432 | n213 SA1 (stem) | 1 does not excite the fault | 3 wrong PI assignment | 3 / 20 | 0 | 1 | 9 |
| test-fault | c432 | n306 SA0 (stem) | 2 excites but does not propagate | 3 wrong PI assignment | 2 / 12 | 0 | 0 | 9 |
| test-fault | c432 | n306 SA1 (stem) | 2 excites but does not propagate | 3 wrong PI assignment | 2 / 14 | 0 | 1 | 9 |
| test-fault | c432 | G422->n309 SA1 (branch) | 1 does not excite the fault | 4 multiple-valid-vector ambiguity | 1 / 7 | 0 | 1 | 6 |
| test-fault | c432 | G329->n182 SA0 (branch) | 2 excites but does not propagate | 3 wrong PI assignment | 5 / 15 | 0 | 1 | 7 |
| test-fault | c499 | G282 SA0 (stem) | 1 does not excite the fault | 4 multiple-valid-vector ambiguity | 1 / 40 | 0 | 1 | 9 |
| test-circuit:c2670 | c2670 | G1885 SA1 (stem) | 1 does not excite the fault | 3 wrong PI assignment | 4 / 5 | 0 | 2 | 5 |
| test-circuit:c2670 | c2670 | G2250->G2896 SA1 (branch) | 1 does not excite the fault | 3 wrong PI assignment | 13 / 19 | 0 | 1 | 8 |
| test-circuit:c2670 | c2670 | G2978->G3293 SA0 (branch) | 2 excites but does not propagate | 3 wrong PI assignment | 14 / 26 | 0 | 3 | 10 |
| test-circuit:c2670 | c2670 | G1250->n660 SA0 (branch) | 1 does not excite the fault | 4 multiple-valid-vector ambiguity | 5 / 5 | 0 | 3 | 5 |
| test-circuit:c2670 | c2670 | G2613->n1050 SA1 (branch) | 2 excites but does not propagate | 3 wrong PI assignment | 5 / 16 | 0 | 0 | 11 |
| test-circuit:c2670 | c2670 | G2970->G2970.PO SA0 (branch) | 1 does not excite the fault | 3 wrong PI assignment | 3 / 8 | 0 | 0 | 11 |
| test-circuit:c2670 | c2670 | G2359->G3007 SA0 (branch) | 2 excites but does not propagate | 3 wrong PI assignment | 12 / 21 | 0 | 2 | 7 |
| test-circuit:c2670 | c2670 | G1827->G2469 SA1 (branch) | 1 does not excite the fault | 4 multiple-valid-vector ambiguity | 5 / 5 | 0 | 3 | 4 |
| test-circuit:c2670 | c2670 | G1042->n435 SA1 (branch) | 2 excites but does not propagate | 4 multiple-valid-vector ambiguity | 1 / 4 | 0 | 1 | 3 |
| test-circuit:c2670 | c2670 | G1600 SA1 (stem) | 1 does not excite the fault | 4 multiple-valid-vector ambiguity | 1 / 4 | 0 | 1 | 4 |
| test-circuit:c2670 | c2670 | G7 SA0 (stem) | 2 excites but does not propagate | 4 multiple-valid-vector ambiguity | 1 / 2 | 0 | 1 | 2 |
| test-circuit:c2670 | c2670 | n494 SA1 (stem) | 2 excites but does not propagate | 4 multiple-valid-vector ambiguity | 1 / 3 | 0 | 1 | 4 |

## 10. Diagnosis: what limits direct synthesis

Section 18 of the brief asks which of five things limits detection. Evidence for each:

1. **Training data / memorisation: not the limit within a circuit.** The policy
   *underfits* its own training faults (44.6 +- 3.2% detected, 3 seeds), and test faults on new
   sites score nearly the same. More of the same faults would not help much;
   more and larger *circuits* are the obvious lever for transfer (training
   circuits top out at 60 PIs and 1k nodes; the two at-chance held-out circuits
   are 3-4x larger).
2. **Supervised objective and the multiple-valid-vector issue: a real,
   measured handicap.** Detection (42.6%) is nearly twice cube match (22.4%): about
   half of the detected faults are detected by vectors that are not PODEM's,
   so the BCE target is one corner of a much larger target set. Training on
   PODEM's care bits only (don't-cares free) lifts test-fault detection
   42.6 +- 1.9% -> 48.1 +- 3.9% (3 seeds each) and cube match
   22.4 +- 1.1 -> 31.4 +- 3.7%. The cube gain is clear; the detection gain
   (+5.5 points) is about two standard errors. It does not help on held-out circuits.
3. **Vector head: independent bits.** Each PI's bit comes from its own
   embedding alone, and detection needs every care bit right at once. The
   failures are mostly *confident* wrong care bits (cause 3), not coin flips
   (cause 4): the head commits to a value that a joint decision would have
   ruled out. A head that coordinates PIs (iterative or autoregressive) is the
   natural next experiment; it is deliberately out of scope here.
4. **HGAT representation: reach is enough, precision decays with distance.**
   No fault needed a PI more than 32 hops (DRIVE u JUSTIFY) from its site, so
   failure class 5 never fires. But detection falls from 51% (all care PIs
   within 8 hops) to 40% (9-16) to 33% (17-32), and the trained policy works
   only at exactly K = 32 (about 30% at 24 or 48 steps): the head reads one
   specific transient state, not a converged one. On c5315 / c7552 the
   fault-conditioned and fault-blind vectors detect equally often: what a PI
   should do for a given fault has not transferred there.
5. **Encoder vs head vs objective, ranked.** The ablations put the floor at a
   constant vector and show the learned JUSTIFY path carries everything above
   it; the objective change buys about 5 points; train ~= test rules out
   overfitting. Stage 4 is a meaningful but weak supervised baseline. Moving to
   PPO would not fix any of 2-4 above and would hide them, so it should wait.

Failure symptoms split roughly evenly between *not excited* (the site never
takes the opposite value) and *excited but blocked* (the error dies on the way
to an output), which tells a later reward designer that both halves of the
D-algorithm problem need signal.

## 11. Tests

`tests/test_podem.py` (37) and `tests/test_vector_policy.py` (25):

| area | tests |
|---|---|
| teacher | eval3 exact for 16 cell types; PODEM == exhaustive testability on c17 / c17_gates / mux_xor x 5 flows, a redundant toy and a complex-cell toy; cubes detect under every fill; c432 cubes under random fills; a corrupted target makes the builder raise |
| architecture | the encoder is the Stage 3.5 block (K = 32, shared, injection, 64 wide, same parameter count) for all four relation sets; the head is shared across PIs |
| shapes | dynamic PI count (3 and 5 PIs, one model); PI embedding extraction = `H[sorted(pis)]`; output shape; binary decode; `forward_data(HeteroData)` == raw tensors |
| gradients | a gradient reaches the head and every encoder parameter (both W_r, phi, a_r, P); a frozen encoder gets none; no NaN / Inf in logits or either loss |
| conditioning | different faults give different logits; zeroing the fault columns makes them identical |
| batching | our collate and PyG `Batch.from_data_list` both equal one-at-a-time, across two circuits |
| ordering | PI order deterministic and equal to the HeteroData row order; node-permutation equivariance of logits, vectors and detection |
| scoring | generated vectors are scored by `simulate.detects`; random-guess baseline is a probability; failure classes |
| splits | fault split has no key or site overlap and is reproducible; train and held-out circuit lists are disjoint |
| behaviour | 300 Adam steps on c17 bring detection above 90% and above guessing + 20 points |

On the laptop (Yosys 0.68, the toolchain Stages 1 to 3.5 were built with):
**908 passed, 0 failed** (846 from Stages 1 to 3.5, 62 new).

On the Kaggle box (Yosys 0.69): 906 passed, 2 failed. The 2 are
`test_probes.py::test_depth_matches_the_iscas85_sweep` for c432 under the
`nand` and `gates` flows, which pin Yosys `abc` output depths; they failed
identically on the untouched Stage 3.5 checkout with that Yosys, before any
Stage 4 code existed. `techmap`, the flow used here, is identical on both.

## 12. Run it

```bash
python scripts/stage4_build.py --jobs 4                       # PODEM targets, ~2 min on 4 cores
python scripts/stage4_build.py --circuits c1355 --limit 200   # as used for c1355
python scripts/stage4_train.py --baselines-only
for v in hgat drive-only justify-only no-graph random-hgat; do
  python scripts/stage4_train.py --variant $v --loss full --seed 0 --device cuda:0
done
python scripts/stage4_train.py --variant hgat --loss care --seed 0 --device cuda:0
python scripts/stage4_analysis.py --run hgat_full_s0           # hardness / reach / steps
python scripts/stage4_latency.py --run hgat_full_s0 --device cuda:0
python scripts/stage4_report.py                                # -> results/stage4/summary.md
```

## 13. Files

| path | what it is |
|---|---|
| `src/podem.py` | PODEM over `CircuitGraph`, `eval3`, `pi_order`, `to_vector`, `to_pattern` |
| `src/vector_policy.py` | `stage35_encoder`, `VectorHead`, `VectorPolicy`, `decode`, `vector_loss` |
| `src/vector_data.py` | `CircuitTensors`, `Example`, `build_examples` (validated targets), `split_by_site`, `collate`, `detected_by`, `random_detect_prob`, `classify_failure`, `permute_nodes` |
| `scripts/stage4_build.py` | the PODEM dataset, one `.pt` per circuit in `build/stage4/` (not committed) |
| `scripts/stage4_train.py` | training, evaluation, baselines, permutation / conditioning checks, failure report |
| `scripts/stage4_analysis.py`, `stage4_latency.py`, `stage4_report.py` | hardness / reach / steps cuts, latency, tables |
| `results/stage4/*.json`, `summary.md` | every run, the baselines, the analyses, the tables |

## 14. Limits

* One PODEM cube per fault as the target, 0-filled. The model is judged by
  detection, but it is *trained* toward one corner of one cube.
* Faults PODEM aborted are excluded, so the hardest faults are never trained
  on and never scored (13% of c1355, under 4% elsewhere).
* Uncollapsed `techmap` fault lists; equivalent faults can straddle the split.
* 2,500 steps; validation detection was still rising at the end of the main
  runs, so these numbers are a floor for this architecture, not its ceiling.
* One deterministic vector per fault. Coverage of a fault list by a test SET,
  compaction and fault dropping are not measured here.
* Yosys 0.69 on the Kaggle box vs 0.68 on the laptop: the two Stage 3 tests
  that pin `abc` depths for the `nand` / `gates` flows fail on 0.69 (they did
  before any Stage 4 code); `techmap`, used here, is identical.

Stage 5 (PPO) is not started.
