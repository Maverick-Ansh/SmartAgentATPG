# Stage 8: Reproducible transfer and real-benchmark validation

```
(circuit, fault) -> topological encoder -> PI head -> one vector                     CA, unchanged
Task 1   re-score Stage 7's headline checkpoints on data rebuilt from scratch; audit splits
Task 2   gatesmix at three seeds (Stage 7 had one); why NAND / NOR / XNOR never trained
Task 3   R8: 18 real benchmark circuits (ISCAS-89, ITC'99 full-scan cores), validation only
Task 4   does R8 rank checkpoints the way the blind held-out circuits do?
Task 5   c7552 / c6288 misses split by exact simulation (never excited / excited but lost)
Task 6   longer training vs more structural families vs gate-mix vs both
judged by exact single-fault simulation, per fault, every number                       ALWAYS
```

Stage 7 left three things open: its largest cross-flow effect (gatesmix, +25.6 points on
multi-gate netlists) rested on one seed, no validation signal could rank checkpoints of one
architecture, and the c7552 / c6288 failures were described but not explained. Stage 8 runs
on one Kaggle box (2 x T4, 4 vCPU) inside a four-hour budget. It reproduces Stage 7 from
committed artifacts, completes gatesmix to three seeds, builds a validation tier of real
circuits that no model has seen, tests whether it predicts held-out transfer, and splits the
hardest failures by exact simulation. No PPO, no adversary, no new architecture.

Every generated table is in `results/stage8/tables.md` (from `scripts/stage8_report.py`, which
reads only result files). The pre-registration is `results/stage8/protocol.md` (commit 8e0af1f,
written before any R8 score existed and before any Stage 8 run had taken a step).

(sections 0-9 are written from the tables once the runs land)

## 1. Reproduction and audit of Stage 7

**Everything reproduces, to the fault.** The box was a fresh Kaggle container. All data was rebuilt
from scratch (`box/setup.sh`, then the Stage 6.5 / 7 build scripts, 7 + ~40 minutes) and compared
with the committed build records: all 10 records (gates and aig flow builds and maps, X7, V7, V7
derived, re-flowed training circuits, ISCAS native and gates-dec maps) match per circuit (detected,
redundant, aborted counts and every mapping check). Every cross-representation map was re-verified
while rebuilding (detection signature on 2,048 random vectors per mapped fault, equivalence on
4,096 patterns per netlist pair, every transferred PODEM target re-simulated): 0 mismatches.
`scripts/stage8_repro.py` then re-scored Stage 7's headline checkpoints from the committed `.pt`
files (md5 identical to Stage 7's records) and compared every per-fault bit with Stage 7's stored
records: **0 mismatches in 43,877 scored faults** (test sets: Stage 6's CA x 3, the Stage 7
selected CA10k@2500 raw weights x 3, gatesmix seed 0; cross-flow sets: CA x 3 and gatesmix seed 0
on gates and gates-dec). The headline numbers come out exactly:

| Stage 7 claim | Stage 7 | recomputed |
|---|---|---|
| CA, held-out gates-flow faults | 25.4 | 25.4 |
| CA, the same faults in gates-dec (NAND / NOR / XNOR split) | 43.6 | 43.6 |
| Stage 7 selected (CA10k@2500 raw), held-out | 44.0 | 44.0 |
| CA, held-out | 37.9 | 37.9 |
| gatesmix seed 0, held-out gates | 51.1 | 51.1 |

Stage 7's `tables.md` and `summary.json` also regenerate byte for byte from the committed result
files (`stage7_report.py`, `git diff --exit-code` rc 0).

**Leakage audit** (`scripts/stage8_audit.py`, `results/stage8/audit.json`), for every Stage 8
training condition (syn, gatesmix, x7, x7gm; vocab was asserted by Stage 7's tests):

* no training example comes from a held-out test circuit, a Stage 6 validation circuit, a V7,
  R8 or diagnostic circuit, in any representation;
* every gates-flow training example belongs to one of the 26 generated TRAINING circuits (no
  synthesis flow of a test or validation circuit is trained on);
* fault keys and wire sites are disjoint between training and the familiar test and validation
  sets (0 overlaps in every condition);
* Stage 8's gatesmix list equals Stage 7's exactly (15,656 examples, the same 63 circuit keys, the
  same per-circuit techmap / gates split), so seeds 1 and 2 complete the same condition.

One thing worth stating plainly, because the split unit matters: the Stage 4 split is by WIRE
(`vector_data.split_by_site`: node plus branch, both polarities together), so a stem and its
branches are different wires and may land in different splits. 233 of the 463 nodes that carry a
familiar test fault also carry a training fault on another wire. My first version of the Stage 8
test checked node-level disjointness and failed for that reason; the split itself is as designed
(wire-level disjoint, tested), and the familiar test set was already known to be a measure of
fitting, not transfer (Stage 7 section 8). The held-out circuits share nothing with training.

## 2a. Why the NAND / NOR / XNOR parameters never trained

The mechanism is exact, and it is tested (`test_a_cell_type_absent_from_training_gets_exactly_zero_gradient`).
A node type enters the topological encoder in two places: its one-hot column of the input
projection, and its rows of the type-pair embedding phi in the forward and backward sweeps.

* The input projection has no bias. Its output for node v is W x_v, so the gradient of the loss
  with respect to column t of W is the sum over nodes of (upstream gradient at v) x (x_v)_t. The
  one-hot entry (x_v)_t is 0 on every node whose type is not t. If no training graph contains a
  node of type t, every term is 0 and the column's gradient is exactly 0.
* A phi row for the pair (t_v, t_u) is read only when an edge joins nodes of those types. A row
  that no edge indexes is never in the computation graph and gets no gradient (an embedding's
  gradient is non-zero only on the rows it looked up).
* Adam turns a zero gradient into a zero step: the first and second moments stay 0, so the update
  is 0 / (sqrt(0) + eps) = 0. There is no weight decay. So the parameter stays at its initial value
  to the bit, for any number of steps.

The techmap flow writes every NAND as AND + NOT, NOR as OR + NOT and XNOR as XOR + NOT, so CA's 32
training netlists contain zero NAND, NOR and XNOR nodes (counted from the training graphs, below).
On c17 the test reproduces it in six steps: trained on techmap c17 (AND / NOT) the NAND column and
NAND phi rows are bit-identical to their initial values while AND's move; trained on the native c17
(six NAND cells) the NAND parameters move.


## 3. R8: a validation tier of real circuits

**What was available.** The repository holds 11 real circuits, all ISCAS-85, and every one is
already spoken for: c17, c432, c499, c880, c1355 and c1908 are training circuits (their unseen
faults are the "familiar" test and the old validation set), and c2670, c3540, c5315, c7552 and
c6288 are the final held-out test. The held-out circuits have been scored in every stage since
Stage 4, so decisions across the project were made seeing them; only checkpoints trained in
Stage 8 are scored on them blind. No real circuit was free for validation. Moving a test circuit
into validation would have destroyed the test, so R8 comes from two other benchmark suites.

**What R8 is.** 13 ISCAS-89 and 5 ITC'99 circuits as full-scan combinational cores (`src/real8.py`):
every flip-flop `Q = DFF(D)` is cut, Q becomes a pseudo-primary input and D a pseudo-primary
output. That is the circuit scan-based ATPG actually targets, and a test for the core is a test for
the circuit under full scan. The 18 .bench files are vendored unchanged in `circuits/real8/raw/`
(Tallinn University of Technology mirror, md5 recorded). The list was fixed from file headers
alone before any model was scored on them (`protocol.md`): base circuits only, one per
near-duplicate group (s1238 ~ s1196, s1494 ~ s1488, s832 ~ s820, s713 ~ s641, s420 / s838 = scaled
s208), about 100 to 9,000 gates, both suites. A test checks the cut on a toy sequential circuit: one
evaluation of the core equals one clock of the sequential circuit for every state and input.

Each core is synthesized in techmap (the test flow) and gates (abc multi-gate cells), checked
against its .bench file on 4,096 random patterns at every output, and labelled by PODEM (limit
200) on 200 of that flow's OWN sampled faults. No fault is mapped between flows: a gates fault is a
fault of the gates netlist, and its target is re-simulated there (tested). The duplicate audit over
all 116 circuits of every pool (gate-type counts and a name-free hash of the gate DAG) found **no
shared fingerprint**: R8 overlaps nothing.

R8 spans 207 to 11,197 techmap nodes, depth 12 to 108, and 13 to 700 inputs (s13207 has 638 scan
flip-flops, three times c7552's 207 inputs). Its cells are AND, OR, NAND, NOR and NOT only, no XOR,
which is also true of the five held-out ISCAS-85 circuits (c6288 is 2,128 NOR + 256 AND + 32 NOT).
The generated V7 circuits, by contrast, are adder / multiplier / parity families full of XOR. The
largest R8 depth (108, b14) is still below c6288's 240. Full table in `tables.md` section 3.


## 4. Checkpoint selection: does R8 predict transfer?

R (R8 techmap, circuit-macro detection) and its pre-registered secondary parts were computed for
Stage 7's 90 checkpoints (every stage from 4.5 to 7) and for the 28 Stage 8 checkpoints, and
correlated (Spearman, run-level bootstrap) with held-out detection on the five ISCAS-85 test
circuits. The metric was fixed in `protocol.md` before any checkpoint was scored on R8. The 90
older checkpoints had been scored on test by Stage 7, so for them R is a new metric meeting old
test numbers; the Stage 8 checkpoints are scored on test only after the selection was frozen.

[[SELECTION-TABLE]]

* **Across model families R8 is the best validation signal this project has had.** Over all 90
  Stage 4.5-7 checkpoints, rho(R, held-out) = **+0.90 [+0.76, +0.95]**, against +0.73 for V7's M
  and +0.09 for the old familiar validation set; R beats M by +0.17 [+0.03, +0.33]. H1 is confirmed.
* **Among CA-architecture checkpoints R tracks transfer where M did not.** On the 55 CA-type
  checkpoints of Stages 6-7, rho(R) = **+0.62 [+0.13, +0.84]**, an interval above zero for the
  first time in the project, while M sits at +0.11 [-0.24, +0.59] and the old set at -0.04. The
  registered H2 (rho(R) - rho(M) above zero) misses narrowly: +0.51 [-0.04, +0.85]. The large R8
  circuits alone track best (R large +0.74 [+0.45, +0.87]).
* **Within one run R does not order the snapshots.** Kendall's tau between R and held-out across
  the snapshots of a single CA run averages -0.19 over 10 runs (M +0.16, old val -0.10). R ranks
  runs and recipes; it does not say which step of one run to keep.
* **Selection regret.** The single CA-architecture checkpoint with the best R scores 44.1% held-out
  (the best of all 55 is 46.1%); the best-M checkpoint scores 35.9% and the best old-val checkpoint
  34.6%. So R would have picked a near-best checkpoint where V7 and the old set picked poor ones.


## 6. What causes the c7552 and c6288 failures

`scripts/stage8_failures.py` takes every sampled held-out fault of c7552 and c6288, the model's
vector (threshold 0.5, as every evaluation), and simulates each (fault, vector) pair exactly in its
own lane of a bit-parallel pass (checked against `simulate.detects` pair by pair in the tests).
Each miss falls in exactly one of two classes, by construction:

* **never activated**: the good value on the faulted line equals the stuck value, so the fault is
  invisible under this vector;
* **activated, not propagated**: the line is flipped but the difference dies before any primary
  output. For these the lane also records how close the error got: the fewest hops from any line
  carrying the error to a primary output, against the fault site's own distance.

Cross-cut: **close to a detecting vector**, tested exhaustively: does any single-input change of
the vector detect the fault (all 207 / 32 inputs tried), and on c6288 any two-input change (all
496 pairs). There is no "other" class: exact simulation decides every miss. The diagnosis ran after
the Stage 8 selection was frozen and feeds no selection.

[[FAILURE-TABLES]]

<!-- REPRODUCE-START -->
## Reproduce

```
# a Kaggle box (2 x T4), OSS CAD Suite 2026-10-10 (Yosys 0.69+274), from prototype/
bash box/setup.sh                                  # clone, PyG 2.8.1, Yosys, Stage 4 / 6 data (7 min)
# the job queue: box/worker.sh with Q=/kaggle/working/q8 LOG=/kaggle/working/logs8, two workers per
# GPU for training ('^2') and two for builds / scoring ('^0'); box/feeder8.sh feeds box/jobs8/*.job
# from main; box/pusher8.sh pushes results to kaggle-xfer; box/mon8.sh logs load / memory / GPU
python scripts/stage65_flow_build.py --flow gates --jobs 2      # and aig; then stage65_flow_map.py
python scripts/stage7_build.py --what x7 / v7 v7der / reflow iscas_maps --jobs 2
python scripts/stage8_build.py --what audit r8 --jobs 2         # R8 (18 full-scan cores), pool audit
python scripts/stage8_build.py --what diag --jobs 2             # 14x14, 16x16 generated multipliers
F="--head independent --loss care --surrogate 0.1 --surrogate-sim cpu --surrogate-one-circuit"
python scripts/stage8_train.py --data gatesmix -- $F --steps 5000 --snapshots 1250,2500,3750 --seed 1   # and 2
python scripts/stage8_train.py --data x7gm -- $F --steps 5000 --snapshots 1250,2500,3750 --seed 0       # and 1
python scripts/stage8_eval.py --mode r8 --rep techmap [--only REGEX] [--shard i/n]    # validation
python scripts/stage8_eval.py --mode val7 --only '^s8/' --sets '^(val$|synval:|v7:techmap:)'
python scripts/stage8_select.py                                  # -> results/stage8/selection.json
python scripts/stage8_eval.py --mode test --only '^s8/'          # refuses before selection.json
python scripts/stage8_eval.py --mode flows --only '^s8/...gatesmix|x7gm$'
python scripts/stage8_failures.py --ids ...                      # refuses before selection.json
python scripts/stage8_repro.py; python scripts/stage8_audit.py
python -m pytest -q tests/
python scripts/stage8_report.py                                  # -> results/stage8/tables.md
```

Every job file and every job's log is in `results/stage8/logs/` (`*.job`, `*.txt`, `*.done`
holding the exit code; `mon.txt` is the box monitor).

## Files

* `Stage8.md` (this report), `results/stage8/tables.md` and `summary.json` (generated),
  `results/stage8/protocol.md` (pre-registration).
* `results/stage8/{r8_techmap,r8_gates,val7,test,flows,failures}/*.json`: per checkpoint, per set,
  detection bits (and activation bits on R8 and test); `selection.json`, `repro.json`, `audit.json`,
  `audit_pools.json`, `build_r8.json`, `build_diag.json`.
* `results/stage8/runs/*.json`, `results/stage8/ckpt/`: the four Stage 8 runs and their snapshots.
* Code: `src/real8.py`, `scripts/stage8_*.py`, `box/{feeder8,pusher8,mon8}.sh`, `box/jobs8/`,
  `tests/test_stage8.py`; `circuits/real8/raw/` holds the 18 vendored .bench files,
  `circuits/real8/` their full-scan cores, `circuits/diag8/` the diagnostic multipliers.
<!-- REPRODUCE-END -->
