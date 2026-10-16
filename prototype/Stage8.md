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
