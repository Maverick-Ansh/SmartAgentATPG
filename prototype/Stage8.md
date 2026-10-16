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
