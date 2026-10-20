# Stage 14 — SmartPODEM: SCOAP-aware neural backtrace and per-circuit adaptation

## 0. The answer

(filled in from results/stage14/tables.md at the end of the stage)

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
