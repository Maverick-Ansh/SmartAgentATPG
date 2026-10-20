# Stage 13 tables (ckSL_c7552)

Runtime is comparable only WITHIN one pass (tag): passes ran under different CPU load.
Accounting fix applied to 0 non-escalated selective records (inference cost zeroed).

Faults with every method recorded: 500 (incomplete: 0).

Contradictions (one method DETECTED, another PROVEN_UNTESTABLE on the same fault): **0**.
UNRESOLVED records (verify failure / backtrace error): **0**.

## Setup

| circuit | nodes | PIs | faults | budget | tau | flip budget | device | ckpt md5 | graph prep ms | neural prep ms |
|---|---|---|---|---|---|---|---|---|---|---|
| c7552 | 3609 | 207 | 500 | 200 | 0.1 | 32 | cpu | 25936abf | 334 | 81 |

## 1. Coverage at the fixed budget (all faults, nothing excluded)

### All circuits pooled

| method | n | det | untestable | aborted | unresolved | cov |
|---|---|---|---|---|---|---|
| M0 | 500.00 | 492.00 | 3.00 | 5.00 | 0.00 | 98.40 |
| M2 | 500.00 | 476.00 | 3.00 | 21.00 | 0.00 | 95.20 |
| M2b | 500.00 | 476.00 | 3.00 | 21.00 | 0.00 | 95.20 |
| M3b | 500.00 | 476.00 | 3.00 | 21.00 | 0.00 | 95.20 |
| Sb | 500.00 | 495.00 | 3.00 | 2.00 | 0.00 | 99.00 |

### c7552

| method | n | det | untestable | aborted | unresolved | cov |
|---|---|---|---|---|---|---|
| M0 | 500.00 | 492.00 | 3.00 | 5.00 | 0.00 | 98.40 |
| M2 | 500.00 | 476.00 | 3.00 | 21.00 | 0.00 | 95.20 |
| M2b | 500.00 | 476.00 | 3.00 | 21.00 | 0.00 | 95.20 |
| M3b | 500.00 | 476.00 | 3.00 | 21.00 | 0.00 | 95.20 |
| Sb | 500.00 | 495.00 | 3.00 | 2.00 | 0.00 | 99.00 |

## 2. Versus M0, fault by fault (paired, same faults)

gain = M0 not DETECTED -> method DETECTED; loss = M0 DETECTED -> method not DETECTED; p = exact McNemar on gain vs loss.

| method | gain | loss | p | solved_M0_aborted | of_M0_aborted | both_det | fewer_bt | more_bt | fewer_impl | more_impl | faster | slower |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M2 | 2 | 18 | 0.0004 | 2 | 5 | 4.7e+02 | 19 | 3.1e+02 | 1.3e+02 | 2.8e+02 | 0 | 4.7e+02 |
| M2b | 3 | 19 | 0.00086 | 3 | 5 | 4.7e+02 | 24 | 2.8e+02 | 1.4e+02 | 2.6e+02 | 0 | 4.7e+02 |
| M3b | 3 | 19 | 0.00086 | 3 | 5 | 4.7e+02 | 27 | 2.4e+02 | 2.7e+02 | 1.9e+02 | 0 | 4.7e+02 |
| Sb | 3 | 0 | 0.25 | 3 | 5 | 4.9e+02 | 4 | 0 | 4 | 0 | 2e+02 | 2.9e+02 |

Per circuit: M0-aborted faults the method DETECTS (of M0-aborted) / regressions (M0 detected, method not)

| circuit | M0_aborted | M2 | M2b | M3b | Sb |
|---|---|---|---|---|---|
| c7552 | 5 | 2 / 18 | 3 / 19 | 3 / 19 | 3 / 0 |

## 3. Search effort and end-to-end runtime (per fault; budget-aborted runs included)

total_ms = prep (fault columns) + neural forward + pre-search simulation + PODEM + verification; circuit-level prep (graph, SCOAP, tensors, model warm-up) is in the Setup table and NOT in these sums.

### All circuits pooled

| method | n | bt_mean | bt_med | bt_p95 | impl_mean | impl_med | impl_p95 | gate_evals_mean | ms_med | ms_p95 | ms_mean | total_s | neural_s | presearch_s | podem_s | fwd | sim_calls |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M0 | 500.0 | 2.8 | 0.0 | 4.0 | 33.2 | 23.5 | 69.0 | 5212.9 | 14.0 | 21.4 | 15.4 | 7.7 | 0.0 | 0.0 | 4.3 | 0.0 | 0.0 |
| M2 | 500.0 | 12.7 | 2.0 | 52.1 | 49.0 | 31.0 | 126.1 | 6320.4 | 76.5 | 101.8 | 79.9 | 40.0 | 30.9 | 0.0 | 5.6 | 500.0 | 0.0 |
| M2b | 500.0 | 13.4 | 2.0 | 51.6 | 50.3 | 29.0 | 127.2 | 6703.4 | 76.2 | 102.3 | 80.1 | 40.0 | 30.9 | 0.0 | 5.8 | 500.0 | 0.0 |
| M3b | 500.0 | 12.7 | 1.0 | 51.0 | 42.9 | 22.0 | 125.0 | 4862.2 | 83.3 | 109.2 | 83.6 | 41.8 | 30.9 | 4.4 | 4.4 | 500.0 | 10933.0 |
| Sb | 500.0 | 1.5 | 0.0 | 4.0 | 30.7 | 23.5 | 69.0 | 5071.1 | 14.1 | 23.9 | 16.6 | 8.3 | 0.5 | 0.1 | 4.2 | 9.0 | 269.0 |

### c7552

| method | n | bt_mean | bt_med | bt_p95 | impl_mean | impl_med | impl_p95 | gate_evals_mean | ms_med | ms_p95 | ms_mean | total_s | neural_s | presearch_s | podem_s | fwd | sim_calls |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M0 | 500.0 | 2.8 | 0.0 | 4.0 | 33.2 | 23.5 | 69.0 | 5212.9 | 14.0 | 21.4 | 15.4 | 7.7 | 0.0 | 0.0 | 4.3 | 0.0 | 0.0 |
| M2 | 500.0 | 12.7 | 2.0 | 52.1 | 49.0 | 31.0 | 126.1 | 6320.4 | 76.5 | 101.8 | 79.9 | 40.0 | 30.9 | 0.0 | 5.6 | 500.0 | 0.0 |
| M2b | 500.0 | 13.4 | 2.0 | 51.6 | 50.3 | 29.0 | 127.2 | 6703.4 | 76.2 | 102.3 | 80.1 | 40.0 | 30.9 | 0.0 | 5.8 | 500.0 | 0.0 |
| M3b | 500.0 | 12.7 | 1.0 | 51.0 | 42.9 | 22.0 | 125.0 | 4862.2 | 83.3 | 109.2 | 83.6 | 41.8 | 30.9 | 4.4 | 4.4 | 500.0 | 10933.0 |
| Sb | 500.0 | 1.5 | 0.0 | 4.0 | 30.7 | 23.5 | 69.0 | 5071.1 | 14.1 | 23.9 | 16.6 | 8.3 | 0.5 | 0.1 | 4.2 | 9.0 | 269.0 |

## 4. Difficult faults: M0 aborted or needed > 10 backtracks

### Hard faults pooled (9 faults)

| method | n | det | untestable | aborted | unresolved | cov |
|---|---|---|---|---|---|---|
| M0 | 9.00 | 4.00 | 0.00 | 5.00 | 0.00 | 44.44 |
| M2 | 9.00 | 6.00 | 0.00 | 3.00 | 0.00 | 66.67 |
| M2b | 9.00 | 7.00 | 0.00 | 2.00 | 0.00 | 77.78 |
| M3b | 9.00 | 7.00 | 0.00 | 2.00 | 0.00 | 77.78 |
| Sb | 9.00 | 7.00 | 0.00 | 2.00 | 0.00 | 77.78 |

### Hard faults pooled: effort

| method | n | bt_mean | bt_med | bt_p95 | impl_mean | impl_med | impl_p95 | gate_evals_mean | ms_med | ms_p95 | ms_mean | total_s | neural_s | presearch_s | podem_s | fwd | sim_calls |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M0 | 9.0 | 129.6 | 201.0 | 201.0 | 302.4 | 450.0 | 464.0 | 24839.4 | 53.3 | 91.4 | 51.8 | 0.5 | 0.0 | 0.0 | 0.4 | 0.0 | 0.0 |
| M2 | 9.0 | 72.4 | 5.0 | 201.0 | 174.7 | 48.0 | 443.0 | 21452.1 | 80.2 | 180.1 | 105.3 | 0.9 | 0.5 | 0.0 | 0.4 | 9.0 | 0.0 |
| M2b | 9.0 | 48.7 | 3.0 | 201.0 | 121.8 | 44.0 | 423.4 | 11308.3 | 78.6 | 124.1 | 87.0 | 0.8 | 0.5 | 0.0 | 0.2 | 9.0 | 0.0 |
| M3b | 9.0 | 48.6 | 3.0 | 201.0 | 119.2 | 44.0 | 423.4 | 10756.4 | 87.0 | 131.2 | 93.7 | 0.8 | 0.5 | 0.1 | 0.2 | 9.0 | 269.0 |
| Sb | 9.0 | 57.1 | 14.0 | 201.0 | 164.2 | 82.0 | 463.6 | 16959.6 | 98.4 | 138.9 | 104.5 | 0.9 | 0.5 | 0.1 | 0.3 | 9.0 | 269.0 |

### Easy faults pooled (M0 detected with <= 10 backtracks or proved)

| method | n | bt_mean | bt_med | bt_p95 | impl_mean | impl_med | impl_p95 | gate_evals_mean | ms_med | ms_p95 | ms_mean | total_s | neural_s | presearch_s | podem_s | fwd | sim_calls |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M0 | 491.0 | 0.5 | 0.0 | 4.0 | 28.3 | 23.0 | 68.0 | 4853.2 | 14.0 | 20.5 | 14.8 | 7.2 | 0.0 | 0.0 | 3.9 | 0.0 | 0.0 |
| M2 | 491.0 | 11.7 | 2.0 | 49.5 | 46.7 | 30.0 | 121.5 | 6043.0 | 76.5 | 99.9 | 79.4 | 39.0 | 30.3 | 0.0 | 5.3 | 491.0 | 0.0 |
| M2b | 491.0 | 12.8 | 2.0 | 51.0 | 49.0 | 29.0 | 125.5 | 6619.0 | 76.2 | 100.7 | 80.0 | 39.3 | 30.3 | 0.0 | 5.6 | 491.0 | 0.0 |
| M3b | 491.0 | 12.0 | 1.0 | 50.0 | 41.5 | 22.0 | 123.5 | 4754.2 | 83.1 | 108.9 | 83.5 | 41.0 | 30.3 | 4.4 | 4.3 | 491.0 | 10664.0 |
| Sb | 491.0 | 0.5 | 0.0 | 4.0 | 28.3 | 23.0 | 68.0 | 4853.2 | 14.1 | 21.7 | 15.0 | 7.3 | 0.0 | 0.0 | 4.0 | 0.0 | 0.0 |

## 5. By the model's training split (leakage view)

train/val/test = Stage 4 site split of the model's training circuits (c432, c1355, c1908); none = fault PODEM never solved at build time, so never a training target; heldout = c6288 / c7552.

Coverage % by split

| split | n | M0 | M2 | M2b | M3b | Sb |
|---|---|---|---|---|---|---|
| heldout | 500.00 | 98.40 | 95.20 | 95.20 | 95.20 | 99.00 |

Mean backtracks by split

| split | M0 | M2 | M2b | M3b | Sb |
|---|---|---|---|---|---|
| heldout | 2.8 | 12.7 | 13.4 | 12.7 | 1.5 |

## 6. Pre-search (M3 / R) and escalation (S)

| method | n | presearch_ran | shot_hits | presearch_hits | escalated |
|---|---|---|---|---|---|
| M3b | 500 | 500 | 120 | 194 | 0 |
| Sb | 500 | 9 | 0 | 1 | 9 |

## 7. Guidance statistics (decisions where the preference changed PODEM's value)

| method | decisions | overrides | deadzone | override_pct | deadzone_pct |
|---|---|---|---|---|---|
| M2 | 18139.0 | 8292.0 | 1343.0 | 45.7 | 7.4 |
| M2b | 18444.0 | 8416.0 | 1319.0 | 45.6 | 7.2 |
| M3b | 15149.0 | 7518.0 | 1005.0 | 49.6 | 6.6 |
| Sb | 14619.0 | 242.0 | 35.0 | 1.7 | 0.2 |
