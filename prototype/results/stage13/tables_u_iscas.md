# Stage 13 tables (u_iscas)

Runtime is comparable only WITHIN one pass (tag): passes ran under different CPU load.
Accounting fix applied to 0 non-escalated selective records (inference cost zeroed).

Faults with every method recorded: 1329 (incomplete: 0).

Contradictions (one method DETECTED, another PROVEN_UNTESTABLE on the same fault): **0**.
UNRESOLVED records (verify failure / backtrace error): **0**.

## Setup

| circuit | nodes | PIs | faults | budget | tau | flip budget | device | ckpt md5 | graph prep ms | neural prep ms |
|---|---|---|---|---|---|---|---|---|---|---|
| c6288 | 4496 | 32 | 16452 | 200 | 0.1 | 32 | cpu | b1112bfb | 541 | 485 |
| c7552 | 3609 | 207 | 12748 | 200 | 0.1 | 32 | cpu | b1112bfb | 608 | 124 |
| c2670 | 1414 | 233 | 4274 | 200 | 0.1 | 32 | cpu | b1112bfb | 296 | 54 |
| c3540 | 1475 | 50 | 5576 | 200 | 0.1 | 32 | cpu | b1112bfb | 317 | 101 |
| c5315 | 2714 | 178 | 9664 | 200 | 0.1 | 32 | cpu | b1112bfb | 444 | 118 |

## 1. Coverage at the fixed budget (all faults, nothing excluded)

### All circuits pooled

| method | n | det | untestable | aborted | unresolved | cov |
|---|---|---|---|---|---|---|
| M0 | 1329.00 | 675.00 | 54.00 | 600.00 | 0.00 | 50.79 |
| SC | 1329.00 | 1004.00 | 54.00 | 271.00 | 0.00 | 75.55 |
| S | 1329.00 | 948.00 | 54.00 | 327.00 | 0.00 | 71.33 |
| Sb | 1329.00 | 987.00 | 57.00 | 285.00 | 0.00 | 74.27 |

### c6288

| method | n | det | untestable | aborted | unresolved | cov |
|---|---|---|---|---|---|---|
| M0 | 489.00 | 353.00 | 0.00 | 136.00 | 0.00 | 72.19 |
| SC | 489.00 | 489.00 | 0.00 | 0.00 | 0.00 | 100.00 |
| S | 489.00 | 442.00 | 0.00 | 47.00 | 0.00 | 90.39 |
| Sb | 489.00 | 486.00 | 0.00 | 3.00 | 0.00 | 99.39 |

### c7552

| method | n | det | untestable | aborted | unresolved | cov |
|---|---|---|---|---|---|---|
| M0 | 343.00 | 136.00 | 0.00 | 207.00 | 0.00 | 39.65 |
| SC | 343.00 | 220.00 | 0.00 | 123.00 | 0.00 | 64.14 |
| S | 343.00 | 219.00 | 0.00 | 124.00 | 0.00 | 63.85 |
| Sb | 343.00 | 216.00 | 0.00 | 127.00 | 0.00 | 62.97 |

### c2670

| method | n | det | untestable | aborted | unresolved | cov |
|---|---|---|---|---|---|---|
| M0 | 66.00 | 6.00 | 18.00 | 42.00 | 0.00 | 9.09 |
| SC | 66.00 | 12.00 | 18.00 | 36.00 | 0.00 | 18.18 |
| S | 66.00 | 9.00 | 18.00 | 39.00 | 0.00 | 13.64 |
| Sb | 66.00 | 9.00 | 20.00 | 37.00 | 0.00 | 13.64 |

### c3540

| method | n | det | untestable | aborted | unresolved | cov |
|---|---|---|---|---|---|---|
| M0 | 346.00 | 118.00 | 32.00 | 196.00 | 0.00 | 34.10 |
| SC | 346.00 | 216.00 | 32.00 | 98.00 | 0.00 | 62.43 |
| S | 346.00 | 207.00 | 32.00 | 107.00 | 0.00 | 59.83 |
| Sb | 346.00 | 210.00 | 33.00 | 103.00 | 0.00 | 60.69 |

### c5315

| method | n | det | untestable | aborted | unresolved | cov |
|---|---|---|---|---|---|---|
| M0 | 85.00 | 62.00 | 4.00 | 19.00 | 0.00 | 72.94 |
| SC | 85.00 | 67.00 | 4.00 | 14.00 | 0.00 | 78.82 |
| S | 85.00 | 71.00 | 4.00 | 10.00 | 0.00 | 83.53 |
| Sb | 85.00 | 66.00 | 4.00 | 15.00 | 0.00 | 77.65 |

## 2. Versus M0, fault by fault (paired, same faults)

gain = M0 not DETECTED -> method DETECTED; loss = M0 DETECTED -> method not DETECTED; p = exact McNemar on gain vs loss.

| method | gain | loss | p | solved_M0_aborted | of_M0_aborted | both_det | fewer_bt | more_bt | fewer_impl | more_impl | faster | slower |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SC | 3.5e+02 | 25 | 1.5e-75 | 3.5e+02 | 6e+02 | 6.5e+02 | 6e+02 | 40 | 6.1e+02 | 38 | 5.6e+02 | 94 |
| S | 3e+02 | 30 | 5.9e-58 | 3e+02 | 6e+02 | 6.4e+02 | 4.1e+02 | 2.3e+02 | 4e+02 | 2.5e+02 | 11 | 6.3e+02 |
| Sb | 3.5e+02 | 35 | 1e-65 | 3.5e+02 | 6e+02 | 6.4e+02 | 5.3e+02 | 91 | 5e+02 | 1.4e+02 | 12 | 6.3e+02 |

Per circuit: M0-aborted faults the method DETECTS (of M0-aborted) / regressions (M0 detected, method not)

| circuit | M0_aborted | SC | S | Sb |
|---|---|---|---|---|
| c6288 | 136 | 136 / 0 | 96 / 7 | 136 / 3 |
| c7552 | 207 | 84 / 0 | 85 / 2 | 83 / 3 |
| c2670 | 42 | 6 / 0 | 3 / 0 | 3 / 0 |
| c3540 | 196 | 118 / 20 | 110 / 21 | 120 / 28 |
| c5315 | 19 | 10 / 5 | 9 / 0 | 5 / 1 |

## 3. Search effort and end-to-end runtime (per fault; budget-aborted runs included)

total_ms = prep (fault columns) + neural forward + pre-search simulation + PODEM + verification; circuit-level prep (graph, SCOAP, tensors, model warm-up) is in the Setup table and NOT in these sums.

### All circuits pooled

| method | n | bt_mean | bt_med | bt_p95 | impl_mean | impl_med | impl_p95 | gate_evals_mean | ms_med | ms_p95 | ms_mean | total_s | neural_s | presearch_s | podem_s | fwd | sim_calls |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M0 | 1329.0 | 118.0 | 132.0 | 201.0 | 257.7 | 278.0 | 459.0 | 33606.8 | 97.7 | 336.3 | 131.1 | 174.2 | 0.0 | 0.0 | 165.0 | 0.0 | 0.0 |
| SC | 1329.0 | 53.9 | 11.0 | 201.0 | 130.5 | 38.0 | 505.0 | 15558.6 | 54.1 | 164.2 | 65.9 | 87.6 | 0.0 | 17.9 | 68.2 | 0.0 | 22900.0 |
| S | 1329.0 | 71.1 | 18.0 | 201.0 | 170.5 | 77.0 | 486.0 | 21799.0 | 222.2 | 633.4 | 290.9 | 386.6 | 254.7 | 22.5 | 102.3 | 1329.0 | 33969.0 |
| Sb | 1329.0 | 57.9 | 13.0 | 201.0 | 144.0 | 59.0 | 485.6 | 17864.3 | 218.4 | 540.0 | 275.0 | 365.5 | 254.7 | 22.1 | 81.2 | 1329.0 | 33969.0 |

### c6288

| method | n | bt_mean | bt_med | bt_p95 | impl_mean | impl_med | impl_p95 | gate_evals_mean | ms_med | ms_p95 | ms_mean | total_s | neural_s | presearch_s | podem_s | fwd | sim_calls |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M0 | 489.0 | 96.3 | 50.0 | 201.0 | 212.3 | 120.0 | 417.0 | 44952.6 | 153.6 | 500.3 | 199.9 | 97.8 | 0.0 | 0.0 | 91.6 | 0.0 | 0.0 |
| SC | 489.0 | 11.2 | 11.0 | 11.0 | 36.8 | 36.0 | 46.6 | 11719.6 | 57.1 | 98.2 | 61.9 | 30.3 | 0.0 | 9.3 | 20.7 | 0.0 | 3198.0 |
| S | 489.0 | 43.0 | 11.0 | 201.0 | 106.3 | 39.0 | 427.6 | 23927.8 | 479.5 | 716.5 | 512.4 | 250.6 | 189.6 | 12.9 | 44.9 | 489.0 | 10927.0 |
| Sb | 489.0 | 13.2 | 11.0 | 14.0 | 47.9 | 39.0 | 65.0 | 14458.1 | 458.0 | 618.0 | 475.1 | 232.3 | 189.6 | 12.6 | 26.3 | 489.0 | 10927.0 |

### c7552

| method | n | bt_mean | bt_med | bt_p95 | impl_mean | impl_med | impl_p95 | gate_evals_mean | ms_med | ms_p95 | ms_mean | total_s | neural_s | presearch_s | podem_s | fwd | sim_calls |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M0 | 343.0 | 135.0 | 201.0 | 201.0 | 310.2 | 421.0 | 464.0 | 24783.5 | 97.8 | 207.1 | 104.5 | 35.8 | 0.0 | 0.0 | 34.0 | 0.0 | 0.0 |
| SC | 343.0 | 79.9 | 11.0 | 201.0 | 206.9 | 75.0 | 525.0 | 17523.6 | 57.8 | 188.9 | 84.5 | 29.0 | 0.0 | 5.6 | 22.9 | 0.0 | 7205.0 |
| S | 343.0 | 86.4 | 21.0 | 201.0 | 230.9 | 131.0 | 507.0 | 21680.3 | 176.1 | 327.8 | 200.7 | 68.9 | 31.3 | 6.1 | 28.9 | 343.0 | 9864.0 |
| Sb | 343.0 | 86.0 | 17.0 | 201.0 | 227.7 | 124.0 | 506.0 | 21813.4 | 176.0 | 318.7 | 198.0 | 67.9 | 31.3 | 5.9 | 28.3 | 343.0 | 9864.0 |

### c2670

| method | n | bt_mean | bt_med | bt_p95 | impl_mean | impl_med | impl_p95 | gate_evals_mean | ms_med | ms_p95 | ms_mean | total_s | neural_s | presearch_s | podem_s | fwd | sim_calls |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M0 | 66.0 | 148.1 | 201.0 | 201.0 | 303.0 | 407.0 | 415.8 | 13560.7 | 68.6 | 95.7 | 57.7 | 3.8 | 0.0 | 0.0 | 3.8 | 0.0 | 0.0 |
| SC | 66.0 | 131.4 | 201.0 | 201.0 | 274.5 | 409.0 | 426.5 | 13471.4 | 69.7 | 94.9 | 59.7 | 3.9 | 0.0 | 0.4 | 3.5 | 0.0 | 2041.0 |
| S | 66.0 | 138.6 | 201.0 | 201.0 | 290.1 | 408.5 | 427.5 | 14093.5 | 119.4 | 141.3 | 107.3 | 7.1 | 2.7 | 0.4 | 3.9 | 66.0 | 2094.0 |
| Sb | 66.0 | 131.7 | 201.0 | 201.0 | 275.3 | 409.0 | 423.8 | 12967.0 | 113.6 | 138.9 | 100.5 | 6.6 | 2.7 | 0.4 | 3.5 | 66.0 | 2094.0 |

### c3540

| method | n | bt_mean | bt_med | bt_p95 | impl_mean | impl_med | impl_p95 | gate_evals_mean | ms_med | ms_p95 | ms_mean | total_s | neural_s | presearch_s | podem_s | fwd | sim_calls |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M0 | 346.0 | 135.0 | 201.0 | 201.0 | 280.3 | 410.0 | 419.8 | 34229.1 | 80.9 | 200.4 | 88.6 | 30.7 | 0.0 | 0.0 | 30.1 | 0.0 | 0.0 |
| SC | 346.0 | 74.9 | 11.0 | 201.0 | 163.8 | 56.0 | 426.8 | 19987.4 | 25.0 | 173.1 | 55.0 | 19.0 | 0.0 | 1.6 | 17.1 | 0.0 | 8202.0 |
| S | 346.0 | 84.1 | 32.0 | 201.0 | 183.8 | 72.0 | 432.0 | 21551.5 | 111.6 | 264.1 | 130.0 | 45.0 | 23.1 | 2.1 | 19.3 | 346.0 | 8486.0 |
| Sb | 346.0 | 78.6 | 23.5 | 201.0 | 172.5 | 66.0 | 430.8 | 20115.4 | 107.8 | 264.6 | 126.5 | 43.8 | 23.1 | 2.0 | 18.2 | 346.0 | 8486.0 |

### c5315

| method | n | bt_mean | bt_med | bt_p95 | impl_mean | impl_med | impl_p95 | gate_evals_mean | ms_med | ms_p95 | ms_mean | total_s | neural_s | presearch_s | podem_s | fwd | sim_calls |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M0 | 85.0 | 82.0 | 50.0 | 201.0 | 179.2 | 116.0 | 416.0 | 16971.4 | 45.7 | 174.5 | 72.1 | 6.1 | 0.0 | 0.0 | 5.5 | 0.0 | 0.0 |
| SC | 85.0 | 48.9 | 11.0 | 201.0 | 113.2 | 46.0 | 420.0 | 13307.5 | 46.1 | 183.9 | 63.1 | 5.4 | 0.0 | 1.0 | 4.0 | 0.0 | 2254.0 |
| S | 85.0 | 65.2 | 29.0 | 201.0 | 150.2 | 81.0 | 421.8 | 17021.3 | 156.3 | 303.5 | 178.4 | 15.2 | 8.2 | 1.1 | 5.2 | 85.0 | 2598.0 |
| Sb | 85.0 | 60.2 | 18.0 | 201.0 | 140.2 | 56.0 | 425.6 | 16163.5 | 150.8 | 299.8 | 175.2 | 14.9 | 8.2 | 1.1 | 4.9 | 85.0 | 2598.0 |

## 4. Difficult faults: M0 aborted or needed > 10 backtracks

### Hard faults pooled (1329 faults)

| method | n | det | untestable | aborted | unresolved | cov |
|---|---|---|---|---|---|---|
| M0 | 1329.00 | 675.00 | 54.00 | 600.00 | 0.00 | 50.79 |
| SC | 1329.00 | 1004.00 | 54.00 | 271.00 | 0.00 | 75.55 |
| S | 1329.00 | 948.00 | 54.00 | 327.00 | 0.00 | 71.33 |
| Sb | 1329.00 | 987.00 | 57.00 | 285.00 | 0.00 | 74.27 |

### Hard faults pooled: effort

| method | n | bt_mean | bt_med | bt_p95 | impl_mean | impl_med | impl_p95 | gate_evals_mean | ms_med | ms_p95 | ms_mean | total_s | neural_s | presearch_s | podem_s | fwd | sim_calls |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M0 | 1329.0 | 118.0 | 132.0 | 201.0 | 257.7 | 278.0 | 459.0 | 33606.8 | 97.7 | 336.3 | 131.1 | 174.2 | 0.0 | 0.0 | 165.0 | 0.0 | 0.0 |
| SC | 1329.0 | 53.9 | 11.0 | 201.0 | 130.5 | 38.0 | 505.0 | 15558.6 | 54.1 | 164.2 | 65.9 | 87.6 | 0.0 | 17.9 | 68.2 | 0.0 | 22900.0 |
| S | 1329.0 | 71.1 | 18.0 | 201.0 | 170.5 | 77.0 | 486.0 | 21799.0 | 222.2 | 633.4 | 290.9 | 386.6 | 254.7 | 22.5 | 102.3 | 1329.0 | 33969.0 |
| Sb | 1329.0 | 57.9 | 13.0 | 201.0 | 144.0 | 59.0 | 485.6 | 17864.3 | 218.4 | 540.0 | 275.0 | 365.5 | 254.7 | 22.1 | 81.2 | 1329.0 | 33969.0 |

### Easy faults pooled (M0 detected with <= 10 backtracks or proved)

| method | n | bt_mean | bt_med | bt_p95 | impl_mean | impl_med | impl_p95 | gate_evals_mean | ms_med | ms_p95 | ms_mean | total_s | neural_s | presearch_s | podem_s | fwd | sim_calls |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M0 | 0.0 |  |  |  |  |  |  |  |  |  |  | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| SC | 0.0 |  |  |  |  |  |  |  |  |  |  | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| S | 0.0 |  |  |  |  |  |  |  |  |  |  | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| Sb | 0.0 |  |  |  |  |  |  |  |  |  |  | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

## 5. By the model's training split (leakage view)

train/val/test = Stage 4 site split of the model's training circuits (c432, c1355, c1908); none = fault PODEM never solved at build time, so never a training target; heldout = c6288 / c7552.

Coverage % by split

| split | n | M0 | SC | S | Sb |
|---|---|---|---|---|---|
| heldout | 1329.00 | 50.79 | 75.55 | 71.33 | 74.27 |

Mean backtracks by split

| split | M0 | SC | S | Sb |
|---|---|---|---|---|
| heldout | 118.0 | 53.9 | 71.1 | 57.9 |

## 6. Pre-search (M3 / R) and escalation (S)

| method | n | presearch_ran | shot_hits | presearch_hits | escalated |
|---|---|---|---|---|---|
| S | 1329 | 1329 | 65 | 496 | 1329 |
| Sb | 1329 | 1329 | 65 | 496 | 1329 |
| SC | 1329 | 1329 | 174 | 847 | 1329 |

## 7. Guidance statistics (decisions where the preference changed PODEM's value)

| method | decisions | overrides | deadzone | override_pct | deadzone_pct |
|---|---|---|---|---|---|
| Sb | 115983.0 | 37838.0 | 6079.0 | 32.6 | 5.2 |
