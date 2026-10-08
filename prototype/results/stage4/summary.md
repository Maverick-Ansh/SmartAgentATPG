## PODEM teacher (techmap flow, uncollapsed stem + branch faults)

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

## Ablations: detection rate (%) by simulation, mean ± sd over seeds

| | variant | loss | seeds | test-fault det | test-fault cube | held-out circuits det (pooled) | held-out excl. c6288 | val det | train det |
|---|---|---|---|---|---|---|---|---|---|
| B | hgat | full | 3 | 42.6 ± 1.9 | 22.4 ± 1.1 | 26.3 ± 0.3 | 21.1 ± 0.4 | 42.9 ± 1.9 | 44.6 ± 3.2 |
| B | hgat | care | 3 | 48.1 ± 3.9 | 31.4 ± 3.7 | 25.4 ± 1.8 | 21.4 ± 1.5 | 47.8 ± 4.4 | 48.8 ± 4.4 |
| C | drive-only | full | 1 | 21.8 | 8.9 | 23.3 | 20.2 | 21.0 | 21.4 |
| D | justify-only | full | 2 | 34.4 ± 2.9 | 12.9 ± 2.0 | 25.4 ± 1.4 | 21.0 ± 0.5 | 33.7 ± 3.2 | 36.5 ± 5.1 |
| A | no-graph | full | 2 | 21.8 ± 0.0 | 8.9 ± 0.0 | 23.5 ± 0.3 | 20.8 ± 0.9 | 21.0 ± 0.0 | 21.4 ± 0.0 |
| E | random-hgat | full | 1 | 22.3 | 9.1 | 23.3 | 20.1 | 21.7 | 22.0 |
| | random vector (expected) | | | 18.9 | | 20.3 | | | |

## Per circuit: hgat, full loss (3 seed(s)), with model-free baselines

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

## Per circuit: hgat, care loss (3 seed(s)), with model-free baselines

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

## Per circuit: no-graph, full loss (2 seed(s)), with model-free baselines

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

## Training curve (hgat_full_s0)

| step | train loss | val loss | val detection | val exact | minutes |
|---|---|---|---|---|---|
| 250 | 0.323 | 0.258 | 29.0 | 4.7 | 2.38 |
| 500 | 0.241 | 0.228 | 31.0 | 6.0 | 4.84 |
| 750 | 0.218 | 0.209 | 30.3 | 7.0 | 7.35 |
| 1000 | 0.199 | 0.193 | 37.0 | 7.0 | 9.85 |
| 1250 | 0.189 | 0.188 | 36.3 | 8.0 | 12.37 |
| 1500 | 0.177 | 0.181 | 37.0 | 10.7 | 14.86 |
| 1750 | 0.168 | 0.169 | 43.0 | 15.0 | 17.37 |
| 2000 | 0.163 | 0.166 | 42.0 | 15.3 | 19.84 |
| 2250 | 0.159 | 0.163 | 43.0 | 16.7 | 21.82 |
| 2500 | 0.155 | 0.163 | 44.3 | 17.3 | 23.34 |

## Diagnostics

- PI permutation (hgat_full_s0, 40 faults, random relabelling of every node): max |Δp| = 1.55e-06, same vector 100%, same detection result 100%; of the 12 detected, 67% still detected if the permuted rows were read in PyG order (the negative control)
- PI permutation (hgat_full_s1, 40 faults, random relabelling of every node): max |Δp| = 9.83e-07, same vector 100%, same detection result 100%; of the 12 detected, 58% still detected if the permuted rows were read in PyG order (the negative control)
- PI permutation (hgat_full_s2, 40 faults, random relabelling of every node): max |Δp| = 1.79e-06, same vector 100%, same detection result 100%; of the 16 detected, 56% still detected if the permuted rows were read in PyG order (the negative control)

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

## Failure analysis (hgat_full_s0)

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
