# Stage 13: registered hypotheses and paired comparisons

## Registered (confirmation circuits c499, c880, c2670, c3540, c5315; tag `conf`)

| hypothesis | measurement | verdict |
|---|---|---|
| H1 Sb detects more than M0 | Sb-only 42, M0-only 3, McNemar p = 8.7e-10, n = 4432 | CONFIRMED |
| H2 Sb detects more than SC (classical twin) | Sb-only 33, SC-only 1, p = 4.1e-09 | CONFIRMED |
| H3 Sb total time <= 1.10 x M0 | Sb 36.1 s vs M0 34.5 s = 1.048 x | CONFIRMED |
| H4 M2b's (gain - loss) over M0 > M2r's | M2b 38-19 = 19; M2r 17-97 = -80 | CONFIRMED |

## Where the gains come from (not registered; descriptive)

| set | comparison | A-only | B-only | p | n |
|---|---|---|---|---|---|
| conf, model-training circuits (c499, c880) | Sb vs M0 | 32 | 0 | 4.7e-10 | 2932 |
| conf, model-training circuits (c499, c880) | Sb vs SC | 28 | 0 | 7.5e-09 | 2932 |
| conf, model-training circuits (c499, c880) | Sb vs R1 | 28 | 0 | 7.5e-09 | 2932 |
| conf, model-training circuits (c499, c880) | M2b vs M0 | 32 | 8 | 0.00018 | 2932 |
| conf, model-training circuits (c499, c880) | M2b vs M1 | 32 | 8 | 0.00018 | 2932 |
| conf, model-training circuits (c499, c880) | SC vs M0 | 4 | 0 | 0.12 | 2932 |
| conf, unseen circuits (c2670, c3540, c5315) | Sb vs M0 | 10 | 3 | 0.092 | 1500 |
| conf, unseen circuits (c2670, c3540, c5315) | Sb vs SC | 5 | 1 | 0.22 | 1500 |
| conf, unseen circuits (c2670, c3540, c5315) | Sb vs R1 | 11 | 1 | 0.0063 | 1500 |
| conf, unseen circuits (c2670, c3540, c5315) | M2b vs M0 | 6 | 11 | 0.33 | 1500 |
| conf, unseen circuits (c2670, c3540, c5315) | M2b vs M1 | 20 | 9 | 0.061 | 1500 |
| conf, unseen circuits (c2670, c3540, c5315) | SC vs M0 | 6 | 3 | 0.51 | 1500 |
| dev, model-training circuits (c432, c1355, c1908) | Sb vs M0 | 584 | 0 | 3.2e-176 | 7366 |
| dev, model-training circuits (c432, c1355, c1908) | Sb vs SC | 180 | 1 | 1.2e-52 | 7366 |
| dev, model-training circuits (c432, c1355, c1908) | Sb vs R1 | 181 | 1 | 6e-53 | 7366 |
| dev, model-training circuits (c432, c1355, c1908) | M2b vs M0 | 577 | 0 | 4e-174 | 7366 |
| dev, model-training circuits (c432, c1355, c1908) | M2b vs M1 | 271 | 2 | 4.9e-78 | 7366 |
| dev, model-training circuits (c432, c1355, c1908) | SC vs M0 | 405 | 0 | 2.4e-122 | 7366 |
| dev, unseen circuits (c6288, c7552) | Sb vs M0 | 6 | 0 | 0.031 | 1000 |
| dev, unseen circuits (c6288, c7552) | Sb vs SC | 0 | 0 | 1 | 1000 |
| dev, unseen circuits (c6288, c7552) | Sb vs R1 | 0 | 0 | 1 | 1000 |
| dev, unseen circuits (c6288, c7552) | M2b vs M0 | 6 | 26 | 0.00054 | 1000 |
| dev, unseen circuits (c6288, c7552) | M2b vs M1 | 10 | 26 | 0.011 | 1000 |
| dev, unseen circuits (c6288, c7552) | SC vs M0 | 6 | 0 | 0.031 | 1000 |

## Addendum A: every fault of the unseen circuits (screen M0@10, then M0@200 / S / Sb / SC)

Faults screened: 178024; resolved by the screen: 174627; escalated: 3397 (escalated without every method recorded: 0).

* H5 Sb > SC pooled: Sb-only 131, SC-only 176, p = 0.012 -> NOT SHOWN
* H6 Sb > M0@200 pooled: Sb-only 537, M0-only 53, p = 8.3e-102 -> CONFIRMED

### All unseen circuits pooled: 178024 faults, 3397 escalated

| method | detected (whole set) | untestable | not resolved | coverage % | end-to-end s |
|---|---|---|---|---|---|
| M0 | 175483 | 1102 | 1439 | 98.573 | 8171.9 |
| S | 175907 | 1086 | 1031 | 98.811 | 8708.4 |
| Sb | 175967 | 1030 | 1027 | 98.845 | 8677.8 |
| SC | 176012 | 1086 | 926 | 98.870 | 8105.0 |

| comparison | A-only | B-only | p |
|---|---|---|---|
| Sb vs SC | 131 | 176 | 0.012 |
| Sb vs M0 | 537 | 53 | 8.3e-102 |
| S vs SC | 129 | 234 | 3.9e-08 |
| SC vs M0 | 566 | 37 | 1.1e-122 |

### ISCAS-85 held-out: 48714 faults, 1329 escalated

| method | detected (whole set) | untestable | not resolved | coverage % | end-to-end s |
|---|---|---|---|---|---|
| M0 | 47944 | 170 | 600 | 98.419 | 1642.3 |
| S | 48217 | 170 | 327 | 98.980 | 1854.7 |
| Sb | 48256 | 173 | 285 | 99.060 | 1833.6 |
| SC | 48273 | 170 | 271 | 99.095 | 1555.6 |

| comparison | A-only | B-only | p |
|---|---|---|---|
| Sb vs SC | 68 | 85 | 0.2 |
| Sb vs M0 | 347 | 35 | 1e-65 |
| S vs SC | 73 | 129 | 9.9e-05 |
| SC vs M0 | 354 | 25 | 1.5e-75 |

### R8: 129310 faults, 2068 escalated

| method | detected (whole set) | untestable | not resolved | coverage % | end-to-end s |
|---|---|---|---|---|---|
| M0 | 127539 | 932 | 839 | 98.630 | 6529.7 |
| S | 127690 | 916 | 704 | 98.747 | 6853.8 |
| Sb | 127711 | 857 | 742 | 98.763 | 6844.2 |
| SC | 127739 | 916 | 655 | 98.785 | 6549.4 |

| comparison | A-only | B-only | p |
|---|---|---|---|
| Sb vs SC | 63 | 91 | 0.029 |
| Sb vs M0 | 190 | 18 | 2.1e-37 |
| S vs SC | 56 | 105 | 0.00014 |
| SC vs M0 | 212 | 12 | 1.9e-48 |

### Per circuit (escalated faults: Sb-only / SC-only; Sb-only / M0-only)

| circuit | faults | escalated | Sb vs SC | Sb vs M0 |
|---|---|---|---|---|
| c2670 | 4274 | 66 | 0 / 3 | 3 / 0 |
| c3540 | 5576 | 346 | 46 / 52 | 120 / 28 |
| c5315 | 9664 | 85 | 4 / 5 | 5 / 1 |
| c6288 | 16452 | 489 | 0 / 3 | 136 / 3 |
| c7552 | 12748 | 343 | 18 / 22 | 83 / 3 |
| r8_b04 | 3686 | 112 | 12 / 1 | 19 / 2 |
| r8_b07 | 2514 | 78 | 4 / 1 | 3 / 1 |
| r8_b11 | 4078 | 327 | 0 / 0 | 6 / 0 |
| r8_b12 | 6582 | 30 | 3 / 0 | 2 / 0 |
| r8_b14 | 37868 | 696 | 34 / 76 | 142 / 6 |
| r8_s1196 | 2676 | 24 | 0 / 0 | 0 / 0 |
| r8_s13207 | 16918 | 92 | 3 / 0 | 5 / 0 |
| r8_s1423 | 2774 | 37 | 2 / 0 | 3 / 0 |
| r8_s1488 | 3004 | 0 | 0 / 0 | 0 / 0 |
| r8_s15850 | 20676 | 347 | 1 / 9 | 5 / 8 |
| r8_s386 | 786 | 0 | 0 / 0 | 0 / 0 |
| r8_s510 | 1274 | 0 | 0 / 0 | 0 / 0 |
| r8_s526 | 1222 | 0 | 0 / 0 | 0 / 0 |
| r8_s5378 | 8886 | 10 | 1 / 1 | 1 / 0 |
| r8_s641 | 866 | 6 | 0 / 0 | 0 / 0 |
| r8_s820 | 1922 | 0 | 0 / 0 | 0 / 0 |
| r8_s9234 | 11316 | 309 | 3 / 3 | 4 / 1 |
| r8_s953 | 2262 | 0 | 0 / 0 | 0 / 0 |

## Exploratory: RSb = 33 random vectors, then Sb (tag `x_rsb`, one pass)

### model-training circuits (c432, c1355, c1908, c499, c880): 10298 faults

| method | coverage % | total s | median ms | P95 ms | forward passes |
|---|---|---|---|---|---|
| M0 | 93.74 | 188.4 | 10.1 | 89.8 | 0 |
| R1 | 97.70 | 78.0 | 3.7 | 23.6 | 0 |
| Sb | 99.72 | 166.3 | 10.1 | 75.6 | 731 |
| RSb | 99.73 | 90.2 | 3.7 | 29.2 | 480 |

| comparison | A-only | B-only | p |
|---|---|---|---|
| RSb vs R1 | 209 | 0 | 2.4e-63 |
| RSb vs Sb | 1 | 0 | 1 |
| RSb vs M0 | 617 | 0 | 3.7e-186 |

### unseen circuits (c6288, c7552, c2670, c3540, c5315; 500-fault samples): 2500 faults

| method | coverage % | total s | median ms | P95 ms | forward passes |
|---|---|---|---|---|---|
| M0 | 98.24 | 65.0 | 15.6 | 62.6 | 0 |
| R1 | 98.36 | 37.8 | 14.4 | 43.4 | 0 |
| Sb | 98.76 | 70.8 | 15.6 | 64.8 | 65 |
| RSb | 98.76 | 40.5 | 14.3 | 42.3 | 37 |

| comparison | A-only | B-only | p |
|---|---|---|---|
| RSb vs R1 | 11 | 1 | 0.0063 |
| RSb vs Sb | 0 | 0 | 1 |
| RSb vs M0 | 16 | 3 | 0.0044 |

