# Results of the v3 analysis

This file is written by `make_paper_numbers.py` from the result files in this directory; do not edit it.
Efficiencies are in percent, for the lensed pairs of the final-evaluation partition. The background is pairs of
unlensed events; thresholds are set on the calibration partition. Intervals are 95 % block-bootstrap intervals
that include the uncertainty of the thresholds. Directories: `ET3` (ET networks trained on `data_v3_ET3`,
evaluated on `data_v3_ET2`), `O4`, `ET3_NFW` and `ET3_NFWm` (elliptical NFW lenses, as generated and with
amplitudes scaled to the S/N of the galaxy pairs), `ET` and `ET_NFW` (the first ET networks, trained on
`data_v3_ET`; kept for the record), `bench` (timings). `PROTOCOL_V3.md` records what was decided when.

## PI-ResNet, four training seeds (background: all pairs of unlensed events)

**ET**

| Seed | 1e-2 | 1e-3 | 1e-4 | 1e-5 | with time delay: 1e-2 | 1e-3 | 1e-4 | 1e-5 |
|---|---|---|---|---|---|---|---|---|
| 42 | 80.7 | 42.0 | 18.8 | 7.5 | 87.2 | 51.4 | 24.5 | 10.6 |
| 43 | 72.8 | 32.8 | 10.5 | 2.5 | 80.2 | 43.7 | 19.7 | 8.5 |
| 44 | 80.5 | 40.4 | 9.9 | 1.3 | 86.4 | 51.7 | 21.8 | 1.8 |
| 45 | 80.0 | 39.1 | 9.2 | 1.1 | 86.3 | 49.9 | 19.4 | 1.3 |
| mean | 78.5 | 38.6 | 12.1 | 3.1 | 85.0 | 49.2 | 21.3 | 5.5 |
| interval, seed 42 | [79.6, 82.0] | [40.8, 43.6] | [16.8, 20.2] | [4.5, 9.2] | [86.2, 88.2] | [49.8, 52.9] | [22.1, 26.7] | [8.4, 13.1] |

**O4**

| Seed | 1e-2 | 1e-3 | 1e-4 | 1e-5 | with time delay: 1e-2 | 1e-3 | 1e-4 | 1e-5 |
|---|---|---|---|---|---|---|---|---|
| 42 | 42.6 | 18.6 | 7.6 | 2.4 | 81.8 | 61.1 | 44.0 | 28.2 |
| 43 | 43.3 | 17.5 | 6.5 | 2.8 | 81.0 | 61.1 | 44.1 | 30.0 |
| 44 | 43.9 | 19.9 | 8.7 | 3.7 | 81.4 | 60.7 | 43.6 | 28.7 |
| 45 | 44.6 | 19.9 | 8.0 | 2.6 | 81.3 | 61.1 | 45.2 | 28.2 |
| mean | 43.6 | 19.0 | 7.7 | 2.8 | 81.4 | 61.0 | 44.2 | 28.8 |
| interval, seed 42 | [40.9, 44.5] | [17.2, 20.1] | [6.2, 8.4] | [1.2, 3.5] | [79.9, 83.5] | [59.0, 63.3] | [41.7, 45.9] | [24.3, 33.0] |

## The five networks on the common set of pairs, AUC and efficiency at P_f = 1e-3

All networks are scored on the same pairs (calibration background: every within-block pair of calibration unlensed
events). For each configuration: AUC and efficiency of the network trained with seed 42, then the mean and the range
over the n trainings of the network.

**Network alone**

| Network | ET AUC | ET, seed 42 | ET, trainings | O4 AUC | O4, seed 42 | O4, trainings |
|---|---|---|---|---|---|---|
| PI-ResNet | 0.9948 | 43.4 [41.5, 45.1] | 39.6 (33.6 to 43.4), n = 4 | 0.9547 | 18.9 [17.5, 20.4] | 19.1 (17.4 to 20.4), n = 4 |
| Stream A only | 0.9913 | 33.5 [31.9, 35.6] | 32.6 (31.7 to 33.5), n = 4 | 0.9555 | 20.1 [18.0, 21.8] | n = 1 |
| Reduced input | 0.9747 | 13.8 [11.9, 15.8] | n = 1 | 0.9308 | 11.6 [10.2, 12.9] | n = 1 |
| Early fusion | 0.9837 | 32.1 [30.1, 34.1] | 33.2 (28.3 to 38.5), n = 4 | 0.9077 | 7.8 [7.0, 9.0] | 8.3 (7.8 to 8.8), n = 2 |
| CQT-DeiT | 0.9857 | 14.9 [13.5, 16.5] | 13.9 (12.9 to 14.9), n = 2 | 0.8659 | 12.4 [10.7, 14.4] | n = 1 |

**With the time delay**

| Network | ET AUC | ET, seed 42 | ET, trainings | O4 AUC | O4, seed 42 | O4, trainings |
|---|---|---|---|---|---|---|
| PI-ResNet | 0.9960 | 51.0 [49.2, 52.8] | 49.3 (44.6 to 51.8), n = 4 | 0.9889 | 61.2 [58.9, 63.4] | 61.0 (60.8 to 61.2), n = 4 |
| Stream A only | 0.9934 | 44.6 [43.3, 45.9] | 44.6 (44.2 to 45.4), n = 4 | 0.9888 | 61.4 [59.3, 63.6] | n = 1 |
| Reduced input | 0.9801 | 29.2 [27.1, 31.1] | n = 1 | 0.9832 | 57.8 [55.5, 60.1] | n = 1 |
| Early fusion | 0.9874 | 44.9 [43.4, 46.5] | 49.8 (44.9 to 55.6), n = 4 | 0.9807 | 55.9 [54.0, 57.8] | 55.5 (55.1 to 55.9), n = 2 |
| CQT-DeiT | 0.9861 | 27.3 [25.2, 28.9] | 27.1 (27.0 to 27.3), n = 2 | 0.9714 | 52.1 [49.9, 54.1] | n = 1 |

## Every training, efficiency at P_f = 1e-3 on the common set of pairs (network alone)

| Set | Network | seed 42 | seed 43 | seed 44 | seed 45 |
|---|---|---|---|---|---|
| ET | PI-ResNet | 43.4 | 33.6 | 42.3 | 39.1 |
| ET | Stream A only | 33.5 | 31.7 | 33.5 | 31.9 |
| ET | Early fusion | 32.1 | 28.3 | 33.9 | 38.5 |
| ET | CQT-DeiT | 14.9 | 12.9 | n/a | n/a |
| O4 | PI-ResNet | 18.9 | 17.4 | 19.9 | 20.4 |
| O4 | Early fusion | 7.8 | 8.8 | n/a | n/a |

## Elliptical NFW set with amplitudes scaled to the S/N of the galaxy pairs (seed 42, common set, P_f = 1e-3)

| Network | AUC | NFW | galaxy lenses |
|---|---|---|---|
| PI-ResNet | 0.9953 | 47.5 [45.9, 49.2] | 43.4 [41.5, 45.1] |
| Reduced input | 0.9730 | 12.9 [11.7, 14.4] | 13.8 [11.9, 15.8] |
| Early fusion | 0.9813 | 34.4 [32.7, 36.2] | 32.1 [30.1, 34.1] |
| CQT-DeiT | 0.9854 | 14.7 [13.8, 16.0] | 14.9 [13.5, 16.5] |

## Thresholds per range of total mass (PI-ResNet, seed 42, P_f = 1e-3; `*_mass_conditional.csv`)

Ranges of detector-frame total mass with equal numbers of calibration unlensed events. Third column: fraction of the
unrelated pairs of the range above the threshold set on all pairs. Efficiencies in percent: at the threshold set on
all pairs, and at the threshold set on the unrelated pairs of the range.

| Set | Total mass [solar masses] | Lensed pairs | Unrelated pairs above the single threshold | Efficiency, single threshold | Efficiency, threshold of the range |
|---|---|---|---|---|---|
| ET | below 43 | 231 | 4.6e-3 | 32 | 20 |
| ET | 43 to 54 | 454 | 4.1e-3 | 29 | 21 |
| ET | 54 to 68 | 671 | 3.9e-3 | 28 | 20 |
| ET | 68 to 104 | 994 | 4.3e-3 | 36 | 21 |
| ET | above 104 | 1,150 | 7.1e-3 | 62 | 27 |
| O4 | below 27 | 20 | 6.1e-3 | 10 | 5 |
| O4 | 27 to 75 | 602 | 5.2e-3 | 25 | 10 |
| O4 | 75 to 106 | 286 | 7.1e-3 | 22 | 10 |
| O4 | 106 to 147 | 489 | 1.8e-3 | 13 | 10 |
| O4 | above 147 | 1,403 | 1.8e-3 | 17 | 10 |

## Efficiency against the distance of the delay from a whole number of sidereal days (PI-ResNet, seed 42, P_f = 1e-3)

Pairs with delays above one day, in quarters of the S/N of the fainter image (1 = faintest).

| Set | Quarter of S/N | within 0.05 d | pairs | more than 0.3 d away | pairs |
|---|---|---|---|---|---|
| ET | 1 | 8 [4, 16] | 76 | 9 [7, 13] | 314 |
| ET | 2 | 36 [26, 48] | 66 | 15 [11, 19] | 328 |
| ET | 3 | 66 [55, 76] | 71 | 35 [30, 41] | 310 |
| ET | 4 | 95 [89, 98] | 88 | 64 [58, 69] | 270 |
| O4 | 1 | 4 [1, 13] | 50 | 2 [0, 6] | 123 |
| O4 | 2 | 5 [1, 16] | 41 | 5 [2, 11] | 101 |
| O4 | 3 | 21 [11, 36] | 39 | 1 [0, 6] | 89 |
| O4 | 4 | 47 [32, 63] | 36 | 21 [13, 31] | 76 |

## PI-ResNet against pairs of unlensed events of similar chirp mass (P_f = 1e-3 among these pairs)

The background is restricted to the pairs whose detector-frame chirp masses (catalog values) differ by less than
the given fraction; the threshold is set among them. Share: percent of all pairs of unlensed events inside the
window. Efficiency: seed 42, then mean (range) of the four trainings (`*_mchirp_window.csv`).

| | Chirp masses within | ET share | ET seed 42 | ET trainings | O4 share | O4 seed 42 | O4 trainings |
|---|---|---|---|---|---|---|---|
| network alone | 2 % | 2.3 | 12.3 | 10.7 (8.8 to 12.3) | 1.7 | 7.5 | 7.4 (6.1 to 8.3) |
| network alone | 5 % | 5.7 | 15.4 | 12.1 (9.5 to 15.4) | 4.3 | 7.6 | 7.5 (6.4 to 8.5) |
| network alone | 10 % | 11.4 | 19.9 | 15.1 (11.9 to 19.9) | 8.4 | 8.0 | 8.1 (6.9 to 9.2) |
| network alone | 20 % | 22.4 | 24.9 | 20.4 (16.6 to 24.9) | 16.4 | 9.0 | 9.5 (8.4 to 10.6) |
| network alone | all pairs | 100 | 42.0 | 38.6 (32.8 to 42.0) | 100 | 18.6 | 19.0 (17.5 to 19.9) |
| with the time delay | 2 % | 2.3 | 17.2 | 17.0 (16.6 to 17.6) | 1.7 | 45.8 | 46.7 (45.8 to 47.4) |
| with the time delay | 5 % | 5.7 | 20.3 | 20.0 (17.8 to 21.8) | 4.3 | 47.8 | 47.6 (46.6 to 48.6) |
| with the time delay | 10 % | 11.4 | 25.8 | 24.1 (21.3 to 25.8) | 8.4 | 48.6 | 48.4 (47.6 to 49.1) |
| with the time delay | 20 % | 22.4 | 32.4 | 30.3 (26.8 to 32.4) | 16.4 | 50.1 | 50.0 (49.6 to 50.5) |
| with the time delay | all pairs | 100 | 51.4 | 49.2 (43.7 to 51.7) | 100 | 61.1 | 61.0 (60.7 to 61.1) |

## Mean of the logits of the trainings of a network

Against all pairs of unlensed events (PI-ResNet, mean of the four trainings; `pi_mean*.json`):

| Set | 1e-2 | 1e-3 | 1e-4 | 1e-5 | with time delay: 1e-2 | 1e-3 | 1e-4 | 1e-5 |
|---|---|---|---|---|---|---|---|---|
| ET | 89.1 [88.0, 90.3] | 52.6 [51.6, 53.9] | 19.2 [16.7, 23.0] | 1.9 [1.3, 3.1] | 91.4 [90.6, 92.1] | 59.7 [58.3, 61.2] | 29.1 [26.8, 31.1] | 8.2 [5.1, 11.2] |
| O4 | 46.1 [44.2, 47.8] | 20.8 [20.0, 21.7] | 8.9 [7.8, 10.2] | 3.4 [2.3, 4.9] | 82.4 [80.5, 83.9] | 61.8 [59.8, 63.9] | 45.0 [43.0, 47.0] | 30.1 [26.1, 34.0] |

On the common set of pairs, P_f = 1e-3 (`threshold_bootstrap_uu_cal_means.json`; ET: four trainings of each network; O4: four
of PI-ResNet and two of early fusion):

| Set | Mean of the trainings of | network alone | with the time delay |
|---|---|---|---|
| ET | PI-ResNet | 53.6 [52.4, 55.2] | 59.7 [58.2, 61.1] |
| ET | early fusion | 56.1 [54.3, 57.3] | 64.3 [62.6, 66.1] |
| ET | stream A only | 36.0 [34.1, 37.5] | 47.5 [45.9, 48.8] |
| ET | PI-ResNet − early fusion | −2.5 [−4.1, −0.3] | −4.6 [−6.6, −2.5] |
| ET | PI-ResNet − stream A only | +17.6 [+16.2, +19.1] | +12.1 [+10.7, +13.8] |
| O4 | PI-ResNet | 21.0 [20.1, 22.4] | 62.0 [59.8, 64.0] |
| O4 | early fusion | 8.6 [7.8, 9.4] | 56.3 [54.6, 57.9] |
| O4 | PI-ResNet − early fusion | +12.4 [+11.5, +13.8] | +5.7 [+4.2, +6.9] |

## Differences on the common set of pairs (percentage points, with 95 % intervals)

| Set | Difference | P_f = 1e-2 | P_f = 1e-3 |
|---|---|---|---|
| ET | early fusion − early43 | −2.2 [−3.5, −1.2] | +3.9 [+2.0, +5.1] |
| ET | PI-ResNet − CQT-DeiT | +27.1 [+24.9, +29.1] | +28.5 [+26.5, +30.1] |
| ET | PI-ResNet − CQT-DeiT (seed 43) | +27.2 [+25.4, +29.0] | +30.5 [+28.3, +32.1] |
| ET | PI-ResNet − early fusion | +7.1 [+5.6, +8.9] | +11.3 [+8.7, +14.0] |
| ET | PI-ResNet − early43 | +4.8 [+3.5, +6.5] | +15.1 [+12.5, +17.5] |
| ET | PI-ResNet − stream A only | +7.5 [+5.9, +9.3] | +9.9 [+7.5, +11.6] |
| ET | PI-ResNet − reduced input | +31.5 [+29.2, +33.8] | +29.5 [+26.9, +31.8] |
| ET | PI-ResNet (seed 43) − CQT-DeiT | +19.5 [+17.4, +21.5] | +18.7 [+16.9, +20.4] |
| ET | PI-ResNet (seed 43) − CQT-DeiT (seed 43) | +19.6 [+17.9, +21.2] | +20.7 [+19.1, +22.1] |
| ET | PI-ResNet (seed 43) − early fusion | −0.5 [−1.9, +1.1] | +1.5 [−0.9, +4.3] |
| ET | PI-ResNet (seed 43) − early43 | −2.8 [−4.1, −1.2] | +5.3 [+2.8, +7.8] |
| ET | PI-ResNet (seed 43) − stream A only | −0.1 [−1.5, +1.5] | +0.1 [−2.1, +1.9] |
| ET | PI-ResNet (seed 43) − reduced input | +23.9 [+21.9, +25.9] | +19.8 [+17.7, +21.7] |
| ET | PI-ResNet (seed 43) − CQT-DeiT (both with the time delay) | +15.5 [+14.3, +16.7] | +17.3 [+15.6, +19.8] |
| ET | PI-ResNet (seed 43) − PI-ResNet (seed 43) (first with the time delay) | +7.6 [+6.6, +8.5] | +11.0 [+9.2, +12.9] |
| ET | PI-ResNet (seed 44) − CQT-DeiT | +26.9 [+24.8, +28.7] | +27.4 [+24.9, +29.1] |
| ET | PI-ResNet (seed 44) − early fusion | +6.9 [+5.4, +8.5] | +10.1 [+7.5, +12.6] |
| ET | PI-ResNet (seed 44) − stream A only | +7.3 [+6.3, +8.3] | +8.7 [+6.8, +10.0] |
| ET | PI-ResNet (seed 44) − reduced input | +31.4 [+29.5, +33.1] | +28.4 [+25.8, +30.3] |
| ET | PI-ResNet (seed 44) − PI-ResNet (seed 44) (first with the time delay) | +6.1 [+5.4, +6.9] | +9.6 [+8.1, +11.3] |
| ET | PI-ResNet (seed 45) − CQT-DeiT | +26.5 [+23.9, +28.6] | +24.3 [+21.9, +26.3] |
| ET | PI-ResNet (seed 45) − early fusion | +6.5 [+5.0, +8.1] | +7.0 [+4.5, +9.9] |
| ET | PI-ResNet (seed 45) − stream A only | +6.9 [+5.4, +8.2] | +5.6 [+3.7, +7.3] |
| ET | PI-ResNet (seed 45) − reduced input | +30.9 [+28.9, +32.9] | +25.3 [+22.4, +28.1] |
| ET | PI-ResNet (seed 45) − PI-ResNet (seed 45) (first with the time delay) | +6.3 [+5.3, +7.3] | +10.7 [+8.7, +12.6] |
| ET | common sign − PI-ResNet | −0.0 [−1.5, +1.4] | −2.3 [−4.5, −0.3] |
| ET | PI-ResNet − CQT-DeiT (both with the time delay) | +22.0 [+20.5, +23.3] | +23.7 [+21.9, +25.6] |
| ET | PI-ResNet − early43td (both with the time delay) | +7.5 [+6.5, +8.4] | +6.0 [+4.2, +7.7] |
| ET | PI-ResNet − early fusion (both with the time delay) | +8.5 [+7.2, +9.7] | +6.1 [+3.8, +8.3] |
| ET | PI-ResNet − PI-ResNet (first with the time delay) | +6.5 [+5.1, +7.5] | +7.6 [+5.6, +9.7] |
| ET | PI-ResNet − stream A only (both with the time delay) | +6.6 [+5.3, +7.8] | +6.4 [+4.4, +8.3] |
| ET | PI-ResNet − reduced input (both with the time delay) | +25.0 [+22.5, +27.3] | +21.8 [+20.1, +23.7] |
| ET | unlensed pairs in training − PI-ResNet | +4.8 [+3.3, +6.2] | +1.2 [−0.8, +3.2] |
| ET | 80,000 steps − PI-ResNet | +5.8 [+4.7, +6.8] | +1.5 [−0.1, +3.3] |
| O4 | early fusion − early43 | −0.1 [−1.4, +1.1] | −0.9 [−1.9, +0.4] |
| O4 | PI-ResNet − CQT-DeiT | +12.7 [+10.3, +15.0] | +6.5 [+4.4, +8.5] |
| O4 | PI-ResNet − early fusion | +16.7 [+14.2, +19.3] | +11.1 [+9.4, +12.6] |
| O4 | PI-ResNet − early43 | +16.6 [+14.5, +19.1] | +10.1 [+8.9, +11.6] |
| O4 | PI-ResNet − stream A only | −2.5 [−3.7, −1.3] | −1.3 [−2.5, +0.8] |
| O4 | PI-ResNet − reduced input | +11.3 [+9.5, +13.1] | +7.2 [+5.6, +9.1] |
| O4 | PI-ResNet (seed 43) − CQT-DeiT | +13.4 [+11.2, +15.2] | +4.9 [+2.9, +6.9] |
| O4 | PI-ResNet (seed 43) − early fusion | +17.4 [+14.5, +20.5] | +9.5 [+7.7, +11.5] |
| O4 | PI-ResNet (seed 43) − early43 | +17.3 [+14.3, +20.4] | +8.6 [+6.9, +10.6] |
| O4 | PI-ResNet (seed 43) − stream A only | −1.8 [−3.6, −0.2] | −2.8 [−4.2, −1.0] |
| O4 | PI-ResNet (seed 43) − reduced input | +12.0 [+10.1, +13.7] | +5.7 [+4.1, +7.5] |
| O4 | PI-ResNet (seed 43) − CQT-DeiT (both with the time delay) | +8.8 [+7.4, +10.2] | +8.7 [+7.1, +10.7] |
| O4 | PI-ResNet (seed 43) − PI-ResNet (seed 43) (first with the time delay) | +37.6 [+36.1, +39.4] | +43.5 [+41.1, +46.0] |
| O4 | PI-ResNet (seed 44) − CQT-DeiT | +13.9 [+11.6, +15.7] | +7.5 [+5.5, +9.4] |
| O4 | PI-ResNet (seed 44) − early fusion | +17.9 [+15.5, +20.0] | +12.1 [+10.6, +13.2] |
| O4 | PI-ResNet (seed 44) − stream A only | −1.4 [−2.9, −0.2] | −0.2 [−2.0, +2.0] |
| O4 | PI-ResNet (seed 44) − reduced input | +12.5 [+10.2, +14.5] | +8.3 [+6.5, +10.1] |
| O4 | PI-ResNet (seed 44) − PI-ResNet (seed 44) (first with the time delay) | +37.5 [+36.0, +39.1] | +41.0 [+38.9, +43.5] |
| O4 | PI-ResNet (seed 45) − CQT-DeiT | +14.9 [+12.7, +17.2] | +8.0 [+5.8, +10.1] |
| O4 | PI-ResNet (seed 45) − early fusion | +18.9 [+16.5, +21.7] | +12.6 [+10.9, +14.0] |
| O4 | PI-ResNet (seed 45) − stream A only | −0.3 [−1.5, +0.8] | +0.3 [−1.4, +2.5] |
| O4 | PI-ResNet (seed 45) − reduced input | +13.5 [+11.5, +15.3] | +8.8 [+7.0, +10.6] |
| O4 | PI-ResNet (seed 45) − PI-ResNet (seed 45) (first with the time delay) | +36.6 [+34.6, +38.1] | +40.6 [+38.3, +42.9] |
| O4 | PI-ResNet − CQT-DeiT (both with the time delay) | +9.7 [+8.1, +11.3] | +9.1 [+7.3, +11.2] |
| O4 | PI-ResNet − early43td (both with the time delay) | +6.4 [+5.1, +7.5] | +6.1 [+4.0, +7.6] |
| O4 | PI-ResNet − early fusion (both with the time delay) | +6.2 [+4.9, +7.6] | +5.3 [+4.0, +6.5] |
| O4 | PI-ResNet − PI-ResNet (first with the time delay) | +39.3 [+37.4, +40.6] | +42.3 [+39.7, +44.9] |
| O4 | PI-ResNet − stream A only (both with the time delay) | +0.1 [−0.7, +1.0] | −0.2 [−1.2, +0.8] |
| O4 | PI-ResNet − reduced input (both with the time delay) | +3.7 [+2.6, +5.1] | +3.4 [+1.7, +4.8] |
| NFWm | PI-ResNet − CQT-DeiT | +30.9 [+29.4, +32.2] | +32.8 [+30.4, +34.8] |
| NFWm | PI-ResNet − early fusion | +12.9 [+11.5, +14.5] | +13.1 [+11.0, +15.2] |
| NFWm | PI-ResNet − reduced input | +35.7 [+33.2, +38.1] | +34.6 [+32.1, +36.8] |
| NFWm | PI-ResNet (seed 43) − CQT-DeiT | +25.1 [+22.7, +27.0] | +24.2 [+22.1, +26.0] |

## Variants of the ET analysis (seed 42)

| Variant | 1e-2 | 1e-3 | 1e-4 | with time delay, 1e-3 |
|---|---|---|---|---|
| PI-ResNet | 80.7 | 42.0 | 18.8 | 51.4 |
| Common sign for the two images of a lensed pair | 80.5 | 40.6 | 17.1 | 50.6 |
| A third of the training negatives are pairs of unlensed events | 85.5 | 44.2 | 10.0 | 55.3 |
| 80,000 training steps | 86.3 | 44.5 | 19.6 | 54.9 |
| Windows displaced by up to 0.125 s at evaluation | 79.2 | 38.7 | 13.6 | n/a |
| Windows displaced by up to 7.8 ms at evaluation | 81.0 | 41.9 | 17.9 | n/a |
| Catalogs reweighted to a selection on the injected waveform | 80.7 | 41.8 | 18.8 | 51.5 |
| Catalogs reweighted to a selection on the full band | 68.3 | 31.4 | 14.5 | 39.7 |

## Fraction of unrelated pairs at or above the PI-ResNet thresholds (seed 42, final-evaluation partition)

| Set | Target P_f | two unlensed events | lensed image and unlensed event | images of two lensed sources |
|---|---|---|---|---|
| ET | 1e-2 | 9.5e-3 [9.3e-3, 9.8e-3] | 7.8e-3 | 8.2e-3 |
| ET | 1e-3 | 1.0e-3 [9.9e-4, 1.1e-3] | 1.2e-3 | 1.6e-3 |
| ET | 1e-4 | 1.1e-4 [9.8e-5, 1.1e-4] | 1.6e-4 | 2.6e-4 |
| ET | 1e-5 | 1.4e-5 [9.8e-6, 1.7e-5] | 2.3e-5 | 4.2e-5 |
| O4 | 1e-2 | 1.0e-2 [9.9e-3, 1.1e-2] | 7.1e-3 | 1.1e-2 |
| O4 | 1e-3 | 1.0e-3 [9.5e-4, 1.1e-3] | 8.5e-4 | 1.6e-3 |
| O4 | 1e-4 | 1.0e-4 [8.7e-5, 1.2e-4] | 9.8e-5 | 2.0e-4 |
| O4 | 1e-5 | 7.3e-6 [4.3e-6, 1.1e-5] | 7.7e-6 | 1.9e-5 |

## Staged search at a fixed overall efficiency (CPU-years; `cost_model/staged_search_fixed_efficiency.csv`)

A: PO2.0, then joint parameter estimation. B: PI-ResNet with the time delay, then joint parameter estimation.
C: PI-ResNet, then PO2.0, then joint parameter estimation; the range is from independent to fully correlated
false positives of the two statistics. x is the fraction of the pairs recovered by A that B and C must recover.

| Events | PO2.0 cost per pair [s] | A | B (x = 0.90) | C (x = 0.90) | A/C | C (x = 0.99) | A/C |
|---|---|---|---|---|---|---|---|
| 200 | 0.1 | 0.012 | 0.015 | 0.011 | 1.0 | 0.011 | 1.0 |
| 200 | 1 | 0.012 | 0.015 | 0.012 | 1.0 | 0.012 | 1.0 |
| 200 | 10 | 0.018 | 0.015 | 0.012 to 0.013 | 1.4 | 0.014 | 1.3 |
| 1e4 | 0.1 | 0.84 | 38 | 0.62 to 0.71 | 1.2 to 1.4 | 0.67 to 0.74 | 1.1 to 1.3 |
| 1e4 | 1 | 2.3 | 38 | 0.86 to 0.95 | 2.4 to 2.7 | 1.2 | 1.8 to 1.9 |
| 1e4 | 10 | 17 | 38 | 3.2 to 3.3 | 4.9 to 5.1 | 6.2 to 6.3 | 2.6 to 2.7 |
| 1e5 | 0.1 | 33 | 9,000 | 6.3 to 17 | 1.9 to 5.3 | 6.9 to 18 | 1.8 to 4.8 |
| 1e5 | 1 | 180 | 9,000 | 9.3 to 20 | 8.6 to 19 | 13 to 24 | 7.3 to 13 |
| 1e5 | 10 | 1,600 | 9,000 | 39 to 50 | 32 to 41 | 77 to 88 | 18 to 21 |
