# Objective 3 source-only matrix review

## Receipt and alignment checks

- The completed matrix has **44/44 new jobs**, **1,364/1,364 rounds**, and 44 passing independent audits.
- It reuses **19/19** audited compatible records: 18 magnitude-plus-dot federated jobs and the matched centralized fold-2/seed-13 control. Together these give **63 unique completed cells**.
- Reused receipts all passed with zero target evaluations. Aggregate target evaluations are 0, held-out files opened is false, and T08 remains open.
- The source/representation contract passed for folds 2/5/15 (validation subjects 3/8/16). Train-window counts are 25,038 / 24,932 / 25,221; source-ideal validation counts are 1,607 / 1,674 / 1,759.
- The gate verified matching source recording hashes, split membership, labels, and window IDs for mag+dot and raw; raw is the original six axes and moments are fit on ideal training clients only.

Differences are signed **left minus right** and use source-ideal best-checkpoint and fixed final-round macro-F1. Subject means average seeds 13/29/47; the equal-subject mean averages the three subject means. Each full comparison has 9 pairs, with 3 seeds per validation subject.

### Mag+dot minus raw — centralized

| Validation subject | Seed | Best Δ macro-F1 | Final Δ macro-F1 |
| --- | --- | --- | --- |
| 3 | 13 | -0.011289 | -0.007089 |
| 3 | 29 | -0.004525 | -0.004737 |
| 3 | 47 | +0.016022 | +0.015127 |
| 8 | 13 | -0.047047 | -0.049003 |
| 8 | 29 | -0.022329 | -0.017532 |
| 8 | 47 | -0.030008 | -0.019329 |
| 16 | 13 | -0.029052 | -0.034083 |
| 16 | 29 | -0.009182 | +0.014183 |
| 16 | 47 | -0.022644 | -0.027882 |
### Mag+dot minus raw means — centralized

| Validation subject | Paired count | Best mean Δ | Final mean Δ |
| --- | --- | --- | --- |
| 3 | 3 | +0.000069 | +0.001100 |
| 8 | 3 | -0.033128 | -0.028621 |
| 16 | 3 | -0.020292 | -0.015928 |
| Equal-subject mean | 9 | -0.017784 | -0.014483 |

### Mag+dot minus raw — fedavg

| Validation subject | Seed | Best Δ macro-F1 | Final Δ macro-F1 |
| --- | --- | --- | --- |
| 3 | 13 | +0.042124 | +0.040802 |
| 3 | 29 | -0.001945 | -0.002474 |
| 3 | 47 | +0.050293 | +0.049286 |
| 8 | 13 | -0.103184 | -0.105054 |
| 8 | 29 | -0.046943 | -0.045019 |
| 8 | 47 | -0.101318 | -0.100526 |
| 16 | 13 | -0.086042 | -0.085808 |
| 16 | 29 | -0.027680 | -0.027680 |
| 16 | 47 | -0.045770 | -0.044500 |
### Mag+dot minus raw means — fedavg

| Validation subject | Paired count | Best mean Δ | Final mean Δ |
| --- | --- | --- | --- |
| 3 | 3 | +0.030158 | +0.029205 |
| 8 | 3 | -0.083815 | -0.083533 |
| 16 | 3 | -0.053164 | -0.052663 |
| Equal-subject mean | 9 | -0.035607 | -0.035664 |

### Mag+dot minus raw — fedbn

| Validation subject | Seed | Best Δ macro-F1 | Final Δ macro-F1 |
| --- | --- | --- | --- |
| 3 | 13 | +0.043201 | +0.042513 |
| 3 | 29 | -0.001412 | -0.001761 |
| 3 | 47 | +0.048129 | +0.047929 |
| 8 | 13 | -0.103054 | -0.103425 |
| 8 | 29 | -0.046868 | -0.047182 |
| 8 | 47 | -0.103057 | -0.101813 |
| 16 | 13 | -0.086616 | -0.087194 |
| 16 | 29 | -0.028379 | -0.028379 |
| 16 | 47 | -0.042846 | -0.043400 |
### Mag+dot minus raw means — fedbn

| Validation subject | Paired count | Best mean Δ | Final mean Δ |
| --- | --- | --- | --- |
| 3 | 3 | +0.029973 | +0.029560 |
| 8 | 3 | -0.084326 | -0.084140 |
| 16 | 3 | -0.052614 | -0.052991 |
| Equal-subject mean | 9 | -0.035656 | -0.035857 |

### fedavg minus centralized — mag_dot

| Validation subject | Seed | Best Δ macro-F1 | Final Δ macro-F1 |
| --- | --- | --- | --- |
| 3 | 13 | -0.043302 | -0.036064 |
| 3 | 29 | -0.073476 | -0.071051 |
| 3 | 47 | -0.087863 | -0.085381 |
| 8 | 13 | -0.083804 | -0.077943 |
| 8 | 29 | -0.076941 | -0.072516 |
| 8 | 47 | -0.108125 | -0.106416 |
| 16 | 13 | -0.112962 | -0.106159 |
| 16 | 29 | -0.058444 | -0.055812 |
| 16 | 47 | -0.061064 | -0.049185 |
### fedavg minus centralized — mag_dot means

| Validation subject | Paired count | Best mean Δ | Final mean Δ |
| --- | --- | --- | --- |
| 3 | 3 | -0.068214 | -0.064165 |
| 8 | 3 | -0.089623 | -0.085625 |
| 16 | 3 | -0.077490 | -0.070385 |
| Equal-subject mean | 9 | -0.078442 | -0.073392 |

### fedbn minus centralized — mag_dot

| Validation subject | Seed | Best Δ macro-F1 | Final Δ macro-F1 |
| --- | --- | --- | --- |
| 3 | 13 | -0.042693 | -0.034921 |
| 3 | 29 | -0.073476 | -0.071051 |
| 3 | 47 | -0.088665 | -0.085255 |
| 8 | 13 | -0.083371 | -0.076314 |
| 8 | 29 | -0.076941 | -0.072516 |
| 8 | 47 | -0.109412 | -0.107703 |
| 16 | 13 | -0.113537 | -0.107545 |
| 16 | 29 | -0.059856 | -0.057224 |
| 16 | 47 | -0.061342 | -0.049772 |
### fedbn minus centralized — mag_dot means

| Validation subject | Paired count | Best mean Δ | Final mean Δ |
| --- | --- | --- | --- |
| 3 | 3 | -0.068278 | -0.063742 |
| 8 | 3 | -0.089908 | -0.085511 |
| 16 | 3 | -0.078245 | -0.071514 |
| Equal-subject mean | 9 | -0.078810 | -0.073589 |

### fedavg minus centralized — raw

| Validation subject | Seed | Best Δ macro-F1 | Final Δ macro-F1 |
| --- | --- | --- | --- |
| 3 | 13 | -0.096715 | -0.083955 |
| 3 | 29 | -0.076056 | -0.073314 |
| 3 | 47 | -0.122135 | -0.119540 |
| 8 | 13 | -0.027667 | -0.021892 |
| 8 | 29 | -0.052327 | -0.045028 |
| 8 | 47 | -0.036814 | -0.025219 |
| 16 | 13 | -0.055972 | -0.054434 |
| 16 | 29 | -0.039946 | -0.013950 |
| 16 | 47 | -0.037938 | -0.032567 |
### fedavg minus centralized — raw means

| Validation subject | Paired count | Best mean Δ | Final mean Δ |
| --- | --- | --- | --- |
| 3 | 3 | -0.098302 | -0.092270 |
| 8 | 3 | -0.038936 | -0.030713 |
| 16 | 3 | -0.044619 | -0.033650 |
| Equal-subject mean | 9 | -0.060619 | -0.052211 |

### fedbn minus centralized — raw

| Validation subject | Seed | Best Δ macro-F1 | Final Δ macro-F1 |
| --- | --- | --- | --- |
| 3 | 13 | -0.097183 | -0.084522 |
| 3 | 29 | -0.076589 | -0.074027 |
| 3 | 47 | -0.120773 | -0.118057 |
| 8 | 13 | -0.027365 | -0.021892 |
| 8 | 29 | -0.052402 | -0.042866 |
| 8 | 47 | -0.036363 | -0.025219 |
| 16 | 13 | -0.055972 | -0.054434 |
| 16 | 29 | -0.040659 | -0.014662 |
| 16 | 47 | -0.041140 | -0.034255 |
### fedbn minus centralized — raw means

| Validation subject | Paired count | Best mean Δ | Final mean Δ |
| --- | --- | --- | --- |
| 3 | 3 | -0.098182 | -0.092202 |
| 8 | 3 | -0.038710 | -0.029992 |
| 16 | 3 | -0.045923 | -0.034450 |
| Equal-subject mean | 9 | -0.060938 | -0.052215 |

Magnitude-only has no completed cells in the 63-cell evidence set; its 36 jobs are authorized in the next stage. No magnitude-only result is inferred here.

## Local-only known-client self scores

Local-only has no unseen-source validation endpoint. Scores below use known-client self recordings. Selected-self metrics are selection-set scores and are descriptive, with optimism from checkpoint selection. Fixed-final scores come from the last round and are reported separately. The equal-client mean gives each available client one vote; the window-weighted sensitivity weights each client macro-F1 by the count of known-self windows. Missing-self clients use the final-round checkpoint and are excluded from self-score means.

| Representation | Validation subject | Seed | Training clients | Self present | Self missing | Selected self, equal-client | Selected self, window-weighted | Fixed-final self, equal-client | Fixed-final self, window-weighted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| mag_dot | 3 | 13 | 15 | 13 | 2 | 0.811017 | 0.821556 | 0.807276 | 0.817854 |
| mag_dot | 3 | 29 | 15 | 13 | 2 | 0.811937 | 0.823099 | 0.807515 | 0.818751 |
| mag_dot | 3 | 47 | 15 | 13 | 2 | 0.815414 | 0.826509 | 0.812072 | 0.823204 |
| mag_dot | 8 | 13 | 15 | 13 | 2 | 0.810662 | 0.822741 | 0.806740 | 0.818903 |
| mag_dot | 8 | 29 | 15 | 13 | 2 | 0.805810 | 0.818463 | 0.801291 | 0.814078 |
| mag_dot | 8 | 47 | 15 | 13 | 2 | 0.809881 | 0.822327 | 0.806344 | 0.818788 |
| mag_dot | 16 | 13 | 15 | 13 | 2 | 0.828467 | 0.840543 | 0.824333 | 0.836458 |
| mag_dot | 16 | 29 | 15 | 13 | 2 | 0.824978 | 0.837253 | 0.820790 | 0.833154 |
| mag_dot | 16 | 47 | 15 | 13 | 2 | 0.829355 | 0.841613 | 0.826109 | 0.838383 |

- mag_dot: 9 jobs, 135 client models, 18 clients missing known-self recordings.

## Reconciliation for the next matrix

The preceding evidence covers 63 unique cells: 44 audited new jobs plus 19 compatible audited reuses. It contains 9 mag+dot local-only bundles (135 client models), which are tabulated above; no raw local-only cell is yet completed. The next handoff adds 36 magnitude-only jobs and 9 raw local-only bundles, for 45 new jobs and 108 total cells. Those new local-only bundles contain 270 client models. Targets remain closed and T08 stays open.
