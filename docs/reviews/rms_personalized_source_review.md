# Source-only review of RMS normalization and personalized federation

Both stage receipts passed the nine-job census. Stage A used the r2 RMS paired summary. Stage B fold means were recalculated from the nine r4 job summaries and checked against its paired summary. The workstation handoff records checkpoint verification. This review used saved source artifacts only.

| Fold (validation subject) | A: RMS minus axis, best F1 | A: RMS minus axis, final F1 | B: personalized minus FedBN, final F1 | B: final accuracy difference | B: clients improving after averaging seeds |
|---|---:|---:|---:|---:|---:|
| 2 (3) | +0.150 | +0.253 | +0.459 | +0.169 | 12/13 |
| 5 (8) | −0.382 | −0.449 | +0.293 | +0.087 | 10/13 |
| 15 (16) | −0.620 | −0.015 | +0.500 | +0.289 | 9/13 |
| Equal-fold mean | −0.284 | −0.070 | +0.418 | +0.182 | 31/39 client-fold observations |

Differences are percentage points from unrounded metrics. Stage A measures ideal placement on the source validation subject. Best macro-F1 averaged 95.883% with RMS and 96.167% with axis standardization. Final scores were 95.195% and 95.266%. Keep axis standardization as the raw reference. Comparing these numbers cannot establish robustness to induced placement.

Stage B measures known training clients on their self-placement recordings at round 31. Personalized macro-F1 averaged 87.951% against 87.534% for FedBN, with equal weight per available client, seed and fold. All nine job means improved. Per-job differences ranged from +0.031 to +1.054 points. Seed 13 gave the largest gain in every fold. Clients 6 and 13 lacked self scores in each fold. The 39 client-fold observations cover 15 distinct clients and the nine jobs include repeated seeds on the same data. Neither windows nor client-fold observations supply independent population replicates. The data support a modest benefit for known clients under this protocol. They leave performance on a new wearer unmeasured.

## Decision

The intervention combines a 0.5 self-weight, personalized shared parameters, and similarity-weighted peers. Existing FedBN alone cannot isolate the last component. Across the nine saved matrices, mean row total variation from a uniform-peer matrix was 0.106 to 0.117 (half the sum of absolute weight differences, averaged over clients). Thus peer assignments actually differed. Their contribution to recognition accuracy still needs a matched control.

Prepare one uniform-peer ablation. Keep the self-weight at 0.5 and assign each of 14 peers 0.5/14. Retain local BN and all other r4 settings. The primary contrast is the existing similarity-weighted checkpoint outcome minus the uniform-peer outcome, paired by fold, seed and known-client self windows at round 31. FedBN is a secondary anchor. If differences are inconsistent, attribute the original gain to the combined personalization procedure and leave the contribution of similarity unresolved. The comparison is a follow-up designed after examining r4. Keep target access and T08 as separate decisions.
