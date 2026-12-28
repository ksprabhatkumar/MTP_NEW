# Masked-reconstruction ablation decision

The 18-job receipt and all nine paired comparisons agree with an independent read of the source prediction archives. The review checked 558 consecutive epoch records, final heartbeats, common initialization, first-step classification loss and identical epoch-level order/mask fingerprints. For every job the selected epoch was the earliest clean-source macro-F1 maximum. Recomputing fixed-33 macro-F1 and accuracy from argmax logits reproduced both selected views and every paired difference to within 1e-12. All paired recording, subject, window-start, scenario and label arrays matched.

| Source ideal validation | Masked CE | Masked CE + 0.01 reconstruction | Difference, percentage points |
|---|---:|---:|---:|
| Fixed sensor removal, macro-F1 (primary) | 94.0122% | 93.9521% | −0.0602 |
| Fixed sensor removal, accuracy | 95.2761% | 95.2057% | −0.0704 |
| Clean macro-F1 | 95.1408% | 95.0317% | −0.1091 |
| Clean accuracy | 96.3337% | 96.2443% | −0.0894 |

The masked macro-F1 differences for folds 2, 5 and 15 were −0.0327, −0.0309 and −0.1170 points. Three of nine pairs favored reconstruction. The nine-pair range was −0.440 to +0.209 points. Mean final-epoch hidden-feature training MSE was 0.996 for the control decoder, which received no reconstruction gradient, and 0.668 for the auxiliary arm. Fitting the auxiliary task improved without a corresponding recognition gain. Retain masked CE as the reference for this missing-sensor comparison. The small mean effect on three validation subjects is insufficient for a general claim of harm. This test does not assess actual induced placement or graph superiority.

The passing per-job audits require loading both checkpoints and reproducing selected clean and masked logits from the best checkpoint on the workstation. There are no checkpoint binaries in this review copy. A fresh workstation inventory remains distinct from the verified saved audit evidence.

Next: read-only workstation inventory, reconcile the current source experiment ledger against the original objectives, and freeze an evaluation plan for review. Preserve completed runs. No reconstruction sweep, graph promotion, target access or TRI-HAR restart is authorized.
