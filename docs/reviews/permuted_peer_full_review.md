# Peer-assignment sensitivity at round 31

The four nine-job receipts passed. The final status reports 36 jobs in 43,651 seconds (12.13 hours). All 36 histories contain consecutive rounds 1 through 31 and a final heartbeat at round 31. Each independent audit records successful source prediction replay for 13 available clients. The local review matched client, recording, window start and label across similarity and permuted predictions, verified argmax predictions, and recomputed accuracy and fixed-33-class macro-F1 from the prediction archives. All 468 client/job comparisons agreed with the saved client metrics within 1e-12. Target evaluations were zero. Checkpoint binaries are absent locally. The original runner audited both files on the workstation; the next gate checks all 36 pairs there again.

| Similarity minus reassigned weights | Macro-F1 gain (percentage points) |
|---|---:|
| Assignment 1 | 0.587 |
| Assignment 2 | 0.536 |
| Assignment 3 | 0.445 |
| Assignment 4 | 0.554 |
| Fold 2, averaged over seeds and assignments | 0.620 |
| Fold 5 | 0.452 |
| Fold 15 | 0.518 |

Similarity achieved 87.951% macro-F1 and 93.358% accuracy, against 87.421% and 93.077% for reassignment. All 36 job-level macro-F1 differences were positive (0.047 to 1.477 points). Each row kept its original weight distribution, self-weight and training recipe. The result supports the value of assigning weights to the identified peers on known-client self-placement. The same nine similarity runs and overlapping subjects recur across assignments. No independent population significance or unseen-wearer claim follows. Further peer shuffles are low priority.

## Next training decision

Address the current-backbone reconstruction ablation identified in the research coverage ledger. Use the centralized no-graph magnitude-plus-dot SSM. Both arms have identical sensor masks, initial weights, auxiliary decoder, batches and dropout seed. Decode the five normalized features at each time point for one intentionally hidden available location from the temporal output. Control uses masked cross-entropy; treatment adds 0.01 times mean squared error over hidden targets only. The coefficient reuses the historical workstation reconstruction setting. This tests the incremental contribution of the auxiliary objective; it does not test graph superiority or reproduce the historical graph autoencoder.

The first authorization is a two-update and recovery smoke per arm on the same 64 source training windows. It is an engineering check only. On success review the receipts before freezing any full-data experiment. Proposed next comparison: two matched arms, three folds, three seeds, 31 epochs, source ideal checkpoint selection and a prespecified masked-input source validation endpoint alongside clean validation. Freeze mask schedule, availability handling, scheduler, evaluation masks, checkpoint rule and artifact audit before launch. Do not use a previously trained clean unmasked control as the primary comparator. Keep all targets closed.
