# Residual FedAvg source-only closeout

Status: passed for source-artifact reconciliation; proposed evaluation remains pending separate approval.

## Verified inventory

- Queue status: complete, 18/18 jobs, 558 round records, no failed jobs.
- Checkpoints: 18 best/latest pairs (36 nonempty files); SHA-256 digests recorded in `checkpoint_inventory.json`.
- Replay: all 18 per-job `paired_audit.json` receipts passed with 31 rounds and zero target evaluations. Both best and round-31 prediction NPZs exist for each cell. Their source-validation IDs, labels, scenarios and window starts match. Fixed-33 accuracy and macro-F1 recomputed from stored logits/classes agree with saved metrics.
- Source isolation: all 18 manifests record zero target evaluations and `heldout_test_npz_opened=false`.

## Equal-fold paired source contrasts

Deltas are computed within each fold/seed and then averaged across seeds within each fold; the three fold means receive equal weight. Values below are percentage points (pp). `no_graph` is the matched archived source control referenced by each cell's saved source manifest.

| Checkpoint rule | Local repair − no graph | Graph repair − no graph | Graph repair − local repair |
|---|---:|---:|---:|
| Best by source ideal macro-F1: accuracy | +0.2734 pp | +0.2597 pp | −0.0137 pp |
| Best by source ideal macro-F1: macro-F1 | +0.4615 pp | +0.3966 pp | −0.0648 pp |
| Latest round 31: accuracy | +0.2271 pp | +0.2271 pp | 0.0000 pp |
| Latest round 31: macro-F1 | +0.3723 pp | +0.3520 pp | −0.0202 pp |

The per-fold/per-seed values for both checkpoint rules and all three contrasts are in `paired_source_comparisons.csv` and `.json`. Results are descriptive source-validation evidence; T08 remains open and these small differences do not establish graph superiority.

## Proposed evaluation manifest

`evaluation_manifest_proposed.json` lists folds/held-out subjects 2, 5 and 15; seeds 13, 29 and 47; local repair as the simpler primary candidate and graph repair as the matched comparator; both checkpoint paths per cell; and the source-only checkpoint rule (best fixed-33 source ideal macro-F1, earliest round on ties). It proposes ideal, self and induced placement conditions. Induced is explicitly marked previously inspected and descriptive only, with prior review references. The manifest is non-executable and records zero target access.

## Remaining evidence for a later authorized evaluation

Before execution, the separate review should freeze the exact target artifact mapping and confirm the scoring/window protocol for each placement condition. This closeout intentionally did not resolve that by opening target files. No training, target evaluation or TRI-HAR work was run; T08 remains open.
