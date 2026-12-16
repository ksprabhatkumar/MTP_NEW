# Objective 3 saved-checkpoint diagnostic

Reproduction checks passed: True
Target evaluations: 0; held-out test files opened: false.

| Fold | Method | Best round | Saved macro-F1 | Recomputed macro-F1 | Exact logits |
|---:|---|---:|---:|---:|:---:|
| 2 | centralized | 3 | 0.913242 | 0.913242 | True |
| 2 | fedavg | 4 | 0.085354 | 0.085354 | True |
| 2 | fedbn | 4 | 0.086178 | 0.086178 | True |
| 5 | centralized | 4 | 0.892189 | 0.892189 | True |
| 5 | fedavg | 4 | 0.093516 | 0.093516 | True |
| 5 | fedbn | 3 | 0.093509 | 0.093509 | True |
| 15 | centralized | 4 | 0.879166 | 0.879166 | True |
| 15 | fedavg | 4 | 0.069047 | 0.069047 | True |
| 15 | fedbn | 3 | 0.069470 | 0.069470 | True |

See `diagnostic.json` for round-level LR, loss, optimizer steps, aggregation weights, class histograms, true supports, majority baselines and state comparisons.

Round-by-round per-client pre-aggregation model snapshots were not saved, so aggregate weight updates cannot be reconstructed exactly from this evidence.
