# Uniform-peer source-only comparison

Stage receipt and final status passed. Each of nine jobs recorded rounds 1 through 31 and a final heartbeat at 31. The replay audits passed for 13 known clients per job with zero target evaluations. The audit implementation loads both fixed-final checkpoints on the workstation. The review copy has no checkpoint binaries. The next workstation gate inventories and loads each pair again.

Scores below are round-31 fixed-33-class macro-F1 percentages. Each seed gives equal weight to available clients. Each fold gives equal weight to its three seeds. Values were recomputed from saved logits, predictions and labels for similarity, uniform and FedBN, with exact agreement on the window identities and agreement with archived client metrics to within 1e-12.

| Fold | Similarity | Uniform | FedBN | Similarity minus uniform, points | Seed 13 / 29 / 47 differences, points |
|---|---:|---:|---:|---:|---|
| 2 | 87.560 | 87.028 | 87.101 | +0.532 | +1.128 / +0.276 / +0.193 |
| 5 | 87.834 | 87.450 | 87.541 | +0.384 | +0.784 / +0.153 / +0.214 |
| 15 | 88.459 | 88.005 | 87.960 | +0.454 | +0.788 / +0.267 / +0.309 |
| Mean | 87.951 | 87.494 | 87.534 | +0.457 | |

Accuracy averaged 93.358%, 93.132% and 93.176% respectively. Similarity improved mean macro-F1 over uniform in every fold-seed pair. Within each fold, the seed-averaged client benefit was positive for 12/13, 10/13 and 11/13 clients respectively. The repeated subjects and seeds limit population inference. The endpoint is self-placement on known source clients.

Uniform peer mixing averaged 0.039 points below FedBN. The personalized advantage thus depends on the peer-weighting rule in these runs. Equal weighting changes both concentration and recipient-to-peer assignment. The next smoke isolates assignment while holding concentration constant. Its five-round scores are for engineering validation only. Review the smoke separately before deciding on nine matched 31-round jobs.
