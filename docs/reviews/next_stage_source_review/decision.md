# Research completion order

## 1. Scalar comparator review completed

The three external models have 54 completed runs with 31 epochs each. The review read the source histories for all 1,674 epochs. In every run, the first maximum of ideal source-validation macro-F1 reproduced the recorded best epoch. The table averages nine runs per row, with equal representation of the three subjects. Validation percentages describe checkpoint selection. The target comparison remains in the existing T13 decision.

| Input | Model | Median best epoch (range) | Mean training CE, first to last | Mean ideal validation F1, best to last (%) |
|---|---|---:|---:|---:|
| Raw | DeepConvLSTM | 14 (8–26) | 3.498 to 0.005 | 95.18 to 93.77 |
| Raw | DynamicWHAR | 16 (8–23) | 3.574 to 0.006 | 96.02 to 94.97 |
| Raw | DecomposeWHAR | 17 (9–24) | 3.915 to 0.003 | 92.21 to 91.41 |
| Magnitude plus dot | DeepConvLSTM | 23 (11–29) | 3.495 to 0.024 | 93.48 to 92.90 |
| Magnitude plus dot | DynamicWHAR | 24 (16–31) | 3.603 to 0.020 | 95.46 to 95.03 |
| Magnitude plus dot | DecomposeWHAR | 21 (15–26) | 3.870 to 0.041 | 86.51 to 85.83 |

Only one run selected epoch 31. Repeating this matrix would add little. DecomposeWHAR fit its training data, and every one of its runs reached peak validation F1 before the last epoch. That observation cannot distinguish the influence of patch count, optimizer schedule and architecture.

- DynamicWHAR's archived REALDISP presets use 40 or 100 samples, nine features per IMU, 60 epochs, batch 128, Adam at 0.0001 and exponential decay. T13 retained its spatial core and adapted the inputs and window length.
- DecomposeWHAR's 100-sample preset uses patch length 50, stride 25, Adam at 0.001, 60 epochs and batch 128. T13 retained these patch dimensions with a 50-sample window, producing two patches instead of four. The author script supports an optional centre loss, disabled by default. T13 used clean cross-entropy and the reference Mamba recurrence. The archived code alone cannot establish which optional flags the authors used for a particular reported score.
- DeepConvLSTM is a paper-based implementation of four temporal convolutions and two LSTMs. Its results establish performance under the common REALDISP protocol. Numerical reproduction of the original Lasagne training has not been tested.
- Across all three, T13 used 50 samples, 31 epochs, batch 64, Adam and the project's OneCycle schedule. Retain the common-budget interpretation. Any independent author-recipe experiment needs its own protocol and results.

Evidence: `source_curves.csv`, the T13 `protocol.py` and `model.py`, and the archived `vendor/{DynamicWHAR,DecomposeWHAR}/main.py`. Reproduce the curve extraction from the project root with `Prabhat\Scripts\python.exe docs/reviews/source_comparator_curves.py results/t13_workstation_full_r31/jobs NEW.csv`.

## 2. Objective 3 is the next major experiment

The October configuration selected magnitude plus dot using ideal source-validation F1 (94.18% versus 93.54% for magnitudes). Its recorded 144 bundles cover four spatial/input arms, four training methods, three held-out subjects and three seeds. Its model factory uses the Summer backbone. The MTP-II report also evaluates a selective SSM, so the older smoke cannot certify the current model. Keep the historical matrix on the ledger.

**Checks completed here.** Rebuilding the client manifest reproduced 15 ideal-placement training clients per fold. Test/validation pairs 2/3, 5/8 and 15/16 have 25,038, 24,932 and 25,221 training windows respectively. The current magnitude-plus-dot SSM no-graph clean control has one encoder BatchNorm with five state entries. An identity round preserved its logits on each fold. Two distinct source clients then performed real Adam updates on three and five windows respectively. Reloading the round-one checkpoint and repeating round two reproduced every server tensor, local BatchNorm tensor and CPU RNG state exactly under FedAvg and FedBN. This is CPU recovery evidence for a small batch. Recognition accuracy and GPU recovery are still unmeasured.

**Next workstation experiment.** Build a source-only smoke for the current magnitude-plus-dot SSM clean control. Use the same backbone and clean CE for centralized, local-only, FedAvg and FedBN. Use seed 13 on all three folds, all 15 clients, batch 64, one local pass per round and a source-only validation loader. Start with four rounds. Keep the full 31-round decision separate. Local-only has a known-client endpoint. A client that has never trained has no local-only checkpoint.

1. Load only source ideal data in the smoke training/selection path. The legacy `run_summer_o3.py` builds target folds and `run_job` calls end-of-job held-out evaluation even during smoke. Implement the source-only route before running it. Resolve the legacy config's absolute O2 paths using the locally verified selection and completion records.
2. Compute normalization from training clients only. Persist feature moments and counts, fold membership and recording/window identifiers. Match initialization, sample budget, optimizer groups, and checkpoint selection across comparable arms. Keep the T11 fixed 31-epoch centralized result for reuse only if the new centralized arm reproduces its protocol, including normalization.
3. Preserve each client's own normalization for the known-client FedBN endpoint. For unseen subjects, freeze a source-only fallback before target access. If using the legacy sample-weighted source BN reference, record how its buffers are obtained and count the extra communication. A source-derived reference and each client's personalized BN represent different deployment settings.
4. Verify checkpoint recovery after an interrupted GPU round. Compare the resumed model, per-client state, RNG, sample order, scheduler and validation logits. Save best/latest, client counts, bytes in both directions, selections, epoch/round histories and per-client predictions. Confirm zero target evaluations in smoke. Independently audit all expected arms and folds before scientific training.
5. After smoke review, run the frozen full matrix on the workstation. Keep legacy and current-SSM tracks separately identifiable. The scope of any extension across all legacy arms needs a documented architecture mapping first.

Evidence: `current_ssm_source.json`, `legacy_cpu.json`, `results/o3_ssm_cpu_recovery_r1/receipt.json`, `summer_o3_study.json`, `summer_o3_experiments.py`, and `results/summer_o2_session_20261021_173341/o3_selection.json`.

## 3. Remaining comparison and ablation work

**TRI-HAR protocol.** Use the archived location-wise raw-vector adapter with nine IMUs and two triaxial streams. Its configured core uses FP64, five neighbors, initial width 128, rotation orders 1 and 2, and concatenation across locations. For each fold and IMU/modality, divide the three axes by one RMS estimated from available source-training samples, with no centering. This is the square root of the sum of squared vector norms divided by three times the number of available instants. A rotation commutes with division by this scalar. This preprocessing property passed on real source probes in all three folds. Model-level rotation and gradient evidence so far comes from the older synthetic CPU diagnostic.

Compare TRI-HAR against a new raw no-graph SSM with identical RMS scaling, folds, seeds, sample order, clean CE and checkpoint rule. Reuse the archived axis-standardized SSM as a distinct scaling reference. The proposed full comparison is nine TRI-HAR and nine RMS-control runs. The vendor configuration specifies 300 epochs, learning rate 0.001 and patience 20. A 31-epoch project-budget run answers a different question. Document precision differences and measure GPU batch capacity before freezing the queue. Check author-forward/gradient parity, independent per-location rotations, normalization/mask handling and interrupted-step recovery. Report synthetic rotation and recorded displacement separately.

**Ablations.** Reconcile training-time rotation augmentation and reconstruction/GAE on the current SSM against the original objectives. The historical ablations remain supporting evidence. A synthetic rotation at evaluation measures a different intervention from rotation augmentation in training. Freeze each missing comparison against a same-recipe control before launching it.

## 4. Consolidated evaluation and final submission

Aggregate paired differences across seeds within each held-out subject. Show ideal, self and induced placement separately, fixed-33 macro-F1, accuracy, support and confusion by subject, missing-sensor stress and per-client communication. Retain the prior-inspection disclosure for induced data. Only three participants are independent units in the matched test comparison. Report the graph result as an open hypothesis under T08. Finalize the thesis and presentation after the federated results and the remaining scope decisions are available.
