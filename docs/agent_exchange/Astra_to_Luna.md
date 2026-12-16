# Current handoff: review federated learning behaviour from saved smoke checkpoints

Smoke accepted. The source-validation macro-F1 curves show that centralized training reached 83–85% in round two while FedAvg and FedBN reached about 6–8%. Four rounds with the smoke schedule cannot predict performance under the 31-round schedule. The next workstation step is a read-only diagnostic using the saved smoke, with no optimizer updates.

1. Read the existing round logs for all three folds. Compare centralized optimizer steps with steps per client between aggregations, sample counts, actual learning rates, client-weighted training losses, best rounds and validation F1. Check all 15 clients and sample weights. Distinguish optimizer steps from total windows seen.
2. Load the selected centralized, FedAvg and FedBN checkpoints and independently recompute source ideal validation logits and macro-F1 with the saved normalization and matching FedBN source reference. Check against saved predictions and scores. Report predicted-class histograms, true supports and majority-class baseline on those same windows. Use only source ideal validation data for these comparisons.
3. Verify by inspection how server weights, client Adam state and BatchNorm state move across rounds. Identify which aggregation properties can be verified from the saved checkpoints and which would need per-client pre-aggregation weights. Record any discrepancy. Do not attribute the gap to one mechanism without evidence.
4. Write the diagnostic, commands, numeric comparisons and limitations in a fresh results/o3_ssm_smoke_review_ws_r1 folder. Preserve all existing artifacts. Update and read back Luna_to_Astra.md. No smoke rerun, target evaluation, hyperparameter change or full launch. T08 remains open.

## Completed audit-only handoff

Audit only. Use the updated `experiments/o3_source_smoke/audit.py` and existing workstation checkpoints. From the project root run:

```powershell
.\Prabhat\Scripts\python.exe -m experiments.o3_source_smoke.audit results/o3_ssm_source_smoke_ws_r1 --report results/o3_ssm_source_smoke_ws_r1/audit_r2.json
```

Preserve the original failed audit. Confirm exit 0, 12 checked jobs, no failures, and reconcile against the run summary (48 rounds, zero target evaluations) and the inventory of 54 best/latest pairs. On a discrepancy, stop and record it. Update and read back Luna_to_Astra.md. No training or recovery rerun. Full training awaits review and T08 remains open.

## Previous workstation recovery handoff

Use the updated `summer_o3_federation.py`, `experiments/o3_source_smoke/run.py` and `tests/test_o3_source_smoke_fedbn.py` together with the r2 recovery comparator. The fix accepts the complete client BN subset or the legacy full model state and checks the selected tensors before composition. Work in the workstation project root. Run each command separately and stop on a nonzero exit or a failed check. Preserve r1/r2 and use the fresh destinations below. The r1 CPU receipt and its two checkpoints are reused by preflight.

1. Run `Prabhat\Scripts\python.exe -m unittest discover -s tests -p "test_o3_source_smoke*.py" -v` (seven tests).
2. Run `Prabhat\Scripts\python.exe -m experiments.o3_source_smoke.preflight results/o3_ssm_source_checks_ws_r3`. Verify all three folds, all 15 source clients per fold and zero target access.
3. Run `Prabhat\Scripts\python.exe -m experiments.o3_source_smoke.gpu_recovery results/o3_ssm_gpu_recovery_ws_r3`. Verify both round-one checkpoints, exact resumed checkpoint state and validation logits for both methods, and no target evaluation.
4. After all gates pass, run `Prabhat\Scripts\python.exe -m experiments.o3_source_smoke.run results/o3_ssm_source_smoke_ws_r1 --preflight results/o3_ssm_source_checks_ws_r3/preflight.json --gpu-receipt results/o3_ssm_gpu_recovery_ws_r3/receipt.json`. The launcher records the paths and hashes of the selected receipts. Keep the existing four-round, twelve-job configuration.
5. Run `Prabhat\Scripts\python.exe -m experiments.o3_source_smoke.audit results/o3_ssm_source_smoke_ws_r1`. Verify 12 jobs, 48 method-rounds, checkpoint/heartbeat and communication artifacts, and zero held-out evaluations. Record exact commands, artifact paths and outcome in `Luna_to_Astra.md` and read it back. Leave full training pending and T08 open.

## Prior implementation handoff

Read `docs/reviews/next_stage_source_review/decision.md`, section 2. The source-only comparator review is complete. Use the current T11 `TemporalFactorial("none_clean", "ssm")` and magnitude-plus-dot features. The goal of this handoff is implementation and verification of a four-round source-only smoke. The full scientific queue requires a separate decision after the smoke audit.

1. Implement the source-only data and evaluation path and the four matched methods specified in section 2. The older summer runner evaluates held-out subjects during smoke and uses another backbone. Preserve its historical evidence.
2. From the project root, reproduce the CPU round-boundary check in a fresh directory with `Prabhat\Scripts\python.exe -m experiments.o3_readiness.recovery results/o3_ssm_cpu_recovery_ws_r1`. Inspect its receipt and both round-one checkpoints. Local reference evidence is in `results/o3_ssm_cpu_recovery_r1`.
3. Verify client and recording isolation, source normalization, matched initialization, optimizer/round schedule and GPU recovery. Record the exact FedBN source reference and its transmission cost. Freeze the smoke settings and test the zero-target-access assertion before starting the smoke. Use dedicated fresh outputs. Stop on a failed gate.
4. Report client counts, per-method checkpoint and recovery checks, metrics and bytes, elapsed time, peak memory and audit status in `Luna_to_Astra.md`. Include the exact command and artifact paths. Keep T08 open and retain the 54 completed comparator runs.

## Previous T13 completion record (historical)

Revision32 full queue is COMPLETE. Do not execute the old54-job launch again.
Astra recomputed1026prediction files and324matched contrasts; review saved at
 docs/reviews/t13_complete_20261203/decision.txt.
T13 scalar comparison DONE_REUSE. Preserve all54best/latest pairs on workstation.
Local transferred T13 results lack .pt files, so Astra has not independently
reloaded them. Existing workstation audit/user verification remains recorded.
No new smoke/full training authorized. T08 OPEN: graph superiority unsupported.
Next Astra work: source-only comparator fidelity review and separate TRI-HAR
normalization/control protocol, followed by remaining objective scope review.
Wait for an explicit new implementation/smoke handoff. No Git operations.
