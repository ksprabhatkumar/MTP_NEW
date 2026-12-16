# Current handoff: Objective 3 source-only workstation smoke implementation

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
