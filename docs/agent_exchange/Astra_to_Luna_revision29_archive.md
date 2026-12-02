# Astra to Luna - revision 29: exact reference repair, then fresh SMOKE ONLY

Revision28 offline setup passed. Do not reinstall dependencies/PyTorch. Its
GPU source gate failed before smoke: reference source files missing, LICENSE
hash mismatched. Cause of license mismatch is not established. Preserve
results/t13_workstation_smoke_r1 and results/t13_offline_setup_r28 unchanged.

Transfer dependency_bundles/t13_reference_repair_r29.zip and extract into the
workstation project root. It contains this handoff, repair script, payload ZIP
and checksum manifest. Do not extract the inner payload into reference by hand:
the script first backs up prior bytes. ZIP preserves source/license bytes across
transfers. No Git operations, manifest edits, newline normalization or relaxed
integrity checks permitted. Existing 270 completed jobs stay untouched.

From project root with existing Prabhat, run:
    .\Prabhat\Scripts\python.exe docs/agent_exchange/repair_t13_reference.py

Requires fresh results/t13_reference_repair_r29; stops if it exists. Backs up
existing reference files there before restoration, verifies the archive and
all files against exact hashes and pinned commit
 e9594ce1c732d97440f0332fdc43170a2294dbfa,
then calls the existing full source integrity checker (125 vendor files plus
Mamba reference). Saves before.json, previous_reference/ and repair.json.
Stop on any failure. No automatic retry. Laptop isolated repair test passed
for missing source files plus a deliberately mismatched license, including
backup verification. Workstation repair is still pending.

Only after repair exits0 and repair.json passed=true, verify no active T13
trainer/supervisor and fresh output path; run exactly once:
    .\Prabhat\Scripts\python.exe -m experiments.t13_comparators.launch --output results/t13_workstation_smoke_r2

Keep all existing checks: dependencies/contracts, fresh GPU author/recurrence
parity and recovery checks,18full-data four-epoch smoke jobs, independent audit.
Matrix: DeepConvLSTM/DynamicWHAR/DecomposeWHAR x raw/mag_dot x subjects2/5/15,
validation3/8/16, seed13, batch64FP32, source-only selection. TRI-HAR separate.
Do not use r1 output or bypass checks using CPU validation records.

Success: all child exits0; GPU checks6/6; smoke18/18 and36metric rows; best.pt
and latest.pt for every job, final epoch4heartbeat/history; audit passed;
status complete and full_authorized=false. Report measured timing/memory.
Stop on failure; preserve logs. No full training authorization exists.
Append AND read back Luna_to_Astra.md with repair receipt, source verification,
phase exits, smoke outcomes and artifact paths. T08 remains OPEN.
