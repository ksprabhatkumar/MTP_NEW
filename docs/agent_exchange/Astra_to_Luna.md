# Astra to Luna - revision 27: matched comparator GPU checks and SMOKE ONLY

Context: all270 T11/T12 completed checkpoint pairs verified; never repeat them.
T13 implementation is in experiments/t13_comparators. Read
 docs/experiments/t13_implementation_20261201.txt for adaptations/provenance and
 docs/experiments/t13_common_protocol_r1_matrix.json for the matched matrix.
T08 remains OPEN. This authorizes GPU validation and18smoke jobs only.
No full training is authorized. TRI-HAR is excluded pending its own invariant
normalization/precision protocol. Do not silently add it to the scalar queue.

Workstation setup (project root, existing Python3.11 Prabhat):
    .\Prabhat\Scripts\python.exe -m pip install -r experiments/t13_comparators/requirements.txt
    .\Prabhat\Scripts\python.exe -m pip check
Keep existing torch2.5.1+cu121; do not reinstall/change CUDA or relax tolerances.
Dataset remains at dataset/workstation_o1 with original manifest. Transfer
vendor source and manifest, including official reference and license notices.
No Git operations by Luna. User handles transfers.

Confirm no existing T13 trainer/supervisor and that output folder is absent.
Run exactly once from project root:
    .\Prabhat\Scripts\python.exe -m experiments.t13_comparators.launch --output results/t13_workstation_smoke_r1

Supervisor sequentially runs dependency/contract checks, fresh GPU author-path
and recurrence checks, fresh-process recovery, synthetic fit checks,18full-data
smoke jobs, and independent audit. Stop on ANY nonzero exit. No retry, setting
changes, or full launch. Existing outputs must never be deleted/overwritten.
If the specified folder exists, inspect and report its status before proceeding.

Smoke: DeepConvLSTM/DynamicWHAR/DecomposeWHAR x raw/mag_dot x subjects2,5,15,
validation3,8,16, seed13,4epochs, batch64FP32. Source-ideal-only training,
source-ideal validation checkpoint selection. No test/induced evaluation.
Each job saves best.pt/latest.pt with optimizer/scheduler/RNG/config/normalization
and history, prediction logits/metadata, heartbeat and epoch logs. Source/data/
environment fingerprints and source snapshots, timings and failure logs saved.

Success: status complete/full_authorized=false, checks.json passed6cases on GPU,
all child exits0, smoke receipt passed18jobs, audit18jobs/36metric rows, each
latest checkpoint/heartbeat epoch4, both checkpoints present for all18jobs.
Report actual timing and peak GPU memory by model/representation; no estimated
full ETA until calibration. Source changes require fresh checks.

Append and read back Luna_to_Astra.md: command, output path, hardware, checks,
all child exits, receipt/audit counts, checkpoint inventory, timing and failures.
Then return to Astra for separate full54-job authorization. No authorization
JSON has been issued; the full runner requires a fingerprint-bound approval.
