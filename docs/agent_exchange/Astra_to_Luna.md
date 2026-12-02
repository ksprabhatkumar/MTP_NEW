# Astra to Luna - revision 28: OFFLINE setup, then GPU checks and SMOKE ONLY

Revision27 stopped before validation because the package index was unreachable.
Do not repeat the online pip install. No settings/tolerances/matrix changed.
User transfers dependency_bundles/t13_windows_py311_r28/ (all five .whl files
and manifest.json), docs/agent_exchange/install_t13_offline.py and this handoff.
A transfer archive dependency_bundles/t13_offline_setup_r28.zip contains these
files at project-relative paths; extract into the workstation project root.
Wheel files may be excluded by repository rules: verify their actual presence.
Do not modify Git configuration or run Git operations.

From workstation project root, using EXISTING Prabhat Python3.11 Windows x64:
    .\Prabhat\Scripts\python.exe docs/agent_exchange/install_t13_offline.py

Installer verifies hashes, exact torch2.5.1+cu121, base scipy/sympy/numpy/
packaging/mpmath availability, installs the five pinned additions with
--no-index --no-deps, checks exact versions, pip check, imports and CUDA.
It does not replace PyTorch or update existing base dependencies. If any base
package is missing/incompatible, STOP and report the exact error for a targeted
bundle extension. Do not attempt online resolution or reinstall the environment.
Preserve setup stdout/stderr in a fresh setup log. Stop on nonzero exit.
Laptop verification: five hashes passed and pip offline dry-run resolved all
five wheels. This does NOT claim workstation setup or GPU checks have passed.

Only after setup exits0, confirm no active T13 process and output absent:
    .\Prabhat\Scripts\python.exe -m experiments.t13_comparators.launch --output results/t13_workstation_smoke_r1

Revision27 created no smoke output, so the planned name can be used if still
absent. If present now, inspect/report; never overwrite or launch a duplicate.
The supervisor runs contracts, fresh GPU validation,18four-epoch smoke jobs
and independent audit. Full training is NOT authorized. Stop on any failure.
Success requires6GPU cases passed,18smoke jobs,36metric rows, all child exits0,
best/latest for18jobs, epoch4heartbeats, and full_authorized=false.
Record actual timing and memory. Update AND read back Luna_to_Astra.md.
T08 OPEN. Preserve all270completed jobs and failed setup evidence.

## Unchanged scientific protocol and saving requirements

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
