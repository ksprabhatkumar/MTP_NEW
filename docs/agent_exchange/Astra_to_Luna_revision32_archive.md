# Astra to Luna - revision32: receipt-encoding correction; approved T13 FULL54-job workstation queue

## Revision32 receipt correction

Revision31 stopped safely before launch. The reviewed local receipt uses LF;
the workstation hash matches its CRLF encoding exactly. JSON contents are
identical. New separate approval binds the exact CRLF digest:
409c91820323d97cc59932ca24fbcb240a704dfe042c05b42f2d35bfe0856b48
Old LF approval remains preserved. Do not rewrite either receipt or edit hashes.
Do not relax or normalize the runner's hash gate. The complete exact digest,
all fingerprints,54job IDs and independent audit remain mandatory.
If the complete workstation hash differs, STOP and return the full digest.
The previous repeat audit passed18jobs/36rows per user; full runner repeats it.
No trainer/output exists per latest report; confirm again before launch.
Use the original fresh results/t13_workstation_full_r31 output path: no earlier
full attempt started. Do not change training sources or reinstall dependencies.


Astra reviewed r3 saved smoke evidence:6GPU checks,18jobs,36metric rows, all
child exits0,18complete epoch4 histories/heartbeats; saved audit passed.
Local .pt smoke files were not transferred, so workstation checkpoint audit
MUST run again (also enforced by full runner). Current laptop vs recorded
source differences are only LF/CRLF. DO NOT copy training sources again or
change newline policy; retain workstation source bytes that passed r3.

Transfer only this handoff and docs/agent_exchange/t13_full_authorization_r32.json.
They are bundled in dependency_bundles/t13_full_launch_r32.zip. Extract at
project root. Approval binds exact r3 receipt bytes, source/data/environment
fingerprint and54full job IDs. Do not regenerate hashes or approval on failure.
No dependency reinstall, reference repair, or repeat smoke is required.

1. Confirm no active T13 trainer/supervisor. Ensure fresh output
   results/t13_workstation_full_r31 does not exist. Never duplicate a queue.
2. From workstation project root, use existing Prabhat:
   .\Prabhat\Scripts\python.exe -m experiments.t13_comparators.audit --stage smoke --output results/t13_workstation_smoke_r3/smoke
   Stop if nonzero. Preserve original checkpoints/results.
3. Launch exactly once after audit passes:
   .\Prabhat\Scripts\python.exe -m experiments.t13_comparators.run --stage full --checks results/t13_workstation_smoke_r3/checks/checks.json --smoke results/t13_workstation_smoke_r3/smoke --authorization docs/agent_exchange/t13_full_authorization_r32.json --output results/t13_workstation_full_r31
   Run in a persistent standalone shell/process if chat will close; capture
   stdout/stderr and PID outside the fresh output folder, e.g.
   results/t13_workstation_full_r31_console.log. Do NOT pre-create the full
   output folder. Confirm actual first checkpoint/heartbeat before RUNNING.
4. Stop on ANY failure, including hash/environment/receipt mismatch. Preserve
   logs and report exact failing check. Do not edit hashes, rerun complete jobs,
   relax tolerance, reinstall, or automatically retry. No other training.

Frozen54jobs:3models x2representations x3subjects x3seeds;31epochs,64batchFP32,
cleanCE, source-ideal checkpoint selection. TRI-HAR remains separate/pending.
Completed T11/T12 none_clean results reused as controls; never rerun them.
Full saves best/latest per job including optimizer/scheduler/RNG/config/
normalization/history, predictions/window IDs, heartbeat, fingerprints and
source snapshots. Reports source108metric rows plus target162rows and324paired
contrasts against saved controls; stress tests keep original seeds. Induced
was previously inspected and is not an untouched confirmatory test.

Success: receipt passed54jobs, independent source audit54jobs/108rows, target
audit54jobs/162rows/324contrasts,108best/latest checkpoint files, final epoch31
histories/heartbeats, all exits0 and status complete. Preserve all diagnostics.
Measured smoke cumulative epoch time801.112seconds (13m21s); saved smoke runner
elapsed831.641seconds (13m52s). Linear full epoch estimate5.17hours, plus target
stress evaluation/I/O/overhead. This is an estimate, not a deadline.

Update AND read back Luna_to_Astra.md at launch/failure/completion with PID,
command, artifact paths, passed checks, job counts, timing and memory.
T08 remains OPEN until scientific review. No new model settings authorized.
