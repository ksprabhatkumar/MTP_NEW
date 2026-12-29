# Astra T13 scientific review - 3 December 2026

54jobs complete;1026prediction files and324contrasts independently recomputed.
Report: docs/reviews/t13_complete_20261203/decision.txt. Representation benefit
is strong; mag_dot SSM and DynamicWHAR induced F1 effectively tied. No broad
SSM/graph-superiority claim. T13 scalar matrix DONE_REUSE; T08 OPEN.
No new training authorized. Local T13checkpoints absent; workstation audit
and user checkpoint verification recorded, not independently reloaded here.

---

# Astra revision32 receipt diagnosis - 2 December 2026

Computed exact LF and CRLF hashes from reviewed r3 receipt. LF6af50da2...8b7455f
matches r31 approval; CRLF409c9182...f0856b48 matches reported workstation hash.
JSON equality verified. New t13_full_authorization_r32.json binds exact CRLF
hash; original approval/receipt/results untouched, no gate relaxed. Review:
docs/reviews/t13_receipt_hash_r32.json. No training launched here. Revision32
permits the same54jobs only after existing strict workstation gates pass.
T08 OPEN.

---

# Astra revision31 full decision - 2 December 2026

Reviewed transferred r3 smoke evidence and prepared fingerprint-bound54-job
full authorization. Repeat checkpoint audit on workstation required because
local smoke .pt files absent. Exact source/data/environment/receipt checks
remain enforced. No training launched here. T08 OPEN.
Review: docs/reviews/t13_smoke_r3_review.json.
Measured epoch801.112s vs smoke runner831.641s; full epoch estimate5.17h plus
evaluation/overhead. No scientific settings changed.

---

# Astra revision30 - cuDNN backward validation fixed - 2 December 2026

Validation-only fix keeps dropout disabled but zero-dropout RNN modules in
training mode for cuDNN backward reserve state. Applied both to gradient parity
and synthetic fitting. Added CUDA-capable regression test. A first local GPU
attempt passed5cases then failed1e-6 gradient parity; preserved in
results/t13_validation_r30_local_gpu. Validation/worker now use deterministic
cuDNN convolution algorithms; no scientific runner change or tolerance change.
Fresh RTX2050 validation passed6/6, exit0, matching final source hashes:
results/t13_validation_r30_local_gpu_deterministic/checks.json. Four contract
tests passed. No dataset training/smoke/full launched. Revision30 authorizes
fresh workstation checks and18smoke jobs at results/t13_workstation_smoke_r3.
Preserve prior r1/r2/repair evidence. T08 OPEN; full training not authorized.

---

# Astra revision29 - 2 December 2026

User reports revision28 offline dependencies passed; source gate failed before
smoke. Prepared exact pinned Mamba reference repair archive, preserving all
hash checks and backing up pre-existing bytes. Local archive/hash verification
and isolated missing-file/corrupt-license restoration test passed, including
full125vendor-file integrity checks. No scientific source edits or training.
Workstation repair pending; revision29 then authorizes fresh r2smoke only.
Do not repeat dependency installation; preserve r1 failure. T08 OPEN.

---

# Astra revision28 setup recovery - 2 December 2026

Prepared five official pinned Windows/Python3.11 wheels with SHA256 manifest
and offline installer; local hash checks and offline resolution dry-run passed.
No workstation install, GPU validation or smoke completion claimed. No training
launched. Read revision28: offline setup first, then unchanged18-job smoke only.
Original scientific source fingerprints remain unchanged by this setup fix.

---

# Astra implementation review - 2 December 2026

Matched comparator implementation verified: DeepConvLSTM (paper architecture
reimplementation), DynamicWHAR and DecomposeWHAR (pinned author adapters),
raw/mag_dot;18smoke and54full jobs. Full is NOT authorized. TRI-HAR remains a
separate pending normalization/precision track, not silently omitted.
Fresh CPU validation passed6/6 with source hashes matching current files:
results/t13_comparator_validation_20261202_r4/checks.json. Three contract tests
and pip check passed. GPU checks and full-data smoke have NOT run here.
Audit strengthened to verify evaluation-window identities across conditions,
normalization consistency and mandatory recovery state. Original results intact.
Revision27 handoff contains exact dependency and smoke commands. Stop on failure.
T08 OPEN. Checkpoint inventory270pairs complete. No scientific training or Git
operations performed; only bounded synthetic implementation checks executed.

---

# Checkpoint verification COMPLETE - 1 December 2026

All270 best/latest pairs are now present in this workspace and passed CPU
restoration checks: T11mag_dot90, T12raw90, T12magnitude90 (540 checkpoint files).
Model/teacher strict state loading, optimizer/scheduler loading, config and
best-epoch consistency, epoch31/history, finite model/normalization, matching
normalization, and CPU/Python/NumPy/stream RNG restoration passed. CUDA RNG
presence/type checked; no GPU resume or optimizer step was executed.
Inventory with SHA256 and sizes: docs/reviews/t12_complete_20261201/checkpoint_inventory_all270.json.
Reproducible verifier: docs/reviews/verify_completed_checkpoints.py.
This supersedes ALL older notes claiming missing checkpoint files. No training
or result changes. Checkpoint inventory prerequisite is complete; comparator
preparation remains next, with no full comparator training authorized. T08 OPEN.

---

# Checkpoint verification update - 1 December 2026

Magnitude checkpoints are NOW available locally: all90 best/latest pairs passed
CPU strict model/teacher restoration, optimizer/scheduler loading, config and
best-epoch consistency, epoch31/history checks, finite model/normalization
checks and CPU/stream RNG state loading. SHA256/size inventory:
docs/reviews/t12_complete_20261201/checkpoint_inventory.json.
No resumed optimizer step or CUDA RNG restoration was tested; no training ran.
Raw90 and mag_dot90 checkpoint pairs remain absent from this local copy, so
270-job checkpoint verification is NOT complete. Verify those on workstation.
The .queue.lock contains the normal sentinel0 and persists after release;
its existence is not evidence of active training. It was not modified.
This supersedes earlier statements that magnitude checkpoints were absent.

---


# Astra review - 1 December 2026

T12 raw90/magnitude90 complete; audits and recomputed metrics pass. T11mag_dot90
reused. Verified3420 new prediction files and540 cross-representation metadata
pairs. T08 OPEN; no graph promotion. Checkpoints absent from LOCAL copy;
workstation inventory still required. Review: docs/reviews/t12_complete_20261201/decision.txt.
Revision26 supersedes all earlier RUNNING/recovery instructions. No new training
launched; next stage is external comparator preparation, not full authorization.

---
# Astra review - revision25

Reviewed raw completion and magnitude native child exit0xC0000409. No magnitude
completed job or latest checkpoint reported. Native cause not identified.
Prepared standalone one-attempt magnitude full recovery, original scientific
code/gates unchanged, parent avoids CUDA initialization; first-epoch trace
and fault output enabled. Raw90jobs and failed outputs preserved. Syntax/import
and folder-reservation checks passed; no GPU/training run locally. T08 OPEN.

---

# Astra startup repair - revision24

Confirmed r22supervisor failed on self-created output directory before any
training command. Added r24supervisor with one-time reservation/claim, direct
sequential child supervision and unchanged scientific gates. All5CPUregression
tests passed. Old supervisor/results preserved; training source untouched.
Revision24 authorizes check-only then fresh full launch, raw r2followed by
magnitude r3. No training launched by Astra. T08 OPEN.

---

# Astra review - revision22

Verified revision21diagnostic exit0 and worker output; original output absent,
no native cause identified. Authorized ONE fresh magnitude preflight/smoke
at r3with fault logging, original checks and no source/tolerance changes.
Raw r2smoke preserved, no retraining. Recovery wrapper syntax checked only;
no GPU/training run here. Full awaits successful smoke review; T08 OPEN.

---

# Astra native-failure review - revision21

Inspected r2 magnitude error.txt/console.log and raw audit. The fresh-process
recovery worker failed after15passing cases with0xC0000409; saved logs do not
locate its internal failure stage. The failed-case checkpoint is absent from
the transferred copy. Added standalone stage/fault diagnostics outside training
source folders. Raw smoke preserved. Syntax validated; no GPU replay or training.
Revision21 assigns ONE bounded workstation diagnostic, no smoke/full retry.
Root cause and repair remain unverified; T08 OPEN. Historical return bytes
below were preserved, including their pre-existing mixed text encoding.

---

# Astra readiness repair â€” revision20, 27 November 2026

Read transferred r1readiness/supervisor evidence and revision19 execution entry.
PowerShell CIM inventory exited1 after CUDA/packages/data checks; its original
stderr is absent, so the underlying Windows error is unknown. Replaced CIM
with native Win32 RAM/Python CPU detection, retaining fail-closed resource and
GPU checks. Added recorded command exit/stdout/stderr/timeouts. All8CPUtests
passed, including actual native resource retrieval and forced failure cases.
No GPUreadiness/training launched. Preserve failed r1; revision20 assigns fresh
r2smoke only, reusing prior90pair T11checkpoint inventory. T08 OPEN.

---

# Astra preparation â€” revision19, 27 November 2026

Prepared isolated T12representation runner:180newraw/magnitude jobs,90T11mag_dot
jobs reused;40full-data smoke jobs first. CPU tests4/4passed, no GPUpreflight,
smoke or training launched. Preserve workstation90checkpoint pairs; inventory
script provided. FinalGPUexecution remains unverified until Luna runs gates.
Paper/venue work deferred at user request. O3/GAE/augmentation/SOTA requirements
remain tracked, not declared complete. T08 OPEN. Actual execution report follows
when Luna runs revision19; do not interpret this preparation as training.

---

# Astra completed-results review â€” 22 November 2026

T11 full is COMPLETE based on saved supervisor/receipt/audits and90job histories.
Independently recomputed1710prediction artifacts; all metrics agree.2790epochs;
44.955h epoch sum,45.278h receipt elapsed.270target rows/243contrasts and180source
rows/162contrasts. Local copy lacks .pt checkpoints: preserve/verify originals
on workstation. Current graph gains do not establish superiority beyond local
control. T08 stays OPEN; no new training launched or authorized. Detailed review:
docs/reviews/t11_complete_20261122/review.txt. Historical RUNNING entries below
are superseded, not deleted.

---

# Astra smoke review â€” revision 18

Accepted transferred r2 smoke metrics/gates:20jobs,40 independently recomputed
prediction metrics,36contrasts, matching saved fingerprints, zero child exits,
3584.114481epoch seconds. No full launch performed by Astra. Copied checkpoint
binaries were absent; transferred snapshot line endings differed, with all
recorded hashes recoverable and no normalized-content differences. Revision18
requires a read-only check against ORIGINAL workstation snapshots/checkpoints
and live fingerprint before launching90jobs. No gate relaxation or result edits.
Full conditionally authorized by the reviewed handoff; T08 remains OPEN.

---

# Astra repair note â€” revision 17

Reviewed the transferred r1 logs: readiness/reference passed, preflight 20 cases
passed in 163.2487 seconds, supervisor failed on nonzero preflight child; no
smoke receipt. No error.txt/status.json was present in the transferred preflight
folder. CPU reproduction of the un-restored Tee/closed-file lifetime produced
exit 120 and the same unraisablehook symptom. The original supervisor did not
record its child exit code, so 120 is the reproduced value, not a recorded r1 value.
Fixed stream restoration in preflight and training; supervisor records future
exit codes. Two CPU regressions passed (success exit 0; intentional exception
exit 1 with readable traceback). No GPU checks/training launched by Astra.
Revision 17 assigns fresh r2 preflight and smoke only. Old results untouched.
Full unauthorized; T08 OPEN. Luna must append actual workstation execution.

---

# Astra preparation note â€” workstation revision 16 â€” 18 November 2026

This is a preparation note, NOT a Luna execution result. The portable T11
workstation package and root context_for_Luna.txt are ready for setup/preflight/
smoke. No new training has run. Full remains blocked until the user returns
passing smoke for Astra review; T08 remains OPEN. Luna: append your actual
workstation execution report and read the file back. Preserve historical entries.

---

# Astra review of completed T10 â€” 17 November 2026

This entry is written by Astra after reading saved evidence, not a new Luna execution. Both full queue receipts/audits pass:10+30=40scientific pilot jobs;18+54=72paired contrasts. T10 source pilot COMPLETE. Earlier RUNNING entries below are historical.

Combined self F1: SSM robust no graph94.53235%, local94.54655%, graph94.57230%. Graph mean advantage is+0.03994pp vs no graph and+0.02574pp vs local, with inconsistent subject signs. No graph promotion; T08 OPEN. SSM robust no graph is the representation/robustness reference; old backbone remains efficiency control. Review and exact paired evidence: docs/reviews/t10_complete_20261117/.

Revision15 freezes a90-job,31-epoch main core study but currently assigns implementation plus20full-data smoke jobs ONLY. No new training was launched by this review. Final full launch requires successful new gates and separate instruction. Pilot reuse is for evidence/diagnostics, not substituting16-epoch checkpoints into31-epoch schedules. No saved results modified.

---
Historical return entries follow.

# Revision 14 executed â€” smoke PASSED; full RUNNING â€” 17 November 2026

- Smoke completed all 10 jobs / 40 full-data epochs. Receipt passed, independent audit passed, 20 metric rows and 18 paired contrasts. Actual order and robust-corruption hashes checked. Source/data/preflight and T09 reference fingerprints passed unchanged. No induced/test evaluation.
- Saved smoke: results/t10_laptop_remaining_20261117_r1/smoke/. Cumulative saved epoch time 1701.15s (0.47h), including validation. Last invocation receipt 275.69s is continuation time, not whole smoke duration.
- Thirty-job laptop_remaining FULL queue launched after all gates. Saved command/PIDs: results/t10_laptop_remaining_20261117_r1/full_launch_receipt.json; verified heartbeat: launch_verification.json. Supervisor PID21536; venv launcher PID9532; actual trainer PID10756 from heartbeat. First job old__none_clean__subject_2__seed_29 has reached epoch 5/16. Full queue is RUNNING, not complete.
- Durable standalone supervisor experiments/t10_temporal/supervise_r14.py continues after chat closure, stops on failed child/gate, and preserves status/logs. No changes to scientific training sources were needed in this turn. Ten previously completed scientific jobs excluded; original matrix and all results retained. No Git operations.
- Earlier smoke status counts of 2/10 were incorrect: saved progress already showed7/10 then8/10. Process enumeration inside the restricted view was insufficient to prove a trainer absent. A prior duplicate attempt was blocked by the queue lock and its traceback remains in console.log. This turn checked system processes with approval, then acquired the smoke lock before safely continuing the saved attempt. Never remove/bypass the lock or launch another full queue while this one runs.
- Next: monitor full/status.json, full/progress.json, job heartbeats and supervisor_status.json. If stopped, inspect preserved error; do not silently retry or relax checks. On completion require 30 jobs,60 metric rows,54 contrasts and passing full audit. T08 remains OPEN pending scientific review.

---
Historical entries below are preserved and superseded by this status.

# Luna to Astra â€” report review and execution hold / 16 November 2026

This status amendment was written by Astra during the results review; it does not represent a new Luna run. The previous Luna return is preserved in archive/Luna_to_Astra_before_result_2_20261116.md.

- User decision: all previously planned workstation/Colab work moves to the RTX 2050 laptop. Scientific scope is unchanged. User requested results_2-style reporting first, then wait. **HOLD_AFTER_RESULT_2: no new smoke, audit or training launched.**
- Created ../../../result_2/explain.md, eleven new figure subjects, eleven unchanged archived plots in PNG/PDF, compact evidence/provenance, and one_week_plan.md. Folder name is result_2 as requested.
- Saved T10 evidence remains results/t10_temporal_r1_laptop_fix2/full/: ten jobs, twenty metric rows, eighteen paired contrasts, artifact audit passed. Thirty original cloud-allocation jobs remain pending. Planning allocation lists all forty IDs without changing the original matrix.
- Timing correction: saved per-epoch train.seconds sums to 12072.64 seconds (3.35 hours), including validation. Prior 6259.36 seconds/1.74 hours is the receipt invocation timer, not the cumulative workload. Remaining thirty project to about 10.06 base hours /12.58 with 25% contingency, plus separate engineering work and fold/runtime uncertainty.
- Static review identified missing promised T10 preflight coverage: disk/next-training-step recovery, shared initialization between temporal families, and corruption-stream matching evidence. These require a reviewed patch/checkpoint audit before extending the queue; they do not justify discarding saved metrics or blindly retraining ten jobs.
- T08 OPEN. T09 local checks passed. T10 scientific matrix incomplete. Final O1/O2 and O3 remain pending; one-week completion cannot be guaranteed before final matrix and representative O3 timing are known.
- Next action waits for the user. Astra prepares corrected migration/gates; Luna executes only the ensuing approved handoff. No results deleted or overwritten, no Git actions.

## 17 November 2026 â€” requested next validation tests completed

User resumed tests. Enhanced experiments/t10_temporal/checks.py and ran it on RTX 2050 in fresh results/t10_validation_20261117_r1. All ten arm/temporal cases passed. Disk checkpoint roundtrip plus next stochastic optimizer/teacher/scheduler step passed at unchanged atol=1e-6, rtol=0. Shared non-temporal initialization matched exactly across temporal families. Dedicated matched-corruption probe hashes agreed across ten cases. Existing masking, donor/local isolation, finite gradients, SSM gradients and evaluation replay gates passed. Source snapshot, disk recovery checkpoints, per-case diagnostics, preflight.json, console and exit code are preserved.

Scope: real-data eight-example validation probes, not full-data smoke or scientific training. Corruption probe does not retrospectively verify historical full-run corruption sequences. Recovery loaded disk state into the current process, not a fresh interpreter. No existing results were overwritten. Remaining thirty-job laptop migration and full-data smoke still need completion before full training; T08 remains OPEN.

## Revision 14 migration and smoke launch â€” 17 November 2026

Remaining 30 jobs migrated via execution owner laptop_remaining; original matrix and completed ten scientific jobs preserved. Migration manifest and expanded preflight are in results/t10_laptop_remaining_20261117_r1. Preflight passed ten combinations. Full-data four-epoch smoke is RUNNING in the smoke subfolder; current saved completion count: 2/10. Read live progress/status rather than treating this snapshot as final. No full training launched. The current process must be monitored, not duplicated. Revision14 authorizes the specified 30-job full queue only after smoke receipt and independent audit pass with exact source/data fingerprints. T08 OPEN.

Actual corruption inputs now hashed per epoch and independently matched across robust arms/backbones. Scientific training settings and numerical tolerances unchanged. Existing results preserved. Sources snapshotted by the smoke runner. No Git operations. If smoke fails, preserve it and stop.


## Smoke monitor update â€” 17 Nov

Resumed same smoke output from saved checkpoint after confirming no trainer was live. It is still running; current status: {
  "state": "running",
  "stage": "smoke",
  "owner": "laptop_remaining"
}
. Two of ten jobs have completed; third is SSM physical_robust in progress. No smoke receipt/audit exists yet. No full queue launched. Continue monitoring this process; do not duplicate. T08 OPEN.

## 2026-11-18 workstation revision 16 execution

Command: `.\Prabhat\Scripts\python.exe -m experiments.t11_core_confirmation.launch --stage smoke --output-base results/t11_workstation_r1 --detach`. Output: `results/t11_workstation_r1`. One attempt, preserved. Supervisor failed because the checks child exited nonzero after writing its results. Launcher log ends with `Exception ignored in: Exception ignored in sys.unraisablehook` and does not reveal the underlying exit cause. No smoke jobs started, so receipt, audit, metrics and smoke timing are absent. Full training was not authorized or launched.

Readiness passed. All 93 manifest data files matched SHA-256. Source and data hashes and environment are recorded in readiness.json and preflight.json. Offline SSM reference passed, output maximum difference 0 and largest reported parameter gradient difference 7.450580596923828e-09; reference files and provenance are preserved in preflight/reference_check and reference_cache. Preflight.json reports passed=true, 20 cases, 163.25 seconds, and all 20 case PASS lines were logged, but the checks process exited nonzero, so the supervisor marked the attempt failed. Preserve partial_checks.json and recovery checkpoints for diagnosis.

Windows, Python 3.11.9 64-bit, torch 2.5.1+cu121, pip check passed, NVIDIA RTX A2000 12GB, 12877955072 bytes VRAM, driver 596.71, RAM 68387848192 bytes, 24 logical processors, free disk 575514652672 bytes at readiness. Launch 21:39:50 and failure 21:42:53 local time, approximately 183 seconds. Package installation encountered repeated DNS warnings on an extra index but both install commands succeeded. Process inspection after failure showed no Python processes. No retry was launched.

## 2026-11-18 revision 17 workstation smoke complete

Passed logging regression: `Prabhat` Python ran `python -m unittest experiments.t11_core_confirmation.test_logging -v`; 2/2 passed. `pip check` passed. No active trainers were found before launch.

Fresh attempt command: `.\Prabhat\Scripts\python.exe -m experiments.t11_core_confirmation.launch --stage smoke --output-base results/t11_workstation_r2 --detach`. Evidence is under `results/t11_workstation_r2`. Readiness passed on NVIDIA RTX A2000 12GB with Python 3.11.9 and torch 2.5.1+cu121. Fresh preflight passed 20/20 in 173.39 seconds. Source/data/environment fingerprints and reference checks are recorded under readiness.json and preflight.

Smoke passed: receipt `passed=true`, `jobs_passed=20`; independent audit `passed=true`, `audited_jobs=20`, `paired_contrasts=36`; metrics.csv has 40 rows. All four epochs completed for all 20 jobs. Smoke runner return code 0 is recorded in child_exits.jsonl. Timing reports 3,584.11 cumulative epoch seconds. The supervisor state is complete and `full_authorized=false`. No full training or induced evaluation launched. Revision 16 attempt r1 was preserved unchanged. Smoke completion and audit artifacts were written at approximately 23:18:39 local time.

## Revision 18 full queue launched â€” 2026-11-18

The specified read-only gate passed on the original workstation artifacts: `Prabhat` Python ran `docs/agent_exchange/t11_full_prelaunch.py` and returned 0 with PASS. It verified matching original fingerprints and source snapshots, all 20 smoke checkpoint pairs, normalization, and prediction artifacts. Before launch, no active trainer was found and `results/t11_workstation_r2/full` did not exist.

Launched once with `.\Prabhat\Scripts\python.exe -m experiments.t11_core_confirmation.launch --stage full --output-base results/t11_workstation_r2 --confirm-full SMOKE_REVIEWED_BY_USER --detach`. Full supervisor PID 44192 and run child PID 11764 are recorded in `full_supervisor.json`; the active first-job PID is 13036. Supervisor and full status report running. First job `old__none_clean__subject_2__seed_13` has heartbeat epoch 17 at 2026-11-18 23:41:58 +05:30. `latest.pt` and `best.pt` both exist and were updated at that time. Loaded latest checkpoint reports epoch 7/history length 7 at the earlier 23:40 checkpoint and contains model, teacher, optimizer, scheduler, streams, CPU/CUDA RNG, mean/std and raw_scale. The epoch 17 heartbeat and checkpoint file modification times confirm continued advancement. Full queue is running; no final result claimed. Do not close down the workstation or suspend it. The chat can be closed after this startup/checkpoint verification because the detached supervisor continues, provided the workstation stays powered and awake. T08 remains open.

## Revision 19 T12 workstation smoke â€” 2026-11-27

Four CPU tests passed: `experiments.t12_representation.test_contract` and `test_logging` (4/4). `pip check` passed. No Python trainer was active before launch; RTX A2000 12GB present and Windows sleep timeout was zero. T11 was not rerun.

The read-only inventory command `.\Prabhat\Scripts\python.exe docs/agent_exchange/t11_checkpoint_inventory.py --output results/t12_representation_workstation_r1/t11_checkpoint_inventory.json` passed and recorded 90 T11 best/latest checkpoint pairs and three normalization files. Original T11 results/checkpoints remain untouched.

Launched sequential queue once with `.\Prabhat\Scripts\python.exe -m experiments.t12_representation.queue --stage smoke --output-root results/t12_representation_workstation_r1 --detach`. It stopped at raw readiness with exit code 1. The preserved traceback identifies the failing subprocess as `powershell -NoProfile -Command Get-CimInstance Win32_ComputerSystem | Select-Object TotalPhysicalMemory,NumberOfLogicalProcessors | ConvertTo-Json`, which returned nonzero. Raw `readiness.json`, `child_exits.jsonl`, `smoke_supervisor.json`, outer `smoke_batch_status.json` and launcher log are preserved under `results/t12_representation_workstation_r1`. No raw preflight or smoke jobs ran; magnitude was not started by the sequential queue. No T12 smoke passed, no smoke receipts/audits exist, no retry was launched, and no full training was launched. Stop pending Astra review of this readiness failure. T08 remains open.

## Revision 20 T12 workstation smoke — 2026-11-27

The eight requested CPU tests passed and `pip check` passed. Revalidated the preserved T11 inventory: it reports 90 best/latest checkpoint pairs and three normalization files; every inventoried file exists and its current SHA-256 matches. T11 checkpoints and prior T12 r1 results were preserved unchanged.

Launched one fresh sequential smoke queue in `results/t12_representation_workstation_r2`. Raw representation completed all 20 smoke jobs. Its receipt and audit passed (`20/20` jobs, 40 metric rows, 36 paired contrasts); per-job epoch logs, heartbeats and result artifacts are preserved. No test split was evaluated.

Magnitude readiness passed, then its 20-case preflight stopped after 15 passing cases. The worker for `magnitude__ssm__none_clean__subject_15__seed_13` exited with Windows native status `3221226505` (`0xC0000409`); the supervisor and sequential queue failed closed. Magnitude smoke did not start. The failed queue is preserved in `results/t12_representation_workstation_r2`; no retry or setting change was made. No full training was launched. T08 remains OPEN.

## Revision 21 targeted T12 native diagnostic — 2026-11-27

Ran the single authorized isolated diagnostic against the original failed magnitude checkpoint in `results/t12_native_diagnostics_r21`. The checkpoint hash was `4cfdc20c3eb07b09ec149927a6e000350a0f2a599cf9d08b0979b02ba11677b4`. Raw smoke receipt and source/data fingerprints passed the diagnostic's unchanged checks. It copied the checkpoint, traced the original recovery worker and optimizer continuation, and exited 0 (`0x00000000`); `worker.log` shows `objects`, `step`, and `worker_returned`. The diagnostic output checkpoint exists. The original `.actual.pt` did not exist, so no output comparison was available.

Windows event query returned 0 and the available 12 recent Application events are preserved in `windows_application_events.txt`. No Python faulting-application/module record matching this replay was present; returned WER entries include LiveKernelEvent records but do not identify this worker's earlier `0xC0000409` failure. Evidence does not establish a repair or root cause. No smoke retry or full training was launched. Existing raw/r1/T11 artifacts remain preserved. T08 remains OPEN.

## Revision 22 T12 magnitude recovery and combined smoke — 2026-11-28

Launched the single magnitude-only recovery in fresh `results/t12_representation_workstation_r3` after confirming no Python queue/trainer was active. The wrapper verified the passing raw r2 receipt/audit, unchanged source and data fingerprints, and successful revision 21 diagnostic. Raw r2 was not rerun; its receipt SHA-256 remains `36665D8E36BD0D96E045A93542793FDB3E77A033FC92B79D7B81AD89A23EF153`.

Magnitude readiness passed. Fresh preflight passed all 20/20 cases, including the original parent-reference equivalence checks. Magnitude smoke then completed 20/20 jobs. The receipt and independent audit passed; `metrics.csv` has 40 rows and the audit reports 36 paired contrasts. No test split was evaluated. Smoke runner child exit was 0. Checkpoint verification found `best.pt` and `latest.pt` for all 20 jobs, each heartbeat at epoch 4 and each epoch log containing all four epochs. No failures or retries occurred.

The wrapper wrote passing `smoke_pair.json` linking raw r2 and magnitude r3: 40 combined smoke jobs, matching source/data/environment fingerprints, `full_authorized=false`. Magnitude cumulative epoch time was 3983.84 seconds. All r1/r2/T11 artifacts remain preserved. No full training was launched; this evidence is returned for the separate full-launch review. T08 remains OPEN.

## Revision 23 full-launch gate verification and stopped startup — 2026-11-28

Read the revision 22 handoff, T12 completion specification, matrix and saved `smoke_pair.json`. A read-only gate check passed: raw r2 and magnitude r3 smoke receipts/audits and 20-case preflights match current source/data/environment fingerprints; smoke pair passes with 40 jobs; full matrix is 180 new jobs plus 90 reused T11 mag+dot jobs; raw and magnitude full folders were absent. No Python process was active before the attempt. Receipt SHA-256 values: raw `36665d8e36bd0d96e045a93542793fdb3e77a033fc92b79d7b81ad89a23ef153`; magnitude `0959a20595e010b98f34e10acc96355809c297df662031f7388819849a72ad4a`.

Attempted the detached durable supervisor command `Prabhat\Scripts\python.exe docs/agent_exchange/t12_full_sequential_r22.py --output-root results/t12_full_workstation_r22 --detach`. Launcher PID 27028 started supervisor PID 47836. The supervisor failed before issuing either requested training command because its output-root freshness assertion rejected the directory that its own detached launcher had just created. Status is preserved as `results/t12_full_workstation_r22/status.json`; launcher log is `sequence_supervisor.log`. `full_started=false`, `magnitude_started=false`, no child training commands or child exit codes exist, and no raw/magnitude full output or full supervisor files were created. Process inspection after failure found no active Python process. Per the stop-on-failure instruction, no retry or script correction was attempted. T08 remains OPEN.

## Revision 24 authorized T12 full startup — 2026-11-28

Five supervisor regressions passed (`Ran 5 tests ... OK`). The read-only gate command passed with `new_full_jobs=180`, `reused_t11_mag_dot_jobs=90`, no existing full destinations, and unchanged smoke receipt hashes: raw `36665d8e36bd0d96e045a93542793fdb3e77a033fc92b79d7b81ad89a23ef153`; magnitude `0959a20595e010b98f34e10acc96355809c297df662031f7388819849a72ad4a`. Both preflight/receipts/audits still match current source/data/environment fingerprints. No smoke or T11 training was rerun.

Launched once from project root: `Prabhat\Scripts\python.exe docs/agent_exchange/t12_full_sequential_r24.py --output-root results/t12_full_workstation_r24 --detach`. Durable supervisor launcher PID 49352; sequential worker PID 6356. Current outer status: `running`, `verified_gates=true`, `full_started=true`, `magnitude_started=false`; magnitude is held until raw receipt, source audit, target audit, checkpoint checks and supervisor exit all pass. Raw output is `results/t12_representation_workstation_r2/raw/full`; magnitude destination remains `results/t12_representation_workstation_r3/magnitude/full`. Outer status/logs are `results/t12_full_workstation_r24/status.json` and `sequence_supervisor.log`.

Raw command recorded by the supervisor: `Prabhat\Scripts\python.exe -m experiments.t12_representation.launch --representation raw --stage full --output-base results/t12_representation_workstation_r2/raw --confirm-full SMOKE_REVIEWED_BY_USER`. Active PID chain recorded at inspection: sequence worker 6356, direct launch child 39560, T12 launch supervisor 31544, its runner child 19920; training heartbeat PID 29428. The first job `raw__old__none_clean__subject_2__seed_13` is RUNNING at epoch 14/31. Heartbeat and `latest.pt` advanced from epoch 6 to 14; epoch log has 14 entries. Loaded `latest.pt` contains model, EMA teacher, optimizer, scheduler, CPU/CUDA RNG, independent streams, mean/std normalization, raw scale, config and full history. `best.pt` is epoch 12, matching the maximum source-ideal validation macro-F1 in the saved history; its config matches latest. Both checkpoint files are present and advancing as expected. No child exit code or full receipt exists yet; training is not complete.

T08 remains OPEN. Workstation must stay powered and awake for the detached sequential supervisor to finish raw and then magnitude. Stop on any child, audit or checkpoint failure; no automatic retries or settings changes.

Revision 24 progress refresh (2026-11-28 00:33 +05:30): sequence status remains `running`; raw is still the only full stage started and no magnitude process has been launched. The first raw job advanced to heartbeat/latest epoch 18 with 18 history entries and all required checkpoint state keys. `best.pt` remains epoch 12 and matches the highest source-ideal macro-F1 in its saved history. Both sequential supervisor PID 6356 and trainer heartbeat PID 29428 remain active. No failure or exit code is recorded.

## Revision 24 completion/fail-stop update — 2026-11-29

Raw full completed all 90 jobs successfully. Its full source audit and 270-row target evaluation audit passed, with 162 source contrasts and 243 target contrasts; the sequential supervisor recorded raw child exit 0. Magnitude full was then launched as required but failed in its training child with native exit `3221226505` (`0xC0000409`). Magnitude supervisor PID 44720 reports `failed`; run child PID 51036 exited with that code. No magnitude result, heartbeat, checkpoint, receipt or audit was produced, and no magnitude job completed. The outer supervisor status is `failed`, with `raw_full` complete and `magnitude_full` failed; no Python trainers remain active. Do not retry automatically. Preserve the full evidence and stop pending review. T08 remains OPEN.

Magnitude output is preserved at `results/t12_representation_workstation_r3/magnitude/full`; failure status/logs are in `full_supervisor.json`, `child_exits.jsonl` and the outer `results/t12_full_workstation_r24/status.json` / `magnitude_launch.log`. Raw full results remain preserved at `results/t12_representation_workstation_r2/raw/full`.

## Revision 25 magnitude-only full recovery — RUNNING — 2026-11-29

Verified raw r2 full receipt (90/90), source audit (90 jobs/162 contrasts) and target audit (90 jobs/270 rows/243 contrasts) passed. Original magnitude r3 preflight (20/20) and smoke (20/20) fingerprints match current magnitude source/data/environment. The prior failed magnitude full output contains no latest checkpoints or completed results. No Python trainer/supervisor was active before launch. Raw and smoke were not rerun; the prior r24 failure and all earlier results remain preserved.

Launched once with `Prabhat\Scripts\python.exe docs/agent_exchange/t12_magnitude_full_r25.py --output-root results/t12_magnitude_full_r25 --detach`. Detached launcher PID 21436; recovery supervisor PID 5820; instrumented worker PID 20812; original T12 training runner/heartbeat PID 24280. Current `status.json` is `running`, `raw_rerun=false`. Output path: `results/t12_magnitude_full_r25/full`; supervisor evidence is under `results/t12_magnitude_full_r25`.

The first job `magnitude__old__none_clean__subject_2__seed_13` advanced to epoch 9/31. `latest.pt`, `heartbeat.json`, and nine epoch-history entries agree. Loaded `latest.pt` contains model, teacher, optimizer, scheduler, CPU/CUDA RNG, independent streams, mean/std, raw scale, config and history. `best.pt` is epoch 6, matching the maximum source-ideal macro-F1 in that history; config matches latest. `first_epoch_stages.jsonl` records import, configuration, fold build, model setup, loss/backward, validation, and first checkpoint/heartbeat. No failure or child exit is recorded; the 90-job magnitude run is in progress, not complete. T08 remains OPEN. Keep the workstation powered and awake; stop on any failure and do not retry automatically.

## Revision 27 T13 comparator GPU checks and smoke - STOPPED AT DEPENDENCY SETUP - 2026-12-02

Read revision 27, the T13 implementation/provenance document and common protocol matrix. Confirmed experiments/t13_comparators/requirements.txt, the vendor manifest and dataset/workstation_o1 exist; results/t13_workstation_smoke_r1 was absent. Get-CimInstance Win32_Process returned access denied, so process inspection used Get-Process; it found no Python processes. No T13 trainer or supervisor was active.

Ran the specified setup command once: .\Prabhat\Scripts\python.exe -m pip install -r experiments/t13_comparators/requirements.txt. It failed because package-index network access was denied (WinError 10013 / DNS resolution failure); pip ended with: Could not find a version that satisfies the requirement einops==0.8.1. Per stop-on-any-failure, pip check, GPU validation, smoke checks/jobs and audit were not run. No T13 smoke output folder or training was created; no experiment was repeated and no settings were changed. Existing results/checkpoints were left in place. GPU memory and smoke timing are unavailable. T08 remains OPEN; full training was not authorized or launched.
## Revision 28 T13 offline setup and GPU validation - STOPPED AT SOURCE INTEGRITY CHECK - 2026-12-02

Read revision 28 and used only the transferred offline bundle. The existing Prabhat Python 3.11 installer verified all five wheel SHA-256 hashes, existing base dependencies (scipy 1.14.1, sympy 1.13.1, numpy 1.26.4, packaging 26.3, mpmath 1.3.0), and existing torch 2.5.1+cu121. It installed only the five pinned additions with --no-index --no-deps; pip check passed, imports passed, CUDA was available, and setup reported NVIDIA RTX A2000 12GB. Setup command exit 0; complete stdout/stderr is preserved in results/t13_offline_setup_r28/setup.log. No package indexes were accessed by this setup and PyTorch was not reinstalled.

Confirmed no Python process was active and results/t13_workstation_smoke_r1 was absent before launch. Ran once: .\Prabhat\Scripts\python.exe -m experiments.t13_comparators.launch --output results/t13_workstation_smoke_r1. Dependency phase passed (exit 0, 1.15 s) and contract phase passed (exit 0, 9.76 s). GPU checks phase exited 1 after 5.14 s. `results/t13_workstation_smoke_r1/checks.log` shows source verification failed in experiments/t13_comparators/author.py before any GPU cases: expected archived reference files `mamba_simple.py` and `selective_scan_interface.py` are absent from `experiments/t11_core_confirmation/reference`; the reference `LICENSE` SHA-256 also differs from its recorded hash. Full child exits are in child_exits.json; supervisor status is failed, full_authorized=false.

Stopped on this failure. No smoke jobs started (0 job directories), no receipt/audit/checkpoint inventory exists, and full training was not launched. Logs, partial checks and failure status are preserved in results/t13_workstation_smoke_r1. Post-failure GPU query reported NVIDIA RTX A2000 12GB, 1248 MiB used and 10863 MiB free; this is a point-in-time snapshot, not validation-peak memory. Smoke timing and per-model/representation peak memory are unavailable. T08 remains OPEN; preserve revision 27 setup-failure evidence and all prior checkpoints/results.
## Revision 29 T13 reference repair and r2 GPU validation - STOPPED BEFORE SMOKE - 2026-12-02

Used the supplied `dependency_bundles/t13_reference_repair_r29.zip`; did not reinstall dependencies or PyTorch. The outer archive handoff matched revision 29 and the bundled repair script matched the existing script after CRLF line-ending comparison. Existing `results/t13_workstation_smoke_r1` and `results/t13_offline_setup_r28` were left untouched. The repair script verified the payload archive and all pinned file hashes/commit `e9594ce1c732d97440f0332fdc43170a2294dbfa`, preserved prior reference bytes in `results/t13_reference_repair_r29/previous_reference`, and ran full source integrity successfully (125 vendor files plus Mamba reference). Repair exit 0; `repair.json` reports passed=true. Command output is preserved in `results/t13_reference_repair_r29_console.log`.

Confirmed no Python processes were active and `results/t13_workstation_smoke_r2` was absent. Ran once: ` .\Prabhat\Scripts\python.exe -m experiments.t13_comparators.launch --output results/t13_workstation_smoke_r2`. Dependencies passed (exit 0, 1.16 s); all three contracts passed (exit 0, 4.67 s). CUDA checks failed (exit 1, 7.71 s) in `experiments/t13_comparators/check.py` line 61 during backward parity: `RuntimeError: cudnn RNN backward can only be called in training mode`. `checks.json` reports passed=false, zero completed cases, and full_authorized=false; Mamba recurrence max error recorded before failure was 6.0070306062698364e-08. Child exits and traceback are preserved in `results/t13_workstation_smoke_r2/child_exits.json`, `checks.log`, and `checks/checks.json`.

Stopped without retry. No smoke jobs started (0 job directories), no receipt/audit/checkpoints exist, and no full training was launched. Post-failure GPU snapshot: NVIDIA RTX A2000 12GB, 1399 MiB used and 10712 MiB free; this is not peak validation or smoke memory. Smoke timing and per-model/representation memory are unavailable. r1, offline setup evidence, repair backups, prior checkpoints/results remain preserved. T08 remains OPEN.
## Revision 30 T13 workstation GPU validation and smoke - COMPLETE - 2026-12-02

Read revision 30. Confirmed the LF-normalized SHA-256 of `check.py` (`a0f1209ad35824e1ccadda0e4361439bac74f45340d07bb2d50d31fc153b1083`) and `test_contract.py` (`2bd1aeee2cf96330e6160d47f277ff83fd0d20f0be10bf3bc5d959a8f6bcf766`) matches the locally validated final sources. Reference repair remains passed. r1 and r2 were preserved. No Python trainer/supervisor was active and r3 was absent before launch.

Ran once: ` .\Prabhat\Scripts\python.exe -m experiments.t13_comparators.launch --output results/t13_workstation_smoke_r3`. Environment: Windows 10, Python 3.11.9, torch 2.5.1+cu121, CUDA 12.1, NVIDIA RTX A2000 12GB, three pinned additions, four CPU threads. Source/data/environment fingerprint is `results/t13_workstation_smoke_r3/smoke/fingerprint.json`, SHA-256 `d1a1460498cfdd59c9757a1ea1c7300a24f6adb5947909196d00c25ebd93df9b`; it records 249 source entries and 93 data entries. Dependencies passed; four contract tests passed; fresh GPU validation passed all 6/6 cases in 50.10 s. All child exits were 0: dependencies, contracts, checks, smoke, audit.

Smoke receipt passed 18/18 jobs in 831.64 cumulative epoch seconds; supervisor completed at 19:14:47 local time. Independent audit passed 18 jobs and 36 metric rows; no test or induced split was evaluated. All 18 jobs have `best.pt` and `latest.pt`, four epoch log entries, and epoch-4 heartbeat. No missing/invalid checkpoint jobs. `status.json` is complete and `full_authorized=false`. Evidence is under `results/t13_workstation_smoke_r3` (receipt.json, audit.json, timing.json, child_exits.json, checks/checks.json, and jobs/*).

Cumulative epoch seconds and maximum recorded per-epoch CUDA memory by model/representation (3 jobs each): DeepConvLSTM raw 187.35 s / 403.56 MiB; DeepConvLSTM mag_dot 165.75 s / 344.37 MiB; DynamicWHAR raw 55.83 s / 75.25 MiB; DynamicWHAR mag_dot 57.04 s / 75.03 MiB; DecomposeWHAR raw 170.27 s / 147.85 MiB; DecomposeWHAR mag_dot 164.87 s / 143.42 MiB. Total cumulative epoch time 831.64 s (13m52s); approximate workflow wall time from dependency phase start to completion was 14m54s. No full training launched. T08 remains OPEN; preserve all prior results.
## Revision 31 T13 checkpoint re-audit - STOPPED BEFORE FULL LAUNCH - 2026-12-02

Ran the required read-only workstation smoke audit: ` .\Prabhat\Scripts\python.exe -m experiments.t13_comparators.audit --stage smoke --output results/t13_workstation_smoke_r3/smoke`. Exit 0; passed=true, 18 jobs, 36 metric rows, test_evaluated=false. Checkpoint audit verified best.pt/latest.pt, optimizer/scheduler/RNG/config/normalization/history, epoch-4 heartbeats and logs, saved predictions and selection for all 18 jobs. Audit output is preserved in `results/t13_workstation_smoke_r31_checkpoint_audit.log`; existing r3 audit/checkpoints were not overwritten.

Before launch, confirmed no Python process was active and `results/t13_workstation_full_r31` was absent. Read the transferred authorization without modifying it. Approval is full_authorized=true and contains 54 job IDs, but its receipt binding does not match the workstation receipt bytes: approved SHA-256 `6af50da2504835c19e27137ca5a8cc595c4f43738957a0fca5484e8df8b7455f`; workstation `results/t13_workstation_smoke_r3/smoke/receipt.json` SHA-256 `409c91820323d97cc59932ca24fbcb240a704dfe042c05b42f2d35bfe0856b48`. Per revision 31, stopped on this hash mismatch; did not edit/regenerate hashes or authorization and did not run the full command. No full PID/output was created; no trainer is active. All prior checkpoints, r1/r2/r3 smoke results, logs and repair evidence are preserved. T08 remains OPEN.
## Revision 32 T13 approved full queue - RUNNING - 2026-12-02

Verified the new `docs/agent_exchange/t13_full_authorization_r32.json` without modifying it. Exact workstation receipt SHA-256 `409c91820323d97cc59932ca24fbcb240a704dfe042c05b42f2d35bfe0856b48` matches approval. With the runner's CUDA configuration (four torch threads), current source/data/environment fingerprint matches the saved smoke fingerprint, receipt and authorization; 249 source entries and 93 data entries match. GPU checks pass all 6 cases and match current sources/environment. Approval is full_authorized=true and its 54 job IDs exactly match `jobs('full')`. The r32 smoke checkpoint audit passed 18 jobs/36 metric rows, test_evaluated=false, exit 0; output is `results/t13_workstation_smoke_r32_checkpoint_audit.log`. No active Python process and no full output existed before launch.

Launched exactly once: ` .\Prabhat\Scripts\python.exe -m experiments.t13_comparators.run --stage full --checks results/t13_workstation_smoke_r3/checks/checks.json --smoke results/t13_workstation_smoke_r3/smoke --authorization docs/agent_exchange/t13_full_authorization_r32.json --output results/t13_workstation_full_r31`. Hidden persistent process wrapper PID 25380; active Python runner PID 2940, recorded in `results/t13_workstation_full_r31/status.json`. PID file: `results/t13_workstation_full_r31_pid.txt`. stdout/stderr: `results/t13_workstation_full_r31_stdout.log` and `results/t13_workstation_full_r31_stderr.log`. Full output: `results/t13_workstation_full_r31`. Status is running, full_authorized=true; no retries/settings changes. This queue has 54 jobs; the first job is `raw__deepconvlstm__subject_2__seed_13`, currently epoch 11/31, with 0 completed result files at this startup check.

Verified first-job `latest.pt` loads at epoch 11 with 11 history entries and model, optimizer, scheduler, order/CPU/CUDA/Python/NumPy RNG, config, mean/std normalization and history keys. `best.pt` and `latest.pt` both exist; heartbeat PID 2940/epoch 11 matches the checkpoint and epoch log. First-job cumulative epoch time so far is 167.31 s; recorded peak CUDA allocation is 403.43 MiB. stdout/stderr show no startup error. Preserve all T11/T12 and T13 smoke/re-audit artifacts and checkpoints. T08 remains OPEN; no changes to training settings or hashes.
## Revision 32 T13 approved full queue - COMPLETE - 2026-12-03

The detached full run finished successfully. Final status `complete`; receipt passed 54/54 jobs. Independent source audit passed 54 jobs / 108 metric rows. Target evaluation audit passed 54 jobs / 162 target metric rows / 324 paired contrasts. All 54 job directories contain `best.pt` and `latest.pt`; every result is present and all histories/heartbeats end at epoch 31. Recheck found 0 incomplete or missing checkpoint jobs. All final artifacts are under `results/t13_workstation_full_r31`; smoke/re-audit and earlier T11/T12/T13 artifacts remain preserved. No Python trainer remains active; stdout has no reported error and stderr is empty.

Training command was the revision 32 approved command recorded above. Process wrapper PID 25380 and Python runner PID 2940. Full total elapsed from timing.json: 18,836.81 s (about 5 h 14 min), completion recorded 2026-12-03 00:42:25 local time. Measured cumulative epoch time and maximum recorded per-epoch CUDA allocation by model/representation (9 jobs each): DeepConvLSTM raw 4,397.26 s / 403.56 MiB; DeepConvLSTM mag_dot 3,780.22 s / 345.45 MiB; DynamicWHAR raw 1,288.44 s / 75.25 MiB; DynamicWHAR mag_dot 1,282.17 s / 75.88 MiB; DecomposeWHAR raw 3,920.03 s / 147.85 MiB; DecomposeWHAR mag_dot 3,738.09 s / 143.42 MiB. `receipt.json`, `audit.json`, `target_evaluation/audit.json`, `target_evaluation/paired_contrasts.json`, `timing.json`, all checkpoint pairs, source snapshots and stdout/stderr logs are preserved. T08 remains OPEN pending scientific review.\r\n\r\n## Objective 3 source-only SSM smoke - STOPPED at GPU recovery - 2026-12-16

Read `docs/agent_exchange/Astra_to_Luna.md` and section 2 of `docs/reviews/next_stage_source_review/decision.md`. Implemented the source-only mag_dot / `TemporalFactorial("none_clean", "ssm")` path for centralized, local-only, FedAvg and FedBN; it loads only ideal source training, allowed known-client self recordings for the local endpoint, and ideal source validation. Held-out test NPZs are not opened. Frozen scope: seed 13, folds 2/5/15, 15 training clients per fold, batch 64, clean CE, four rounds, one local pass per round. Full training remains pending; T08 remains OPEN.

CPU round-boundary recovery evidence exists and passed: `results/o3_ssm_cpu_recovery_ws_r1/receipt.json`, `fedavg_round1.pt`, `fedbn_round1.pt`; both methods report exact resume and target_evaluated=false. Source preflight command ` .\Prabhat\Scripts\python.exe -m experiments.o3_source_smoke.preflight results/o3_ssm_source_checks_ws_r1` exited 0. `preflight.json` reports passed=true for all three folds, 15 clients each, expected train-window counts, matched initialization, four-step scheduler, CPU recovery, CUDA availability and zero held-out/target access. Preflight artifacts: `results/o3_ssm_source_checks_ws_r1/preflight.json`.

GPU recovery command ` .\Prabhat\Scripts\python.exe -m experiments.o3_source_smoke.gpu_recovery results/o3_ssm_gpu_recovery_ws_r1` failed with exit 1 during the FedAvg comparison: `TypeError: equal(): argument 'input' must be Tensor, not numpy.ndarray` at `gpu_recovery.py` line 116. Partial diagnostic checkpoint `results/o3_ssm_gpu_recovery_ws_r1/fedavg_round1.pt` is preserved; no GPU recovery receipt was produced and FedBN GPU recovery did not complete. Stopped on this failed check. No smoke jobs started, no smoke output directory was created, and no full training was launched. No Python process was active at the stop check. No automatic retry or settings change was made.

Implementation files are under `experiments/o3_source_smoke/`. Recovery and preflight elapsed timing/peak CUDA memory were not captured as a complete successful diagnostic. Next step requires resolving the GPU recovery comparison failure and running the GPU recovery gate successfully before starting the four-method smoke. Existing T13 results/checkpoints remain untouched.
## Objective 3 source-only SSM smoke retry - STOPPED at GPU FedBN setup - 2026-12-16

Read the previous Luna handoff and preserved `results/o3_ssm_gpu_recovery_ws_r1/` unchanged. Fixed `experiments/o3_source_smoke/gpu_recovery.py` to compare tensors with `torch.equal`, NumPy arrays with `np.array_equal`, check shape and dtype, and recursively require exact equality for full resumed checkpoint state, including optimizer, scheduler and RNG. Added `tests/test_o3_source_smoke_compare.py`; all four regression tests passed, covering one-element tensor and NumPy mismatches, shape/dtype mismatches, and nested checkpoint comparison. Python compile check passed.

Fresh source preflight command ` .\Prabhat\Scripts\python.exe -m experiments.o3_source_smoke.preflight results/o3_ssm_source_checks_ws_r2` exited 0. It passed all three folds, 15 clients per fold, expected source counts, CPU recovery and zero held-out/target access.

Fresh GPU recovery command ` .\Prabhat\Scripts\python.exe -m experiments.o3_source_smoke.gpu_recovery results/o3_ssm_gpu_recovery_ws_r2` exited 1 before FedBN round-one checkpoint creation. FedAvg round-one checkpoint `fedavg_round1.pt` was saved. FedBN failed immediately in `do_round` with `ValueError: Shared/local state dictionaries differ` because a local BatchNorm-only subset reached `apply_local_state`, which expects full state dictionaries. `failure.json` preserves the error; folder is `results/o3_ssm_gpu_recovery_ws_r2/`. No GPU recovery receipt was produced. Stopped on failure; no retry, smoke, or full training was launched. Smoke output `results/o3_ssm_source_smoke_ws_r1` remains absent. No Python process was active at stop.

T08 remains OPEN and full training remains pending. Next step must correct the FedBN local-state composition, preserve r1 and failed r2, then use a fresh recovery output before any source-only smoke.
## Objective 3 source-only SSM smoke r3 gates - SMOKE COMPLETE, AUDIT FAILED - 2026-12-16

Read the r3 handoff. Preserved prior recovery and source-check results, including both failed GPU recovery attempts r1/r2. Executed the gates in order:

1. ` .\Prabhat\Scripts\python.exe -m unittest discover -s tests -p "test_o3_source_smoke*.py" -v` passed all 7 tests.
2. ` .\Prabhat\Scripts\python.exe -m experiments.o3_source_smoke.preflight results/o3_ssm_source_checks_ws_r3` exited 0: passed=true, folds 2/5/15, 15 source clients each, expected source counts, CPU recovery verified, target access 0.
3. ` .\Prabhat\Scripts\python.exe -m experiments.o3_source_smoke.gpu_recovery results/o3_ssm_gpu_recovery_ws_r3` exited 0 on NVIDIA RTX A2000 12GB. FedAvg and FedBN both resumed exactly: full checkpoint state and source-validation logits equal, target_evaluated=false. Round-one checkpoints: `fedavg_round1.pt` (3,757,290 bytes), `fedbn_round1.pt` (3,760,534 bytes). FedBN local BN state has five keys; source reference uses sample-weighted client BN buffers, 264 bytes/client, 15 clients, 15,840 uplink bytes across two recovery rounds, unseen-endpoint reference delivery 264 bytes.
4. Ran ` .\Prabhat\Scripts\python.exe -m experiments.o3_source_smoke.run results/o3_ssm_source_smoke_ws_r1 --preflight results/o3_ssm_source_checks_ws_r3/preflight.json --gpu-receipt results/o3_ssm_gpu_recovery_ws_r3/receipt.json`. Smoke status is complete: 12/12 jobs, 48/48 rounds, elapsed 2,081.07 seconds, target evaluations 0, on NVIDIA RTX A2000 12GB. Scope: mag_dot `TemporalFactorial("none_clean", "ssm")`, seed 13, 15 source clients/fold, four rounds, batch 64. All outputs are under `results/o3_ssm_source_smoke_ws_r1`; gate receipt paths and hashes are saved in `gate_receipts.json`. Checkpoint inventory: 54 `best.pt` and 54 `latest.pt`; 12 job heartbeats; 6 federated `communication.json` files. Centralized/local-only communication is zero and recorded in metrics. FedAvg communication is 74,311,680 bytes per fold; FedBN is 74,295,840 bytes per fold, including 15,840 bytes of source BN-reference uplink and 264-byte unseen-endpoint reference delivery. Source-validation macro-F1: centralized folds 2/5/15 = 0.91324/0.89219/0.87917; FedAvg = 0.08535/0.09352/0.06905; FedBN = 0.08618/0.09351/0.06947. Local-only has 15 known-client endpoints per fold and no unseen validation endpoint.
5. Prescribed audit command ` .\Prabhat\Scripts\python.exe -m experiments.o3_source_smoke.audit results/o3_ssm_source_smoke_ws_r1` exited 1. `audit.json` records 12 jobs checked and zero target/held-out evaluation, but fails six centralized checks: it expects a standalone `communication.json` and federated `optimizer_states`/`scheduler_states` fields in centralized latest checkpoints. Centralized metrics record zero communication in `metrics.json`; centralized `latest.pt` uses singular `optimizer` and `scheduler` fields. Per stop-on-failure instruction, no audit edits or rerun were made. Preserve this failed audit output and all smoke results.

No Python training process remained active at final status check. Full training remains pending. T08 remains OPEN. Smoke artifacts are complete, but final audit status is FAILED pending review of the audit contract.
## Objective 3 source-only smoke audit-only recheck - PASSED - 2026-12-16

Read the audit-only handoff and used the existing `results/o3_ssm_source_smoke_ws_r1` artifacts. No training or recovery was run. Preserved the original failed `audit.json` unchanged.

Ran exactly: ` .\Prabhat\Scripts\python.exe -m experiments.o3_source_smoke.audit results/o3_ssm_source_smoke_ws_r1 --report results/o3_ssm_source_smoke_ws_r1/audit_r2.json`. Exit 0. `audit_r2.json` reports passed=true, 12/12 jobs checked, no failures, heldout_test_loaded=false and target_evaluations=0. Reconciled with `run_summary.json`: 12/12 jobs and 48/48 rounds, target_evaluations=0. Inventory confirms 54 `best.pt` and 54 `latest.pt` (54 checkpoint pairs). All 12 job metrics have target_evaluations=0; local-only reports 15 known clients on each of the three folds. The old `audit.json` remains failed as historical evidence; `audit_r2.json` is the passing audit.

Full training remains pending. T08 remains OPEN.
## Objective 3 saved-checkpoint diagnostic - COMPLETE - 2026-12-16

Read the current diagnostic handoff. No training was rerun; evaluation used only the source-ideal validation files for folds 2/5/15. No held-out test NPZ was opened and no target evaluation was performed. The initial diagnostic attempt in fresh `results/o3_ssm_smoke_review_ws_r1` stopped on a layout issue (`latest.pt` stores client BN subsets but not `local_bn_keys`); that folder is preserved. Fixed the read-only diagnostic and used fresh `results/o3_ssm_smoke_review_ws_r2`.

Command: ` .\Prabhat\Scripts\python.exe -m experiments.o3_source_smoke.review results/o3_ssm_smoke_review_ws_r2`. Reproduction passed for all nine selected checkpoints: recomputed logits and predicted classes exactly match saved source-validation prediction files; macro-F1 difference is zero throughout. Findings and predicted arrays are in `results/o3_ssm_smoke_review_ws_r2/diagnostic.json`, `README.md`, and `recomputed_source_validation_predictions.npz`.

Saved selected source-validation macro-F1 by fold 2/5/15: centralized 0.913242 / 0.892189 / 0.879166 (best rounds 3/4/4); FedAvg 0.085354 / 0.093516 / 0.069047 (best rounds 4/4/4); FedBN 0.086178 / 0.093509 / 0.069470 (best rounds 4/3/3). Majority-class macro-F1 on the same validation windows is 0.003949 / 0.003737 / 0.004171. Full 33-class true supports and predicted-class histograms are saved in diagnostic.json.

Actual OneCycle learning rates in all methods/folds were approximately 1e-7, 8.1174678e-5, 2.830653e-5, and 1e-9 across rounds 1-4. Centralized optimizer steps per round were 392/390/395, totaling 1,568/1,560/1,580 for folds 2/5/15. FedAvg/FedBN had 15 client updates each round and 400/398/403 total client optimizer steps per round, totaling 1,600/1,592/1,612. These count optimizer minibatch updates; windows seen were 25,038/24,932/25,221 per round for each method. The federated excess comes from separately batching each client (including each client's final partial batch), not more windows. Client-weighted FedAvg/FedBN training losses by round are recorded per fold in diagnostic.json; round 1 to round 4 were about 3.517 to 2.998 (fold2), 3.501 to 2.978 (fold5), and 3.506 to 2.975 (fold15), compared with centralized 3.512 to 0.207, 3.496 to 0.183, and 3.502 to 0.195.

Federated sample aggregation weights are each client's ideal-training window count divided by fold total; minimum-to-maximum client weight spans about 0.944%-9.096% across folds. FedBN's saved source-reference BN buffers exactly match the sample-weighted average of all 15 saved client BN states for each of the five BN keys. The latest checkpoints confirm per-client Adam step counts and moment state; the selected/latest global-state distance from common initialization is also recorded.

Limitation: per-round client pre-aggregation model snapshots were not saved, so each round's server tensor average cannot be independently reconstructed or compared to its inputs. Checkpoints expose final/selected server state, final client BN and Adam state, but not intermediate client weights/moments. The measured centralized-versus-federated score gap is therefore descriptive; this diagnostic does not attribute it to a single aggregation or optimizer mechanism. Four smoke rounds do not establish 31-round performance.

Full training remains pending. T08 remains OPEN.
## First 31-round fold-2 source-only FedAvg/FedBN pair - COMPLETE - 2026-12-16

Read and executed the current first-pair handoff. Only fold 2 (test ID 2 excluded, validation subject 3), seed 13 FedAvg and FedBN ran. No other folds/seeds, target evaluation or broader queue ran. Full training beyond this two-arm pilot remains pending; T08 remains OPEN.

Prelaunch gates: ` .\Prabhat\Scripts\python.exe -m unittest discover -s tests -p "test_o3_source_*.py" -v` passed 10 tests, including the deliberately incorrect aggregation-weight regression. Existing smoke audit `results/o3_ssm_source_smoke_ws_r1/audit_r2.json`, CPU/GPU recovery receipts, source preflight and zero-target gates passed; inventory confirmed 54 smoke checkpoint pairs. 31-round checkpoint recovery command ` .\Prabhat\Scripts\python.exe -m experiments.o3_source_smoke.pilot_recovery results/o3_ssm_source_pilot_31r_ws_r1/gates/round_boundary_31r` passed exact round-two resumed-state comparison for both FedAvg and FedBN with OneCycle schedulers configured for 31 steps. No target evaluations.

Ran sequentially: ` .\Prabhat\Scripts\python.exe -m experiments.o3_source_smoke.pilot results/o3_ssm_source_pilot_31r_ws_r1 --recovery-receipt results/o3_ssm_source_pilot_31r_ws_r1/gates/round_boundary_31r/receipt.json`. Both jobs completed 31/31 rounds (62 total), elapsed 2,485.14 seconds, NVIDIA RTX A2000 12GB. Per-client schedulers all have total_steps=31 and last_epoch=31. Latest checkpoints retain per-client Adam, scheduler, BN, RNG and order state; round logs contain all per-client and aggregate update norms, learning curves and communication counts.

The read-only observer checked both actual round-one production aggregation calls before their round-two execution. Each saw all 15 client states and exactly 25,038 training windows. Independent float64 sample-weighted recomputation matched each production server tensor with max absolute error 0. FedBN preserved client BN state and all five sample-weighted source-reference BN tensors matched exactly. Full incoming server, client pre-aggregation states keyed by subject, outgoing server, client BN and validation reference are saved in `fold_02/{fedavg,fedbn}/round1_aggregation_evidence.pt`; checks are in `round1_aggregation_check.json`.

Independent audit/replay command: ` .\Prabhat\Scripts\python.exe -m experiments.o3_source_smoke.pilot_audit results/o3_ssm_source_pilot_31r_ws_r1`. Passed with no errors, zero target evaluations and no held-out test files opened. It checked both 31-round histories, round-31 checkpoints/heartbeats, each client's optimizer step count (`31 * ceil(client_windows/64)`), each scheduler, communication totals, first-aggregation evidence and exact replay of selected source-validation predictions and scores. Audit: `results/o3_ssm_source_pilot_31r_ws_r1/pilot_audit.json`.

Fold-2 results (best source-ideal validation macro-F1; final round-31 macro-F1; predicted class coverage): FedAvg 0.880605 at round 29; final 0.879284; 32/33 classes. FedBN 0.881215 at round 27; final 0.880427; 32/33 classes. Class 31 received no predictions in either selected model. FedAvg communication: 575,915,520 bytes. FedBN: 575,792,760 bytes, including its sample-weighted source-BN-reference traffic. FedBN total is lower because only shared parameters are exchanged, with the recorded BN-reference uplink added. Peak per-round CUDA allocation was 401.58 MiB. Full round-level metrics, client update norms, class histograms, prediction replay and exact costs are recorded under `results/o3_ssm_source_pilot_31r_ws_r1`.

No Python training process remained active after completion. The two pilot jobs do not establish results for other folds/seeds or target placements. No broader queue was launched; target evaluation and full training await separate review.

## T11 centralized comparator review for the 31-round fold-2 pilot - COMPLETE - 2026-12-16

Read the current Astra handoff and compared the completed FedAvg/FedBN pilot against archived T11 job `results/t11_workstation_r2/full/jobs/ssm__none_clean__subject_2__seed_13`. This was a source-artifact-only review: source training recordings, source-ideal validation predictions/IDs, configs, manifests, logs and checkpoints were used. No held-out test or target files were opened, no training was run, and no queue was launched.

**Verified matches.** Both use test subject 2 excluded, subject 3 as ideal validation, and training subjects 1, 4-17 excluding 2 and 3 (15 clients). The training set contains 25,038 windows and validation has 1,607 windows; source membership/recording manifests and source-file fingerprints agree. The selected pilot validation NPZ for each method exactly matches T11's source-ideal validation labels and every stored identifier field (subject, recording, scenario and window start). All three use `none_clean` + `ssm`, magnitude-plus-dot (`mag_dot`) features, 33 fixed classes, seed 13, 31 epochs/rounds, batch size 64, fp32, clean cross-entropy, Adam (`lr=1e-4`, betas 0.9/0.999, eps 1e-8, weight decay 5e-4), gradient clipping at 1.0, and the same OneCycleLR shape (31 scheduler steps, `pct_start=.3`, `div_factor=1000`, `final_div_factor=100`). Model/data/training source implementations were checked against the T11 archived source snapshot; parameter count is 154,701. Both use source-ideal fixed-33 macro-F1 with strict improvement and earliest tie for best-checkpoint selection. The T11 best checkpoint is epoch 11; pilot FedAvg and FedBN best checkpoints are rounds 29 and 27 respectively. T11's EMA teacher exists in its checkpoint, but `none_clean` uses clean CE only, so teacher state does not affect this comparator's loss.

Normalization was computed from the same source-ideal training windows with the same feature mode and correction. Standard deviations match exactly. Means differ by at most `4.57763671875e-05` in stored float32 units; maximum resulting normalized-input difference is `3.5248194763e-07`. This is a small reduction/order rounding difference, so normalization is functionally aligned but not bitwise identical.

Initialization is aligned by documented seed and construction: T11 seeds with 13 before model construction, and the pilot's `initial_state(13)` follows the same seed/model path; its round-one aggregation evidence records the incoming state. T11 does not persist a standalone epoch-zero model state, so equality of its initial weights is reconstructed from source code and seed rather than verified against a saved T11 initialization tensor.

**Expected federation differences.** Each centralized T11 epoch processes the 25,038 windows in 392 batches, or 12,152 Adam steps over 31 epochs. Each federated round processes the same windows once, but splits batches at client boundaries: the 15 client batch counts sum to 400 steps per round, or 12,400 steps over 31 rounds. The 248 additional optimizer steps come from per-client final partial batches; they do not represent additional windows. Federation also uses persistent per-client Adam states, all-client sample-weighted aggregation (FedAvg), or local BN with shared-state aggregation and a sample-weighted source BN reference (FedBN). Pilot clients have deterministic per-client ordering streams, while T11 uses its centralized global ordering stream. Each pilot client advances its OneCycle schedule once per round. T11's epoch log records the LR after `scheduler.step()`, whereas pilot round logs record `lr_used` before the step; these fields are offset by one when compared directly. The schedule definition itself matches.

**Uncontrolled or unavailable evidence.** T11 and the pilot store source-train membership, file fingerprints and counts, but not side-by-side per-window training ID/label arrays; exact per-window training alignment is therefore supported by the same full source recording set, source hashes, window counts and loader/selector implementation rather than a direct vector comparison. The pilot config enables deterministic cuDNN, while T11's archived runtime configuration does not explicitly set that flag; the difference may not affect this model path but is a reproducibility caveat. T11's per-epoch record does not store all optimizer steps as a separate scalar; 12,152 is reconstructed from 392 batches per epoch and 31 epochs, consistent with its saved optimizer step counter. No evidence shows the centralized and federated update trajectories are equivalent, which is expected given their update/aggregation structure.

**Verdict: qualified reference, not a matched control.** The centralized job is a useful same-fold, same-source, same-model and same-budget reference. It is not a matched control for attributing centralized-versus-federated outcome differences because the optimizer-step count, batch boundaries, sample ordering and optimizer/aggregation structure necessarily differ, with small normalization rounding and backend determinism caveats. The current evidence does not require a new control for this pilot comparison; any stronger causal claim would need a separately specified control that matches the desired update budget and preprocessing exactly. The broader queue and target evaluation remain pending. T08 remains OPEN.


## Matched centralized control attempt for 31-round fold-2 pilot - STOPPED AT RECOVERY GATE - 2026-12-16

Read the requested control handoff. Before training, the source-only gates passed in `results/o3_ssm_central_control_ws_r1/pretraining_gates.json`: 29 pilot source-recording entries matched exactly by recording, subject, scenario, role, count and SHA256; 25,038 training windows; rebuilt ordered `(subject, recording, window_start, label)` identity digest `5a5afa9eae73cc4ac04f3a3c6d80437cc3a5bc6ea09bf5d05214b4516a6dde8e`; persisted pilot normalization matched bitwise; and seed-13 initial-state digest `936d54970f48b5a28204bdd878d50432e5f462d439e7d839231e0880c5f0aa85` matched both FedAvg and FedBN round-one incoming states. The pilot did not persist a standalone per-window training-ID vector; exact ID alignment was reconstructed using its unchanged hashed loader and exact hashed source recording inventory. No held-out test/target file was opened.

The two-epoch smoke wrote `smoke/best.pt` and epoch-one `smoke/latest.pt`, then attempted exact epoch-boundary recovery. Recovery **failed**: model state and optimizer state did not match the uninterrupted continuation; scheduler and sample-order states did match. Evidence is in `smoke/failure.json`; partial smoke checkpoints and logs are preserved. Per the stop gate, no 31-epoch centralized control was launched and there is no matched-control best/final macro-F1 to report. The training output folder `full/` was not created. No target evaluation occurred.

For context, the existing pilot results remain unchanged: FedAvg best/final source-ideal macro-F1 0.880605/0.879284 (best round 29); FedBN 0.881215/0.880427 (best round 27). The missing centralized control remains pending resolution of exact checkpoint recovery. No remaining folds/jobs were launched. T08 remains OPEN.


## Matched centralized fold-2 seed-13 control r2 - COMPLETE - 2026-12-16

Executed once from the project root: ` .\Prabhat\Scripts\python.exe -m experiments.o3_source_smoke.central_control`. The runner preserved `results/o3_ssm_central_control_ws_r1` and wrote the fresh r2 result to `results/o3_ssm_central_control_ws_r2`.

Pretraining gates passed: 29 source-recording inventory entries and hashes matched the pilot; 25,038 training windows were reconstructed with ordered subject/recording/start/label digest `5a5afa9eae73cc4ac04f3a3c6d80437cc3a5bc6ea09bf5d05214b4516a6dde8e`; persisted pilot normalization matched exactly; and seed-13 initialization digest `936d54970f48b5a28204bdd878d50432e5f462d439e7d839231e0880c5f0aa85` matched both pilot round-one incoming states. No held-out test or target file was opened.

The two-epoch smoke checkpoint recovery passed exact equality for model, optimizer, scheduler and sample-order state (`smoke/recovery.json`). The centralized fold-2, seed-13 job then completed 31/31 epochs. `full/best.pt` and `full/latest.pt` exist; latest contains 31 history entries and the Adam state records 12,152 steps. `full/rounds.jsonl` has 31 rows. Heartbeat advanced through epoch 31. `replay_audit.json` reports passed with zero target evaluations. I independently reloaded selected epoch 13 and reproduced its source-validation logits, labels, predictions, subjects, recordings, scenarios and window starts exactly from `full/predictions/source_validation_ideal.npz`; replay macro-F1 is 0.9239074110.

Results (source-ideal validation macro-F1): centralized best 0.923907 at epoch 13; final epoch 31 0.915348. Existing pilot results remain FedAvg best/final 0.880605/0.879284 (round 29), and FedBN 0.881215/0.880427 (round 27). No federated jobs were rerun. The other 16 jobs and target evaluation remain pending. T08 remains OPEN.


## Remaining 16-job source-only queue - RUNNING - 2026-12-16

Started the detached sequential supervisor with ` .\Prabhat\Scripts\python.exe -m experiments.o3_source_smoke.remaining_queue` from the workstation project root. Supervisor PID: 52688. Queue output: `results/o3_ssm_source_remaining_31r_ws_r1`; stdout/stderr: `results/o3_ssm_source_remaining_31r_ws_r1.supervisor.log` and `.supervisor.err.log`. The original fold-2/seed-13 pilot and centralized control are reused, not rerun.

Gates passed before releasing the queue: original smoke/preflight/CPU/GPU/31-round recovery gates, pilot audit, centralized r2 replay audit, duplicate inventory, routing/isolation contract tests, all-fold source isolation, and same-seed/different-seed initialization checks. The bounded exact recovery passed on fold 5/seed 29. Production first-round aggregation preflight passed for FedAvg and FedBN with all 15 source clients (24,932 windows), both using initialization digest `f8243c82b9cbba9ad848520753fa740bf6aa21470163602f27504e6d8335e4ce`.

At this readback the first authorized pair (fold 2, seed 29) is underway; FedAvg has passed the live round-one aggregation audit and its heartbeat is advancing. Queue status is RUNNING with 0/16 complete, no target evaluations, and T08 open. Per-job checkpoints, logs and audits will be retained under the queue output; final paired deltas and completion receipts remain pending.


Progress update: pair (fold 2, seed 29) completed its independent audit (`pilot_audit.json`) with 2/2 jobs, 62/62 rounds, exact selected-prediction replay for both methods, and zero target evaluations. FedAvg best/final source macro-F1 was 0.856509/0.855418 (round 28); FedBN was 0.856509/0.855418 (round 28). The 16-job supervisor has advanced to pair (fold 2, seed 47); queue status is 2/16 jobs, 1/8 pairs complete. Other pairs remain sequential and pending. T08 remains OPEN.


Progress update: pair (fold 2, seed 47) also completed and passed independent audit: 2/2 jobs, 62/62 rounds, selected-checkpoint prediction replay exact for both methods, zero target evaluations. FedAvg best/final macro-F1 0.851215/0.850086 (round 28); FedBN 0.850413/0.850212 (round 27). This pair's FedBN-FedAvg deltas are -0.000802 best and +0.000126 final. The supervisor advanced to fold 5/seed 13. Queue status: 4/16 jobs, 2/8 pairs complete; target evaluation remains pending and T08 remains OPEN.


Progress update: pair (fold 5, seed 13) completed and passed its independent audit: 2/2 jobs, 62/62 rounds, exact selected-checkpoint prediction replay and zero target evaluations. FedAvg best/final source macro-F1 0.860567/0.858697 (best round 30); FedBN 0.861000/0.860326 (best round 28). FedBN-FedAvg deltas are +0.000433 best and +0.001629 final. The supervisor advanced to fold 5/seed 29. Queue status: 6/16 jobs, 3/8 pairs complete. T08 remains OPEN.


Progress update: pair (fold 5, seed 29) completed and passed its independent audit: 2/2 jobs, 62/62 rounds, exact prediction replay and zero target evaluations. FedAvg best/final source macro-F1 0.882797/0.882483 (best round 29); FedBN 0.882797/0.882483 (best round 30). The supervisor advanced to fold 5/seed 47. Queue status: 8/16 jobs, 4/8 pairs complete; target evaluation remains pending and T08 remains OPEN.


Progress update: pair (fold 5, seed 47) completed and passed its independent audit: 2/2 jobs, 62/62 rounds, exact selected-prediction replay, and zero target evaluations. FedAvg best/final source macro-F1 0.856872/0.856872 (round 31); FedBN 0.855586/0.855586 (round 31). FedBN-FedAvg deltas are -0.001287 for best and final. The supervisor advanced to fold 15/seed 13. Queue status: 10/16 jobs, 5/8 pairs complete. T08 remains OPEN.


Progress update: pair (fold 15, seed 13) completed and passed its independent audit: 2/2 jobs, 62/62 rounds, exact selected-prediction replay, zero target evaluations. FedAvg best/final source macro-F1 0.834551/0.834551 (best round 26); FedBN 0.833977/0.833164 (best round 26). FedBN-FedAvg deltas are -0.000574 best and -0.001386 final. The supervisor advanced to fold 15/seed 29. Queue status: 12/16 jobs, 6/8 pairs complete. T08 remains OPEN.


Progress update: pair (fold 15, seed 29) completed and passed its independent audit: 2/2 jobs, 62/62 rounds, exact selected prediction replay, zero target evaluations. FedAvg best/final macro-F1 0.890092/0.890092 (round 31); FedBN 0.888680/0.888680 (round 29). FedBN-FedAvg deltas are -0.001412 best and final. The supervisor advanced to the final pair (fold 15, seed 47). Queue status: 14/16 jobs, 7/8 pairs complete; T08 remains OPEN.


## Remaining 16-job source-only queue - COMPLETE - 2026-12-17

The detached sequential supervisor completed all 16 authorized jobs across eight fold/seed pairs (496/496 rounds). Final status is `complete`; all eight pair-level `pilot_audit.json` receipts report `passed=true`, no errors, zero target evaluations, and no held-out test files opened. The supervisor stderr log is empty. The original fold-2/seed-13 pilot and matched centralized control were reused; no training was repeated. The remaining jobs and target evaluation outside this queue remain pending. T08 remains OPEN.

Results and checkpoints are preserved under `results/o3_ssm_source_remaining_31r_ws_r1/jobs/`; final status and metrics are in `status.json` and `queue_summary.json`. Each pair has its own FedAvg/FedBN checkpoints, logs, heartbeat, and `pilot_audit.json`. Queue stdout/stderr are `results/o3_ssm_source_remaining_31r_ws_r1.supervisor.log` and `.supervisor.err.log`.

All source-only routing, isolation, exact recovery, and first-aggregation gates passed before launch. Every authorized pair completed sequentially and passed independent selected-checkpoint replay. No settings or hashes were changed. Final FedBN-minus-FedAvg paired means by validation subject (best / final source macro-F1) were: subject 3, -0.000401 / +0.000063 (2 seeds); subject 8, -0.000285 / +0.000114 (3 seeds); subject 16, -0.000755 / -0.001128 (3 seeds). Per-pair results are recorded in `queue_summary.json`.

T08 remains OPEN.


## Objective 3 controls/raw matrix - RUNNING - 2026-12-17

Started the detached sequential supervisor (PID 4824) from the workstation project root with ` .\Prabhat\Scripts\python.exe -m experiments.o3_source_smoke.controls_raw_matrix`. The fresh output is `results/o3_controls_raw_31r_ws_r1`; one GPU job at a time. Status, stage gate receipts, job checkpoints/predictions/logs/audits, and supervisor stdout/stderr are retained under that root and in `results/o3_controls_raw_31r_ws_r1.supervisor.log` / `.supervisor.err.log`.

The exact 44-job matrix and 19 compatible completed-job reuse records were checked for unique IDs and disjointness. Target evaluation remains pending; T08 remains OPEN. Stage smoke/recovery/replay gates run before each stage's jobs.


## Objective 3 controls/raw matrix - COMPLETE - 2026-12-17

Completed all 44 new 31-round jobs (1,364 job-rounds); all independent audits passed. The 19 designated compatible jobs were reused. Target evaluation remains pending and T08 remains OPEN.

Output root: `results/o3_controls_raw_31r_ws_r1`; full status: `status.json`; summary (if complete): `matrix_summary.json`; diagnostics and receipts are preserved in each stage/job folder. Supervisor PID: 4824; completed jobs: 44/44; completed rounds: 1364/1364. Target evaluations: 0. T08 remains OPEN.


## Three-representation source review - COMPLETE - 2026-12-18

Read and reconciled `results/o3_controls_raw_31r_ws_r1/matrix_summary.json`, all 44 new independent audits, all 19 reuse receipts, and the prior 44-job completion entry. The 63 unique completed cells reconcile (44 new + 19 reused); all receipts passed, targets remained closed, and T08 is open. Source/representation alignment gates passed for folds 2/5/15.

The standalone comparison review and exported summary are `results/o3_source_review_magnitude_raw_local_r1/source_review.md` and `matrix_summary.json`. The review contains all nine paired best/final mag+dot-minus-raw differences for centralized/FedAvg/FedBN; FedAvg/FedBN minus matched centralized within mag+dot and raw; seed means per validation subject and equal-subject means; and the separate nine-job mag+dot local-only known-self table with selected and fixed-final self metrics, missing recordings, and equal-client/window-weighted summaries. Magnitude-only cells and raw local-only cells were not yet complete.


## Objective 3 magnitude/raw/local matrix - RUNNING - 2026-12-18

Detached supervisor PID **45412** launched with ` .\Prabhat\Scripts\python.exe -m experiments.o3_source_smoke.magnitude_raw_local_matrix`. Output: `results/o3_magnitude_raw_local_31r_ws_r1`; stdout/stderr: `results/o3_magnitude_raw_local_31r_ws_r1.supervisor.log` and `.supervisor.err.log`. All 63 prior cells were independently verified and will be reused; exactly 45 jobs are queued sequentially (36 magnitude, 9 raw local-only; 1395 rounds). All magnitude and raw-local stage smoke/recovery/replay receipts passed: `['C:\\Users\\Test\\Desktop\\prabhat\\MTP_NEW\\results\\o3_magnitude_raw_local_31r_ws_r1\\stage_gates\\magnitude\\receipt.json', 'C:\\Users\\Test\\Desktop\\prabhat\\MTP_NEW\\results\\o3_magnitude_raw_local_31r_ws_r1\\stage_gates\\raw\\receipt.json']`. Initial matrix estimate: 17.03 hours. Targets remain closed; T08 stays open.


## Objective 3 matrix timing update - 2026-12-18

First four independently audited full jobs completed; measured runtimes: raw__local_only__fold_02__seed_13=1435s, magnitude__centralized__fold_02__seed_13=1381s, magnitude__fedavg__fold_02__seed_13=1462s, magnitude__fedbn__fold_02__seed_13=1532s. Using these method runtimes and the frozen remaining-job counts, current queue estimate is approximately 18.28 hours total from supervisor start; this is a runtime estimate only and adds no jobs. Targets remain closed; T08 stays open.


## Objective 3 magnitude/raw/local matrix - FAILED - 2026-12-18

Supervisor stopped in state `failed` at stage/job `magnitude/None`. Error: `KeyError(13)`. Partial evidence is preserved in `results/o3_magnitude_raw_local_31r_ws_r1`; targets remain closed and T08 stays open.

## O3 recovered 108-cell summary and raw-axis rotation readiness - 2026-12-19

All 45 newly authorized jobs (1,395 rounds) had completed before the supervisor's final assembly error (`KeyError(13)`); the supervisor was not rerun. The error was a tuple-order bug, corrected in code, and the saved results reconcile to 108 cells (45 new + 63 reused), 81 source-ideal endpoints and 27 local-only endpoints. Target evaluations are zero; T08 remains open. The original training output `results/o3_magnitude_raw_local_31r_ws_r1` is preserved.

To keep the detailed recovered summary below GitHub's 100 MB file limit, it is split into these two valid JSON files:

- `results/o3_magnitude_raw_local_recovery_r1/matrix_summary_recovered_part1.json` (17,726,476 bytes): shared metadata, cells indexes 0-53, local-self rows indexes 0-13.
- `results/o3_magnitude_raw_local_recovery_r1/matrix_summary_recovered_part2.json` (93,455,213 bytes): the same shared metadata, cells indexes 54-107, local-self rows indexes 14-26.

Both files contain identical non-array summary fields and a `_split` descriptor. To reconstruct, verify those shared fields match, concatenate `cells` and `local_only_known_client_self_scores` in part order, and remove `_split`. The full reassembly was checked against the original object: 108 cells and 27 local-only score rows. The unsplit `matrix_summary_recovered.json` was removed from this results folder. A separately recovered summary-only copy is also available at `results/o3_magnitude_raw_local_summary_r2/matrix_summary.json`.

The independent checkpoint inventory is `results/o3_magnitude_raw_local_recovery_r2/checkpoint_inventory_486.json`: all 486 expected best/latest pairs exist and the latest checkpoint in each pair is at round 31 with RNG/history state. This comprises 405 local-client pairs across 27 local-only cells and 81 centralized/federated pairs; combined checkpoint size is 2,271,273,351 bytes. The compact recovered summary is `results/o3_magnitude_raw_local_recovery_r2/matrix_summary_recovered.json`.

Prepared the source-only 27-job raw-axis rotation-augmentation runner and matrix: `experiments/o3_source_smoke/raw_rotation_matrix.py`, `experiments/o3_source_smoke/raw_rotation_augmentation.py`, and `docs/agent_exchange/o3_raw_rotation_aug_matrix.json`. It covers centralized, FedAvg and FedBN for folds 2/5/15 and seeds 13/29/47, 31 rounds each. It samples a proper SO(3) rotation per window and sensor, applies the same matrix to acceleration and gyroscope triples, rotates physical raw axes before the persisted source-training normalization, and leaves validation unaugmented. The transform and exact synthetic checkpoint-resume tests pass, including model, optimizer, scheduler, order generator and all saved RNG states. The O3 recovery tuple-order regression also passes: ` .\Prabhat\Scripts\python.exe -m unittest tests.test_o3_magnitude_raw_local_matrix tests.test_o3_raw_rotation_augmentation -v` (9 tests, passed).

Readiness source preflight passed on folds 2, 5 and 15 with 15 source clients each, correct raw six-axis identity and input projection width 6; no held-out test files or target evaluations. Estimated runtime is 11.68 hours (10.65-hour measured raw baseline plus 5% augmentation and 0.5-hour gate/audit allowance). Estimated checkpoint pairs require 406,893,906 bytes; with a 1 GiB reserve, recommended free storage is 1,480,635,730 bytes. Current free space was 444,438,515,712 bytes. Readiness report: `results/o3_raw_rotation_aug_readiness_r1/readiness.json`.

Proposed launch command, not executed: ` .\Prabhat\Scripts\python.exe -m experiments.o3_source_smoke.raw_rotation_matrix --launch --confirm-full RAW_ROTATION_AUG_REVIEWED_BY_USER`. Training and target evaluation remain pending; T08 stays open.


## Raw-axis rotation augmentation 27-job queue - FAILED - 2026-12-19

Stopped at `None`: `FileExistsError: [WinError 183] Cannot create a file when that file already exists: 'C:\\Users\\Test\\Desktop\\prabhat\\MTP_NEW\\results\\o3_raw_rotation_aug_31r_ws_r1\\stage_gate'`. Partial output preserved at `results/o3_raw_rotation_aug_31r_ws_r1`; targets remain closed and T08 stays open.


## Raw-axis rotation gate failure detail - 2026-12-19

The documented launch command was run once after verifying that `results/o3_raw_rotation_aug_31r_ws_r1` and its supervisor logs did not exist, no Python queue process or active queue status was present, and 444,159,389,696 bytes were free (minimum 1,480,635,730). The built-in synthetic test suite passed 4/4 and source preflight passed for folds 2/5/15 (15 source clients per fold, zero target access). The runner then stopped before smoke/recovery/replay/aggregation or any full job: `run_matrix` had already created `stage_gate`, and `_run_source_gates` failed trying to create that directory again with `exist_ok=False` (`FileExistsError`). Status is `failed`, 0/27 jobs, 0/837 rounds, and the jobs folder is empty. Preserve diagnostics in `results/o3_raw_rotation_aug_31r_ws_r1/status.json`, `failure.json`, `source_preflight.json`, and the supervisor stdout/stderr logs. Do not retry this queue until a new handoff authorizes a code fix and fresh output path. Targets remain closed; T08 stays open.


## Raw-axis rotation augmentation 27-job queue r2 - RUNNING - 2026-12-19

Supervisor PID 51084 passed synthetic exact-recovery, source, smoke, replay and aggregation gates. Training output: `results/o3_raw_rotation_aug_31r_ws_r2`; 27 jobs will run sequentially. Targets remain closed; T08 stays open.

## Raw-axis rotation augmentation r2 startup heartbeat - 2026-12-19

Supervisor PID 51084 is detached and remains `running` in `results/o3_raw_rotation_aug_31r_ws_r2/status.json`. All stage gates passed (`stage_gate_receipt.json`: passed; synthetic suite 4/4; three source smoke/recovery/replay checks passed; three round-one aggregation checks passed; zero target evaluations and `heldout_test_npz_opened: false`). The first full job is `raw_rotation_aug__centralized__fold_02__seed_13`. Its heartbeat advanced from round 0 at 10:52:02 to round 1 at 10:52:41 (Unix timestamp 1797657761.58). Full queue estimate is about 12 hours. The 27-job queue is continuing sequentially; final 837-round audit is pending. Targets remain closed; T08 stays open.


## Raw-axis rotation augmentation 27-job queue r2 - COMPLETE - 2026-12-19

Completed 27/27 jobs (837 rounds); all independent audits passed. Results: `results/o3_raw_rotation_aug_31r_ws_r2`; targets remain closed and T08 stays open.

## Raw-axis rotation augmentation r2 independent completion audit - 2026-12-21

Read-only verification of the completed queue: `status.json` reports `complete`, 27/27 jobs, 837/837 rounds, and zero target evaluations. `matrix_summary.json` reports `passed: true`, 27 jobs, 837 rounds, zero target evaluations, `heldout_test_files_opened: false`, and T08 open. Independently inspected every job folder: 27/27 `independent_audit.json` files passed; each has 31 round records, best.pt and latest.pt, and one expected checkpoint pair; all audits report zero target evaluations. No bad jobs. Queue duration from recorded start/completion timestamps: about 11 h 33 min. Results remain in `results/o3_raw_rotation_aug_31r_ws_r2`. Targets remain closed; T08 stays open.

## TRI-HAR/raw-vector RMS source matrix - GATES PASSED, SMOKE RUNNING - 2026-12-21

Implemented `experiments/t13_comparators/tri_har_rms.py` and `tri_har_rms_audit.py`; three synthetic source-matrix/scaling/rotation tests pass. Pinned TRI-HAR sources and the 18-cell matrix passed verification. Source-only fold scaling matches `current_ssm_source.json` within 1.8e-15; folds 2/5/15 each use 15 training subjects and exclude held-out/validation subjects from scaling. GPU author/adapter logits and gradient parity passed at atol 1e-6; fixed per-location rotation invariance and scalar-scale commutation passed; exact interrupted-step recovery passed for both models. Batch-64 peak allocation: SSM 377.2 MiB; TRI-HAR FP64 1,778.2 MiB. No target evaluation or held-out test NPZ access.

Detached supervisor PID 40220 is running six four-epoch smoke jobs in `results/tri_har_rms_source_ws_r1/smoke`. SSM fold-2 seed-13 smoke completed and its selected-prediction replay passed. TRI-HAR fold-2 seed-13 is in its first epoch; at 19:10 it had not yet emitted an epoch checkpoint. GPU is active with no reported exception or OOM. Full 18-job queue remains gated on all six smoke audits. The supervisor log files are `results/tri_har_rms_source_ws_r1.supervisor.log` and `.supervisor.err.log`. Targets remain closed; T08 stays open.

Clarification for the preceding entry: the six smoke jobs run sequentially. At the recorded status, 1/6 had completed and passed replay; the second was active and four had not started.

## TRI-HAR/raw-vector RMS source matrix - PAUSED BY USER - 2026-12-21

The user requested no training while another model is training. I stopped our detached supervisor (PID 40220; launcher PID 48108), so it cannot start the full queue. The full 18 jobs were never launched. At pause, 1/6 smoke jobs passed: `ssm_none_clean__fold_02__seed_13` completed four epochs and its selected source-validation replay passed. The sequential `trihar_locwise__fold_02__seed_13` smoke had started its first epoch but had not written an epoch checkpoint. Remaining smoke jobs did not start. Existing gate/recovery/memory evidence, logs, completed SSM smoke artifacts, and the partial TRI-HAR job manifest/config/normalization/initialization files are preserved under `results/tri_har_rms_source_ws_r1`; `status_before_user_pause.json` preserves the previous supervisor status and `pause.json` records this stop. No target access occurred. Do not resume or launch training until the user authorizes it. Targets remain closed; T08 stays open.

## TRI-HAR/raw-vector RMS restart r2 - GATED PREFLIGHT RUNNING - 2026-12-23

Per the user's restart instruction, the paused r1 output remains preserved and this clean run uses `results/tri_har_rms_source_ws_r2`. Detached supervisor PID 44136 (launcher PID 43932) started once. It is in source preflight; no smoke/full jobs have started. Current active handoff is unchanged: frozen 18 jobs, source-only, batch 64, 31 epochs. The shared device lock was free and no Python trainer was active at launch. Targets remain closed; T08 stays open.

## TRI-HAR/raw-vector RMS restart r2 - SMOKE RUNNING - 2026-12-23

The r2 source-only folds/scaling, GPU parity, exact recovery for both models, and batch-64 memory gates passed. Six four-epoch smoke jobs are running sequentially in `results/tri_har_rms_source_ws_r2/smoke`; full training has not launched. The SSM fold-2 seed-13 smoke completed its four epochs with advancing checkpoints and selected-prediction replay. The TRI-HAR fold-2 seed-13 job is active but has not completed epoch 1; worker heartbeat advances. GPU is at 90 C and 100% utilization, so a reliable full-queue ETA is not yet measurable. Supervisor PID 44136 (launcher 43932); logs are `results/tri_har_rms_source_ws_r2.supervisor.log` and `.supervisor.err.log`. No target evaluation or held-out test NPZ access. Preserve paused r1. Targets remain closed; T08 stays open.

## TRI-HAR/raw-vector RMS restart r2 - SMOKE HEARTBEAT UPDATE - 2026-12-23

At 17:44 local, the sequential smoke remains on `trihar_locwise__fold_02__seed_13`, epoch 0. The supervisor heartbeat has continued to advance (latest timestamp 1798028086.12); worker PID 44136 is responsive with increasing CPU time. No failure is recorded, but the first TRI-HAR epoch has not checkpointed after starting at 17:27. GPU is 89 C / 100% utilization. Thus the smoke gate has not passed and the 18-job full queue remains unlaunched. No bypass or parallel training was started. Preserve all r2 and r1 evidence; targets closed, T08 open.

## TRI-HAR/raw-vector RMS restart r2 - PRELIMINARY RUNTIME MEASUREMENT - 2026-12-23

Current smoke timing, using completed four-epoch jobs only: SSM averages 45.9 seconds/epoch across folds 2 and 5; TRI-HAR fold-2 averages 2,816.5 seconds/epoch. Extrapolating these measured times across the 18-job, 31-epoch matrix (9 jobs per model) gives about 221.8 hours (9.2 days) for full training, or about 255.1 hours (10.6 days) with 15% overhead. This is preliminary because only one TRI-HAR fold has completed; the supervisor will record the full measured estimate after all six smoke jobs and audits pass. Full training remains gated and has not launched.

## TRI-HAR/RMS r2 one-time runtime diagnostic - PAUSED FOR ASTRA REVIEW - 2026-12-23

### Stop and execution inventory

The r2 runner is paused and cannot transition to full training. The launcher was PID 43932 (`Prabhat\Scripts\python.exe`) and the status-file supervisor/worker was child PID 44136 (`C:\Users\Test\AppData\Local\Programs\Python\Python311\python.exe`). Both are confirmed exited. The runner has no signal handler, cooperative stop file, or main window, so no graceful stop path was available; only these two identified run processes were terminated. The pre-stop status is preserved as `results/tri_har_rms_source_ws_r2/status_before_user_pause.json`; `stop.json` records the stop. `jobs/` is empty and `completed_jobs` is 0: no full job started.

Launch command: `.\Prabhat\Scripts\python.exe -m experiments.t13_comparators.tri_har_rms --launch` (started detached with stdout/stderr files beside the output folder). Runtime fingerprint: NVIDIA RTX A2000 12GB, CUDA 12.1, PyTorch 2.5.1+cu121. The TRI-HAR LocWise model and SSM model both executed on CUDA; TRI-HAR parameters and input batches were float64, SSM was float32, batch size 64. There is no CPU fallback in the runner. Source windows were loaded and indexed in CPU tensors, then each batch, availability mask and labels were copied synchronously to CUDA (`non_blocking=False`) before GPU model/gradient/optimizer work. The launcher path and worker executable differ as listed above.

Fold 2 had 25,038 training windows, 392 batches per epoch (391 full batches plus 14 windows). Fold 5 had 24,932 windows, 390 batches (389 full plus 36 windows). Smoke used four complete epochs, with no batch cap. Completed: 3/6 smoke jobs and 12 epochs: SSM fold 2, SSM fold 5, TRI-HAR fold 2. Interrupted: TRI-HAR fold 5, during epoch 1 before an epoch checkpoint. Not started: both fold-15 smoke jobs. The three completed jobs retain best/latest checkpoints, epoch logs, predictions and job summaries. The interrupted job retains config, initialization digest, normalization and source manifest; no best/latest checkpoint was written for its unfinished epoch.

### Available timing and memory evidence

`epochs.jsonl` records one wall-time value per full epoch. That value combines training batches, ideal source validation, best/latest checkpoint handling, and epoch logging; it does not split those phases. Per-batch training time, validation time and checkpoint-write time were not independently measured. Job setup/model construction occurs before the job timer and is not separately timed. `job_summary.elapsed_seconds` includes the epoch totals plus selected-checkpoint reload/replay and associated work; its excess over epoch totals is a combined post-epoch figure, not an isolated replay measurement. Independent `audit_job` runs after that timer and has no recorded duration.

| Model/fold | Completed epoch timing | Total epoch time | Job elapsed | Post-epoch combined | Batches per epoch | Effective epoch seconds / train batch* |
|---|---:|---:|---:|---:|---:|---:|
| SSM FP32 / fold 2 | 4 epochs, mean 40.068 s | 160.273 s | 160.806 s | 0.532 s | 392 | 0.102 s |
| SSM FP32 / fold 5 | 4 epochs, mean 51.599 s | 206.397 s | 207.119 s | 0.722 s | 390 | 0.132 s |
| TRI-HAR FP64 / fold 2 | 4 epochs, mean 2,816.477 s | 11,265.908 s | 11,312.692 s | 46.783 s | 392 | 7.185 s |
| TRI-HAR FP64 / fold 5 | 0 completed | unavailable | unavailable | unavailable | 390 expected | unavailable |

\*These divisions allocate whole-epoch time across the number of training batches; they are not measured training-batch latencies because validation and checkpointing are included. The 4 recorded epoch observations per completed job cover 1,568 training batches for each fold-2 job and 1,560 for SSM fold 5; no per-batch durations were saved.

The isolated batch-64 memory gate reset CUDA peak counters and measured 377.245 MiB for SSM and 1,778.171 MiB for TRI-HAR. Smoke epoch records all say 2,223.835 MiB, but the training loop did not reset peak counters between jobs/epochs; that repeated value is process-wide carried peak data and cannot be attributed to each smoke model. Live operator samples saw 98–100% GPU utilization and about 89–90 C while TRI-HAR ran; no utilization time series was persisted.

### ETA arithmetic and limits

The earlier 221.829-hour estimate used the available smoke timings as follows:

- TRI-HAR: fold 2 only, 2,816.477 s/epoch x 31 epochs x 9 jobs = 785,797.1 seconds = 218.277 h.
- SSM: mean of fold 2 (40.068 s/epoch) and fold 5 (51.599 s/epoch) = 45.834 s/epoch; x 31 epochs x 9 jobs = 12,787.6 seconds = 3.552 h.
- Total: 218.277 + 3.552 = 221.829 h (about 9.24 days).
- 15% allowance: 221.829 x 0.15 = 33.274 h; total with allowance = 255.103 h (about 10.63 days).

Each timing came from four complete, uncapped smoke epochs. TRI-HAR timing came only from fold 2; the SSM estimate averaged folds 2 and 5. The extrapolation assumes those timings represent all three folds and all seeds, which is unverified. Epoch timing already includes that epoch's source validation and checkpoint handling exactly once. Setup and independent audit are not included in the base 221.829 h; replay is only in the small post-epoch difference and was not itemized. The 15% is an arithmetic buffer, not a separately measured setup/audit estimate. No setup or audit duration was added twice.

### Slowdown evidence, not attribution

Measured facts: TRI-HAR fold-2 epoch wall time averaged 2,816.5 s versus 40.1–51.6 s for the SSM smoke; TRI-HAR runs in float64 on the RTX A2000; the batch-64 preflight peak was 1,778 MiB; utilization samples were near 100%. The current adapter sets `location_batch_chunk=64`. Its author model flattens 64 windows × 9 locations = 576 independent branches and processes them in nine chunks of at most 64. The loader keeps tensors on CPU and the loop synchronously copies data, masks and labels to CUDA for every batch. These are concrete execution-path facts, but the existing timing does not isolate their costs. The evidence cannot determine how much slowdown comes from FP64 math, nine chunked location passes, repeated host-to-device copies, validation, or another kernel/driver cost. Treat each as a possible contributor, not a proven cause.

Smallest useful follow-up, pending Astra approval: profile one representative fold-2 batch for each model using the unchanged batch size, dtype, loader and TRI-HAR chunk setting. Add ranges around host-to-device copies, forward (including the nine TRI-HAR chunks), backward and optimizer step; use synchronized CUDA events/PyTorch profiler and record peak memory. This would separate transfer from model compute and show chunk/operator costs without changing the training protocol. It has not been run. No benchmark, smoke restart, precision/batch change or full training was performed for this diagnostic. Targets remain closed; T08 stays open.

## TRI-HAR bounded batch profile r1 - COMPLETE - 2026-12-23

Ran once: `.\Prabhat\Scripts\python.exe -m experiments.t13_comparators.tri_har_batch_profile results/tri_har_batch_profile_ws_r1 --test-activation-memory`. Exit code 0 on the RTX A2000 12GB. This diagnostic used one fold-2 source batch (64 windows) and disposable models. It did not resume smoke or full training; r2 remains `paused_pending_astra_review`, full jobs remain 0, targets stayed closed and T08 open.

All exact comparisons passed for SSM baseline versus combined parameter-finiteness check (`model`, `optimizer`, `logits`, `rng` all true), and for TRI-HAR baseline versus combined check (same four true). The TRI-HAR saved-activation variant also matched those four exactly and reported `changed_state_keys: []`. It did not OOM. Artifacts: `results/tri_har_batch_profile_ws_r1/ssm_none_clean.json`, `trihar_locwise.json`, and `saved_activations.json`.

Synchronized single-batch phase timings (seconds; original check vs combined device-side check):

| Model/trial | Copy/cast | Forward + loss | Backward + clip | Adam | Finiteness | Peak allocated |
|---|---:|---:|---:|---:|---:|---:|
| SSM FP32 original | 0.000752 | 0.288951 | 0.127733 | 0.019644 | 0.008581 | 377.837 MiB |
| SSM FP32 candidate | 0.000457 | 0.025064 | 0.069383 | 0.005988 | 0.007772 | 384.618 MiB |
| TRI-HAR FP64 original | 0.001477 | 1.604077 | 3.576142 | 0.018581 | 0.009179 | 1,776.212 MiB |
| TRI-HAR FP64 candidate | 0.002897 | 1.541211 | 3.564612 | 0.018391 | 0.007082 | 1,776.909 MiB |
| TRI-HAR saved activations | 0.001188 | 3.609669 | 2.567440 | 0.018335 | 0.006618 | 11,411.703 MiB |

The saved-activation allocation was about 11.97 GB decimal of the A2000’s 12 GB class capacity and completed without OOM, leaving little headroom. Its forward time rose while backward time fell; total step time did not improve in this single trial. Do not enable it for production from this diagnostic alone.

Cold/warm caveat: these are single sequential trials, not warmed repeats. SSM original forward time (0.289 s) is far above candidate (0.025 s), consistent with cold-start/cache effects; therefore the apparent phase speedup is not a reliable steady-state comparison. TRI-HAR original/candidate are closer, but still one observation each. The combined finite check reduced the measured finite-check phase slightly, but no production change is justified from this sample. Before adoption, request a warmed repeat, then require full source-validation parity/replay and exact recovery evidence. No repeat or training was run here.


## RMS-to-FedHealth2 sequential queue - LAUNCHED - 2026-12-23

Supervisor PID 49188 started once in `results/rms_fedhealth2_sequence_ws_r1` with a 20-hour combined wall cap. Stage A is SSM raw-vector RMS (9 jobs); Stage B starts automatically only after Stage A's independent audit passes. TRI-HAR remains paused; targets are closed; T08 stays open.


## RMS-to-FedHealth2 sequential queue - STOPPED - 2026-12-23

Stopped in stage `ssm_rms` after 64.7 seconds: CalledProcessError(1, ['C:\\Users\\Test\\Desktop\\prabhat\\MTP_NEW\\Prabhat\\Scripts\\python.exe', '-u', '-m', 'experiments.t13_comparators.ssm_rms_only', '--output', 'C:\\Users\\Test\\Desktop\\prabhat\\MTP_NEW\\results\\rms_fedhealth2_sequence_ws_r1\\ssm_rms']). Preserved output: `results/rms_fedhealth2_sequence_ws_r1`. No automatic retry. TRI-HAR remains paused; targets stay closed; T08 stays open.

## RMS-to-FedHealth2 r1 failure detail - preserved, no retry - 2026-12-23

The single supervisor stopped after 64.7 seconds in Stage A, before any of the nine 31-epoch RMS jobs. The stage's source-fold, RMS probe, exact-recovery and reused fold-2/fold-5 SSM smoke gates had passed. Its fresh fold-15 four-epoch smoke began, completed its first train/validation pass and wrote `best.pt`, then stopped when saving the selected validation prediction: `FileNotFoundError` because `ssm_rms_only._save_predictions` did not create the parent `predictions/` directory. No `latest.pt` or completed epoch log exists for that partial fold-15 smoke. Stage A emitted no `stage_audit.json`; Stage B never started. No target evaluation occurred.

Supervisor PID 49188 and stage worker PID 15580 exited; launcher PID 48544 also exited. Root status is `stopped`, Stage A status is `stopped`, full completed jobs = 0, and the partial evidence remains under `results/rms_fedhealth2_sequence_ws_r1`. No automatic retry was made. TRI-HAR remains paused, targets closed and T08 open.


## RMS-to-FedHealth2 sequential queue - LAUNCHED - 2026-12-23

Supervisor PID 58984 started once in `results/rms_fedhealth2_sequence_ws_r2` with a 20-hour combined wall cap. Stage A is SSM raw-vector RMS (9 jobs); Stage B starts automatically only after Stage A's independent audit passes. TRI-HAR remains paused; targets are closed; T08 stays open.


## RMS-to-FedHealth2 sequential queue - STOPPED - 2026-12-23

Stopped in stage `personalized` after 13370.9 seconds: CalledProcessError(1, ['C:\\Users\\Test\\Desktop\\prabhat\\MTP_NEW\\Prabhat\\Scripts\\python.exe', '-u', '-m', 'experiments.o3_source_smoke.fedhealth2_personalized', '--output', 'C:\\Users\\Test\\Desktop\\prabhat\\MTP_NEW\\results\\rms_fedhealth2_sequence_ws_r2\\personalized']). Preserved output: `results/rms_fedhealth2_sequence_ws_r2`. No automatic retry. TRI-HAR remains paused; targets stay closed; T08 stays open.


## FedHealth2 personalized Stage B - LAUNCHED - 2026-12-24

Stage A r2 receipt passed for nine jobs. Launching only Stage B once in `results/fedhealth2_personalized_ws_r3`; supervisor PID 47272; remaining shared budget 58629.1 s. TRI-HAR remains paused, targets closed, T08 open.


## FedHealth2 personalized Stage B - STOPPED - 2026-12-24

Stage B stopped without retry: CalledProcessError(1, ['C:\\Users\\Test\\Desktop\\prabhat\\MTP_NEW\\Prabhat\\Scripts\\python.exe', '-u', '-m', 'experiments.o3_source_smoke.fedhealth2_personalized', '--output', 'C:\\Users\\Test\\Desktop\\prabhat\\MTP_NEW\\results\\fedhealth2_personalized_ws_r3']). Preserve partial evidence in `results/fedhealth2_personalized_ws_r3` if created. TRI-HAR paused, targets closed, T08 open.

## FedHealth2 personalized Stage B - failure details - 2026-12-24

All six adapter tests passed before launch. The Stage A r2 receipt and Stage B reference preflight passed. The 5-round fold-2/seed-13 smoke wrote `smoke/fold_02_seed_13/latest.pt`, `recovery_round4.pt`, `recovery_round5.pt`, and `rounds.jsonl`. Smoke replay then failed while writing `smoke/fold_02_seed_13/predictions/client_01.npz`: `FileNotFoundError` because the `predictions/` parent directory was absent when `_audit_personalized_smoke` called `common.evaluate_part`. The smoke/replay gate therefore did not pass; no smoke audit or recovery receipt was produced, and **0 of 9 full personalized jobs started**. Root `status.json` is `stopped`, `completed_jobs: 0`, `target_evaluations: 0`. Supervisor PID 47272 and stage PID 40424 were confirmed exited. Partial smoke and preflight evidence is preserved in `results/fedhealth2_personalized_ws_r3`; r1 and r2 remain preserved. No retry or code change was made. TRI-HAR remains paused, targets closed, T08 open.

## FedHealth2 personalized Stage B r4 - launch - 2026-12-24

The full seven-test adapter suite and the fresh-directory replay regression both passed. The r2 Stage A receipt passed validation; r2 is stopped with only `ssm_rms` complete. r3 is stopped with zero full jobs and zero target evaluations. r4 was confirmed absent. No Python trainer process was active. The RTX A2000 reported 5% utilization and 747 MiB/12282 MiB allocated (desktop/system GPU contexts visible; no Python trainer). Starting the authorized Stage B-only wrapper once. It reuses Stage A and will stop unless the reference, source checks, five-round GPU recovery and prediction replay pass. TRI-HAR remains paused; targets closed; T08 open.

r4 live update: runner PID 13836 is in `preflight` in `results/fedhealth2_personalized_ws_r4/status.json`; expected jobs = 9, completed jobs = 0, target evaluations = 0. Source checks and five-round recovery/replay are still in progress. No full personalized job is reported as started yet.

r4 gate transition: `results/fedhealth2_personalized_ws_r4/status.json` now reports `state: running`, `gates_passed: true`, `current_job: fold_02_seed_13`, `completed_jobs: 0`, and `target_evaluations: 0`. `smoke_audit.json` and the smoke independent replay audit are present. The runner is now proceeding with the nine personalized jobs under the remaining shared deadline; this is the first full-job startup.

r4 startup verification: full job `fold_02_seed_13` is training. `heartbeat.json` advanced to round 2/31 at 1798084655.86 under PID 13836; `latest.pt` was written/updated (28,731,305 bytes at 09:27:35). Root status remains `running`, jobs completed = 0, target evaluations = 0. GPU was active (50%, 1470 MiB, 89 C) during the sampled step.

r4 progress: `fold_02_seed_13` completed all 31 rounds. Its `best.pt`, `latest.pt`, `metrics.json`, `job_summary.json`, and `independent_audit.json` are present; root status advanced to `completed_jobs: 1` and `current_job: fold_02_seed_29`. Target evaluations remain zero. The sequential queue continues under PID 13836.

r4 progress: `fold_02_seed_29` completed 31 rounds and has `best.pt`, `latest.pt`, and `independent_audit.json`. Root status advanced to 2/9 completed and `current_job: fold_02_seed_47`. Target evaluations remain zero; queue PID 13836 continues sequentially.

Session note: this is a foreground long-running runner in the durable PowerShell command session, not a detached Windows process. Leave PID 13836 running. Current heartbeat for `fold_02_seed_47` is round 10/31; root status is 2/9 complete and target evaluations = 0.

r4 progress: `fold_02_seed_47` completed all 31 rounds and passed its independent audit; best/latest checkpoints are present. Root status advanced to 3/9 completed and `current_job: fold_05_seed_13`, whose heartbeat started at round 1/31. Target evaluations remain zero; queue PID 13836 continues.

r4 progress: `fold_05_seed_13` completed 31 rounds and passed its independent audit; best/latest checkpoints are present. Root status advanced to 4/9 completed and `current_job: fold_05_seed_29`, heartbeat round 1/31. Target evaluations remain zero; PID 13836 continues sequentially.

r4 progress: `fold_05_seed_29` completed 31 rounds and passed its independent audit; best/latest checkpoints are present. Root status advanced to 5/9 completed and `current_job: fold_05_seed_47`, heartbeat round 1/31. Target evaluations remain zero; PID 13836 continues.

r4 progress: `fold_05_seed_47` completed 31 rounds and passed its independent audit; best/latest checkpoints are present. Root status advanced to 6/9 completed and `current_job: fold_15_seed_13`, heartbeat round 1/31. Target evaluations remain zero; PID 13836 continues sequentially.

r4 progress: `fold_15_seed_13` completed 31 rounds and passed its independent audit; best/latest checkpoints are present. Root status advanced to 7/9 completed and `current_job: fold_15_seed_29`, heartbeat round 1/31. Target evaluations remain zero; PID 13836 continues sequentially.

r4 progress: `fold_15_seed_29` completed 31 rounds and passed its independent audit; best/latest checkpoints are present. Root status advanced to 8/9 completed and `current_job: fold_15_seed_47`, heartbeat round 2/31. Target evaluations remain zero; PID 13836 continues.

## FedHealth2 personalized Stage B r4 - COMPLETE - 2026-12-24

All seven tests in `tests.test_rms_personalized_adapters` passed; the fresh-directory prediction replay regression also passed individually. The Stage A receipt was reused and revalidated from `results/rms_fedhealth2_sequence_ws_r2/ssm_rms/stage_audit.json`. The r3 failure was preserved; r4 was fresh. The Stage B source reference preflight, five-round GPU recovery, smoke prediction replay and independent smoke audit passed before full training began.

The Stage B-only wrapper was run once from the project root. It invoked `python -u -m experiments.o3_source_smoke.fedhealth2_personalized --output results/fedhealth2_personalized_ws_r4`, under runner PID 13836, and completed with exit code 0. All nine personalized jobs ran sequentially for 31 rounds each and passed their independent audits. Final `status.json` says `state: complete`, `completed_jobs: 9`, `expected_jobs: 9`, `gates_passed: true`, and `target_evaluations: 0`. Final read-only verification confirmed nine independent audit files, nine best/latest checkpoint pairs, 31 round records per job, the passing stage receipt, and passing smoke audit. The wrapper reported 58,315.25 seconds remaining at completion. Runner PID 13836 exited after completion.

Outputs are preserved under `results/fedhealth2_personalized_ws_r4`; Stage A remains reused from r2; r1, r2 and failed r3 evidence remain preserved. TRI-HAR remains paused, targets closed and T08 open.

## Uniform-peer smoke r1 - STOPPED - 2026-12-24

All ten tests passed. Ran only `python -u -m experiments.o3_source_smoke.uniform_peer_smoke`; it exited nonzero after 282.219 seconds. The smoke stopped during warm-up parity before round-four receiver aggregation, round-five recovery, or prediction replay. `failure.json` reports an assertion mismatch: 6/4608 elements, greatest absolute difference 2.384185791015625e-07, at `rtol=1e-7`/`atol=1e-12` (as shown in the error). Partial config, source manifest, normalization, three-round history and uniform weights are preserved in `results/fedhealth2_uniform_peer_smoke_ws_r1`. No receipt was produced; zero full jobs launched and no target evaluation. No retry or threshold change. Nine-job queue remains pending; targets closed, TRI-HAR paused, T08 open.

## Uniform-peer smoke r2 - COMPLETE, smoke only - 2026-12-24

Preserved failed r1. All 11 tests passed. Ran only `python -u -m experiments.o3_source_smoke.uniform_peer_smoke`; exit code 0. Verified `results/fedhealth2_uniform_peer_smoke_ws_r2/smoke_audit.json`: `passed=true`, five rounds, warm-up checks all true, 15/15 round-four receivers verified, exact round-five recovery checks all true, and deterministic prediction replay for all 13 available known clients. The receipt records `full_jobs_started=0` and `target_evaluations=0`. Elapsed time: 375.75 seconds. Artifact bytes before receipt: 63,294,032; final folder total: 63,374,733 bytes across 35 files. Nine-job queue remains pending. Targets closed, TRI-HAR paused, T08 open.

## Uniform-peer full queue r1 - LAUNCHED - 2026-12-24

All 13 tests passed. Started `python -u -m experiments.o3_source_smoke.uniform_peer_full` once in fresh `results/fedhealth2_uniform_peer_full_ws_r1`. Runner PID 57416; first job fold 2 seed 13, heartbeat round 1/31. Reuses the passed uniform smoke and archived similarity/FedBN controls. Queue is sequential and source-only; target evaluations remain zero. TRI-HAR paused, targets closed, T08 open.

## Permuted-peer smoke r1 - COMPLETE - 2026-12-24

All 17 tests passed. The output folder was absent, so ran the authorized python -u -m experiments.o3_source_smoke.permuted_peer_smoke once. Receipt 
esults/fedhealth2_permuted_peer_smoke_ws_r1/smoke_audit.json passed: 5 rounds, 15/15 round-four receivers, 13 known-client replay checks, 0 full jobs and 0 target evaluations. Elapsed 376.93700000003446 seconds; current folder artifacts: 37 files, 63378184 bytes. Preserved all output. Stop for full-run approval; no full queue launched. Targets closed, TRI-HAR paused and T08 open.

## Permuted-peer 36-job full queue r1 - LAUNCHED - 2026-12-24

All 17 prescribed tests passed. The passed permuted-peer five-round smoke receipt was reused; no duplicate runner was active and the full r1 output was fresh. Ran `python -u -m experiments.o3_source_smoke.permuted_peer_full` once. Runner PID 56776; status is `running`, expected jobs 36, completed 0, current job fold 2 / seed 13 / assignment 1, target evaluations 0. Output: `results/fedhealth2_permuted_peer_4x9_ws_r1`. Sequential source-only queue; TRI-HAR paused, targets closed, T08 open.

## Masked reconstruction paired smoke - COMPLETE - 2026-12-25

Both tests passed (`tests.test_reconstruction_smoke`). Ran only `python -u -m experiments.o3_source_smoke.reconstruction_smoke`; exit 0. Pre-GPU inventory verified all 36 permuted-peer jobs, each with best/latest fixed-final checkpoints, matching identity, 31-round history, and exact client-model equality. Inventory saved at `results/ssm_masked_reconstruction_smoke_ws_r1/checkpoint_inventory.json`.

The fold-2, seed-13 source-only paired smoke receipt passed in 15.906 s. Starting classification losses matched exactly (3.6556110382); masks matched. Decoder gradient was zero for masked-CE control and nonzero (0.00426132046) for reconstruction arm. Both arms passed exact step-two recovery and deterministic source-validation logits. `target_evaluations=0`, `full_jobs=0`. Output contains 9 files totaling 7,931,498 bytes. Receipt: `results/ssm_masked_reconstruction_smoke_ws_r1/smoke_audit.json`. No full reconstruction queue launched; stop for review. Targets closed, TRI-HAR paused, T08 open.

## Masked reconstruction full queue r1 - LAUNCHED - 2026-12-25

All four tests passed. Reused the passing `results/ssm_masked_reconstruction_smoke_ws_r1/smoke_audit.json`; full output path was fresh and no Python trainer was active before launch. Ran `python -u -m experiments.o3_source_smoke.reconstruction_full` once. Runner PID 31696. Status is running, 0/18 jobs completed, target evaluations 0; current cell fold 2, seed 13, masked-CE arm. Output: `results/ssm_masked_reconstruction_full_ws_r1`. The authorized 18-job queue is sequential under the 20-hour cap. TRI-HAR paused, targets closed, T08 open.

## Masked reconstruction checkpoint inventory - COMPLETE - 2026-12-28

Ran `.\Prabhat\Scripts\python.exe -m experiments.o3_source_smoke.reconstruction_inventory` once; exit code 0. Read back `results/ssm_masked_reconstruction_checkpoint_review_ws_r1/inventory.json`: `passed=true`, 18 completed pairs, 36 checkpoint file records, `target_evaluations=0`. Inventory JSON size is 8,287 bytes. No training or target evaluation was run. TRI-HAR remains paused and T08 open.

## Objective 3 coverage reconciliation - COMPLETE - 2026-12-28

Ran the read-only inventory once into `results/o3_scope_workstation_r1`. Compared its `coverage.csv` and `summary.json` with `docs/reviews/o3_scope_local_r1`: both summaries are identical; each has 144 planned cells and 108 audited current SSM cells (36 no-graph counterparts, 108 graph cells with control-only evidence). Both CSVs have 144 rows, identical cell identities and zero row differences. The standard-layout scan found zero legacy full-config candidates. It opened no target files and started no training.

Known archive outside that scan's expected config layout: `results/t11_workstation_r2/full`, including flat job paths such as `jobs/ssm__graph_repair__subject_2__seed_13` (also corresponding `old__graph_repair__...` paths). These are candidate legacy graph-run locations, not evidence certified by this inventory; the scanner's expected layout is `jobs/ARM/METHOD/subject_NN/seed_N/config.json`, which does not match the flat T11 job layout. The T11 archive is documented as a separate completed 90-job archive in the existing review notes. No target artifacts were inspected for this reconciliation. TRI-HAR remains paused and T08 open.

## Physical-graph FedAvg smoke r1 - COMPLETE - 2026-12-28

Both `tests.test_physical_fedavg_smoke` tests passed. Ran only `python -u -m experiments.o3_source_smoke.physical_fedavg_smoke`; exit 0. Receipt `results/o3_physical_fedavg_smoke_ws_r1/smoke_audit.json` passed for two rounds. It records all 15 source-client sample counts, active sender delta 0.4388235 and masked/unavailable sender delta 0, exact round-two recovery, and exact source-validation prediction replay. `full_jobs=0`, `target_evaluations=0`; elapsed 150.266 seconds. Saved manifest, round-one/latest/replay checkpoints, source-ideal predictions and receipt. Stop at smoke for review; no full queue. TRI-HAR paused and T08 open.

## Physical-graph FedAvg full-queue request - BLOCKED - 2026-12-28

The requested full launch could not proceed from the current synced handoff. `Astra_to_Luna.md` still has the active heading `fixed physical graph FedAvg smoke only` and explicitly requires review of all nine matched no-graph FedAvg source references and a frozen comparison before any 31-round launch. In this checkout, `experiments/o3_source_smoke/physical_fedavg_full.py` and full-queue tests are absent; only the passed smoke runner/test exist. The requested fresh output path remains absent. No full training was started. The passed smoke remains preserved at `results/o3_physical_fedavg_smoke_ws_r1`; target evaluations remain zero. No test command for a full runner was available to run. Need the updated authorized handoff, matched-control review, runner and four tests before launch. TRI-HAR paused, targets closed, T08 open.

## Physical-graph FedAvg full queue r1 - LAUNCHING - 2026-12-28

The active nine-job handoff is present. All four prescribed tests passed. The two-round smoke receipt at `results/o3_physical_fedavg_smoke_ws_r1/smoke_audit.json` passed with zero full jobs and zero target evaluations. The full output folder `results/o3_physical_fedavg_full_ws_r1` is fresh and no Python trainer process was active. RTX A2000 showed 9% utilization and 1669 MiB allocated by non-Python desktop/system processes. Starting the authorized queue once with `python -u -m experiments.o3_source_smoke.physical_fedavg_full`. TRI-HAR paused, targets closed, T08 open.

## Physical-graph FedAvg full queue r1 - STOPPED - 2026-12-28

The four tests passed and the launch command was run once. The runner stopped on its first cell before training: `ValueError: Source manifest mismatch` at archived reference `results/o3_ssm_source_pilot_31r_ws_r1/fold_02/fedavg`. Root status is `stopped`, `completed_jobs=0`, `target_evaluations=0`, current job fold 2 seed 13. Partial status is preserved in `results/o3_physical_fedavg_full_ws_r1/status.json`; no job checkpoints or epoch records were created. No retry was made. Requested 279 rounds, checkpoint pairs and paired audits were not produced. TRI-HAR paused, targets closed, T08 open.

## Physical-graph FedAvg full queue r1 - STOPPED - 2026-12-28

The updated active full handoff was present. All four tests passed; the passed smoke and archived controls were available; output path was fresh. Launched `python -u -m experiments.o3_source_smoke.physical_fedavg_full` once. It stopped before any training on fold 2, seed 13: `ValueError: Source manifest mismatch: results/o3_ssm_source_pilot_31r_ws_r1/fold_02/fedavg`. Root status is `stopped`, completed jobs 0, target evaluations 0. Preserved `results/o3_physical_fedavg_full_ws_r1/status.json`; no epoch records, job checkpoints or paired audits were created. No retry. The requested 279 rounds and nine pairs remain incomplete. TRI-HAR paused, targets closed, T08 open.

## Physical-graph FedAvg full queue r2 - LAUNCHING - 2026-12-28

All five prescribed tests passed, including `test_real_source_manifests_and_client_order` across all nine controls. The passed smoke receipt was reused; r1 remains preserved; r2 was fresh. No Python trainer was active. Starting the full queue once via `python -u -m experiments.o3_source_smoke.physical_fedavg_full`. Targets closed, TRI-HAR paused, T08 open.

r2 launch update: Runner process PID 36716 is active. First cell `fold_02_seed_13` has entered round 1/31; `round1_aggregation_check.json`, `best.pt`, `latest.pt`, heartbeat, and aggregation evidence are present. Root status remains running, completed jobs 0, target evaluations 0. The archived source-manifest gate passed for this first cell.

## Physical-graph FedAvg full queue r2 - COMPLETE - 2026-12-28

The five-test gate passed, including the nine-control source-manifest/client-order check. The r2 full queue completed with exit 0. Final status: `complete`, 9/9 jobs, zero target evaluations. `stage_audit.json` passed with 279 rounds. Independent file check confirmed nine `best.pt`/`latest.pt` pairs, nine `paired_audit.json` files, 31 round records per job (279 total), and `paired_results.json`. Equal-fold mean physical-minus-no-graph latest source-ideal macro-F1 delta: -0.031639; fold deltas: fold 2 -0.008918, fold 5 -0.021377, fold 15 -0.064623. Outputs preserved in `results/o3_physical_fedavg_full_ws_r2`; failed r1 remains preserved. Targets closed, TRI-HAR paused, T08 open.

## Physical-graph FedBN smoke r1 - COMPLETE - 2026-12-28

Both prescribed tests passed. Ran only `python -u -m experiments.o3_source_smoke.physical_fedbn_smoke`; exit 0. Receipt `results/o3_physical_fedbn_smoke_ws_r1/smoke_audit.json` passed for two rounds: all 15 client counts recorded; sender influence was nonzero (0.4388235) and unavailable-sender delta was zero; client-local BN keys were retained; implementation assertions verified server BN remained at initialization and weighted source BN equaled the sample-count-weighted client BN reference for every tracked key. Exact round-two recovery and source prediction replay passed. `full_jobs=0`, `target_evaluations=0`; elapsed 126.297 seconds. Saved manifest, round-one/latest/replay checkpoints, source predictions and receipt. Stop for review; no full FedBN queue. Targets closed, TRI-HAR paused, T08 open.

## Physical-graph FedBN full queue r1 - LAUNCHING - 2026-12-28

All five prescribed tests passed, including the real source-manifest/client-order check for all nine archived controls. The FedBN smoke receipt passed; output path `results/o3_physical_fedbn_full_ws_r1` is fresh; no Python trainer was active. RTX A2000 showed 13% and 1971 MiB system/desktop usage. Starting `python -u -m experiments.o3_source_smoke.physical_fedavg_full --method fedbn` once. Targets closed, TRI-HAR paused, T08 open.

FedBN r1 live update: runner PID 38704 is active. First cell `fold_02_seed_13` advanced to round 1/31 and wrote its heartbeat. Root status is running, 0/9 jobs completed, target evaluations 0. Archived source-manifest validation passed for the first cell.

## Physical-graph FedBN full queue r1 - COMPLETE - 2026-12-29

The authorized nine-job queue finished. Final `status.json` reports `state=complete`, `completed_jobs=9`, and `target_evaluations=0`. `stage_audit.json` passed with 279 rounds. Independent inventory found nine job folders, nine `best.pt`/`latest.pt` pairs, nine `paired_audit.json` files, `interaction.json`, and `paired_results.json`. Per-stage audit reports equal-fold mean physical-minus-no-graph latest source-ideal macro-F1 delta -0.031670; fold deltas: fold 2 -0.008524, fold 5 -0.022521, fold 15 -0.063965. Output preserved at `results/o3_physical_fedbn_full_ws_r1`. TRI-HAR remains paused, target evaluation was not performed, and T08 remains open.

## Half-strength physical-message FedAvg smoke r1 - COMPLETE - 2026-12-29

All three tests passed: `test_half_strength_before_encoder_and_masked_sender`, `test_neighbor_path_and_common_initialization`, and `test_two_client_checkpoint_and_prediction_replay`. Launched once with `.\Prabhat\Scripts\python.exe -u -m experiments.o3_source_smoke.half_physical_smoke`; exit code 0; elapsed 128.25 s. Receipt: `results/o3_half_physical_fedavg_smoke_ws_r1/smoke_audit.json`; its `passed` and `scale_gate_passed` fields are true, with `physical_message_scale=0.5`. The test and runner verify the half-scaled adjacency immediately before the encoder, exact zero-scale equivalence to the no-graph local encoder, active sender influence (delta 0.2114056) and masked-sender delta 0. All 15 source-client counts are in the receipt; 25,038 training windows and 1,607 source-ideal validation windows were used. Exact round-two checkpoint recovery and source-logit prediction replay passed. `full_jobs=0`, `target_evaluations=0`; held-out test data were not opened. Checkpoints and replay evidence are preserved in the fresh r1 folder. Stop at smoke for review; no full queue launched. TRI-HAR remains paused and T08 open.

## Half-strength physical FedAvg full queue r1 - LAUNCHING - 2026-12-29

All seven prescribed tests passed. The passed half-strength smoke and both nine-cell archived controls were checked by the test gates. Output `results/o3_half_physical_fedavg_full_ws_r1` was fresh; 428.75 GiB disk space was available. No Python training process was active before launch. The RTX A2000 showed 10% utilization and 1,860 MiB used by desktop/system processes. Launched once with `.\Prabhat\Scripts\python.exe -u -m experiments.o3_source_smoke.physical_fedavg_full --method fedavg --half-strength`. The runner has created the fold-2/seed-13 source manifest; root status is running, 0/9 jobs complete, target evaluations 0. Python PIDs observed: 42984 and 58992. Awaiting first round heartbeat. Targets remain closed; TRI-HAR paused; T08 open.

Half-strength queue startup verification: child PID 58992 wrote `heartbeat.json` for fold 2/seed 13, round 1, and the round-one aggregation check passed. `best.pt`, `latest.pt`, aggregation evidence and the round log are present. Root status remains running, 0/9 complete, target evaluations 0. The round-one heartbeat confirms training is advancing.

Half-strength queue progress: fold 2/seed 13 completed all 31 rounds and passed its paired audit and prediction replay. Its best/latest checkpoints, communication record, 31-round metrics, source validation predictions and `paired_audit.json` are present. Root status advanced to fold 2/seed 29, 1/9 jobs complete, target evaluations 0. No failure or retry.

Half-strength queue progress: fold 2/seed 29 completed 31 rounds and passed its paired audit/replay; `physical_message_scale=0.5` is recorded. Root status advanced to fold 2/seed 47, 2/9 jobs complete, target evaluations 0. No failure or retry.

Half-strength queue progress: fold 2/seed 47 completed 31 rounds and passed its paired audit/replay. Root status advanced to fold 5/seed 13, 3/9 jobs complete, target evaluations 0; the new cell has a round-one heartbeat. No failure or retry.

Half-strength queue progress: fold 5/seed 13 completed 31 rounds and passed its paired audit/replay. Root status advanced to fold 5/seed 29, 4/9 jobs complete, target evaluations 0; its first heartbeat is present. No failure or retry.

Half-strength queue progress: fold 5/seed 29 completed 31 rounds and passed its paired audit/replay. Root status advanced to fold 5/seed 47, 5/9 jobs complete, target evaluations 0; its round-one heartbeat is present. No failure or retry.

Half-strength queue progress: fold 5/seed 47 completed 31 rounds and passed its paired audit/replay. Root status advanced to fold 15/seed 13, 6/9 jobs complete, target evaluations 0; the new cell has a round-one heartbeat. No failure or retry.

Half-strength queue progress: fold 15/seed 13 completed 31 rounds and passed its paired audit/replay. Root status advanced to fold 15/seed 29, 7/9 jobs complete, target evaluations 0; its round-one heartbeat is present. No failure or retry.

Half-strength queue progress: fold 15/seed 29 completed 31 rounds and passed its paired audit/replay. Root status advanced to the final cell, fold 15/seed 47, 8/9 jobs complete, target evaluations 0; its round-one heartbeat is present. No failure or retry.

## Half-strength physical FedAvg full queue r1 - COMPLETE - 2026-12-29

The authorized sequential queue completed; runner exit code 0. Final `status.json` reports complete, 9/9 jobs and zero target evaluations. `stage_audit.json` passed with 279 rounds. Independent inventory confirmed nine job folders, 279 per-job round records, nine `best.pt`/`latest.pt` pairs, nine passing 31-round `paired_audit.json` files, and `strength_contrasts.json`; all nine audits record physical-message scale 0.5. `paired_results.json` is present. Equal-fold mean latest source-ideal macro-F1 contrasts: half-minus-zero = -0.018569; half-minus-unit = +0.013070. By fold, half-minus-zero: fold 2 -0.005756, fold 5 -0.014813, fold 15 -0.035139; half-minus-unit: fold 2 +0.003162, fold 5 +0.006565, fold 15 +0.029483. Outputs are preserved in `results/o3_half_physical_fedavg_full_ws_r1`. No target evaluation occurred. TRI-HAR remains paused and T08 open.

## Matched residual-repair FedAvg smoke r1 - COMPLETE - 2026-12-29

All four prescribed tests passed. Ran `.\Prabhat\Scripts\python.exe -u -m experiments.o3_source_smoke.residual_fedavg_smoke` once; exit code 0; elapsed 272.25 s. Combined receipt `results/o3_residual_fedavg_smoke_ws_r1/smoke_audit.json` passed for fold 2, seed 13, both arms, two rounds each, with zero full jobs and zero target evaluations. Both arms used the same initialization digest (`936d54970f48b5a28204bdd878d50432e5f462d439e7d839231e0880c5f0aa85`) and all 15 source-client counts matched. The initial correction was zero for both; the graph arm showed active sender delta 0.0475625, while local repair showed 0, and masked-sender delta was 0 for both. Learned projection norms were nonzero: local 0.00093743, graph 0.00090702. Exact checkpoint recovery and source-validation prediction replay passed for each arm. Checkpoints, replay files and per-arm receipts are preserved. No full queue launched. Targets remain closed, TRI-HAR paused and T08 open; stop for review.

## Matched residual-repair FedAvg full queue r1 - LAUNCHED - 2026-12-29

The six listed tests passed. Reused the passing two-arm smoke receipt. The r1 output and supervisor stdout/stderr log paths were fresh, and no Python trainer was active before launch. Started the detached supervisor once with `.\Prabhat\Scripts\python.exe -u -m experiments.o3_source_smoke.residual_fedavg_full`; `Start-Process` PID 47796; Python supervisor PID 17912. `results/o3_residual_fedavg_full_ws_r1/status.json` reports running, 0 completed, 0 failed, target evaluations 0, current job `local_repair/fold_02_seed_13`. First worker log `results/o3_residual_fedavg_full_ws_r1/local_repair/fold_02_seed_13.log` contains `fold2 fedavg round1/31 source_ideal_f1=0.02743`. The durable sequential supervisor is running detached; no second supervisor was launched. Targets remain closed, TRI-HAR paused, T08 open.

Residual queue progress: the first independent job, `local_repair/fold_02_seed_13`, completed all 31 rounds and passed its paired audit. The supervisor automatically started job two, `local_repair/fold_02_seed_29`; status is 1 completed, 0 failed, target evaluations 0. Second worker PID 14940 wrote heartbeat round 1 and its log contains `fold2 fedavg round1/31 source_ideal_f1=0.03206`. Supervisor PID 17912 remains alive. No duplicate worker or supervisor was launched.

Residual queue progress: `local_repair/fold_02_seed_29` completed 31 rounds and passed its paired audit. The supervisor automatically started job three, `local_repair/fold_02_seed_47`; status is 2 completed, 0 failed, target evaluations 0. Its worker heartbeat is at round 1 (PID 30408), with log `fold2 fedavg round1/31 source_ideal_f1=0.01030`. Supervisor PID 17912 remains alive. No duplicate launch.

Correction to the progress line above: the verified fold-2/seed-47 worker PID is 25668 (from its `heartbeat.json`), not 30408. All other reported state is unchanged.

Residual queue progress: `local_repair/fold_02_seed_47` passed its 31-round paired audit. The supervisor started `local_repair/fold_05_seed_13`; status is 3 completed, 0 failed, target evaluations 0. Worker PID 49608 wrote heartbeat round 1 and the log records `fold5 fedavg round1/31 source_ideal_f1=0.01233`. Supervisor PID 17912 remains alive.

## Residual FedAvg source-only closeout and proposed evaluation manifest - COMPLETE / REVIEW PENDING - 2026-12-30

Ran `.\Prabhat\Scripts\python.exe results/o3_residual_fedavg_closeout_ws_r1/closeout.py` once against saved source artifacts. `closeout_audit.json` passed: queue complete, 18/18 jobs, 558 rounds, 18 best/latest pairs (36 nonempty checkpoint files with SHA-256), 18 passing per-job paired/replay audits, nine fold/seed pairs, zero target evaluations, and targets not opened. The closeout script also checked each pair's 31-round history, source-only manifests, both prediction NPZs, exact source validation window metadata, argmax predictions, and fixed-33 accuracy/macro-F1 recomputation against saved metrics.

Exports are in `results/o3_residual_fedavg_closeout_ws_r1/`: `checkpoint_inventory.json`, `paired_source_comparisons.csv` and `.json` (18 rows: both checkpoint rules for all nine pairs and local-minus-no-graph, graph-minus-no-graph, graph-minus-local), `evaluation_manifest_proposed.json`, `closeout_audit.json`, and `report.md`. Equal-fold latest source deltas in percentage points: local-minus-no-graph accuracy +0.2271, macro-F1 +0.3723; graph-minus-no-graph accuracy +0.2271, macro-F1 +0.3520; graph-minus-local accuracy 0.0000, macro-F1 -0.0202. Best-checkpoint deltas: local-minus-no-graph accuracy +0.2734, macro-F1 +0.4615; graph-minus-no-graph accuracy +0.2597, macro-F1 +0.3966; graph-minus-local accuracy -0.0137, macro-F1 -0.0648.

The proposed manifest lists folds/held-out subjects 2/5/15, seeds 13/29/47, both arms and checkpoint paths, and best-by-source-validation fixed-33 macro-F1 with earliest-round tie break as primary selection. Latest is secondary. Planned placement conditions are ideal, self and induced. Induced is separately marked previously inspected and descriptive only, with references to `docs/reviews/t13_complete_20261203/decision.txt` and `docs/reviews/t11_complete_20261122/analysis.json`. The proposal is non-executable and awaits separate evaluation approval. Missing evidence before any later run: exact authorized target artifact mapping and confirmation of the condition-specific target scoring/window protocol; neither was resolved by opening target data here.

No training, target evaluation or TRI-HAR work was run. Targets remain closed, TRI-HAR paused, and T08 open. Readback check follows.

## Residual-repair target evaluation protocol proposal - READY FOR APPROVAL - 2026-12-30

Prepared `results/o3_residual_fedavg_eval_protocol_ws_r1/proposed_manifest.json` and `protocol.md` using code, review docs, the saved `fold_preflight.json`, `dataset/workstation_o1/audit.json` metadata, and the 18 source manifests only. No target `.log` or `.npz` was opened. The manifest maps all 17 expected target recordings: subject 2 ideal/self plus mutual4-7; subject 5 ideal/self plus mutual4-7; subject 15 ideal/self plus mutual5-7. Subject15 mutual4 is explicitly excluded by the frozen fold manifest. Expected condition counts are 1820/1974/8531 windows for subject2, 1859/1891/7184 for subject5 and 1485/1737/5529 for subject15 (ideal/self/induced).

Protocol: include all cached windows from each frozen recording list; preprocessing takes complete 50-sample windows at stride 25, assigns the majority activity label, drops original label 0 and maps original labels 1..33 to IDs 0..32. Keep each availability mask with its window. Use fixed-33 macro-F1 (class IDs 0..32, zero_division=0), accuracy over all eligible windows, and report 33-class support/confusion. Best checkpoints are selected only by source-ideal validation fixed-33 macro-F1, earliest round on ties; latest.pt is a secondary round-31 sensitivity. Both arms use the identical ordered `(subject, condition, recording, window_start)` windows, labels, availability masks, and the shared saved fold-specific source-training mag_dot normalization. That normalization matched across arms and seeds for all three folds. Pair graph-minus-local within fold/seed/condition, average seeds within each held-out subject, then report the equal-weight mean of the three subject summaries. The three subjects are the independent units.

Induced results are explicitly previously inspected and descriptive only. The manifest does not treat induced comparisons as untouched confirmatory evidence; T08 remains open.

Missing or unresolved before execution: (1) actual target-file presence and content identity are unverified; the saved audit has size/mtime/version metadata but no content SHA-256, so this remains blocked while target files stay closed; (2) no dedicated current residual-arm target loader exists to enforce these mappings, saved normalization, and identical-window assertions; `common.evaluate_part` is reusable once such a part is supplied; (3) a human-readable activity-name map was not found, though numeric IDs are sufficient for requested metrics; and (4) separate target-evaluation approval is still required. No evaluation or training was run. TRI-HAR stays paused and T08 open. Readback follows.

## Offline residual evaluation loader and synthetic verification - READY FOR REVIEW - 2026-12-30

Implemented `experiments/o3_source_smoke/residual_eval_loader.py`. It requires explicit project/cache roots (no real-data fallback), uses the manifested recording allowlist and cached `starts`, validates artifact count/shape/dtypes/finite values/label range/availability/class counts/unique window keys, preserves window-start gaps after preprocessing removed raw label-zero windows, loads only saved per-fold source-training mag_dot mean/std, and rejects arm normalization differences. Both arms receive exact copies of the same ordered inputs, IDs, masks and labels. It exposes fixed-33 scoring and equal-subject aggregation helpers.

Added `tests/test_residual_evaluation_loader.py`. Command `.\Prabhat\Scripts\python.exe -m unittest tests.test_residual_evaluation_loader -v` passed all 11 synthetic tests. Coverage includes label-zero-filtered identity (stored start gaps and valid class ID 0), ordered recording allowlist, subject15 mutual4 exclusion, missing/duplicate records, count/shape/label/mask errors, normalization mismatch, reordered arm rejection, exact pair equality, fixed-33 hand calculation and equal-subject hand calculation. All fixtures use temporary roots; the no-root test fails explicitly rather than falling back to real data. `py_compile` passed for both the loader and inventory module.

Prepared `experiments/o3_source_smoke/residual_eval_inventory.py` and `results/o3_residual_fedavg_eval_protocol_ws_r1/inventory_preflight.md`. The later command requires the explicit `TARGET_INVENTORY_REVIEWED_BY_USER` token, checks only manifested file presence/metadata/SHA-256, and does no NPZ parsing, inference or scoring. It was not executed; the `results/o3_residual_target_inventory_ws_r1` output does not exist. Future first-observed hashes are baselines only and cannot prove historical identity.

Unresolved: real target files and their stored starts remain unverified while closed; the saved audit has no content hash. The synthetic loader establishes that stored starts survive label-zero filtering, but does not establish identities in real target caches. The inventory must be separately approved and run before any target loader invocation; then any dedicated target preflight must compare actual counts and ordered window keys against the manifest. No target file was opened and no target scoring or training occurred. TRI-HAR remains paused and T08 open. Readback follows.

## Inventory-only gate and offline manifest contract repair - INVENTORY BLOCKED / OFFLINE CHECKS PASS - 2026-12-30

The active handoff approved inventory only if `proposed_manifest.json` hashed to `E9942BACF2606368866877713A5D14A6A6767A1EE12EB3869D0D4DF2F06B3C66`. The preserved file actually hashes to `3524DD604F327D7B48048D3AF95A8C1AFE9AC33EC3AE3411496984F6A843E2AF`. Per the handoff's stop-on-mismatch rule, I did not run the inventory command or access any target `.log`/`.npz`. Neither r1 nor r2 inventory output exists. The 34 current file paths/digests, nonempty status and original-log size/timestamp comparisons therefore remain unverified; only the expected 17-log/17-cache mapping exists in saved metadata.

Preserved the original manifest unchanged. Created `results/o3_residual_fedavg_eval_protocol_ws_r1/proposed_manifest_v2.json` by adding `expected_class_counts` for all 17 entries from `dataset/workstation_o1/audit.json` only, with per-entry provenance. All class IDs are 0..32 and every per-recording count sum equals both the frozen expected count and audit window count. Original manifest SHA-256 is recorded as parent provenance. Candidate v2 SHA-256 is `DD027DCD8D5AEE2294129E50C0BADBC415C500A9B1B5D5A8B45ADB05CB350CBB`; this is not approved for inventory yet.

Ran `.\Prabhat\Scripts\python.exe -m unittest tests.test_residual_evaluation_loader -v`: 13/13 passed. The tests include the real-manifest/audit JSON class-count contract without target access and synthetic starts that are strictly increasing, stride-aligned, and gapped; nonincreasing or misaligned starts fail. `py_compile` passed for the updated inventory module and the new no-inference structural preflight module. The inventory and structural preflight commands were not executed.

Prepared `inventory_preflight_v2.md` and `structural_preflight.md`. The inventory module now requires an explicit expected-manifest SHA and review token, records 34 file roles/counts, size/mtime discrepancies and first-observed SHA baselines, and states that these do not establish historical identity. The separate structural preflight requires a passing inventory tied to the same manifest hash, rechecks hash continuity, and covers nine subject/condition groups by three seeds for ordered keys, saved normalization, masks, labels and normalized inputs. It has no model inference or scoring. Both await separate review; induced remains descriptive, TRI-HAR paused and T08 open. Readback follows.

## V2 target inventory - COMPLETE / STRUCTURAL PREFLIGHT PENDING - 2026-12-30

Verified the preserved v2 manifest digest `DD027DCD8D5AEE2294129E50C0BADBC415C500A9B1B5D5A8B45ADB05CB350CBB` against the active handoff. Ran the exact command from `results/o3_residual_fedavg_eval_protocol_ws_r1/inventory_preflight_v2.md` once. Exit code 0; `inventory.json` reports presence passed, 34 records, zero missing. `reconciliation.json` confirms 34 unique paths, all present/nonempty, 17 original logs + 17 cached NPZs, and 34 well-formed first-observed SHA-256 values.

The 17 original-log size values all match saved audit fingerprints (zero size discrepancies). All 17 original-log timestamps differ from saved `mtime_ns` (timestamp drift reported separately in `reconciliation.json`). The v2 manifest's saved fingerprint metadata matches the audit for all 17, including preprocessing metadata version 1. Timestamp drift is not content evidence. The saved data has no historical content hashes; the 34 inventory hashes are first-observed baselines only and cannot establish what bytes prior training used. Cached NPZs were hashed only; their contents were not parsed.

No structural preflight, target scoring or training was run. Induced results remain descriptive, TRI-HAR paused and T08 open. Readback follows.

## Residual target structural-only preflight - COMPLETE / STOPPED BEFORE SCORING - 2026-12-30

Verified the approved v2 manifest SHA-256 `DD027DCD8D5AEE2294129E50C0BADBC415C500A9B1B5D5A8B45ADB05CB350CBB` and used the existing r2 inventory. Ran the exact command in `results/o3_residual_fedavg_eval_protocol_ws_r1/structural_preflight.md` once into fresh `results/o3_residual_window_pair_preflight_ws_r1`; exit code 0. Receipt `structural_preflight.json` passed hash continuity for all 34 files and produced all 27 paired structures (subjects 2/5/15 x ideal/self/induced x seeds 13/29/47).

Within each of the nine subject/placement groups, ordered window-key, label, availability-mask and normalized-input digests were consistent across all three seeds. Each seed's local/graph pair also had exactly equal ordered keys, labels, masks and normalized inputs using the matched saved source normalization. Receipt verification confirms nine passing cross-seed groups, 27 arm-pair checks, zero inference, zero scoring and zero target evaluations. No failure occurred; no `failure.json` was needed. Historical identity remains unverified because inventory hashes are first-observed baselines only.

The structural command parsed manifested cache arrays only for shape, count, label, mask, identity and normalized-input checks. It did not load models or compute metrics. No training or scoring was run. Induced results remain descriptive; TRI-HAR paused and T08 open. Readback follows.


## Task 6 frozen residual checkpoint scoring ? STOPPED AT INPUT STRUCTURE GATE ? 2026-12-30

Implemented `experiments/o3_source_smoke/residual_frozen_score.py` and added `tests/test_residual_frozen_score.py`. The four synthetic tests passed: fixed-33 scoring and ordered prediction output, paired-input mismatch detection and equal-subject aggregation, wrong checkpoint metadata rejection, and checkpoint hash mismatch rejection. `py_compile` also passed.

Before target scoring, the scorer verified the approved v2 manifest SHA-256 `DD027DCD8D5AEE2294129E50C0BADBC415C500A9B1B5D5A8B45ADB05CB350CBB` and rehashed all 34 manifested files; every file matched the r2 first-observed inventory. The gate then reloaded the first paired input (subject 2, ideal, seed 13) and found a `labels_sha256` mismatch against the saved structural receipt. The scorer stopped immediately under the handoff failure rule.

No source replay was started, no target model inference was performed, and no detached evaluation worker was launched. The failure is preserved at `results/o3_residual_target_scores_ws_r1/failure.json`; this r1 output is now consumed and must not be reused. All 108 model results and 54 comparisons remain unproduced. Checkpoint-wide 36-file rehash and replay were not reached. Induced results remain descriptive, TRI-HAR paused, and T08 open. Readback follows.


## Task 6 corrected frozen residual scoring r2 ? LAUNCHED ? 2026-12-30

Ran `Prabhat\Scripts\python.exe -m unittest tests.test_residual_frozen_score -v`: 6/6 passed. Confirmed no Python scorer was active and `results/o3_residual_target_scores_ws_r2` was fresh, then invoked `Prabhat\Scripts\python.exe -u -m experiments.o3_source_smoke.residual_frozen_score` once.

Gate receipt `results/o3_residual_target_scores_ws_r2/gate_receipt.json` passed the frozen manifest digest, all 34 current file hashes, 27 paired input structures, all 36 checkpoint hashes, and 36 exact source-validation replays (both arms and best/latest). The detached worker was launched; `launch.json` records launcher PID 1064, and `status.json` records worker PID 57648. At readback the worker state is `running`, with 10/108 result rows completed. The status target_evaluations field still reads 0 despite those saved rows (its live counter is not incremented); final audit remains pending. No second invocation was made. Completion audit is pending. Induced results remain descriptive; TRI-HAR paused and T08 open.


## Task 6 frozen residual scoring r2 ? COMPLETE / INDEPENDENT AUDIT PASSED ? 2026-12-30

The detached worker reached `complete`: 108/108 ordered prediction files and `target_evaluations: 108`; no failure receipt was produced. Launcher PID 1064 and worker PID 57648 have both exited.

A separate closeout script reloaded the frozen paired inputs and all 108 prediction files. It verified ordered subjects, recordings, conditions, window starts and labels; checked each result against its checkpoint inventory path and digest; and independently recomputed support, 33x33 confusion, accuracy and fixed-33 macro-F1 from saved predictions. All 108 result rows passed. It independently recomputed and matched all 54 graph-minus-local comparisons: 27 best-checkpoint primary pairs and 27 latest-checkpoint secondary pairs. Receipt: `results/o3_residual_target_scores_ws_r2/independent_audit_r2.json`. The scorer's own audit is `results/o3_residual_target_scores_ws_r2/audit.json`.

No training or target-based checkpoint selection occurred. Induced-condition results remain descriptive, and historical artifact identity remains unverified. TRI-HAR remains paused and T08 remains open. Readback follows.
