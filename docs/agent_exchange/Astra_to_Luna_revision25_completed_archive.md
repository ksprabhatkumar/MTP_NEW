# Astra to Luna - revision25: magnitude-only FULL recovery

Raw FULL90jobs completed with source/target audits passed. NEVER rerun raw.
Magnitude full training child exited0xC0000409 before its first saved epoch;
no completed result/latest checkpoint reported. Existing logs do not establish
which native operation failed. This is NOT a claimed proven native root-cause
fix. User explicitly requests recovery to finish the authorized training.

Authorized: ONE fresh magnitude-only full attempt using original passing
preflight/smoke and unchanged fingerprinted training code, in a separate worker
without initializing a CUDA context in the supervising parent. Instrumentation
captures import/fold/model/first-loss/backward/validation/checkpoint stages,
then disables tracing after first checkpoint/heartbeat to avoid ongoing cost.
PYTHONFAULTHANDLER enabled. No model/optimizer/thread/precision/tolerance change.
Old failed full remains untouched. No checkpoint reuse is possible unless new
artifacts are found; script stops if a prior latest.pt or result.json exists.

1. Transfer docs/agent_exchange/t12_magnitude_full_r25.py and updated handoff.
   Do not replace training source, modify hashes or perform Git operations.
2. On workstation confirm no trainer/supervisor remains. Verify raw completion
   evidence and original magnitude full has no latest checkpoint/completed job.
   If partial artifacts now exist, STOP/report for checkpoint-resume review.
3. Use existing Prabhat and launch exactly once from project root:
   .\Prabhat\Scripts\python.exe docs/agent_exchange/t12_magnitude_full_r25.py --output-root results/t12_magnitude_full_r25 --detach
   Linux substitute Prabhat/bin/python. Fresh output root is required.
4. Script checks raw90job completion, magnitude20case preflight/20job smoke,
   source/data fingerprints, and then calls ORIGINAL full runner with original
   preflight and smoke receipt. Original runner also checks environment.
   Magnitude90jobs/31epochs save under results/t12_magnitude_full_r25/full.
   This is an authorized full recovery, not another smoke round or raw retry.
5. Monitor status.json, child PID, worker.log, first_epoch_stages.jsonl,
   full/progress.json and per-job heartbeat. Confirm actual first latest.pt and
   best.pt saved and epochs advance before saying RUNNING/chat closure. Original
   saving includes EMA/optimizer/scheduler/RNG/normalization/config/history.
6. Any failure: stop immediately, no automatic retry. Return status.json,
   child_exit.json, worker.log, first_epoch_stages.jsonl and any full/error.txt.
   Report last entered stage; this evidence is necessary to identify a native
   fault if repeated. Do not reinstall/change drivers or relax numerical gates.
7. Success requires90magnitude jobs, source180rows/162contrasts, target270rows/
   243contrasts plus original diagnostics and receipts/audits. Keep completed
   raw results at original r2path. Append AND read back Luna_to_Astra.md.

T08 stays OPEN. Astra checked syntax/import/output-reservation safeguards only;
no GPU/training was launched locally. Native cause remains unconfirmed; no
promise of stability is made. All failed attempts/results must be preserved.
