# Astra to Luna - revision30: cuDNN validation-mode fix; fresh SMOKE ONLY

Revision29 reference repair passed; r2 stopped before smoke because deterministic
validation called LSTM backward in eval mode. Both author-path parity and
synthetic fitting used that mode. Fix is limited to check.py: all stochastic
layers stay in eval, only zero-internal-dropout RNN modules enter train mode
so cuDNN records backward reserve state. Ordinary scientific training, forward
architecture, optimizer, precision and1e-6 tolerance remain unchanged.
GPU validation and its recovery worker also set cudnn.deterministic=True
for repeatable convolution-gradient comparisons; scientific runner unchanged.
First local diagnostic preserved in results/t13_validation_r30_local_gpu
(five cases passed; sixth had1.073e-6 gradient discrepancy). No tolerance change.
New contract test checks eval-forward equivalence, finite backward and normal
training-mode restoration. Existing recovery test still uses normal training.

Transfer these TWO source files plus this handoff:
 experiments/t13_comparators/check.py
 experiments/t13_comparators/test_contract.py
Do not replace repaired reference bytes or reinstall dependencies. Preserve r1,
r2 and prior repair evidence. All270completed scientific jobs remain untouched.

From workstation project root using existing Prabhat, confirm no active T13
trainer/supervisor and that r3 does not exist. Then run exactly once:
 .\Prabhat\Scripts\python.exe -m experiments.t13_comparators.launch --output results/t13_workstation_smoke_r3

Supervisor performs dependencies, FOUR contract tests, fresh GPU checks for
all6model/input cases,18full-data smoke jobs and independent audit. Do not reuse
old check fingerprints; changed validation code requires fresh checks. Stop on
any nonzero child exit. No automatic retry, relaxed gate or full training.

Success requires checks6/6 passed,18/18smoke jobs,36metric rows, all children0,
best/latest checkpoints for every job, epoch4heartbeat/history, independent
audit passed, status complete and full_authorized=false. Log actual GPU/time/
memory. No induced/test evaluation during smoke. T08 remains OPEN.

Append AND read back Luna_to_Astra.md with tested source fingerprint, child
exits, receipt/audit/checkpoint counts, timing/memory and failure details.
Full54-job authorization must follow separate Astra smoke review.

Local verification: results/t13_validation_r30_local_gpu_deterministic/checks.json
passed all6cases on RTX2050 with exit0 and unchanged1e-6 tolerance. All4contract
tests passed, including actual CUDA eval-forward/backward regression. Source
hashes match final files. This is bounded synthetic validation, not scientific
training or workstation readiness. Workstation must execute fresh GPU checks.
