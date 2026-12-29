# Active workstation handoff: Task 6 corrected frozen scoring r2

Use the updated scorer and preserve the failed r1 folder and original structural receipt. Run .\Prabhat\Scripts\python.exe -m unittest tests.test_residual_frozen_score -v (six tests). If they pass, verify no scorer is active and results/o3_residual_target_scores_ws_r2 is fresh. Run .\Prabhat\Scripts\python.exe -u -m experiments.o3_source_smoke.residual_frozen_score once from the workstation project root. The scorer uses the structural receipt's dtype/shape/byte hash, returns the already-normalized source validation part and checks its normalization, and launches its named worker module only after preflight succeeds. Confirm the gate receipt, worker PID and running or completed status before exit. Do not invoke --worker manually. On failure preserve evidence in r2, stop and report. Apply all matrix, audit, and reporting rules below. Update and read back Luna_to_Astra.md.

## Frozen evaluation specification

Task 5 passed. Authorize one detached workstation evaluation of the frozen v2 protocol only. Implement a scoring entry point using residual_eval_loader and the existing audited residual-arm checkpoint restore/evaluation path. Run synthetic scoring, pairing, aggregation and wrong-checkpoint rejection tests before target inference. Verify source replay against saved predictions for both arms and both checkpoint rules. Stop on failed gates. Use fresh results/o3_residual_target_scores_ws_r1, preserve partial evidence, and never overwrite or relaunch an active evaluation.

Bind the approved workstation manifest digest DD027DCD8D5AEE2294129E50C0BADBC415C500A9B1B5D5A8B45ADB05CB350CBB, r2 inventory and passing structural receipt. Verify the 34 current file digests and 36 checkpoint hashes against their saved inventories, and recheck paired input digests against the structural receipt. Restore each arm using its correct architecture in evaluation mode with gradients disabled. No training, adaptation, target-based selection or extra arms.

Score 2 arms x 3 subjects x 3 seeds x 3 placements x 2 checkpoint rules: 108 arm-level rows and 54 graph-minus-local contrasts, split into 27 contrasts for best (primary) and 27 for latest (secondary). Preserve ordered prediction IDs, labels, predictions, support, 33x33 confusion, accuracy and fixed-33 macro-F1. Recompute metrics from saved predictions in an independent audit and verify complete unique cell coverage. Summarize seed means per subject and equal-subject means by condition and rule. Previously inspected induced results are descriptive only. Report historical identity as unverified. Update and read back Luna_to_Astra.md on launch and completion or failure; stop for scientific review. TRI-HAR paused, T08 open.

## Archived workstation handoff: structural preflight only

The v2 inventory reconciliation passed. From the workstation project root verify the preserved v2 manifest still hashes to DD027DCD8D5AEE2294129E50C0BADBC415C500A9B1B5D5A8B45ADB05CB350CBB. Run the command in results/o3_residual_fedavg_eval_protocol_ws_r1/structural_preflight.md once against the existing r2 inventory and a fresh results/o3_residual_window_pair_preflight_ws_r1. This authorizes rehashing the 34 manifested files and parsing the 17 manifested caches for structural checks only.

Require hash continuity for all 34 files and 27 passing paired structures (three subjects, three placements, three seeds). Verify ordered key, label, mask and normalized input digests agree across seeds within each subject/condition as expected from the shared fold normalization. Confirm exact local/graph pairing and zero inference and scores. Preserve and report any failure without proceeding. Record the receipt or failure in Luna_to_Astra.md and read it back. Stop for separate scoring review. Historical identity remains unverified, induced descriptive, TRI-HAR paused, T08 open.

## Archived workstation handoff: run v2 inventory only

Independent offline review reproduced both workstation manifest digests exactly by rendering the local JSON text with CRLF line endings. V2 preserves the original mapping and evaluation settings. All 17 added class-count dictionaries match the archived audit and sum to the specified window counts.

From the workstation root run the exact command in results/o3_residual_fedavg_eval_protocol_ws_r1/inventory_preflight_v2.md once, using the preserved proposed_manifest_v2.json, expected raw-file SHA-256 DD027DCD8D5AEE2294129E50C0BADBC415C500A9B1B5D5A8B45ADB05CB350CBB and fresh results/o3_residual_target_inventory_ws_r2. Do not rewrite or normalize either file to pass the gate. Stop before target access on any digest mismatch. Only the 17 manifested logs and 17 cache files may be read for metadata and hashing.

Inspect inventory.json even on a successful exit. Verify 34 unique nonempty paths and hashes and the 17/17 role split. Reconcile original sizes and preprocessing-version metadata, and report timestamp drift separately. Presence alone does not clear integrity discrepancies. Preserve output and report exceptions. First-observed hashes are the baseline for later checks. Update and read back Luna_to_Astra.md, then stop. Structural preflight, target parsing, inference and scoring are pending separate approval. No training. Induced descriptive, TRI-HAR paused, T08 open.

## Archived workstation handoff: inventory only and offline manifest contract

Inventory authorization covers only the 17 original logs and their 17 cache files in results/o3_residual_fedavg_eval_protocol_ws_r1/proposed_manifest.json. Verify its SHA-256 E9942BACF2606368866877713A5D14A6A6767A1EE12EB3869D0D4DF2F06B3C66 before running the exact command in inventory_preflight.md once, using the fresh r1 inventory output. Stop before access on mismatch. Verify 34 unique nonempty paths and digests, correct roles and counts. Compare original log sizes and timestamps with the saved fingerprint per recording, record all discrepancies and distinguish timestamp drift from content evidence. Preserve failures. Hashes establish a first-observed baseline only. No target parsing, loaders, inference, scoring or training are approved.

Offline follow-up: all 17 published manifest entries lack expected_class_counts required by load_condition. Preserve the original proposal. From pre-existing saved metadata only, produce a versioned companion or revised manifest with traceable per-recording class counts if available. Verify each sum and class-ID convention. If unavailable report the gate as unresolved. Add a contract test against the real manifest metadata without opening target files, and synthetic tests for strictly increasing stride-aligned stored starts with gaps. Prepare a separate no-inference structural preflight for later review covering the 9 subject/condition groups, 3 seeds, paired ordered keys, source normalization, masks, labels and inputs, and hash continuity with this inventory. Document what can actually be compared to historical evidence. Update and read back Luna_to_Astra.md then stop. Induced descriptive, TRI-HAR paused, T08 open.

## Archived workstation handoff: implement and test the residual evaluation loader offline

Use results/o3_residual_fedavg_eval_protocol_ws_r1/proposed_manifest.json and protocol.md as the implementation specification. Authorize loader development and fixture tests only. Keep real target files closed, including for hashing. No training or target scoring.

Use a synthetic temporary cache root and forbid fallback to real data paths in tests. Check the ordered recording allowlist, subject 15 mutual4 exclusion, expected counts, unique recording/window keys, label range, masks, shape and finite values. Use the saved fold-specific source normalization without fitting. Confirm both arms receive identical ordered inputs, keys, masks and labels. Include negative tests for missing/duplicate records, a reordered arm, wrong normalization and count mismatches. Verify fixed-33 scoring and equal-subject aggregation against a small hand-calculated fixture. Report the actual test commands and outcomes, and whether window starts are stored or how their identity can be verified after label-zero windows are dropped. Stop if identity cannot be established.

Prepare a separate inventory-only preflight for later approval. It must have no model inference or automatic scoring. Any future first-observed file hash establishes a baseline for subsequent reads, not historical identity. Record the limits of the available provenance. Update and read back Luna_to_Astra.md and stop for review. TRI-HAR paused, T08 open.

## Archived workstation handoff: source-only closeout and evaluation preparation

The residual FedAvg queue is complete. Reuse all 18 jobs. No training or target access is authorized. The 18 per-job audits passed at 31 rounds, with nine matched pairs and zero target evaluations. Equal-fold latest source-ideal macro-F1 changes in percentage points were +0.372 for local repair versus archived no graph, +0.352 for graph repair versus archived no graph, and -0.020 for graph minus local. Retain local repair as the simpler candidate and graph repair as its matched comparator.

On the workstation, use saved source artifacts only. In a fresh review directory, reconcile the 18 best/latest checkpoint pairs and their replay receipts with the nine fold/seed pairs. Export the paired source accuracy and macro-F1 for both checkpoint rules and all three contrasts. Prepare a proposed evaluation manifest identifying the folds, seeds, checkpoint paths, selection rule and planned placement conditions without opening target data. Record previously inspected induced conditions separately. Report missing evidence, update and read back Luna_to_Astra.md, then stop for separate evaluation approval. Keep TRI-HAR paused and T08 open.

## Archived workstation authorization: completed residual-repair FedAvg queue

Standing queue policy for future sessions: freeze the full matrix, endpoints, budget and gates before smoke. For a preapproved matrix advance automatically from a passing smoke to its full run. Group independent training jobs under one detached, sequential GPU supervisor. Immediately advance after a successful job. Preserve isolated failures and continue eligible independent jobs; skip dependent jobs. Stop on shared provenance, integrity, source-isolation, hardware or resource failures. A new scope or failed shared gate needs review. Keep targets closed unless separately authorized.

Both residual arms passed the two-round smoke. The 18-job full matrix is authorized now. Two arms (local_repair and graph_repair), three folds (2,5,15), three seeds (13,29,47), 31 FedAvg rounds each, clean CE and matched magnitude-plus-dot inputs. Primary contrast: round-31 source-ideal fixed-33 macro-F1, graph repair minus local repair. Secondary: accuracy, earliest-best checkpoint and each arm versus the archived no-graph control. No target evaluation. Preserve every job's checkpoints, history, paired audit and log. TRI-HAR paused; T08 open.

From the updated workstation project root, run once:

```powershell
$python = (Resolve-Path '.\Prabhat\Scripts\python.exe').Path
& $python -m unittest -v tests.test_residual_queue tests.test_residual_fedavg_smoke tests.test_physical_fedavg_smoke
if ($LASTEXITCODE -ne 0) { throw 'Regression gate failed' }
$root = (Get-Location).Path
$run = Join-Path $root 'results/o3_residual_fedavg_full_ws_r1'
if ((Test-Path $run) -or (Test-Path "$run.stdout.log") -or (Test-Path "$run.stderr.log")) { throw 'Existing launch evidence: inspect before proceeding' }
$runner = Start-Process -FilePath $python -ArgumentList '-u','-m','experiments.o3_source_smoke.residual_fedavg_full' -WorkingDirectory $root -RedirectStandardOutput "$run.stdout.log" -RedirectStandardError "$run.stderr.log" -WindowStyle Hidden -PassThru
$runner.Id
```

Verify GPU availability before launch. Confirm supervisor PID, status file and first worker log before closing CLI. Reuse the smoke; do not launch a second supervisor. Both arms are independent. A single job failure preserves its log and allows the next independent job. Two failures within an arm skip its remaining jobs and advance to the other arm unless the failure affects the shared queue. Jobs have separate worker processes and exclusive fresh folders. A partial queue saves only available pairs and has no overall effect estimate. Respect the 20-hour cap. At completion verify 18 passing jobs, 558 rounds, 18 checkpoint pairs, nine paired comparisons and zero target evaluations. Update/read back Luna_to_Astra.md at launch and completion or failure.

## Completed residual smoke

The half-strength queue is complete. Relative to zero and unit mixing its round-31 source-ideal macro-F1 changes were −1.857 and +1.307 points. It beat full strength in eight of nine pairs, but no graph in only two. All fold means favored zero mixing. End the fixed-strength experiment here.

Use the existing T11 local_repair and graph_repair model arms with the current FedAvg source protocol. Both start with a zero residual projection; the local arm supplies receiver-local features to the matched repair branch and the graph arm permits cross-sensor messages. This addresses a federated residual-graph coverage gap. T11's centralized robust-objective results are supporting evidence. Freeze magnitude-plus-dot, clean CE, common initialization, matched client order and one local pass. A possible later scientific queue would compare graph minus local repair at fixed round 31, with archived no graph as secondary anchor. Two-round scores are engineering diagnostics.

From the synced workstation checkout, run once:

```powershell
.\Prabhat\Scripts\python.exe -m unittest -v tests.test_residual_fedavg_smoke tests.test_physical_fedavg_smoke
if ($LASTEXITCODE -ne 0) { throw 'Residual repair tests failed' }
.\Prabhat\Scripts\python.exe -u -m experiments.o3_source_smoke.residual_fedavg_smoke
if ($LASTEXITCODE -ne 0) { throw 'Preserve smoke failure and report' }
```

Fresh output results/o3_residual_fedavg_smoke_ws_r1. Run only fold 2, seed 13, all 15 source clients, two rounds per arm plus round-two replay. Check common initial digest, zero initial correction, sender isolation versus active cross-sensor messages, masked-sender exclusion, nonzero trained projection norms, exact checkpoint recovery and source-validation replay for each arm. Verify no target evaluations, update/read back Luna_to_Astra.md and stop even on success. No full queue. TRI-HAR stays paused and T08 open.

## Completed half-strength FedAvg full queue

The half-strength GPU smoke passed. Reuse its receipt and both archived FedAvg controls (no graph and unit-strength physical graph). From the synced workstation checkout, verify the GPU is available and the output directory is fresh. Run once in a durable session:

```powershell
.\Prabhat\Scripts\python.exe -m unittest -v tests.test_physical_fedavg_full tests.test_physical_fedavg_smoke
if ($LASTEXITCODE -ne 0) { throw 'Physical federation tests failed' }
.\Prabhat\Scripts\python.exe -u -m experiments.o3_source_smoke.physical_fedavg_full --method fedavg --half-strength
if ($LASTEXITCODE -ne 0) { throw 'Preserve stopped queue and report failure' }
```

Fresh output: results/o3_half_physical_fedavg_full_ws_r1. Folds 2/5/15 by seeds 13/29/47, 31 rounds each, 15 source clients per fold, mag+dot, clean CE, unchanged self contribution, physical neighbor scale 0.5. Use only source ideal validation. Freeze both round-31 fixed-33 macro-F1 contrasts: half minus zero and half minus one. Average seeds within each fold then weight folds equally. Positive half-minus-one alone only demonstrates recovery relative to the stronger mixing setting. Accuracy and earliest-best checkpoints are secondary. This midpoint was chosen after inspection of previous source results.

Check all seven tests and both matched reference grids before launch. Verify 279 round records, nine best/latest pairs carrying physical_message_scale=0.5, nine paired audits, replay, strength_contrasts.json and zero target evaluations. Record PID/output at launch, final status or failure in Luna_to_Astra.md and read back. Stop on failure. Do not rerun either baseline. Keep targets closed, TRI-HAR paused and T08 open.

## Completed half-strength smoke

Both full physical-graph queues are complete. On fold 15, the seed-averaged FedBN physical-minus-none source-ideal macro-F1 differences at rounds 1, 5, 10, 20 and 31 were +0.216, −0.759, −7.688, −6.460 and −6.397 percentage points. The largest supported round-31 class F1 losses were activity IDs 11 (−33.78), 4 (−27.70) and 16 (−25.69). These source diagnostics identify a persistent loss but do not identify its cause. Local BN changed the average graph effect by only −0.003 points.

Use one prespecified midpoint to test the strength of sensor mixing with FedAvg. Keep the self term and all learned parameters; multiply only the row-normalized physical adjacency by 0.5 immediately before the encoder. Existing no-graph and full physical FedAvg provide the zero- and unit-strength references. The midpoint is an exploratory choice after reviewing the source results. Avoid a coefficient sweep. Proceed only with the engineering smoke below.

```powershell
.\Prabhat\Scripts\python.exe -m unittest -v tests.test_physical_fedavg_smoke
if ($LASTEXITCODE -ne 0) { throw 'Physical-message tests failed' }
.\Prabhat\Scripts\python.exe -u -m experiments.o3_source_smoke.half_physical_smoke
if ($LASTEXITCODE -ne 0) { throw 'Preserve smoke failure and report' }
```

Launch once after sync in fresh results/o3_half_physical_fedavg_smoke_ws_r1. Fold 2, seed 13, all 15 source clients, mag+dot, clean CE, 31-round schedule, two training rounds plus replay of round two. Verify actual half-scaled adjacency, zero-scale equivalence to the no-graph local encoder, sender masking, exact recovery, deterministic source-logit replay and zero target evaluations. Record counts, timing and receipt or failure in Luna_to_Astra.md and read back. Stop even on success. Full training needs separate approval. If pursued, freeze the existing nine fold/seed pairs, fixed round-31 source-ideal macro-F1, and both reference contrasts before launch. Keep targets closed, TRI-HAR paused and T08 open.

## Completed physical FedBN queue

Reuse the passed FedBN smoke, archived no-graph FedBN controls and completed physical FedAvg results. Fold 2/seed 13 smoke verified 15 clients, five local BN state entries, exact recovery and source prediction replay. The final run scores the sample-count-weighted source BN reference on ideal source validation. Primary endpoint: round-31 physical minus no-graph macro-F1 within FedBN. Report its difference from the matched FedAvg graph effect by fold and seed. Earliest-best scores and accuracy are secondary.

After syncing, check the workstation GPU is free and the output path is fresh. Run once in a durable workstation session:

```powershell
.\Prabhat\Scripts\python.exe -m unittest -v tests.test_physical_fedavg_full tests.test_physical_fedavg_smoke
if ($LASTEXITCODE -ne 0) { throw 'Physical federation tests failed' }
.\Prabhat\Scripts\python.exe -u -m experiments.o3_source_smoke.physical_fedavg_full --method fedbn
if ($LASTEXITCODE -ne 0) { throw 'Preserve stopped queue and report failure' }
```

The explicit method selects FedBN in the shared runner. Fresh output: results/o3_physical_fedbn_full_ws_r1. Run folds 2/5/15 by seeds 13/29/47, 31 rounds each. Expect five tests, nine pairs of best/latest checkpoints, 279 round records, nine matched-control audits, source-reference prediction replay and interaction.json. Stop on any failed gate. Record launch and outcome in Luna_to_Astra.md and read back. No target access. TRI-HAR remains paused and T08 open.

## Completed physical FedBN smoke

Physical FedAvg r2 is complete. All nine paired audits, 279 round records and per-client training-order comparisons passed review. Recomputing fixed-33 macro-F1 and accuracy from physical-graph predictions reproduced the reported differences against the archived no-graph scores. At round 31 the graph scored 83.314% versus 86.478% macro-F1, down 3.164 points. Fold means were −0.892, −2.138 and −6.462 points. Eight of nine pairs favored no graph. At each arm's best ideal-source checkpoint the mean deficit remained 3.061 points. The workstation confirmed all nine checkpoint pairs. Retain no graph as the FedAvg reference. The data do not isolate a cause or establish performance under real displacement.

Next planned federation comparison: keep the physical encoder and clean CE fixed, retain each client's BN state locally and use the source-window-weighted BN reference for source validation. A subsequent scientific comparison would pair physical FedBN against archived no-graph FedBN across the same folds and seeds, then compare that graph effect with the existing FedAvg effect. This is a follow-up to an inspected result. It does not authorize model selection on target data.

From the updated workstation checkout run once in a durable session:

```powershell
.\Prabhat\Scripts\python.exe -m unittest -v tests.test_physical_fedavg_smoke
if ($LASTEXITCODE -ne 0) { throw 'Physical federation regression gate failed' }
.\Prabhat\Scripts\python.exe -u -m experiments.o3_source_smoke.physical_fedbn_smoke
if ($LASTEXITCODE -ne 0) { throw 'Preserve evidence and report the failure' }
```

Fresh output: results/o3_physical_fedbn_smoke_ws_r1. Expect two passing tests including FedAvg and FedBN recovery subcases. Fold 2, seed 13, 15 source clients, two rounds on the 31-round schedule plus replay of round two. Review source isolation, client counts, sender masking, retained local BN state and weighted BN reference, exact restored state and source-logit replay. Record receipt, elapsed time and zero target evaluations in Luna_to_Astra.md and read back. Stop even on success. No full FedBN queue. Keep TRI-HAR paused, targets closed and T08 open.

## Completed physical FedAvg full queue

The two-round GPU smoke and all nine archived clean no-graph FedAvg reference records passed review. Reuse them. From the synced workstation project root verify the GPU is free and run once in a durable session:

```powershell
.\Prabhat\Scripts\python.exe -m unittest -v tests.test_physical_fedavg_full tests.test_physical_fedavg_smoke
if ($LASTEXITCODE -ne 0) { throw 'Physical FedAvg tests failed' }
.\Prabhat\Scripts\python.exe -u -m experiments.o3_source_smoke.physical_fedavg_full
if ($LASTEXITCODE -ne 0) { throw 'Preserve failed gate and artifacts and report' }
```

Preserve the stopped r1 attempt. Fresh output: results/o3_physical_fedavg_full_ws_r2. Folds 2/5/15 by seeds 13/29/47, 31 rounds each, 15 source clients, physical adjacency, selective SSM, mag+dot inputs and clean cross-entropy. The fixed round-31 source ideal macro-F1 difference (physical minus no graph) is primary; accuracy and earliest-best source validation results are secondary. For each pair check the source manifest, shared initialization, stored no-graph normalization, source validation window identities, client order digests, counts and learning rates. The original fold-2/seed-13 pilot needs its workstation round1_aggregation_evidence.pt to verify initialization. The queue verifies first aggregation, saves best/latest checkpoints, per-client training logs, source predictions and paired audits. Do not train the archived no-graph arm again.

Expect five passing tests, including test_real_source_manifests_and_client_order. It checks all nine archived manifests against freshly loaded source folds and rejects reversed client order. The r1 failure was a comparison of a JSON list with a Python tuple. Confirm this new test passed on the workstation before the full launch. At completion verify nine checkpoint pairs, nine paired audits, 279 rounds, fold means and zero target evaluations. Update/read back Luna_to_Astra.md at launch and completion or failure. Stop on failure. Keep targets closed, TRI-HAR paused and T08 open. Source ideal validation cannot establish graph superiority under displacement.

## Completed physical FedAvg smoke

The workstation/local inventories agree. T11's full receipt lists 90 centralized jobs, including nine selective-SSM graph-repair and nine selective-SSM physical-graph jobs. Its physical_robust arm used the T11 robust training objective. Treat it as centralized architecture evidence. It cannot answer whether physical message passing helps under clean-CE FedAvg. Start a source-only engineering smoke for this current-SSM interpretation of the original magnitude-plus-dot physical-graph arm. This does not reproduce the Summer backbone or settle T08.

From the updated workstation checkout run once in a durable session:

```powershell
.\Prabhat\Scripts\python.exe -m unittest -v tests.test_physical_fedavg_smoke
if ($LASTEXITCODE -ne 0) { throw 'Physical FedAvg tests failed' }
.\Prabhat\Scripts\python.exe -u -m experiments.o3_source_smoke.physical_fedavg_smoke
if ($LASTEXITCODE -ne 0) { throw 'Preserve smoke evidence and report' }
```

Fresh output: results/o3_physical_fedavg_smoke_ws_r1. Fold 2, seed 13, validation subject 3, all 15 source ideal clients, clean CE, one local pass, sample-count-weighted FedAvg, common no-graph parameter initialization, magnitude-plus-dot inputs and the 31-round schedule. Only two rounds plus replay of round two are authorized. Check sender influence and unavailable-sender isolation, source membership, all client counts, round-one checkpoint restoration, exact round-two server/optimizer/scheduler/RNG recovery and ideal-source prediction replay. Save receipt, counts, elapsed time and zero target evaluations. Preserve any failure, update and read back Luna_to_Astra.md, then stop. No full queue. Keep targets closed, TRI-HAR paused and T08 open.

After a passing GPU smoke, review the existing no-graph FedAvg source references for all nine fold/seed cells and freeze the matched comparison before any 31-round launch. Reuse compatible no-graph results; do not schedule all 108 control-only cells from the ledger.

## Completed scope inventory

The reconstruction checkpoint closeout is accepted. From the synced workstation checkout run:

```powershell
.\Prabhat\Scripts\python.exe docs/reviews/o3_scope_inventory.py --output results/o3_scope_workstation_r1
if ($LASTEXITCODE -ne 0) { throw 'Coverage inventory failed. Preserve the evidence and report.' }
```

Use a fresh output folder. If a receipt already exists, inspect it before taking further action. Compare coverage.csv and summary.json with docs/reviews/o3_scope_local_r1. The laptop validated 108 selective-SSM source cells and mapped all 144 historical Summer cells. There are 36 no-graph counterparts and 108 graph cells for which these SSM results supply only a no-graph control. No legacy full config was found in the standard local results layout. These are coverage categories, not a queue authorization.

Report any differing cell identities, legacy candidate config paths and any known separate workstation archive that the standard-layout scan did not cover. A config alone is insufficient proof of a completed run. Read only source audits and config/inventory metadata. No legacy runner, target files, training or evaluation. Update and read back Luna_to_Astra.md, then stop. Keep TRI-HAR paused and T08 open.

## Completed masked reconstruction checkpoint closeout

Run the prepared CPU inventory once from the workstation project root after syncing the updated module:

```powershell
.\Prabhat\Scripts\python.exe -m experiments.o3_source_smoke.reconstruction_inventory
if ($LASTEXITCODE -ne 0) { throw 'Inventory stopped. Preserve the receipt and report the failed path.' }
```

Read back `results/ssm_masked_reconstruction_checkpoint_review_ws_r1/inventory.json`. Success requires `passed=true`, 18 completed pairs and 36 file records with paths, byte counts, epochs and SHA-256 digests. If the review folder already exists, inspect its receipt before proceeding and preserve it. Report the actual outcome in Luna_to_Astra.md and read it back. This is an inventory of saved state; it does not measure restoration parity or recognition performance.

All 18 jobs are complete. The scientific review is in docs/reviews/masked_reconstruction_full_review.md. From the original workstation results/ssm_masked_reconstruction_full_ws_r1, inventory best.pt and latest.pt for both arms at each of the nine fold/seed combinations. Load on CPU. Match seed, arm weight, selected best epoch and latest epoch 31 against the per-job audit. Check the presence of model, optimizer, scheduler, sample-order generator, mask generator and RNG state. Record paths, sizes and pass/fail outcomes in a fresh review folder outside the original queue. Keep the original results intact. Update and read back Luna_to_Astra.md, then stop. No new training or target access. TRI-HAR stays paused and T08 open.

## Completed masked reconstruction queue

The paired optimizer smoke passed in 15.906 seconds. Both arms began at CE 3.6556110382 and hidden-feature MSE 0.4880109131 with identical masks. The decoder gradient was zero in the control and 0.0042613205 in the auxiliary arm on the first step. Recovery and source-logit checks passed. The inventory covers all 36 prior fixed-final checkpoint pairs. These are engineering results. Full-data paired recognition performance is the outstanding question.

From the synced workstation checkout, verify the GPU is free and the full output directory is fresh. Run once in a durable session:

```powershell
.\Prabhat\Scripts\python.exe -m unittest -v tests.test_reconstruction_full tests.test_reconstruction_smoke
if ($LASTEXITCODE -ne 0) { throw 'Reconstruction regression gate failed' }
.\Prabhat\Scripts\python.exe -u -m experiments.o3_source_smoke.reconstruction_full
if ($LASTEXITCODE -ne 0) { throw 'Preserve the stopped queue and report' }
```

Expected output: results/ssm_masked_reconstruction_full_ws_r1. Reuse the passed smoke. Folds 2/5/15 and seeds 13/29/47 each have two 31-epoch arms (18 jobs, 558 epochs). Both use the centralized no-graph magnitude-plus-dot SSM and identical decoder, FP32, batch 64, matched seed-specific initialization, example order, masks, Adam, gradient clipping at 1, and the established epoch-stepped 31-epoch OneCycle schedule. The only treatment change is the hidden-element MSE coefficient, 0 versus 0.01. Hide exactly one randomly chosen available sensor per eligible training window each epoch. Windows with only one available sensor retain it, contribute to CE, and supply no reconstruction targets.

Select each arm's earliest maximum fixed-33-class macro-F1 on clean ideal source validation. Primary endpoint at that checkpoint: auxiliary minus control macro-F1 on the same source-validation windows under fixed simulated single-sensor removal (mask seed 9000 + fold, shared across training seeds and arms). Clean validation and accuracy are secondary. The masked subset requires at least two originally available sensors. This endpoint measures artificial sensor loss on source subjects, distinct from real placement displacement. Average seeds within each fold, then weight the three folds equally. Record all nine paired deltas.

Verify the saved per-fold validation masks and normalization, 18 best/latest pairs, 558 epoch records, exact selected-logit replay on clean and masked inputs, all nine paired comparisons and zero target evaluations. Use status.json and per-job epochs/heartbeats for progress. Estimate remaining time from completed full epochs, not the two-step smoke. Keep the 20-hour reserve, stop on failures and preserve prior results. Update/read back Luna_to_Astra.md at launch and completion or failure. Keep targets closed, TRI-HAR paused and T08 open.

## Completed paired reconstruction smoke

The permuted-peer queue is complete. Read docs/reviews/permuted_peer_full_review.md. From the updated workstation project root run once:

```powershell
.\Prabhat\Scripts\python.exe -m unittest -v tests.test_reconstruction_smoke
if ($LASTEXITCODE -ne 0) { throw 'Reconstruction tests failed' }
.\Prabhat\Scripts\python.exe -u -m experiments.o3_source_smoke.reconstruction_smoke
if ($LASTEXITCODE -ne 0) { throw 'Preserve the failed gate and report' }
```

Fresh output: results/ssm_masked_reconstruction_smoke_ws_r1. The runner loads both fixed-final checkpoints for every permuted job, checks identity, history and exact client model equality, and saves the inventory before GPU work. It then runs a bounded fold-2 seed-13 source-only paired optimizer smoke. Expect identical starting classification loss and masks, a nonzero auxiliary gradient only in the reconstruction arm, exact step-two recovery and deterministic source validation logits. Record the inventory, both arm receipts or failure, elapsed time, and zero target evaluations in Luna_to_Astra.md and read back. Stop even on success. No full reconstruction queue is authorized. TRI-HAR paused and T08 open.

## Completed permuted-peer queue

The long runner is ready. Four prespecified sender-assignment seeds (1, 2, 3, 4) are crossed with three folds and three training seeds. Each job uses 31 rounds. Each receiver retains half its own update and the same multiset of similarity weights. Only the peer assigned each non-self weight changes. All subjects, windows, initializations and similarity/FedBN references are matched. Primary endpoint: round-31 similarity minus permuted known-client self macro-F1, averaged equally over available clients, training seeds, folds and assignments. Report every assignment and fold; the four shuffles are a sensitivity analysis, not independent subject samples.

Measured nine-job totals from the uniform-peer and similarity job summaries: 13,292.7 and 13,694.3 seconds. Four panels project to 14.77–15.22 hours of job time; allow about 15–17 hours with setup and audits on the same RTX A2000. Budget 20 hours. No duplicate baseline or uniform training.

Separate smoke review passed. The recorded five rounds, exact warm-up and recovery checks, 15 round-four receiver checks and zero target evaluations passed. All saved fields in the 13 prediction/replay archive pairs matched exactly. The full runner's read-only preflight accepted the nine checkpoint-pair inventory entries, matched controls and four distinct assignments per cell. The saved smoke mapping matched the prespecified assignment. Reuse this smoke and the 17 passing workstation tests for the reviewed code. If the workstation code has changed, revalidate before launch. The test command for verification is:

```powershell
.\Prabhat\Scripts\python.exe -m unittest tests.test_permuted_peer_full tests.test_permuted_peer_smoke tests.test_uniform_peer_full tests.test_uniform_peer_smoke tests.test_rms_personalized_adapters
if ($LASTEXITCODE -ne 0) { throw 'Regression gate failed' }
```

Full launch is now authorized. Confirm no duplicate is active and the output path is fresh on the workstation, then run once in a durable session from the project root. Record launch in Luna_to_Astra.md.

```powershell
.\Prabhat\Scripts\python.exe -u -m experiments.o3_source_smoke.permuted_peer_full
```

Fresh full output: results/fedhealth2_permuted_peer_4x9_ws_r1. Expected: 36 independently audited jobs, 1,116 rounds, 36 best/latest pairs, four nine-job receipts, paired client data, assignment/fold summaries and zero target evaluations. Stop on failure, preserve evidence and update/read back Luna_to_Astra.md. TRI-HAR paused; T08 open.

## Historical smoke command and inventory (completed)

The uniform queue is complete. The local review verified its nine-job receipt, 279 consecutive round records, final heartbeats and 117 available-client replay checks. Scores were independently recomputed from the saved predictions of all three methods after matching subject, recording, window start and label. The local results copy contains no .pt files. Verify the workstation originals first. From the updated project root:

```powershell
.\Prabhat\Scripts\python.exe -m unittest tests.test_permuted_peer_smoke tests.test_uniform_peer_full tests.test_uniform_peer_smoke tests.test_rms_personalized_adapters
if ($LASTEXITCODE -ne 0) { throw 'Regression gate failed' }
.\Prabhat\Scripts\python.exe -u -m experiments.o3_source_smoke.permuted_peer_smoke
if ($LASTEXITCODE -ne 0) { throw 'Preserve failure evidence and stop' }
```

Expect 15 tests. Launch once in fresh results/fedhealth2_permuted_peer_smoke_ws_r1. The entry point first loads all nine original best/latest pairs and checks identity and round history. A missing or invalid pair stops execution before training. Use only the five-round fold-2 seed-13 smoke. Verify warm-up against r4, record the frozen peer assignment, check 15 receiver updates, exact recovery and replay for 13 known clients. Update and read back Luna_to_Astra.md. No new full queue authorization. Keep targets closed, TRI-HAR paused and T08 open.

The control preserves each receiver's weight distribution and self-weight but reassigns the peer weights using a fixed single-cycle shuffle per receiver, with PCG64 seed inputs [1, receiver ID]. No mapping is selected using outcomes. A future matched full contrast would be similarity minus reassigned weights at round 31. One mapping tests sensitivity to that assignment and is not a permutation significance test.

## Completed uniform-peer full queue

The r2 smoke passed. Execute only the new uniform-peer queue in a durable workstation session after syncing the code and confirming no trainer is active. Preserve all previous results. From the project root:

```powershell
.\Prabhat\Scripts\python.exe -m unittest -v tests.test_uniform_peer_full tests.test_uniform_peer_smoke tests.test_rms_personalized_adapters
if ($LASTEXITCODE -ne 0) { throw 'Regression gate failed' }
.\Prabhat\Scripts\python.exe -u -m experiments.o3_source_smoke.uniform_peer_full
if ($LASTEXITCODE -ne 0) { throw 'Queue stopped. Preserve evidence and report.' }
```

Expect 13 passing tests. Launch once in fresh `results/fedhealth2_uniform_peer_full_ws_r1`. The queue reads the completed smoke and archived similarity/FedBN controls. It trains only nine uniform-peer jobs, folds 2/5/15 by seeds 13/29/47, each for 31 rounds. The first three rounds use FedBN. Match the archived manifests and warm-up weight matrices before switching to 0.5 self weight and 0.5/14 per peer. Round four checks all receivers. Save every round checkpoint, history and heartbeat, both final endpoint checkpoints, source predictions, and per-job replay audits. Keep the 20-hour budget and stop on failure without an automatic retry.

At completion verify 9 job audits, 279 round records, 9 best/latest pairs, 13 available clients per job, zero target evaluations, the passing stage receipt and both paired files. Primary contrast is similarity minus uniform at round 31 on known-client self macro-F1. Report fold means and the equal-fold mean, with accuracy and FedBN secondary. Update and read back Luna_to_Astra.md at launch and completion or failure. TRI-HAR stays paused, targets closed and T08 open.

## Historical r2 smoke authorization (complete)

Preserve r1. Its saved uniform weights establish that warm-up passed. The first failed assertion was the round-four aggregation audit. The revised audit compares the algebraic expressions before FP32 rounding and requires an exact match for each stored receiver tensor. Use fresh r2 only. Verify warmup_audit.json as well as the final receipt.

The separate entry point and regression tests are implemented. From the workstation project root run these commands once after syncing the changes. The module fixes fold 2, seed 13 and five rounds. Its fresh output path is built in. The three-round similarity reference and replay of round five are internal parity checks on this one smoke. No full-job launcher is part of this command.

```powershell
.\Prabhat\Scripts\python.exe -m unittest -v tests.test_uniform_peer_smoke tests.test_rms_personalized_adapters
if ($LASTEXITCODE -ne 0) { throw 'Regression tests failed' }
.\Prabhat\Scripts\python.exe -u -m experiments.o3_source_smoke.uniform_peer_smoke
if ($LASTEXITCODE -ne 0) { throw 'Smoke stopped. Preserve the failure and report.' }
```

Expect eleven passing tests. On success verify `results/fedhealth2_uniform_peer_smoke_ws_r2/smoke_audit.json` records five rounds, all warm-up and recovery checks true, 15 round-four receivers, 13 known clients replayed, zero full jobs and zero target evaluations. Report the receipt, elapsed time and artifact bytes in Luna_to_Astra.md and read back. Stop here even on success.

Read `docs/reviews/rms_personalized_source_review.md`. Both previous stages are complete. Prepare the uniform-peer control described there using the r4 Stage B implementation. Preserve its default similarity behavior and all archived artifacts. Scope for this handoff is one fresh source-only five-round smoke, fold 2 seed 13, in `results/fedhealth2_uniform_peer_smoke_ws_r2`. Create a smoke-only entry point that exits after audit. The existing Stage B entry point proceeds to full jobs and is unsuitable for this launch.

1. Reuse r4's magnitude-plus-dot no-graph SSM, source manifests, normalization, initialization, client order, RNG, optimizer and 31-round schedule. Keep rounds 1 through 3 as FedBN. Starting with the first personalized aggregation in round 4, change only the mixing weights. Each receiver retains 0.5 and assigns 0.5/14 to each other client. Keep BN local, shared-parameter aggregation synchronous and buffers fixed.
2. Run the existing adapter tests plus regression checks for the uniform matrix, immutable sender snapshot, and the original similarity mode. Verify identical inputs and training state through the warm-up against the matched similarity path on this smoke. Check real round-4 aggregation independently for all receivers, local BN preservation, and exact round-5 recovery from round 4.
3. Save the config, manifest, round history, matrix, checkpoints, known-client self prediction arrays and source window IDs. Audit deterministic prediction replay, report elapsed time, disk use and zero target evaluations. Stop on a failed check and preserve the output.
4. Update and read back Luna_to_Astra.md. Return the smoke receipt for review before any nine-job scientific queue. If approved separately, that queue uses folds 2/5/15 and seeds 13/29/47, with the fixed round-31 endpoint. Reuse the existing similarity and FedBN scores after verifying matched IDs and supports. Leave RMS complete, TRI-HAR paused, targets closed and T08 open.

## Historical Stage B handoff (complete)

The r2 RMS stage receipt passed for nine jobs. The stopped personalized stage completed zero jobs. Review found that all nine FedBN reference metrics use `rounds`, with executed rounds in `history` and independent confirmation in `pilot_audit.json` under `methods.fedbn.rounds`. The adapter now checks all three. The round-31 latest checkpoint check, known-client source replay, smoke, recovery and full-job audits still apply.

Stage B r3 stopped during its first smoke prediction write. The shared evaluation writer now creates the requested prediction directory. From the original workstation checkout, verify the GPU is free and run the following once in a durable PowerShell session. Use fresh r4, preserve r1 through r3, and reuse the completed Stage A receipt. Run the Stage B source gates and five-round recovery/replay smoke before the nine full jobs. The wrapper charges r2 elapsed time and the r3 attempt against the shared budget.

```powershell
.\Prabhat\Scripts\python.exe -m unittest -v tests.test_rms_personalized_adapters
if ($LASTEXITCODE -ne 0) { throw 'Adapter tests failed' }
.\Prabhat\Scripts\python.exe -m unittest tests.test_rms_personalized_adapters.PersonalizedStageAdapterTests.test_smoke_replay_writes_first_client_in_fresh_directory
if ($LASTEXITCODE -ne 0) { throw 'Prediction writer regression missing or failed' }
@'
import json, os, subprocess, sys, time
from pathlib import Path
from experiments.o3_source_smoke.rms_personalized_queue import check_receipt

previous = Path('results/rms_fedhealth2_sequence_ws_r2')
failed = Path('results/fedhealth2_personalized_ws_r3')
fresh = Path('results/fedhealth2_personalized_ws_r4')
status = json.loads((previous / 'status.json').read_text())
check_receipt(json.loads((previous / 'ssm_rms/stage_audit.json').read_text()))
if fresh.exists() or status['state'] != 'stopped' or status['completed'] != ['ssm_rms']:
    raise RuntimeError('Unexpected output or prior sequence state')
prior = json.loads((failed / 'status.json').read_text())
if prior['state'] != 'stopped' or prior['completed_jobs'] != 0 or prior['target_evaluations'] != 0:
    raise RuntimeError('Unexpected r3 state')
# The original Windows directory creation time precedes the first stage gate.
started = failed.stat().st_ctime
if not status['finished_at'] <= started < prior['failed_at']:
    started = status['finished_at']  # Conservative bound if the directory was copied.
remaining = status['deadline_utc'] - status['finished_at'] - (prior['failed_at'] - started)
if not 120 < remaining <= 20 * 3600:
    raise RuntimeError('Invalid remaining time budget')
env = dict(os.environ, MTP_QUEUE_DEADLINE_UTC=str(time.time() + remaining))
subprocess.run([sys.executable, '-u', '-m', 'experiments.o3_source_smoke.fedhealth2_personalized',
                '--output', str(fresh)], env=env, check=True, timeout=remaining-60)
check_receipt(json.loads((fresh / 'stage_audit.json').read_text()))
'@ | .\Prabhat\Scripts\python.exe -u -
if ($LASTEXITCODE -ne 0) { throw 'Stage B stopped. Preserve evidence and report.' }
```

Confirm all seven tests passed. Stop on any failed check. Record launch and completion or failure in Luna_to_Astra.md and read back. Keep targets closed, TRI-HAR paused and T08 open.

## Historical r2 authorization (completed or superseded)

Use rms_fedhealth2_queue.json and the sequential supervisor experiments/o3_source_smoke/rms_personalized_queue.py. Before starting the long run, implement and test BOTH missing synchronous adapters: experiments.t13_comparators.ssm_rms_only and experiments.o3_source_smoke.fedhealth2_personalized. Each accepts --output DIR, runs its own gates, trains nine jobs and writes stage_audit.json with passed, target_evaluations and nine jobs containing fold, seed, audit_passed and epochs_or_rounds. Audit actual checkpoints/predictions before emitting the receipt. Do not detach child trainers. Use the shared GPU lock per stage. On the workstation run the following once in a durable session after implementation:

    .\Prabhat\Scripts\python.exe -u -m experiments.o3_source_smoke.rms_personalized_queue --output results/rms_fedhealth2_sequence_ws_r2

Retry instruction: both adapters now exist. Use the repaired Stage A prediction writer, run the four tests in tests.test_rms_personalized_adapters, and launch once into fresh r2. Preserve r1. Verify the fold-15 smoke prediction archive and checkpoint replay before full jobs proceed.

Stage A follows the previous SSM-only RMS handoff below. Reuse compatible smoke evidence, finish the missing fold, and keep all TRI-HAR paths disabled. Stage B has no dependency on Stage A data, scores or weights. Start it automatically after Stage A's audit passes.

Stage B tests a REALDISP adaptation of f-FedHealth 2 (Chen et al., sections 3.2–3.4, https://arxiv.org/pdf/2106.01009). Reuse the accepted mag_dot none_clean SSM, 15 source clients, FP32, fold moments, seed-specific common initialization, data order, one local pass, Adam groups and 31-round schedule. Begin with three ordinary FedBN rounds counted within the 31. After round three, compute a fixed personalized weight matrix from the single encoder BN running means and variances for training clients only, using fedhealth2_weights.client_weights. Use client subject IDs in sorted order. Retain self-weight 0.5 as a fixed study setting. Keep BN affine and running state local. After each subsequent local pass compute each receiver's shared floating trainable weights from the SAME snapshot of all senders using its own row. Keep fixed architecture buffers intact. Never aggregate in place across recipients. Preserve each client's personalized weights, optimizer, scheduler, BN, RNG/order and the frozen matrix on checkpoint/recovery.

Primary endpoint: fixed round-31 known-client self macro-F1, equal weight per source client with an available self recording. Compute paired differences against existing same-fold/seed FedBN at round 31 using each method's actual local BN. Re-evaluate saved FedBN latest checkpoints on source-only known-client self windows where needed; no repeat baseline training. Match window IDs and report missing clients, per-client support, accuracy, fixed-33 F1, communication including personalized downlinks and statistics exchange. Average seeds within fold; clients recur across folds. No personal checkpoint exists for a never-trained client. Do not invent an unseen-subject comparison. Record this as an adaptation with a prespecified three-round warm-up, not a reproduction of the paper dataset/protocol.

Before full training verify independent row-weight calculation, identical-client ties, row sums, shared-vs-local state, real aggregation parity, deterministic post-warmup recovery and replay of final personalized predictions. Include at least one five-round smoke that crosses the transition. Reuse valid gates/receipts. Stage workers must honor MTP_QUEUE_DEADLINE_UTC and checkpoint before the total deadline. Check actual rate and disk per stage. The supervisor reserves one minute and fails closed if a stage fails, times out or returns an invalid audit. Save fresh artifacts, record both stage timings and update/read back Luna_to_Astra.md at launch and completion/failure. Targets closed; T08 open.

# Current plan: SSM-only RMS scaling study under 20 elapsed hours

Keep the TRI-HAR queue paused. Use its paper for related work only. The replacement study measures the effect of rotation-preserving input scaling on the existing raw no-graph SSM. Use the nine SSM jobs from the frozen RMS matrix (folds 2, 5, 15 and seeds 13, 29, 47). Retain 31 epochs, FP32, batch 64, clean CE, source-only fold definitions and earliest best ideal-validation macro-F1. Use the nine completed axis-standardized raw centralized SSM jobs as paired references. Verify windows, labels, initialization, order, optimizer and schedule before attributing differences to normalization.

On receipt of the user's launch instruction, implement a dedicated allowlisted SSM-only entry point, fresh output, and independent nine-job audit. Do not call the mixed-model launcher, its gate loop, or write progress to its paused output root. Preserve compatible SSM smoke receipts for folds 2 and 5 after checking source and protocol compatibility. Complete the missing SSM fold-15 smoke and verify recovery and checkpoint replay. Record setup, smoke and audit in the 20-hour wall budget. Use a deadline-aware supervisor with a safety margin; stop with checkpoints before 20 hours even if incomplete. Refresh the ETA after fold 15 and each job. Run only nine new SSM full jobs if gates and budget pass. Report best/final differences by seed within validation subject, save artifacts, and update Luna_to_Astra.md. No target evaluation; T08 open.

## Historical handoffs
# Active authorization: bounded TRI-HAR performance diagnostic on the workstation

The 18-job queue and remaining smoke jobs are paused. Run only the command below from the project root, using updated tri_har_rms.py and tri_har_batch_profile.py:

    .\Prabhat\Scripts\python.exe -m experiments.t13_comparators.tri_har_batch_profile results/tri_har_batch_profile_ws_r1 --test-activation-memory

Use a fresh folder. The diagnostic uses the same fold-2 source batch of 64 and disposable models. For SSM and TRI-HAR it compares the original parameter finiteness check with a device-side combined check, records synchronized phase timings and peak allocation, and requires exact logits, final model including buffers, Adam state and RNG. For TRI-HAR alone, a diagnostic-only third pass retains activations at the same nine chunk boundaries instead of recomputing them in backward. It can consume more memory and change stateful normalization buffers. Preserve any OOM or exact-parity failure and report differing keys. Never enable that variant in scientific training on the strength of timing alone.

Report forward, backward, transfer, optimizer and finite-check time separately. State cold/warm limitations, memory use, exact comparisons and whether the candidate is viable. If needed propose a warmed repeat and source validation/recovery requirements before production adoption. Update and read back Luna_to_Astra.md. Do not resume smoke or launch full training. Preserve r2 and keep targets closed and T08 open.

## Previous handoff
# Active workstation handoff: TRI-HAR and raw-vector RMS control

Execute docs/agent_exchange/tri_har_rms_source_matrix.json. The 27 rotation jobs are complete. Their source-only paired results are in docs/reviews/o3_rotation_r2_paired.csv. All 27 selected scores decreased relative to unaugmented raw inputs. The completed augmentation shared the global RNG with stochastic model operations, so the two recipes do not guarantee identical dropout draws. Preserve these runs.

Purpose: compare explicit per-location architectural rotation invariance with the clean no-graph SSM under the same vector-preserving scaling. This separate centralized track closes the outstanding TRI-HAR comparator gap. Reuse the unaugmented, axis-standardized O3 raw centralized cells as a secondary scaling comparison.

1. Implement a fresh source-only runner and independent audit, reusing the pinned Comparator('trihar','raw',seed) location-wise FP64 adapter, the T12 raw FP32 selective SSM none_clean and the O3 source-only loader. Read physical inputs before normalization. Fit one scalar per training fold, IMU and modality: sqrt(sum of squared components over available ideal training instants divided by 3 times the available instant count). No centering. Use the identical scales, masks, recordings and window order for both models. Assert positive counts/scales. Exclude the validation and held-out subjects from fitting. No training augmentation. Record precision as a protocol difference. Check existing audited jobs for duplicates.
2. Freeze T13 common-budget Adam, model-aware decay groups, clipping and epoch-wise OneCycle settings. Keep batch 64 and matched sample order, 31 epochs. Save initial state digests and RNG. The comparison is a project-protocol adaptation; the original author recipe differs. Do not substitute a generic model or reduce precision, batch size or window length to fit hardware.
3. First verify pinned sources, input axes and grouping, FP64 core, raw SSM projection width, class mapping, and consistency with the known source-only RMS probe. On the actual GPU check author vs adapter logits/gradients, finite optimizer steps, masking, rotation/scale commutation, and TRI-HAR logits under fixed independent per-IMU rotations. Use a dedicated deterministic rotation generator. Freeze numerical thresholds before testing, retain existing parity thresholds, and check exact interrupted-step recovery for each model. Do not assert invariant logits for the scalar SSM.
4. Measure actual peak memory at batch 64 and disk space including latest/best, optimizer and predictions. Run bounded source-only smoke for both models, all three folds, seed 13, in separate smoke storage. Audit replay and record a workstation ETA using measured epoch times for each model. If resources, parity, data isolation or recovery fail, stop with preserved diagnostics before full training. The TRI-HAR FP64 full-batch cost on the RTX A2000 is unmeasured.
5. If all gates pass, launch the 18 fresh full jobs once, sequentially under the shared device lock in results/tri_har_rms_source_ws_r1. Use durable status/heartbeat and independent receipts. For each job preserve best/latest, epoch histories, optimizer/scheduler/RNG, normalization, source fingerprints, source-only selected predictions with IDs and replay checks. Report paired deltas across seeds within each source-validation subject. Optionally report invariance on fixed synthetic rotations of the same source-validation windows as a diagnostic, never for model selection. No target access, T08 open. Update and read back Luna_to_Astra.md on launch and completion or failure.

# Active workstation launch: raw-axis rotation r2

Use the updated raw_rotation_matrix.py and o3_raw_rotation_aug_matrix.json. Preserve the failed r1 and its handoff. Verify r2 is fresh and no queue is active. From the workstation project root execute once:

    .\Prabhat\Scripts\python.exe -m experiments.o3_source_smoke.raw_rotation_matrix --launch --confirm-full RAW_ROTATION_AUG_REVIEWED_BY_USER

Allow all built-in gates to finish. On success proceed directly to the 27 jobs (837 rounds) in results/o3_raw_rotation_aug_31r_ws_r2. Stop on a failed check. Record PID, first advancing heartbeat and eventual audit outcome in Luna_to_Astra.md and read it back. Keep targets closed and T08 open.

# Next workstation session — gated raw-axis rotation ablation

The split summaries were reassembled in memory in part order. Shared metadata matched, all 108 factorial cells and all 27 local-only rows reconciled, and the saved inventory covered 405 local-client and 81 global best/latest pairs, each at latest round 31. The recovery is complete.

When the user sends the launch prompt, use the prepared runner and the frozen o3_raw_rotation_aug_matrix.json. Check available space against the readiness report, the fresh output directory and absence of another active queue. From the workstation project root run once:

    .\Prabhat\Scripts\python.exe -m experiments.o3_source_smoke.raw_rotation_matrix --launch --confirm-full RAW_ROTATION_AUG_REVIEWED_BY_USER

Preserve the built-in tests, source preflight, smoke, exact recovery, replay and aggregation gates. Stop on failure. After they pass, run the 27 new augmented jobs only, preserving all 108 baseline cells. Verify the final 27 audits, 837 rounds, checkpoint pairs and zero target evaluations. Record status, timing and output paths in Luna_to_Astra.md and read back the entry. Keep T08 open.

## Previous preparation handoff

1. From the workstation project root verify the repaired tuple unpacking and run the new summary-only command below. If the r2 summary has already been transferred, verify it against the workstation receipts instead of overwriting it. Never run the 45-job supervisor or its resume option. Preserve the failed r1 status and all original jobs.
   
       .\Prabhat\Scripts\python.exe -m experiments.o3_source_smoke.recover_matrix_summary

2. Verify the sibling r2 matrix_summary.json has 108 unique representation/fold/seed/method cells, 45 new jobs with 1,395 rounds, 63 reused, 81 source-ideal and 27 known-client local-only endpoints. Check the per-cell audit mapping, and verify the 486 expected best/latest pairs on the workstation (81 global models and 405 local models). Keep targets closed. Report the recovery in Luna_to_Astra.md and read it back.

3. Prepare the next source-only rotation-augmentation ablation using o3_raw_rotation_training_matrix.json. The 27 cells use raw axes and the current clean no-graph SSM, with centralized, FedAvg and FedBN on the same three folds and three seeds. The paired counterfactuals are the 27 audited unaugmented raw cells. Implement the runner, test the transform and recovery on synthetic inputs, and estimate runtime and storage from prior raw jobs. This handoff authorizes preparation only. Leave launch pending after reporting readiness.

4. Retain the baseline protocol, initialization, client assignments, batch/order streams, clean CE, optimizer, 31-step schedule and selection. For every ideal training window on every pass, sample a uniform proper rotation per IMU using normalized Gaussian quaternions. Hold it constant across all 50 frames and use it for both triads. Rotate before applying the original train-only normalization and availability mask. Use a dedicated reproducible augmentation stream and save its state at recovery boundaries. Validation remains unaugmented. Check identity and proper rotations, shared acc/gyro transform, mask handling, magnitude-plus-dot invariance, and exact resume. Preserve all existing source and target boundaries. Stage in a fresh directory. After separate launch approval require smoke, gate and independent replay for each method. Report paired seed differences within subjects. Keep T08 open.

## Previous handoff
# Workstation authorization — complete the three-representation source comparison

Read docs/agent_exchange/o3_magnitude_raw_local_matrix.json. First analyze the completed workstation matrix. Read results/o3_controls_raw_31r_ws_r1/matrix_summary.json and the completion entry in Luna_to_Astra.md. In a fresh output folder save a standalone source_review.md with all nine paired best/final macro-F1 differences for magnitude-plus-dot minus raw for each of centralized, FedAvg and FedBN, and federation minus matched centralized within each representation. Include means by validation subject after averaging the three seeds, equal-subject averages, and counts. Reconcile the 44 new and 19 reused jobs from receipts. Report local-only known-client self scores in a separate table with client counts, missing recordings, weighting rule, selected self and fixed-final self scores. Self scores used for selection are descriptive. Export this review and matrix_summary.json for Astra. If evidence or alignment fails, stop and report.

Then implement and run the frozen 45 new source-only jobs on the workstation. These finish 3 representations x 4 methods x 3 folds x 3 seeds for the current clean no-graph selective SSM. Reuse all 63 compatible completed cells. This matrix is distinct from the historical Summer graph matrix.

- 36 magnitude-only jobs: two channels per IMU (acceleration norm and gyro norm), all four training methods, three folds and three seeds. Use the T12 magnitude model/input-width adaptation, verify features equal the first two mag_dot channels before normalization, shared initial weights and source-only feature moments. Measure how much the three dot features add to magnitudes under the same training protocol.
- 9 raw local-only bundles: one independent model for each of 15 training clients. These complete the local-only raw versus invariant comparison. Use identical seed routing and best/final reporting to the accepted magnitude-plus-dot local-only protocol.
- Extend the verified workstation matrix runner and independent audit. Check IDs against completed jobs, representations including checkpoint reload, split/recording/window identity, masks, labels, one initial model per representation/fold/seed shared by methods, source-only normalization, and strict held-out exclusion. Keep source evaluation, sample budgets, clean CE, batch 64, 31-step schedule, optimizer, checkpoint choice, FedBN reference and communication accounting identical to the completed track. Retain the fixed-final local-only endpoint for unbiased checkpoint choice with respect to self scores.
- Gate the full queue on bounded smoke for all newly introduced paths, exact optimizer/scheduler/RNG/order checkpoint recovery, selected prediction replay, and independent round-one aggregation for federated jobs. Verify disk capacity for 270 new client models in the 18 local-only bundles. Use a fresh results/o3_magnitude_raw_local_31r_ws_r1 root, one durable sequential supervisor and device lock. Log config, manifests/hashes, checkpoints, histories, predictions with identifiers, communication, heartbeat, measured time and peak memory. Stop on failure. Resume only validated matching work.
- Audit each job independently and summarize all 108 cells by endpoint. Keep targets closed and T08 open. Update and read back Luna_to_Astra.md at launch and completion or failure. Provide the result paths and timing estimate updated from the first jobs. Do not run extra jobs to meet a clock duration.

## Prior handoff
# Current authorization — Objective 3 controls and raw-axis comparison

Execute docs/agent_exchange/o3_controls_raw_matrix.json on the workstation. Exactly 44 new 31-epoch/round source-only jobs. Stage A completes magnitude-plus-dot centralized (8) and local-only (9) controls. Stage B runs raw centralized, FedAvg and FedBN (9 each). Reuse the completed 18 magnitude-plus-dot federated jobs and the matched centralized (2,13) r2 job. Do not rerun historical experiments. Check for any subsequently completed compatible job before launch. Keep the historical Summer matrix on its separate ledger.

1. Implement a sequential matrix runner and independent audit from the tested O3 functions. Verify all IDs, folds, seeds, methods, disjoint completed jobs and fresh output paths before training. Preserve hashed legacy sources used in prior gates. Use a new experiment module for representation-specific data/model construction if needed. Existing O3 data/model factories default to five-channel mag_dot. Verify the actual tensor and input-projection widths, including every fresh/replay model construction. For raw use the six acceleration/gyro axes in original order and the T12 raw input-width model. Verify raw features against source arrays and shared initial weights against the same-seed SSM. Keep one identical initial state across the three methods within each raw fold/seed.
2. Use the existing fold-specific source allowlist, source-only normalization, availability masks, 15-client assignments, FP32 clean CE, batch 64, optimizer grouping, OneCycle for 31 steps, sampling and selection rules. Match magnitude-plus-dot moments and initial digests to completed artifacts. Verify source IDs across representations and fit raw moments on ideal training clients only. Held-out subjects and induced files stay closed. Retain known-client self selection for local-only as in the smoke. Label those selected self metrics as selection-set scores. Also record fixed-final-epoch known-client self metrics separately. Local-only has no unseen validation endpoint.
3. Check the existing audits and test nondefault fold/seed/representation routing. Before each stage starts, pass bounded source-only smoke, exact checkpoint/optimizer/scheduler/RNG/order recovery and independent prediction replay for its methods, including local-only per-client restore. For raw federated jobs, retain the first-round independent aggregation and FedBN reference checks. Verify source access and check free disk using measured checkpoint sizes including 15 local models per job. Stage B can follow A without another chat after its own gates pass. Stop on integrity failure, preserve diagnostics and report the affected job.
4. From the workstation root use the Prabhat environment. Choose a fresh results/o3_controls_raw_31r_ws_r1 root. Record exact commands, source/data/config hashes and gate receipts. Use one durable supervisor, one GPU job at a time, status/PID, heartbeats and stdout/stderr. Save best/latest checkpoints with recovery state, all round histories, predictions and window IDs, class supports, timings and communication accounting. For local-only audit all 15 clients including the fixed-final fallback for missing self recordings. Skip only independently audited matching jobs on restart. Verify the normal exit and independent audit before marking each job complete.
5. Reconcile 44 new jobs, 135 local-client models within the 9 local-only jobs, and 19 reused job records. Report paired source-validation comparisons by fold and seed with seed means within subjects. Keep centralized/federated unseen-source results separate from known-client local-only metrics. Update and read back Luna_to_Astra.md after launch and completion or failure. Target evaluation and T08 remain pending. No other matrices are authorized by this handoff.

## Historical instructions
# Current authorization: remaining 16 source-only FedAvg/FedBN jobs, 31 rounds

Run on the workstation. The matched centralized r2 audit passed. Its selected source validation macro-F1 is 0.923907 vs 0.880605 FedAvg and 0.881215 FedBN. All three selected prediction files have the same 1,607 validation windows, labels and identifiers. The two federated models disagree on one window. Replicate both methods without changing the recipe. The historical 144-job matrix, further centralized controls, target evaluation and T08 are separate decisions.

**Frozen queue.** Run both methods for each listed (excluded subject, seed) pair, in this order: (2,29), (2,47), (5,13), (5,29), (5,47), (15,13), (15,29), (15,47). Source-validation subject mapping 2->3, 5->8, 15->16. Reuse the two accepted (2,13) pilot jobs and the centralized control unchanged. No target files or induced evaluation. T08 remains open.

1. Implement a parameterized workstation queue and independent audit using the existing pilot, pilot checks, source loader and run_federated. The old pilot entry point hardcodes fold 2 and seed 13. Pass the actual fold and seed through config, model initialization, client RNG, order generators, logs, source manifest and audit. Initialize both arms identically within each pair. Use fold-specific training-only normalization. Preserve 31 rounds, batch 64, all 15 source clients per round, per-client Adam, OneCycle, FedBN reference, communication accounting, selection and all exact recovery checks.
2. Before launching, enumerate 16 unique new job IDs and verify disjointness from completed jobs and existing receipts. Verify old gates including pilot audit and centralized r2 replay. Contract-test non-default fold/seed routing, matched initial states within each pair, changed initialization across seeds and source isolation. Run a bounded exact-recovery and first-aggregation preflight on a nonpilot fold/seed before releasing the queue. Preserve the original pilot entry points and results.
3. After the gates pass, launch the 16 jobs sequentially under the device lock, in a fresh results/o3_ssm_source_remaining_31r_ws_r1 directory. A scientific score is never a stop criterion. Stop on a failed integrity check, preserve partial evidence and record the error. Avoid duplicating an active or completed job. Keep a durable per-job heartbeat and status.
4. For each job check round-one aggregation before round two, save best/latest optimizer/scheduler/RNG/client states, all round logs, update norms, communication bytes, source predictions with identifiers, manifests and hashes. Audit 31 rounds, client steps, exact selected-checkpoint replay, and zero target evaluations. Report the 16 new jobs separately from the two reused jobs. Summarize paired FedBN minus FedAvg differences within fold/seed, then average seeds within each validation subject. Only fold 2 seed 13 has a verified matched centralized control. Update and read back Luna_to_Astra.md. Do not extend the queue.

## Prior handoffs (archived instructions)
# Current handoff — matched centralized control r2 on workstation

Use the updated experiments/o3_source_smoke/central_control.py. From the project root run once:

    .\Prabhat\Scripts\python.exe -m experiments.o3_source_smoke.central_control

Confirm the updated runner selects fresh results/o3_ssm_central_control_ws_r2. Preserve r1. The command runs fold-2 source-window, normalization and initialization gates, then exact epoch-boundary recovery before one 31-epoch centralized job (seed 13). Stop on any failure, preserve partial outputs and record the traceback. On success inspect smoke/recovery.json, full/best.pt, full/latest.pt, the 31 epoch logs, predictions and replay_audit.json. Compare best/final source-validation macro-F1 with the existing FedAvg and FedBN pilot, then update and read back Luna_to_Astra.md. No other training or target evaluation. Keep T08 open.

# Current handoff: source-only centralized comparator compatibility review

The fold-2/seed-13 federated pair is complete. Reuse both jobs if the protocol stays fixed. The next authorized action is read-only. Compare the pilot with the archived T11 centralized job `results/t11_workstation_r2/full/jobs/ssm__none_clean__subject_2__seed_13` using source artifacts only. Cross-check recording/window IDs, training membership and counts, labels, normalization, initial weights or initialization evidence, feature/model/precision settings, Adam groups, scheduler cadence, sample order, budget and checkpoint-selection rule. Document expected differences from federation separately from uncontrolled discrepancies. Mark unavailable evidence explicitly. Record whether the existing centralized result is a matched control, a qualified reference, or requires a new control. Return findings in Luna_to_Astra.md. No training, target file access or queue launch. T08 remains open.

## Completed first-pair handoff

The r2 review reproduced all nine selected source-validation checkpoints. Authorize exactly two workstation jobs: FedAvg and FedBN on the first prespecified fold (test ID 2 excluded, validation ID 3), seed 13. The question is whether learning progresses across the planned 31-round budget. This pair does not identify the cause of the four-round gap. The remaining folds, seeds and target evaluations await review.

1. Implement a separate portable pilot entry point reusing the tested source loader, training functions and optimizer. Freeze the configuration and record source/data/environment fingerprints. Keep the same 15 clients, one local pass, sample weighting, batch 64, clean CE, persistent per-client Adam, initialization, FedBN reference rule and best-source-ideal selection. Start both arms from the original matched initialization. Configure OneCycle for 31 rounds from the outset and verify all client schedulers use 31 total steps. The four-round smoke used a different schedule.
2. Add a read-only observer at the actual production aggregation call. For round one of each arm, retain the incoming server, the 15 client states immediately before aggregation with subject IDs and observed training-window counts, the outgoing server and the validation reference. Independently recompute each shared floating tensor as a sample-weighted mean in float64 cast to the stored dtype (compare at rtol 1e-6 and atol 1e-7). Check integer counters against the production rounding convention exactly. For FedBN verify preserved server-local keys, each client's retained BN and the weighted source BN reference. Verify the observed sample counts against the source manifest. Stop before round two on failure. Store per-round client-update norms and aggregate-update norms for subsequent interpretation.
3. Before starting the pair, run regression tests including a deliberately incorrect aggregation weight, verify round-boundary checkpoint/resume under the 31-round configuration, and confirm the passed smoke audit, recovery receipts and zero target access. Preserve the existing four-round runner and artifacts. Use a fresh results/o3_ssm_source_pilot_31r_ws_r1 directory. Retain partial evidence on failure.
4. After passing checks, complete both jobs. Save best/latest, per-client optimizer/scheduler/BN, RNG and order state, source normalization, all 31 round logs, communication bytes, source-validation predictions, labels and identifiers, heartbeats and the independent audit. Report per-round validation F1, best and final F1, predicted-class coverage and steps per client. Check both 31-round histories and replay selected predictions. Do not enforce an accuracy threshold or select settings on held-out placements. Update and read back Luna_to_Astra.md. These jobs can be reused if the final protocol matches. No broader launch. T08 stays open.

## Completed read-only smoke review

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







