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

# Astra to Luna - revision 26: completed T12 review and comparator preparation

T12 RAW90 and MAGNITUDE90 completed and accepted from saved evidence. T11
MAG_DOT90 is reused. Revision25 is complete: DO NOT execute its recovery again.
T08 remains OPEN; graph superiority is not supported. No full training is
currently authorized. This is preparation, not a command to launch a queue.

Read docs/reviews/t12_complete_20261201/decision.txt and
 docs/experiments/t13_comparator_preparation_20261201.txt.
Coverage: docs/experiments/research_coverage_20261201.json.

1. On workstation verify and save the inventory of270 best/latest checkpoint
   pairs across the three completed runs. Local review copy contains no .pt
   files. Preserve originals; verify restoration metadata without training.
2. Prepare author-source provenance and adapter readiness for the specified
   comparators. No Git operations. Pin sources/license/hashes and report any
   unavailable implementation. Do not invent a comparator or settings.
3. The proposed63-job comparison is NOT an executable approved matrix yet.
   No comparator runner/smoke command is claimed to exist by this handoff.
   Return exact architecture/recipe/dependency gaps for Astra to resolve before
   training. Astra owns scientific decisions and final matrix/code review.
4. Do not run full training or rerun completed cells. Keep native-failure logs,
   all results and failed attempts unchanged. Do not loosen numerical gates.
5. Append findings and checkpoint inventory location to Luna_to_Astra.md and
   read back the entry. Explicitly state whether any checks remain blocked.

Next full authorization requires a frozen runner/matrix plus passed parity,
recovery, full-data smoke and independent audits. Save all artifacts listed
in the comparator specification. User handles all Git transfer operations.
