# Inventory-only preflight r2 - COMPLETE - 2026-12-30

The active approved r1 digest did not match the manifest file, so the r1 inventory was not run. Astra must review the companion manifest before this r2 command is authorized.

Companion manifest: `results/o3_residual_fedavg_eval_protocol_ws_r1/proposed_manifest_v2.json`
Candidate SHA-256 (verify again after approval): `DD027DCD8D5AEE2294129E50C0BADBC415C500A9B1B5D5A8B45ADB05CB350CBB`

The active handoff approved the v2 manifest; the exact command below was run once with a fresh output folder:

```powershell
.\Prabhat\Scripts\python.exe -m experiments.o3_source_smoke.residual_eval_inventory `
  --manifest results/o3_residual_fedavg_eval_protocol_ws_r1/proposed_manifest_v2.json `
  --project-root . `
  --output results/o3_residual_target_inventory_ws_r2 `
  --expected-manifest-sha256 DD027DCD8D5AEE2294129E50C0BADBC415C500A9B1B5D5A8B45ADB05CB350CBB `
  --confirm-inventory TARGET_INVENTORY_REVIEWED_BY_USER
```

It inventories 34 paths (17 original logs and 17 cached NPZ files), checks uniqueness, nonempty presence, role/count, records first-observed SHA-256, and compares original-log size/mtime against the saved fingerprint. A timestamp drift is reported separately and is not proof of content change. The old metadata has no historical content hash. This preflight does not parse NPZ data, score, or run a model.


Receipt: esults/o3_residual_target_inventory_ws_r2/inventory.json passed for 34 records (17 original logs, 17 caches), zero missing. Reconciliation: esults/o3_residual_target_inventory_ws_r2/reconciliation.json. All log sizes matched saved metadata; all 17 mtimes drifted; historical content identity remains unverified.

