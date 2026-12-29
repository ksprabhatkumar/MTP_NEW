# Inventory-only target preflight (prepared, not executed)

The command below is for a later separately approved inventory. It must not be run as part of the offline loader handoff:

```powershell
.\Prabhat\Scripts\python.exe -m experiments.o3_source_smoke.residual_eval_inventory `
  --manifest results/o3_residual_fedavg_eval_protocol_ws_r1/proposed_manifest.json `
  --project-root . `
  --output results/o3_residual_target_inventory_ws_r1 `
  --confirm-inventory TARGET_INVENTORY_REVIEWED_BY_USER
```

The module requires explicit paths and the review token. It checks only the manifested original `.log` and cached `.npz` paths, file presence, size, modification time and SHA-256. It does not parse NPZ arrays, load a model, run inference or compute scores. It creates a fresh `inventory.json` and fails on missing files. Its first observed digest is only a baseline for later reads; it cannot establish that these exact bytes were used historically. This command was not executed, and `results/o3_residual_target_inventory_ws_r1` was not created.
