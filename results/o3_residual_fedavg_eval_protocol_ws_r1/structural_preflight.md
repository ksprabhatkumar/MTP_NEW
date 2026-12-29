# No-inference structural pairing preflight - COMPLETE - 2026-12-30

Run only after Astra separately approves the v2 manifest and a passing v2 inventory receipt. It rehashes all 34 files against the inventory baseline, then checks the nine subject/condition groups for all three seeds (27 structures). It parses cached NPZ arrays but performs no model loading, inference or scoring. It uses the source normalization manifests and offline loader to assert pair identity for ordered keys, labels, masks and normalized inputs. Hash continuity is only continuity from the first authorized inventory, not historical identity.

```powershell
.\Prabhat\Scripts\python.exe -m experiments.o3_source_smoke.residual_eval_structure `
  --manifest results/o3_residual_fedavg_eval_protocol_ws_r1/proposed_manifest_v2.json `
  --inventory results/o3_residual_target_inventory_ws_r2/inventory.json `
  --project-root . `
  --output results/o3_residual_window_pair_preflight_ws_r1 `
  --confirm-structure TARGET_STRUCTURE_REVIEWED_BY_USER
```

The exact command above was run once. `results/o3_residual_window_pair_preflight_ws_r1/structural_preflight.json` passed 34 hash-continuity checks, 27 seed-paired structures and 9 across-seed consistency groups. It parsed manifested cached NPZs for structure only; no model inference or scoring occurred. Historical identity remains unverified.

