# Proposed Objective 3 residual-repair evaluation protocol

Status: protocol drafted from existing code, documentation and saved manifests. Target files remain closed; approval is required before target preflight or scoring.

## Target artifact map

| Held-out subject/fold | Condition | Expected source recordings | Expected cached windows |
|---:|---|---|---:|
| 2 | ideal | subject2_ideal.log | 1820 |
| 2 | self | subject2_self.log | 1974 |
| 2 | induced | subject2_mutual4.log, subject2_mutual5.log, subject2_mutual6.log, subject2_mutual7.log | 8531 |
| 5 | ideal | subject5_ideal.log | 1859 |
| 5 | self | subject5_self.log | 1891 |
| 5 | induced | subject5_mutual4.log, subject5_mutual5.log, subject5_mutual6.log, subject5_mutual7.log | 7184 |
| 15 | ideal | subject15_ideal.log | 1485 |
| 15 | self | subject15_self.log | 1737 |
| 15 | induced | subject15_mutual5.log, subject15_mutual6.log, subject15_mutual7.log | 5529 |

For each source filename `subjectN_*.log`, the expected cache path is `dataset/workstation_o1/subjectN_*.npz`; the original source path is `har_data/REALDISP/subjectN_*.log`. Subject 15 induced uses mutual5/6/7 only; mutual4 is explicitly excluded by the frozen fold manifest.

## Eligibility and labels

Use the frozen fold recording list and all cached windows in those recordings. Preprocessing uses 50 samples with stride 25, retains only complete windows, assigns the majority raw activity label, drops raw label 0, and maps raw labels 1..33 to IDs 0..32. A tie follows `Counter.most_common(1)` ordering. Carry each window's sensor availability mask into the model; do not drop a window separately for either arm. Stop at evaluation preflight if any mapped artifact, count, shape, label range or all-sensors-missing check disagrees with the frozen metadata.

## Scoring, pairing and aggregation

Load both `local_repair` and `graph_repair` checkpoints for each fold 2/5/15 and seed 13/29/47. Primary score uses `best.pt`, selected only by highest fixed-33 source-ideal validation macro-F1 with earliest-round tie break. `latest.pt` is a secondary round-31 sensitivity result. Apply the same saved fold-specific source-training `mag_dot` mean/std to both arms; do not fit anything on placement data.

Compute fixed-33 macro-F1 as the unweighted mean of class F1 for IDs 0..32, assigning zero when a class has no positive support; compute accuracy across all eligible windows. Report support and a 33x33 confusion matrix. For every arm pair, assert exact equality of ordered `(subject, scenario, recording, window_start)` IDs, labels and availability masks before scoring.

Report each fold/seed/condition result, then compute graph-minus-local paired deltas within each fold/seed/condition. Average the three seed deltas within each held-out subject, report each of the three subject means and their equal-weight mean. Do not pool windows across folds or treat seeds as independent participants. The proposed primary comparison is 54 paired cells (best checkpoints); 54 latest-checkpoint cells are secondary.

## Previously inspected induced condition

The induced condition was inspected in prior T11/T13 reviews. Keep all induced comparisons descriptive and ineligible as untouched confirmatory evidence. In particular, the T13 review identifies subject 15 as a previously inspected difficult induced fold.

## Sources and unresolved items

Rule-level source paths and references are listed in `proposed_manifest.json`. The fold preflight and cache audit map all 17 expected target artifacts and counts, but they do not carry content SHA-256 values. Actual file presence, integrity and window-ID equality are therefore unverified while targets are closed. The current O3 data loader is source-only; a dedicated target loader/pairing gate has not been implemented. Numeric label IDs are defined; a class-name table was not found (not needed for these metrics). These items remain evaluation-approval gates.

No target data was opened and no training was run. TRI-HAR remains paused; T08 remains open.
