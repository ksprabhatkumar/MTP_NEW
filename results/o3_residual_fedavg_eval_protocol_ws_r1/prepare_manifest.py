import hashlib, json
from pathlib import Path
ROOT=Path.cwd(); OUT=ROOT/'results/o3_residual_fedavg_eval_protocol_ws_r1'
if any(p.name not in {'prepare_manifest.py','proposed_manifest.json','protocol.md','evidence_check.json'} for p in OUT.iterdir()): raise SystemExit('protocol folder not fresh')
def read(p): return json.loads(Path(p).read_text(encoding='utf-8'))
fold_path=ROOT/'results/summer_o1_session_20261017_232945/training/fold_preflight.json'
folds=read(fold_path); audit=read(ROOT/'dataset/workstation_o1/audit.json')
closeout=read(ROOT/'results/o3_residual_fedavg_closeout_ws_r1/evaluation_manifest_proposed.json')
index={r['source']:r for r in audit['recordings']}
subjects=(2,5,15); seeds=(13,29,47); arms=('local_repair','graph_repair')
expected=[]; align={}
for subj in subjects:
    f=folds[str(subj)]
    for cond in ('ideal','self','induced'):
        files=[]
        for src in f['recordings'][cond]:
            if src not in index: raise ValueError(f'fold map source missing from saved audit metadata: {src}')
            row=index[src]
            if int(row['subject'])!=subj or row['scenario']!=cond: raise ValueError(f'manifest identity mismatch {src}')
            if row['windows']<=0: raise ValueError(f'empty expected target recording {src}')
            files.append({'manifest_source':src,
              'original_expected_path':f"har_data/REALDISP/{src}",
              'cached_expected_path':f"dataset/workstation_o1/{Path(src).stem}.npz",
              'expected_windows':int(row['windows']),
              'manifest_fingerprint_only':row.get('fingerprint'),
              'content_sha256_available':False})
        expected.append({'heldout_subject':subj,'condition':cond,'recordings':files,
                         'expected_windows':sum(x['expected_windows'] for x in files),
                         'excluded_recordings_for_fold':f['excluded_recordings']})
    vals=[]
    for arm in arms:
      for seed in seeds:
        sm=read(ROOT/f'results/o3_residual_fedavg_full_ws_r1/{arm}/fold_{subj:02d}_seed_{seed}/source_manifest.json')
        if sm['fold']!=subj or sm['model']['arm']!=arm or sm['model']['representation']!='mag_dot': raise ValueError('source checkpoint manifest identity mismatch')
        vals.append((sm['normalization'],sm['mean'],sm['std']))
    if any(v!=vals[0] for v in vals[1:]): raise ValueError(f'arm/seed normalization mismatch for heldout subject {subj}')
    norm_json=json.dumps(vals[0],sort_keys=True,separators=(',',':')).encode()
    align[str(subj)]={'passed':True,'feature_mode':'mag_dot','train_windows':int(f['counts']['train']),
      'same_persisted_normalization_across_arms_and_seeds':True,
      'normalization_sha256':hashlib.sha256(norm_json).hexdigest(),
      'normalization_source':'paired full-run source_manifest.json files'}
# Cross-check the subject-15 induced exclusion explicitly; no target data is opened.
s15=next(x for x in expected if x['heldout_subject']==15 and x['condition']=='induced')
if [x['manifest_source'] for x in s15['recordings']]!=['subject15_mutual5.log','subject15_mutual6.log','subject15_mutual7.log']:
    raise ValueError('subject-15 induced source list/exclusion changed')
checkpoint_jobs=closeout['jobs']
if len(checkpoint_jobs)!=18: raise ValueError('expected 18 checkpoint manifests')
manifest={
 'manifest_id':'o3_residual_repair_target_protocol_r1',
 'status':'proposed_pending_approval',
 'scope':'Evaluation protocol only; no trainer, target file, or target cache was opened.',
 'target_data_accessed':False,'target_evaluations_performed':0,
 'arms':{'primary_candidate':'local_repair','matched_comparator':'graph_repair','paired_contrast':'graph_repair minus local_repair'},
 'folds_subjects':list(subjects),'seeds':list(seeds),
 'checkpoints':checkpoint_jobs,
 'checkpoint_rules':{'primary':'best.pt','rule':'maximum source-validation ideal fixed-33 macro-F1, earliest round on ties',
  'secondary_sensitivity':'latest.pt (round 31)','selection_uses_target':False},
 'normalization':{'feature_mode':'mag_dot','rule':'use saved per-fold source-ideal-training mean/std; do not refit on any placement condition',
  'availability':'apply the saved per-window sensor availability mask identically to both arms',
  'manifest_alignment':align},
 'target_artifact_map':expected,
 'window_eligibility':{'source':'prepare_workstation_data.py and saved workstation_o1 audit/fold manifests',
  'window_length_samples':50,'stride_samples':25,
  'starts':'0,25,50,... through the last complete 50-sample window',
  'label_per_window':'mode of the 50 raw activity labels; Counter.most_common(1) gives first encountered class on a tie',
  'drop':'raw activity label 0 windows are omitted before caching',
  'mapping':'raw activity labels 1..33 map to class IDs 0..32 by subtracting 1',
  'sensor_availability':'per sensor available unless all selected sensor values across the 50 samples and six channels were missing; keep cached windows and pass availability mask; stop if a window has no available sensor',
  'fold_file_exclusion':'follow each frozen fold_preflight recordings list exactly; subject15_mutual4.log is excluded from fold-15 induced scoring; never add it back'},
 'scoring':{'unit':'all eligible windows pooled within one subject x condition x fold x seed x arm x checkpoint rule',
  'fixed33_macro_f1':'mean of per-class F1 for class IDs 0..32 using zero_division=0, including classes absent from true labels',
  'accuracy':'number of correct predictions divided by all eligible windows',
  'support':'report true-label support for all 33 class IDs',
  'confusion':'33x33 confusion matrix with rows/columns class IDs 0..32',
  'selection':'target metrics never select checkpoints or alter normalization'},
 'identical_window_pairing':{'pair_key':['heldout_subject','condition','recording','window_start'],
  'procedure':'Build each fold/condition input and ordered window-ID/label array once, then score both arm checkpoints on that same tensor/order. Before score comparison assert exact equality of IDs, labels, availability masks and source normalization; record predictions separately. For induced concatenate the frozen recording list in manifest order.',
  'planned_primary_scores':54,'latest_secondary_scores':54,'induced_comparison':'descriptive only'},
 'aggregation':{'report':'all per-fold/seed/condition/arm/checkpoint metrics and supports',
  'paired_delta':'within each fold, seed, condition and checkpoint rule compute graph_repair minus local_repair on identical windows',
  'summary':'average the three seed-level paired deltas within each held-out subject, then report the three subject means and their equal-weight mean; do not pool windows or treat seeds as independent participants',
  'independent_units':3},
 'previously_inspected_conditions':{'induced':{'classification':'previously inspected; descriptive only; not untouched confirmatory evidence',
  'references':['docs/reviews/t13_complete_20261203/decision.txt:32','docs/reviews/t11_complete_20261122/analysis.json']}},
 'sources':[
  {'rule':'placement files, exclusions and expected counts','source':'results/summer_o1_session_20261017_232945/training/fold_preflight.json (recordings/counts/excluded_recordings for folds 2,5,15)'},
  {'rule':'source label/condition identifiers and source-only policy; normalization procedure','source':'experiments/o3_source_smoke/data.py:16-18,24-35,87-106,145-184 (source loader intentionally excludes heldout/test files)'},
  {'rule':'REALDISP artifact naming, 50/25 window construction, majority label, raw label mapping and availability construction','source':'prepare_workstation_data.py:16-20,24-32,47-55'},
  {'rule':'scenario partitioning and training-fold normalization reference','source':'workstation_experiments.py:69-125'},
  {'rule':'fixed-33 metrics and inference contract','source':'workstation_experiments.py:147-180; experiments/o3_source_smoke/common.py:207-234'},
  {'rule':'source-best checkpoint selection, checkpoint paths and fixed rounds','source':'results/o3_residual_fedavg_closeout_ws_r1/evaluation_manifest_proposed.json and each saved job metrics.json/source_manifest.json'},
  {'rule':'paired seeds within subject; ideal/self/induced separate; only three independent subjects','source':'docs/reviews/next_stage_source_review/decision.md:49-51'},
  {'rule':'induced previously inspected, descriptive only','source':'docs/reviews/t13_complete_20261203/decision.txt:32'}],
 'unresolved_before_execution':[
  {'item':'Target file presence and content identity','detail':'The saved audit has byte count, modification time and preprocessing version metadata but no content SHA-256. Expected paths and counts are mapped; actual files and cached arrays remain unverified because target files were kept closed.'},
  {'item':'Dedicated current-model target loader','detail':'experiments/o3_source_smoke/data.py is explicitly source-only and rejects heldout subjects/induced data. common.evaluate_part can score a supplied normalized part, but no current residual-repair target loader enforces the proposed map, persisted normalization and shared-window assertions.'},
  {'item':'Class names','detail':'Numeric class mapping 0..32 is specified and sufficient for metrics. A readable activity-name mapping was not present in the inspected manifests/code; add only if named-class reporting is required.'},
  {'item':'Target access authorization','detail':'Separate approval is required before checking expected target file existence, reading any .npz/.log, computing actual window IDs or scores, or implementing/running the target loader.'}],
 'gate':'This manifest is a proposal only. No target artifacts opened and no evaluation performed. Keep induced results descriptive; keep TRI-HAR paused and T08 open.'}
(OUT/'proposed_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
md=['# Proposed Objective 3 residual-repair evaluation protocol','',
 'Status: protocol drafted from existing code, documentation and saved manifests. Target files remain closed; approval is required before target preflight or scoring.','',
 '## Target artifact map','',
 '| Held-out subject/fold | Condition | Expected source recordings | Expected cached windows |','|---:|---|---|---:|']
for x in expected: md.append(f"| {x['heldout_subject']} | {x['condition']} | {', '.join(a['manifest_source'] for a in x['recordings'])} | {x['expected_windows']} |")
md += ['', 'For each source filename `subjectN_*.log`, the expected cache path is `dataset/workstation_o1/subjectN_*.npz`; the original source path is `har_data/REALDISP/subjectN_*.log`. Subject 15 induced uses mutual5/6/7 only; mutual4 is explicitly excluded by the frozen fold manifest.', '',
 '## Eligibility and labels','',
 'Use the frozen fold recording list and all cached windows in those recordings. Preprocessing uses 50 samples with stride 25, retains only complete windows, assigns the majority raw activity label, drops raw label 0, and maps raw labels 1..33 to IDs 0..32. A tie follows `Counter.most_common(1)` ordering. Carry each window\'s sensor availability mask into the model; do not drop a window separately for either arm. Stop at evaluation preflight if any mapped artifact, count, shape, label range or all-sensors-missing check disagrees with the frozen metadata.', '',
 '## Scoring, pairing and aggregation','',
 'Load both `local_repair` and `graph_repair` checkpoints for each fold 2/5/15 and seed 13/29/47. Primary score uses `best.pt`, selected only by highest fixed-33 source-ideal validation macro-F1 with earliest-round tie break. `latest.pt` is a secondary round-31 sensitivity result. Apply the same saved fold-specific source-training `mag_dot` mean/std to both arms; do not fit anything on placement data.', '',
 'Compute fixed-33 macro-F1 as the unweighted mean of class F1 for IDs 0..32, assigning zero when a class has no positive support; compute accuracy across all eligible windows. Report support and a 33x33 confusion matrix. For every arm pair, assert exact equality of ordered `(subject, scenario, recording, window_start)` IDs, labels and availability masks before scoring.', '',
 'Report each fold/seed/condition result, then compute graph-minus-local paired deltas within each fold/seed/condition. Average the three seed deltas within each held-out subject, report each of the three subject means and their equal-weight mean. Do not pool windows across folds or treat seeds as independent participants. The proposed primary comparison is 54 paired cells (best checkpoints); 54 latest-checkpoint cells are secondary.', '',
 '## Previously inspected induced condition','',
 'The induced condition was inspected in prior T11/T13 reviews. Keep all induced comparisons descriptive and ineligible as untouched confirmatory evidence. In particular, the T13 review identifies subject 15 as a previously inspected difficult induced fold.', '',
 '## Sources and unresolved items','',
 'Rule-level source paths and references are listed in `proposed_manifest.json`. The fold preflight and cache audit map all 17 expected target artifacts and counts, but they do not carry content SHA-256 values. Actual file presence, integrity and window-ID equality are therefore unverified while targets are closed. The current O3 data loader is source-only; a dedicated target loader/pairing gate has not been implemented. Numeric label IDs are defined; a class-name table was not found (not needed for these metrics). These items remain evaluation-approval gates.', '',
 'No target data was opened and no training was run. TRI-HAR remains paused; T08 remains open.']
(OUT/'protocol.md').write_text('\n'.join(md)+'\n',encoding='utf-8')
(OUT/'evidence_check.json').write_text(json.dumps({'passed_for_protocol_draft':True,'source_manifest_normalization_equal_across_arms_and_seeds':align,'mapped_target_recording_count':sum(len(x['recordings']) for x in expected),'target_files_opened':False,'target_integrity_verified':False,'unresolved_count':len(manifest['unresolved_before_execution'])},indent=2)+'\n',encoding='utf-8')
print(json.dumps({'manifest':str(OUT/'proposed_manifest.json'),'expected_target_recordings':sum(len(x['recordings']) for x in expected),'expected_windows':{str(x['heldout_subject'])+'_'+x['condition']:x['expected_windows'] for x in expected},'target_files_opened':False,'unresolved':manifest['unresolved_before_execution']},indent=2))


