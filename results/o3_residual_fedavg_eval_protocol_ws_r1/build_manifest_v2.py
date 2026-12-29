from pathlib import Path
import hashlib
import json
base=Path.cwd()
src=base/'results/o3_residual_fedavg_eval_protocol_ws_r1/proposed_manifest.json'
dst=src.with_name('proposed_manifest_v2.json')
auditp=base/'dataset/workstation_o1/audit.json'
if dst.exists(): raise SystemExit(f'companion already exists: {dst}')
original=json.loads(src.read_text(encoding='utf-8'))
audit=json.loads(auditp.read_text(encoding='utf-8'))
index={r['source']:r for r in audit['recordings']}
missing=[]; checked=0
for condition in original['target_artifact_map']:
    for item in condition['recordings']:
        source=item['manifest_source']
        row=index.get(source)
        if row is None:
            missing.append(source)
            continue
        counts={str(k):int(v) for k,v in sorted(row['class_counts'].items(),key=lambda kv:int(kv[0]))}
        total=sum(counts.values())
        expected=int(item['expected_windows'])
        if total!=expected or int(row['windows'])!=expected or any(int(k)<0 or int(k)>32 for k in counts):
            raise ValueError(f'class count contract failed: {source}; total={total}; expected={expected}')
        item['expected_class_counts']=counts
        item['expected_class_counts_provenance']={
            'source':'dataset/workstation_o1/audit.json',
            'recording':source,
            'source_recording_index':audit['recordings'].index(row),
            'class_ids':'zero-based 0..32 from raw activity label minus 1'}
        checked+=1
if missing or checked!=17:
    raise ValueError(f'missing metadata: {missing}; checked={checked}')
parent_hash=hashlib.sha256(src.read_bytes()).hexdigest()
original['manifest_id']='o3_residual_repair_target_protocol_r2'
original['status']='proposed_pending_new_review'
original['revision']={'parent_manifest':'proposed_manifest.json','parent_sha256':parent_hash,
    'change':'added expected_class_counts from saved audit metadata only','target_files_opened':False}
dst.write_text(json.dumps(original,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'companion':str(dst),'parent_sha256':parent_hash,'entries_repaired':checked,
    'all_counts_sum_to_expected_windows':True,'target_files_opened':False,
    'companion_sha256':hashlib.sha256(dst.read_bytes()).hexdigest()},indent=2))
