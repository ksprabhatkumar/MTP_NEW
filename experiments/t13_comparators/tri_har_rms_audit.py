"""Independent checkpoint, source-only, selected-prediction replay audit."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from experiments.o3_source_smoke.data import load_fold
from experiments.t13_comparators.model import Comparator
from experiments.t13_comparators.author import verify_sources
from experiments.t13_comparators.protocol import configure
from workstation_experiments import metric_values

FOLDS=(2,5,15); VALIDATION={2:3,5:8,15:16}; SEEDS=(13,29,47)
MODELS=('ssm_none_clean','trihar_locwise'); BATCH=64


def _jobs(stage):
    return [dict(fold=f,validation_subject=VALIDATION[f],seed=s,model=m)
            for f in FOLDS for s in SEEDS if stage=='full' or s==13 for m in MODELS]


def _job_id(j):
    return f"{j['model']}__fold_{j['fold']:02d}__seed_{j['seed']}"


def _digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def _source_data(fold):
    source=load_fold(fold,'raw')
    parts=[source['clients'][s]['train'] for s in source['client_subjects']]
    raw=torch.cat([p['x_raw'] for p in parts]).double()
    avail=torch.cat([p['a'] for p in parts]).bool()
    scales=torch.empty((9,6),dtype=torch.float64);counts=[]
    for loc in range(9):
        mask=avail[:,loc];n=int(mask.sum())*50
        if n<=0:raise RuntimeError(f'No source training instants at fold {fold}, location {loc}')
        counts.append(n)
        v=raw[mask,:,loc,:]
        for start in (0,3):
            scales[loc,start:start+3]=torch.sqrt(v[:,:,start:start+3].square().sum()/(3*n))
    train=dict(x=(raw/scales[None,None]).mul(avail[:,None,:,None]).contiguous(),
        y=torch.cat([p['y'] for p in parts]),a=avail,
        recordings=np.concatenate([p['recordings'] for p in parts]),
        window_starts=np.concatenate([p['window_starts'] for p in parts]),
        subjects=np.concatenate([p['subjects'] for p in parts]),
        scenarios=np.concatenate([p['scenarios'] for p in parts]))
    val=source['validation_ideal']
    validation=dict(x=(val['x_raw'].double()/scales[None,None]).mul(val['a'][:,None,:,None]).contiguous(),
        y=val['y'],a=val['a'],**{k:val[k] for k in ('recordings','window_starts','subjects','scenarios')})
    manifest=dict(test_subject=fold,validation_subject=VALIDATION[fold],
        client_subjects=list(source['client_subjects']),source_recording_window_access=source['access_log'],
        training_windows=len(train['y']),validation_windows=len(validation['y']),scales=scales.tolist(),
        scale_counts_available_instants=counts,scale_formula='source ideal training RMS, no centering',
        training_window_id_sha256=_digest({k:train[k].tolist() for k in ('recordings','window_starts','subjects','scenarios')}),
        validation_window_id_sha256=_digest({k:validation[k].tolist() for k in ('recordings','window_starts','subjects','scenarios')}),
        heldout_test_npz_opened=False,target_evaluations=0)
    return dict(train=train,validation=validation,scales=scales,manifest=manifest)


def _new_model(job,device):
    if job['model']=='trihar_locwise':return Comparator('trihar','raw',job['seed']).to(device)
    from experiments.o3_source_smoke import common as o3
    return o3.make_model(o3.initial_state(job['seed'],'raw'),device,'raw')


def _evaluate(model,job,part):
    device='cuda';model.eval();values=[]
    with torch.inference_mode():
        for start in range(0,len(part['y']),BATCH):
            stop=min(start+BATCH,len(part['y']))
            x=part['x'][start:stop].to(device=device,dtype=torch.float64 if job['model']=='trihar_locwise' else torch.float32)
            y,_=model(x,part['a'][start:stop].to(device));values.append(y.cpu().numpy())
    logits=np.concatenate(values);labels=part['y'].cpu().numpy();pred=logits.argmax(-1)
    if not np.isfinite(logits).all():raise FloatingPointError('Nonfinite replay logits')
    return logits,labels,pred,metric_values(labels,pred,classes=list(range(33)))


def audit_job(path,job,data,stage):
    path=Path(path);epochs=4 if stage=='smoke' else 31
    cfg=json.loads((path/'config.json').read_text(encoding='utf-8'))
    if cfg.get('model')!=job['model'] or cfg.get('fold')!=job['fold'] or cfg.get('seed')!=job['seed'] or cfg.get('epochs')!=epochs:
        raise RuntimeError(f'Job config mismatch: {_job_id(job)}')
    latest=torch.load(path/'latest.pt',map_location='cpu',weights_only=False)
    best=torch.load(path/'best.pt',map_location='cpu',weights_only=False)
    history=[json.loads(line) for line in (path/'epochs.jsonl').read_text(encoding='utf-8').splitlines()]
    if latest['epoch']!=epochs or len(history)!=epochs or len(latest['history'])!=epochs:
        raise RuntimeError(f'Wrong epoch count: {_job_id(job)}')
    if history!=latest['history'] or latest['config']!=cfg or best['config']!=cfg:
        raise RuntimeError(f'Checkpoint/history config mismatch: {_job_id(job)}')
    required=('model','optimizer','scheduler','order_rng','rng','scales','source_manifest_sha256','initialization_sha256')
    if any(k not in latest for k in required):raise RuntimeError(f'Missing latest recovery state: {_job_id(job)}')
    if not torch.equal(latest['scales'],best['scales']) or not torch.equal(latest['scales'],data['scales']):
        raise RuntimeError(f'Saved RMS normalization differs from independent source fit: {_job_id(job)}')
    scores=[float(row['val_ideal']['macro_f1']) for row in history]
    selected=int(np.argmax(scores))+1
    if best['epoch']!=selected or best['macro_f1']!=scores[selected-1]:
        raise RuntimeError(f'Best checkpoint rule mismatch: {_job_id(job)}')
    heartbeat=json.loads((path/'heartbeat.json').read_text(encoding='utf-8'))
    if heartbeat.get('epoch')!=epochs:raise RuntimeError(f'Heartbeat did not reach final epoch: {_job_id(job)}')
    prediction_path=path/'predictions_source_ideal.npz'
    with np.load(prediction_path,allow_pickle=False) as z:
        saved={k:z[k].copy() for k in z.files}
    model=_new_model(job,'cuda');model.load_state_dict(best['model'],strict=True)
    logits,labels,pred,metrics=_evaluate(model,job,data['validation'])
    if not np.array_equal(labels,saved['labels']) or not np.array_equal(pred,saved['predictions']):
        raise RuntimeError(f'Selected prediction replay differs: {_job_id(job)}')
    if not np.allclose(logits,saved['logits'],rtol=0,atol=1e-7):
        raise RuntimeError(f'Selected logits replay differs: {_job_id(job)}')
    for field in ('recordings','window_starts','subjects','scenarios'):
        if not np.array_equal(saved[field],data['validation'][field]):
            raise RuntimeError(f'Source validation IDs differ: {_job_id(job)}/{field}')
    if not np.all(saved['subjects']==job['validation_subject']) or not np.all(saved['scenarios']=='ideal'):
        raise RuntimeError(f'Non-source validation data found: {_job_id(job)}')
    if metrics['macro_f1']!=scores[selected-1]:
        if abs(metrics['macro_f1']-scores[selected-1])>1e-12:raise RuntimeError(f'Replayed score mismatch: {_job_id(job)}')
    manifest=json.loads((path/'source_manifest.json').read_text(encoding='utf-8'))
    if manifest.get('target_evaluations')!=0 or manifest.get('heldout_test_npz_opened') is not False:
        raise RuntimeError(f'Target isolation receipt mismatch: {_job_id(job)}')
    if manifest.get('validation_window_id_sha256')!=data['manifest']['validation_window_id_sha256']:
        raise RuntimeError(f'Validation-window digest changed: {_job_id(job)}')
    if latest.get('source_manifest_sha256')!=_digest(manifest) or best.get('source_manifest_sha256')!=_digest(manifest):
        raise RuntimeError(f'Checkpoint source manifest fingerprint mismatch: {_job_id(job)}')
    replay=dict(passed=True,job_id=_job_id(job),selected_epoch=selected,
        selected_macro_f1=metrics['macro_f1'],prediction_count=len(pred),logits_atol=1e-7,
        selected_predictions_reproduced=True,target_evaluations=0,heldout_test_npz_opened=False)
    (path/'replay_audit.json').write_text(json.dumps(replay,indent=2)+'\n',encoding='utf-8')
    return dict(job_id=_job_id(job),model=job['model'],fold=job['fold'],
        validation_subject=job['validation_subject'],seed=job['seed'],best_epoch=selected,
        best_macro_f1=metrics['macro_f1'],final_macro_f1=scores[-1],
        audit_passed=True,target_evaluations=0,history=history)


def audit(output,stage='smoke',fold_data=None):
    output=Path(output);configure('cuda')
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    verify_sources()
    data=fold_data or {fold:_source_data(fold) for fold in FOLDS}
    jobs=_jobs(stage);job_root=output
    found={p.name for p in job_root.iterdir() if p.is_dir()}
    expected={_job_id(j) for j in jobs}
    if found!=expected:raise RuntimeError(f'Job folder set mismatch: missing={expected-found}, extra={found-expected}')
    rows=[];order_hashes={};ids_by_fold={}
    for job in jobs:
        fold=data[job['fold']]
        row=audit_job(job_root/_job_id(job),job,fold,stage);rows.append(row)
        order=[x['order_sha256'] for x in row['history']]
        pair=(job['fold'],job['seed'])
        if pair in order_hashes and order_hashes[pair]!=order:raise RuntimeError(f'Matched sample order differs: {pair}')
        order_hashes[pair]=order
        ids=fold['manifest']['validation_window_id_sha256']
        if job['fold'] in ids_by_fold and ids_by_fold[job['fold']]!=ids:raise RuntimeError('Validation IDs changed between jobs')
        ids_by_fold[job['fold']]=ids
    return dict(passed=True,stage=stage,jobs=len(rows),epochs_per_job=4 if stage=='smoke' else 31,
        completed_epochs=sum(len(row['history']) for row in rows),rows=[{k:v for k,v in row.items() if k!='history'} for row in rows],
        matched_order_pairs=len(order_hashes),source_validation_folds=len(ids_by_fold),
        target_evaluations=0,heldout_test_npz_opened=False)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--stage',choices=('smoke','full'),default='smoke');a=p.parse_args()
    report=audit(a.output,a.stage);print(json.dumps(report,indent=2))
