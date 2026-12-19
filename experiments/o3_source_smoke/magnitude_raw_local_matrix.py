"""Sequential 45-job magnitude/raw-local Objective 3 workstation matrix."""
import argparse
import copy
import hashlib
import json
import os
import platform
import shutil
import statistics
import sys
import threading
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from . import common
from .common import ROOT, atomic_json, atomic_torch, configure, initial_state, make_model, state_digest
from .data import load_fold, file_sha256
from .training import run_centralized, run_federated, run_local_only
from .controls_raw_matrix import (
    METHODS as OLD_METHODS, _stage_gate, _config, _job_record,
    _final_audit, _job_id as old_job_id,
)
from o2_features import features

MATRIX_PATH = ROOT/'docs/agent_exchange/o3_magnitude_raw_local_matrix.json'
BASE_SUMMARY = ROOT/'results/o3_controls_raw_31r_ws_r1/matrix_summary.json'
BASE_RUN = ROOT/'results/o3_controls_raw_31r_ws_r1'
REVIEW = ROOT/'results/o3_source_review_magnitude_raw_local_r1'
OUTPUT = ROOT/'results/o3_magnitude_raw_local_31r_ws_r1'
LUNA = ROOT/'docs/agent_exchange/Luna_to_Astra.md'
FOLDS = (2, 5, 15)
SEEDS = (13, 29, 47)
VAL = {2: 3, 5: 8, 15: 16}
ROUNDS = 31
METHODS = ('centralized','fedavg','fedbn','local_only')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def job_id(j):
    return f"{j['representation']}__{j['method']}__fold_{int(j['fold']):02d}__seed_{int(j['seed'])}"


def job_output(j):
    return OUTPUT/'jobs'/job_id(j)


def _matrix_jobs():
    matrix=read(MATRIX_PATH); jobs=matrix.get('jobs',[])
    if len(jobs)!=45: raise RuntimeError(f'Expected 45 jobs, received {len(jobs)}')
    norm=[]
    for j in jobs:
        x=dict(j);x['fold']=int(j['fold']);x['seed']=int(j['seed'])
        x['validation_subject']=int(j['validation_subject'])
        if x['fold'] not in VAL or x['seed'] not in SEEDS or x['validation_subject']!=VAL[x['fold']]:
            raise RuntimeError(f'Invalid fold/seed/validation route: {j}')
        if not ((x['representation']=='magnitude' and x['method'] in METHODS) or
                (x['representation']=='raw' and x['method']=='local_only')):
            raise RuntimeError(f'Unauthorized representation/method: {j}')
        norm.append(x)
    expected={( 'magnitude',m,f,s) for m in METHODS for f in FOLDS for s in SEEDS}
    expected|={('raw','local_only',f,s) for f in FOLDS for s in SEEDS}
    actual={(x['representation'],x['method'],x['fold'],x['seed']) for x in norm}
    if len(actual)!=45 or actual!=expected: raise RuntimeError('Matrix coverage is not 36 magnitude + 9 raw local-only jobs')
    return matrix,norm


def _cell_key(x):
    return (x['representation'],int(x['fold']),int(x['seed']),x['method'])


def _reuse_inventory():
    status=read(BASE_RUN/'status.json'); summary=read(BASE_SUMMARY)
    if (status.get('state')!='complete' or status.get('completed_jobs')!=44 or
        status.get('completed_rounds')!=1364 or summary.get('completed_new_jobs')!=44 or
        len(summary.get('reused_job_records',[]))!=19 or summary.get('target_evaluations')!=0 or
        summary.get('heldout_test_files_opened') is not False):
        raise RuntimeError('The completed 44-job matrix/reuse summary does not pass reuse gates')
    inventory=read(BASE_RUN/'job_inventory.json')
    rows=[]
    for cell in summary['completed_jobs']:
        audit=cell.get('audit',{})
        if audit.get('passed') is not True or audit.get('target_evaluations')!=0:
            raise RuntimeError(f'Completed-cell summary lacks a passing audit: {cell.get("job_id")}')
        path=BASE_RUN/'jobs'/cell['job_id']
        receipt=path/'independent_audit.json'
        if not receipt.is_file() or read(receipt).get('passed') is not True:
            raise RuntimeError(f'Independent audit missing for prior cell {path}')
        rows.append(dict(cell,source_path=str(path.relative_to(ROOT)),
                         audit_path=str(receipt.relative_to(ROOT)),reused=True))
    # These 19 are the earlier reuse records: 18 mag+dot federated plus the
    # matched centralized fold-2/seed-13 control.
    for cell in summary['reused_source_ideal_scores']:
        match=next((r for r in inventory['reused_jobs']
                    if (r['representation'],int(r['fold']),int(r['seed']),r['method'])==_cell_key(cell)),None)
        if match is None: raise RuntimeError(f'No saved reuse receipt for {cell.get("job_id")}')
        audit=read(ROOT/match['audit'])
        if audit.get('passed') is not True or audit.get('target_evaluations')!=0:
            raise RuntimeError(f'Prior reuse audit failed: {match}')
        rows.append(dict(cell,source_path=match['path'],audit_path=match['audit'],reused=True))
    keys=[_cell_key(x) for x in rows]
    expected={(r,f,s,m) for r,ms in (('mag_dot',METHODS),('raw',('centralized','fedavg','fedbn')))
              for m in ms for f in FOLDS for s in SEEDS}
    if len(rows)!=63 or len(set(keys))!=63 or set(keys)!=expected:
        raise RuntimeError(f'Prior cells do not reconcile to the expected 63: got {len(rows)}')
    # Independently inventory all checkpoint pairs, including 15 local clients.
    pair_count=0
    for row in rows:
        base=ROOT/row['source_path']
        if row['method']=='local_only':
            dirs=list((base/'clients').glob('*'))
            if len(dirs)!=15: raise RuntimeError(f'Expected 15 local client models in {base}')
            for d in dirs:
                if not (d/'best.pt').is_file() or not (d/'latest.pt').is_file():
                    raise RuntimeError(f'Missing prior local checkpoint pair: {d}')
            pair_count+=15
        else:
            if not (base/'best.pt').is_file() or not (base/'latest.pt').is_file():
                raise RuntimeError(f'Missing prior checkpoint pair: {base}')
            pair_count+=1
    return rows,{'passed':True,'completed_cells':63,'reused_client_checkpoint_pairs':pair_count,
        'prior_new_jobs':44,'prior_reuse_records':19,'target_evaluations':0,
        'heldout_test_files_opened':False}


def _part_identity(part):
    h=hashlib.sha256()
    for key in ('subjects','recordings','scenarios','window_starts'):
        arr=np.ascontiguousarray(part[key]);h.update(key.encode());h.update(str(arr.dtype).encode());h.update(arr.tobytes())
    for key in ('y','a'):
        arr=np.ascontiguousarray(part[key].cpu().numpy());h.update(key.encode());h.update(str(arr.dtype).encode());h.update(arr.tobytes())
    return h.hexdigest()


def _compare_parts(a,b,label):
    for key in ('recordings','scenarios','window_starts','subjects'):
        if not np.array_equal(a[key],b[key]): raise RuntimeError(f'{label} window identity mismatch: {key}')
    for key in ('y','a'):
        if not torch.equal(a[key],b[key]): raise RuntimeError(f'{label} tensor mismatch: {key}')


def _source_representation_gate(prior_cells):
    rows=[]; prior_index={_cell_key(x):x for x in prior_cells}
    # Existing mag+dot moments and initial-state digests anchor the three-way comparison.
    for fold in FOLDS:
        repfolds={r:load_fold(fold,r) for r in ('mag_dot','magnitude','raw')}
        magdot,magnitude,raw=(repfolds[r] for r in ('mag_dot','magnitude','raw'))
        if not (_source_set(magdot)==_source_set(magnitude)==_source_set(raw)):
            raise RuntimeError(f'Source recording/hash/split inventory differs by representation in fold {fold}')
        for s in magdot['client_subjects']:
            for part_name in ('train','known_self'):
                a=magdot['clients'][s][part_name];b=magnitude['clients'][s][part_name];c=raw['clients'][s][part_name]
                if a is None:
                    if b is not None or c is not None: raise RuntimeError('Source-self availability differs across representations')
                    continue
                _compare_parts(a,b,f'{fold}/{s}/{part_name}/magdot-magnitude')
                _compare_parts(a,c,f'{fold}/{s}/{part_name}/magdot-raw')
                if not torch.equal(b['x_features'],a['x_features'][...,:2]):
                    raise RuntimeError(f'Magnitude features do not exactly equal first two mag+dot channels before normalization: {fold}/{s}/{part_name}')
                if not torch.equal(c['x_features'],c['x_raw']):
                    raise RuntimeError(f'Raw feature tensor differs from original source channels: {fold}/{s}/{part_name}')
        _compare_parts(magdot['validation_ideal'],magnitude['validation_ideal'],f'{fold}/validation/magdot-magnitude')
        _compare_parts(magdot['validation_ideal'],raw['validation_ideal'],f'{fold}/validation/magdot-raw')
        if not torch.equal(magnitude['validation_ideal']['x_features'],magdot['validation_ideal']['x_features'][...,:2]):
            raise RuntimeError(f'Magnitude validation features do not equal first two mag+dot channels in fold {fold}')
        if not torch.equal(magdot['mean'],torch.tensor(_find_manifest(prior_index[('mag_dot',fold,13,'fedavg')])['mean'])):
            raise RuntimeError(f'Existing mag+dot normalization differs in fold {fold}')
        for rep,folddata in (('mag_dot',magdot),('magnitude',magnitude),('raw',raw)):
            train=torch.cat([folddata['clients'][s]['train']['x_features'] for s in folddata['client_subjects']])
            mean=train.mean((0,1),keepdim=True)
            std=train.std((0,1),keepdim=True).clamp_min(1e-6)
            if not torch.equal(mean,folddata['mean']) or not torch.equal(std,folddata['std']):
                raise RuntimeError(f'{rep} normalization is not fitted only on source ideal train clients: fold {fold}')
        # Validate shared weights and the exact input projections on fresh model construction.
        init_digests={}
        for seed in SEEDS:
            mag_init=initial_state(seed,'mag_dot')
            for rep in ('magnitude','raw'):
                adapted=initial_state(seed,rep)
                mismatches=[k for k,v in adapted.items() if k in mag_init and mag_init[k].shape==v.shape and not torch.equal(v,mag_init[k])]
                if mismatches: raise RuntimeError(f'{rep} shared initial weights differ at seed {seed}: {mismatches[:6]}')
                model=make_model(adapted,'cpu',rep)
                widths=[model.encoder.gin_agg.nn[0].in_features,model.encoder.gin_att.nn[0].in_features,model.sender_encoder[0].in_features]
                wanted={'magnitude':2,'raw':6}[rep]
                if widths!=[wanted]*3: raise RuntimeError(f'{rep} input projection widths wrong: {widths}')
                del model
                init_digests.setdefault(seed,{})[rep]=state_digest(adapted)
            init_digests[seed]['mag_dot']=state_digest(mag_init)
        # The completed raw/mag+dot jobs used these same seed initializations.
        for seed in SEEDS:
            for rep in ('mag_dot','raw'):
                prior=prior_index[(rep,fold,seed,'fedavg')]
                manifest=_find_manifest(prior)
                if _prior_initial_digest(prior,manifest)!=init_digests[seed][rep]:
                    raise RuntimeError(f'Initial digest no longer matches accepted {rep} artifact: fold {fold}, seed {seed}')
        rows.append({'fold':fold,'validation_subject':VAL[fold],
            'training_windows':raw['counts']['train_windows'],
            'validation_windows':len(raw['validation_ideal']['y']),
            'source_recording_count':len(raw['access_log']),
            'source_window_labels_masks_ids_match':True,
            'magnitude_equals_magdot_first_two_before_normalization':True,
            'raw_equals_original_six_channels':True,
            'source_ideal_training_only_moments':True,'initial_digests':init_digests,
            'heldout_test_npz_opened':False,'target_evaluations':0})
        del repfolds,magdot,magnitude,raw
    return {'passed':True,'folds':rows,'target_evaluations':0,'heldout_test_npz_opened':False}


def _source_set(fold):
    return {(x['recording'],int(x['subject']),x['scenario'],x['role'],int(x['windows']),x['sha256']) for x in fold['access_log']}


def _find_manifest(row):
    path=ROOT/row['source_path']
    for candidate in (path/'source_manifest.json',path.parent/'source_manifest.json',
            path.parent.parent/'source_manifest.json',path.parent.parent.parent/'source_manifest.json'):
        if candidate.is_file(): return read(candidate)
    raise FileNotFoundError(f'No source manifest found for reused cell {row["job_id"]}')


def _prior_initial_digest(row,manifest):
    if 'initial_state_sha256' in manifest:return manifest['initial_state_sha256']
    path=ROOT/row['source_path']
    for evidence in (path/'round1_aggregation_evidence.pt',path.parent/'round1_aggregation_evidence.pt'):
        if evidence.is_file():
            saved=torch.load(evidence,map_location='cpu',weights_only=False)
            return state_digest(saved['incoming_server'])
    raise KeyError(f'Prior cell has no initialization digest evidence: {row["job_id"]}')


def _fingerprints(job,matrix):
    files=[ROOT/p for p in ('experiments/o3_source_smoke/common.py','experiments/o3_source_smoke/data.py',
        'experiments/o3_source_smoke/training.py','experiments/o3_source_smoke/controls_raw_matrix.py',
        'experiments/o3_source_smoke/magnitude_raw_local_matrix.py','experiments/t10_temporal/model.py',
        'experiments/t12_representation/model.py','o2_features.py','summer_o3_federation.py')]
    return {'matrix_sha256':file_sha256(MATRIX_PATH),
        'source_sha256':{p.relative_to(ROOT).as_posix():file_sha256(p) for p in files},
        'dataset_audit_sha256':file_sha256(ROOT/'dataset/workstation_o1/audit.json'),
        'fold_preflight_sha256':file_sha256(ROOT/'results/summer_o1_session_20261017_232945/training/fold_preflight.json'),
        'runtime':{'python':sys.version,'platform':platform.platform(),'torch':torch.__version__,
            'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0),'precision':'fp32'},
        'matrix_job':job,'config':_config(job)}


def _prepare_job(job):
    out=job_output(job)
    out.mkdir(parents=True,exist_ok=False)
    fold=load_fold(job['fold'],job['representation'])
    cfg=_config(job,'full');cfg['experiment']='o3_magnitude_raw_local_matrix_r1'
    cfg['methods']=[job['method']];cfg['stage']='full'
    init=initial_state(job['seed'],job['representation'])
    common.atomic_json(out/'config.json',cfg)
    common.atomic_json(out/'job.json',job)
    common.atomic_json(out/'fingerprints.json',_fingerprints(job,read(MATRIX_PATH)))
    common.atomic_json(out/'source_manifest.json',{'fold':job['fold'],'seed':job['seed'],
        'validation_subject':job['validation_subject'],'representation':job['representation'],
        'method':job['method'],'training_clients':list(fold['client_subjects']),
        'counts':fold['counts'],'normalization':fold['normalization'],
        'mean':fold['mean'].tolist(),'std':fold['std'].tolist(),
        'source_recording_window_access':fold['access_log'],
        'initial_state_sha256':state_digest(init),'target_evaluations':0,
        'heldout_test_npz_opened':False})
    parts=[fold['clients'][s]['train'] for s in fold['client_subjects']]
    np.savez_compressed(out/'source_training_window_ids.npz',
        subject=np.concatenate([x['subjects'] for x in parts]),
        recording=np.concatenate([x['recordings'] for x in parts]),
        scenario=np.concatenate([x['scenarios'] for x in parts]),
        window_start=np.concatenate([x['window_starts'] for x in parts]),
        label=np.concatenate([x['y'].numpy() for x in parts]))
    common.atomic_json(out/'class_supports.json',{
        'source_ideal_validation':np.bincount(fold['validation_ideal']['y'].numpy(),minlength=33).tolist(),
        'known_client_self':{str(s):None if fold['clients'][s]['known_self'] is None else
            np.bincount(fold['clients'][s]['known_self']['y'].numpy(),minlength=33).tolist() for s in fold['client_subjects']}})
    return out,fold,cfg,init


def _independent_summary(job,out,audit,wall_seconds):
    m=read(out/'metrics.json')
    if job['method']=='local_only':
        sel={s:v['known_client_self_selection_set'] for s,v in m['clients'].items()}
        fixed=m['known_client_self_fixed_final']
        present=[(s,sel[s],fixed[s]) for s in sel if sel[s] is not None]
        missing=len(sel)-len(present)
        def mean_score(which,weight=False):
            vals=[]
            for _,a,b in present:
                score=a if which=='selected' else b
                if score is not None: vals.append((float(score['macro_f1']),int(score['windows'])))
            if not vals:return None
            return sum(v*n for v,n in vals)/sum(n for v,n in vals) if weight else statistics.mean(v for v,n in vals)
        history=[h for v in m['clients'].values() for h in v['history']]
        peak=max((float(h['train'].get('peak_cuda_allocated_mb',0)) for h in history),default=0)
        return {'job_id':job_id(job),'representation':job['representation'],'fold':job['fold'],
            'validation_subject':job['validation_subject'],'seed':job['seed'],'method':'local_only',
            'source_ideal_best_macro_f1':None,'source_ideal_final_macro_f1':None,
            'no_unseen_validation_endpoint':True,'client_count':15,'self_recording_count':len(present),
            'missing_self_recording_count':missing,'selected_self_equal_client_macro_f1':mean_score('selected'),
            'selected_self_window_weighted_macro_f1':mean_score('selected',True),
            'fixed_final_self_equal_client_macro_f1':mean_score('fixed'),
            'fixed_final_self_window_weighted_macro_f1':mean_score('fixed',True),
            'client_metrics':{'selection_set_scores':{
                s:v.get('known_client_self_selection_set') for s,v in m['clients'].items()},
                'fixed_final_scores':m['known_client_self_fixed_final']},
            'wall_seconds':wall_seconds,'peak_cuda_allocated_mb':peak,
            'audit':audit,'reused':False}
    scores=[float(x['source_validation_ideal']['macro_f1']) for x in m['history']]
    peak=max((float(x.get('peak_cuda_allocated_mb',0)) for x in m['history']),default=0)
    return {'job_id':job_id(job),'representation':job['representation'],'fold':job['fold'],
        'validation_subject':job['validation_subject'],'seed':job['seed'],'method':job['method'],
        'source_ideal_best_macro_f1':max(scores),'best_round':scores.index(max(scores))+1,
        'source_ideal_final_macro_f1':scores[-1],'no_unseen_validation_endpoint':False,
        'wall_seconds':wall_seconds,'peak_cuda_allocated_mb':peak,
        'communication':m.get('communication',{}),'audit':audit,'reused':False}


def _audit_full_job(job,out,fold):
    audit=_final_audit(job,out,fold=fold)
    cfg=read(out/'config.json');manifest=read(out/'source_manifest.json')
    if (cfg['model']['representation']!=job['representation'] or cfg['seed']!=job['seed'] or
        cfg['fold']!=job['fold'] or cfg['rounds']!=31 or cfg['batch_size']!=64 or
        cfg['precision']!='fp32' or cfg['target_evaluations']!=0):
        raise RuntimeError(f'Frozen job config mismatch: {job_id(job)}')
    expected_access={(x['recording'],int(x['subject']),x['scenario'],x['role'],int(x['windows']),x['sha256']) for x in fold['access_log']}
    saved_access={(x['recording'],int(x['subject']),x['scenario'],x['role'],int(x['windows']),x['sha256']) for x in manifest['source_recording_window_access']}
    if expected_access!=saved_access or int(manifest['fold'])!=job['fold'] or manifest['training_clients']!=list(fold['client_subjects']):
        raise RuntimeError(f'Source split/recording manifest mismatch: {job_id(job)}')
    if not torch.equal(torch.tensor(manifest['mean']),fold['mean']) or not torch.equal(torch.tensor(manifest['std']),fold['std']):
        raise RuntimeError(f'Source normalization mismatch: {job_id(job)}')
    saved=np.load(out/'source_training_window_ids.npz',allow_pickle=False)
    parts=[fold['clients'][s]['train'] for s in fold['client_subjects']]
    expected={'subject':np.concatenate([x['subjects'] for x in parts]),
        'recording':np.concatenate([x['recordings'] for x in parts]),
        'scenario':np.concatenate([x['scenarios'] for x in parts]),
        'window_start':np.concatenate([x['window_starts'] for x in parts]),
        'label':np.concatenate([x['y'].numpy() for x in parts])}
    if any(not np.array_equal(saved[k],v) for k,v in expected.items()):
        raise RuntimeError(f'Saved source train window IDs/labels differ: {job_id(job)}')
    dirs=[out/'clients'/f'{s:02d}' for s in fold['client_subjects']] if job['method']=='local_only' else [out]
    schedulers=[]
    for folder in dirs:
        latest=torch.load(folder/'latest.pt',map_location='cpu',weights_only=False)
        best=torch.load(folder/'best.pt',map_location='cpu',weights_only=False)
        if job['method'] in ('fedavg','fedbn'):
            schedulers.extend(x['total_steps'] for x in latest['scheduler_states'].values())
        else:schedulers.append(latest['scheduler']['total_steps'])
        if not torch.equal(latest['mean'],fold['mean']) or not torch.equal(latest['std'],fold['std']):
            raise RuntimeError(f'Checkpoint normalization metadata mismatch: {folder}')
        if 'mean' not in best or 'std' not in best or not torch.equal(best['mean'],fold['mean']) or not torch.equal(best['std'],fold['std']):
            raise RuntimeError(f'Best checkpoint lacks matching normalization: {folder}')
        if int(latest.get('round',latest.get('epoch',0)))!=ROUNDS:
            raise RuntimeError(f'Latest checkpoint did not advance through 31 rounds: {folder}')
    if not schedulers or any(int(x)!=ROUNDS for x in schedulers):
        raise RuntimeError(f'OneCycle scheduler total_steps mismatch: {job_id(job)}')
    if int(audit.get('target_evaluations',0))!=0:
        raise RuntimeError(f'Target evaluation detected during independent audit: {job_id(job)}')
    audit.update({'passed':True,'source_manifest_exact':True,'training_window_ids_exact':True,
        'source_normalization_exact':True,'checkpoint_scheduler_steps':sorted(set(int(x) for x in schedulers)),
        'target_evaluations':0,'heldout_test_npz_opened':False})
    common.atomic_json(out/'independent_audit.json',audit)
    return audit


def _reuse_as_cells(rows):
    cells=[]
    for x in rows:
        rep,fold,seed,method=_cell_key(x)
        cell={'job_id':x['job_id'],'representation':rep,'method':method,'fold':fold,
            'validation_subject':VAL[fold],'seed':seed,'reused':True,
            'source_path':x['source_path'],'audit_path':x['audit_path'],
            'audit':{'passed':True,'target_evaluations':0}}
        if method=='local_only':
            cell.update({'source_ideal_best_macro_f1':None,'source_ideal_final_macro_f1':None,
                'no_unseen_validation_endpoint':True,'client_count':15,
                'client_metrics':{'selection_set_scores':x['selection_set_scores'],
                    'fixed_final_scores':x['fixed_final_scores']}})
        else:
            cell.update({'source_ideal_best_macro_f1':float(x['best_macro_f1']),
                'source_ideal_final_macro_f1':float(x['final_macro_f1']),
                'no_unseen_validation_endpoint':False})
        cells.append(cell)
    return cells


def _paired(cells, left_rep, right_rep, methods):
    ix={_cell_key(x):x for x in cells}; rows=[]
    for method in methods:
        subject_means=[]
        for fold in FOLDS:
            seed_vals=[]
            for seed in SEEDS:
                left=ix[(left_rep,fold,seed,method)];right=ix[(right_rep,fold,seed,method)]
                if left['no_unseen_validation_endpoint'] or right['no_unseen_validation_endpoint']:
                    continue
                b=float(left['source_ideal_best_macro_f1'])-float(right['source_ideal_best_macro_f1'])
                f=float(left['source_ideal_final_macro_f1'])-float(right['source_ideal_final_macro_f1'])
                rows.append({'comparison':f'{left_rep}_minus_{right_rep}','method':method,
                    'fold':fold,'validation_subject':VAL[fold],'seed':seed,
                    'best_macro_f1_delta':b,'final_macro_f1_delta':f})
                seed_vals.append((b,f))
            if seed_vals: subject_means.append({'validation_subject':VAL[fold],
                'paired_seed_count':len(seed_vals),'best_mean_delta':statistics.mean(v[0] for v in seed_vals),
                'final_mean_delta':statistics.mean(v[1] for v in seed_vals)})
        if subject_means:
            rows.append({'comparison':f'{left_rep}_minus_{right_rep}','method':method,
                'summary':'equal_subject_mean','subject_count':len(subject_means),
                'best_mean_delta':statistics.mean(x['best_mean_delta'] for x in subject_means),
                'final_mean_delta':statistics.mean(x['final_mean_delta'] for x in subject_means),
                'paired_cell_count':sum(x['paired_seed_count'] for x in subject_means),
                'by_validation_subject':subject_means})
    return rows


def _final_summary(new_cells,reused_rows,source_contract):
    cells=_reuse_as_cells(reused_rows)+new_cells
    expected={(r,f,s,m) for r in ('mag_dot','magnitude','raw') for m in METHODS for f in FOLDS for s in SEEDS}
    keys=[_cell_key(x) for x in cells]
    if len(cells)!=108 or len(set(keys))!=108 or set(keys)!=expected:
        raise RuntimeError(f'Final cell census mismatch: {len(cells)} cells')
    comparisons=[]
    comparisons+=_paired(cells,'magnitude','mag_dot',('centralized','fedavg','fedbn'))
    comparisons+=_paired(cells,'mag_dot','raw',('centralized','fedavg','fedbn'))
    # Federated-vs-centralized matched outcomes in each input representation.
    ix={_cell_key(x):x for x in cells}
    fvc=[]
    for rep in ('mag_dot','magnitude','raw'):
        for method in ('fedavg','fedbn'):
            vals_by_fold={}
            for fold in FOLDS:
                vals=[]
                for seed in SEEDS:
                    fed=ix[(rep,fold,seed,method)];cen=ix[(rep,fold,seed,'centralized')]
                    delta={'representation':rep,'method':f'{method}_minus_centralized',
                        'fold':fold,'validation_subject':VAL[fold],'seed':seed,
                        'best_macro_f1_delta':fed['source_ideal_best_macro_f1']-cen['source_ideal_best_macro_f1'],
                        'final_macro_f1_delta':fed['source_ideal_final_macro_f1']-cen['source_ideal_final_macro_f1']}
                    fvc.append(delta);vals.append(delta)
                vals_by_fold[VAL[fold]]={'seed_count':len(vals),
                    'best_mean_delta':statistics.mean(x['best_macro_f1_delta'] for x in vals),
                    'final_mean_delta':statistics.mean(x['final_macro_f1_delta'] for x in vals)}
            fvc.append({'representation':rep,'method':f'{method}_minus_centralized',
                'summary':'equal_subject_mean','paired_cell_count':9,
                'best_mean_delta':statistics.mean(x['best_mean_delta'] for x in vals_by_fold.values()),
                'final_mean_delta':statistics.mean(x['final_mean_delta'] for x in vals_by_fold.values()),
                'by_validation_subject':vals_by_fold})
    local=[x for x in cells if x['method']=='local_only']
    if len(local)!=27: raise RuntimeError('Local-only endpoint count is not 27')
    return {'expected_cells':108,'completed_cells':len(cells),
        'new_jobs':45,'reused_cells':63,'source_ideal_endpoint_count':81,
        'local_only_endpoint_count':27,'source_only':True,'target_evaluations':0,
        'heldout_test_files_opened':False,'t08_open':True,
        'source_representation_contract':source_contract,
        'cells':cells,'magnitude_minus_mag_dot_by_method_fold_seed_and_means':comparisons,
        'federation_minus_centralized_by_representation_fold_seed_and_means':fvc,
        'local_only_known_client_self_scores':local}


def _append_luna(title,body):
    text=LUNA.read_bytes().decode('cp1252')
    if title not in text:
        entry=f'\n\n## {title}\n\n{body}\n'
        with LUNA.open('ab') as f:f.write(entry.encode('cp1252'))
        text=LUNA.read_bytes().decode('cp1252')
    if title not in text or body.splitlines()[0] not in text[text.rfind(title):]:
        raise RuntimeError(f'Luna_to_Astra readback failed for {title}')
    return text[text.rfind(title):]


def _record_launch(pid,matrix,gate_receipts):
    body=(f"Detached supervisor PID **{pid}** launched with ` .\\Prabhat\\Scripts\\python.exe -m experiments.o3_source_smoke.magnitude_raw_local_matrix`. "
        f"Output: `results/o3_magnitude_raw_local_31r_ws_r1`; stdout/stderr: `results/o3_magnitude_raw_local_31r_ws_r1.supervisor.log` and `.supervisor.err.log`. "
        f"All 63 prior cells were independently verified and will be reused; exactly 45 jobs are queued sequentially (36 magnitude, 9 raw local-only; {45*ROUNDS} rounds). "
        f"All magnitude and raw-local stage smoke/recovery/replay receipts passed: `{gate_receipts}`. Initial matrix estimate: {matrix.get('estimated_hours')} hours. "
        "Targets remain closed; T08 stays open.")
    _append_luna('Objective 3 magnitude/raw/local matrix - RUNNING - 2026-12-18',body)


def _record_timing(completed_sample,estimated):
    sample=', '.join(f"{x['job_id']}={x['wall_seconds']:.0f}s" for x in completed_sample)
    body=(f"First four independently audited full jobs completed; measured runtimes: {sample}. "
        f"Using these method runtimes and the frozen remaining-job counts, current queue estimate is approximately {estimated:.2f} hours total from supervisor start; this is a runtime estimate only and adds no jobs. "
        "Targets remain closed; T08 stays open.")
    _append_luna('Objective 3 matrix timing update - 2026-12-18',body)


def _record_final(status,summary=None):
    state=status.get('state','failed').upper()
    if state=='COMPLETE':
        body=(f"All 45 authorized jobs completed ({45*ROUNDS} rounds), each passed independent audit. The 63 compatible prior cells were reused; the combined 108-cell matrix was reconciled. "
            f"Output: `results/o3_magnitude_raw_local_31r_ws_r1`; final status is `{status['state']}`; targets remained closed and T08 stays open.")
    else:
        body=(f"Supervisor stopped in state `{status.get('state')}` at stage/job `{status.get('current_stage')}/{status.get('current_job')}`. "
            f"Error: `{status.get('error')}`. Partial evidence is preserved in `results/o3_magnitude_raw_local_31r_ws_r1`; targets remain closed and T08 stays open.")
    _append_luna(f'Objective 3 magnitude/raw/local matrix - {state} - 2026-12-18',body)


def _resume_state(matrix,jobs):
    if not OUTPUT.exists():return None
    status_path=OUTPUT/'status.json'
    if not status_path.is_file():raise RuntimeError('Existing output has no supervisor status; refusing resume')
    status=read(status_path)
    if status.get('state') in ('complete','failed'):
        raise RuntimeError(f"Cannot resume a {status.get('state')} queue; preserve it and report")
    old_pid=int(status.get('pid',-1))
    if old_pid>0 and old_pid!=os.getpid():
        try:os.kill(old_pid,0)
        except OSError:pass
        else:raise RuntimeError(f'Previous supervisor PID {old_pid} is still active')
    if read(OUTPUT/'matrix.json')!=matrix:
        raise RuntimeError('Existing supervisor matrix differs; refusing resume')
    inventory=read(OUTPUT/'reuse_inventory.json')
    if inventory.get('reuse_gate',{}).get('completed_cells')!=63 or len(inventory.get('new_jobs',[]))!=45:
        raise RuntimeError('Existing reuse/job inventory does not match this authorization')
    if not (OUTPUT/'source_contract/receipt.json').exists():
        if (OUTPUT/'stage_gates'/'magnitude').exists() or (OUTPUT/'stage_gates'/'raw').exists():
            raise RuntimeError('A stage was partially written before its source contract receipt; refusing rerun')
    receipts=[]
    for rep in ('magnitude','raw'):
        stage=OUTPUT/'stage_gates'/rep
        receipt=stage/'receipt.json'
        if receipt.exists():
            value=read(receipt)
            if value.get('passed') is not True:raise RuntimeError(f'Prior {rep} stage gate did not pass')
            expected_methods=METHODS if rep=='magnitude' else ('local_only',)
            if {x.get('method') for x in value.get('methods',[])}!=set(expected_methods):
                raise RuntimeError(f'Prior {rep} smoke method coverage differs')
            for method_row in value['methods']:
                if (method_row.get('recovery',{}).get('passed') is not True or
                    method_row.get('replay',{}).get('passed') is not True or
                    method_row.get('smoke',{}).get('target_evaluations')!=0):
                    raise RuntimeError(f'Prior {rep}/{method_row.get("method")} stage receipt is incomplete')
            receipts.append(value)
        elif stage.exists():
            raise RuntimeError(f'Prior {rep} stage gate is incomplete; refusing to retry smoke')
    new_cells=[];completed_ids=[]
    for job in jobs:
        out=job_output(job)
        if not out.exists():continue
        audit_path=out/'independent_audit.json'
        if not audit_path.exists():
            raise RuntimeError(f'Partial unaudited job exists; refusing to retry: {job_id(job)}')
        audit=read(audit_path)
        if audit.get('passed') is not True or audit.get('target_evaluations')!=0:
            raise RuntimeError(f'Existing job audit is not valid: {job_id(job)}')
        cfg=read(out/'config.json')
        if cfg.get('model',{}).get('representation')!=job['representation'] or int(cfg.get('fold',-1))!=job['fold'] or int(cfg.get('seed',-1))!=job['seed'] or cfg.get('methods')!=[job['method']]:
            raise RuntimeError(f'Existing audited job route differs: {job_id(job)}')
        if (out/'job_summary.json').exists():
            row=read(out/'job_summary.json')
            if row.get('job_id')!=job_id(job) or row.get('audit',{}).get('passed') is not True:
                raise RuntimeError(f'Saved job summary does not match audit: {job_id(job)}')
        else:
            completion=read(out/'job_completion.json') if (out/'job_completion.json').exists() else {}
            elapsed=float(completion.get('wall_seconds',0))
            row=_independent_summary(job,out,audit,elapsed)
        new_cells.append(row);completed_ids.append(job_id(job))
    return {'status':status,'new_cells':new_cells,'completed_ids':completed_ids,'stage_receipts':receipts}


def _estimate_disk(reuse_rows,disk_free):
    local_samples=[];federated=[];central=[]
    for row in reuse_rows:
        root=ROOT/row['source_path']
        if row['method']=='local_only':
            for d in (root/'clients').glob('*'):
                local_samples.append((d/'best.pt').stat().st_size+(d/'latest.pt').stat().st_size)
        elif row['method'] in ('fedavg','fedbn'):
            federated.append((root/'best.pt').stat().st_size+(root/'latest.pt').stat().st_size)
        else: central.append((root/'best.pt').stat().st_size+(root/'latest.pt').stat().st_size)
    if not local_samples or not federated or not central: raise RuntimeError('Insufficient measured checkpoint sizes for disk gate')
    local_pair=statistics.median(local_samples)
    fed_pair=statistics.median(federated);cen_pair=statistics.median(central)
    # New jobs: 270 client checkpoint pairs, 18 federated pairs, 9 central pairs.
    estimate=int(3*(270*local_pair+18*fed_pair+9*cen_pair)+1_000_000_000)
    if disk_free<estimate: raise RuntimeError(f'Insufficient disk for 270 local models and all new artifacts: free={disk_free}, estimated={estimate}')
    return {'passed':True,'free_bytes':disk_free,'measured_local_pair_median_bytes':local_pair,
        'measured_federated_pair_median_bytes':fed_pair,'measured_central_pair_median_bytes':cen_pair,
        'local_client_models':270,'reserve_factor':3,'estimated_required_bytes':estimate}


def _supervisor(resume=False):
    configure('cuda')
    matrix,jobs=_matrix_jobs()
    if not (REVIEW/'source_review.md').is_file() or not (REVIEW/'matrix_summary.json').is_file():
        raise FileNotFoundError('Required exported source review is missing')
    prior,reuse_gate=_reuse_inventory()
    new_keys={_cell_key(j) for j in jobs}; prior_keys={_cell_key(j) for j in prior}
    if new_keys&prior_keys: raise RuntimeError(f'New and reused cells overlap: {sorted(new_keys&prior_keys)}')
    disk=_estimate_disk(prior,shutil.disk_usage(ROOT).free)
    with common.queue_lock(ROOT/'results/.t11_device.lock'):pass
    resume_data=_resume_state(matrix,jobs) if OUTPUT.exists() else None
    if OUTPUT.exists() and not resume:
        raise FileExistsError(f'Existing matrix root requires explicit --resume: {OUTPUT}')
    if resume_data is None:
        OUTPUT.mkdir(parents=True,exist_ok=False)
        for name in ('review','source_contract','stage_gates','jobs'): (OUTPUT/name).mkdir()
        shutil.copy2(REVIEW/'source_review.md',OUTPUT/'review/source_review.md')
        shutil.copy2(REVIEW/'matrix_summary.json',OUTPUT/'review/matrix_summary.json')
        common.atomic_json(OUTPUT/'matrix.json',matrix)
        common.atomic_json(OUTPUT/'reuse_inventory.json',{'passed':True,'prior_cells':prior,
            'new_jobs':jobs,'reuse_gate':reuse_gate,'disk_gate':disk})
        status={'state':'preflight','pid':os.getpid(),'expected_new_jobs':45,'completed_jobs':0,
            'completed_rounds':0,'completed_job_ids':[],'reused_cells':63,'target_evaluations':0,
            'keep_targets_closed':True,'keep_t08_open':True,'started_at':time.time(),
            'estimated_hours_initial':matrix.get('estimated_hours')}
        stage_receipts=[];new_cells=[];completed_ids=[]
    else:
        status=resume_data['status'];status.update({'pid':os.getpid(),'resumed_at':time.time(),
            'current_job':None,'current_stage':None,'state':'preflight'})
        new_cells=resume_data['new_cells'];completed_ids=resume_data['completed_ids']
        stage_receipts=resume_data['stage_receipts']
        status.update({'completed_jobs':len(new_cells),'completed_rounds':len(new_cells)*ROUNDS,
            'completed_job_ids':completed_ids})
    atomic_json(OUTPUT/'status.json',status)
    stop=threading.Event()
    def heartbeat():
        while not stop.wait(20):
            atomic_json(OUTPUT/'supervisor_heartbeat.json',{'pid':os.getpid(),'state':status.get('state'),
                'current_stage':status.get('current_stage'),'current_job':status.get('current_job'),
                'completed_jobs':status.get('completed_jobs',0),'updated_at':time.time()})
    thread=threading.Thread(target=heartbeat,name='o3-mag-raw-heartbeat',daemon=True);thread.start()
    try:
        source_receipt=OUTPUT/'source_contract/receipt.json'
        prior_contract=read(source_receipt) if source_receipt.is_file() else _source_representation_gate(prior)
        if prior_contract.get('passed') is not True:raise RuntimeError('Source representation contract receipt failed')
        if not source_receipt.is_file():atomic_json(source_receipt,prior_contract)
        for rep,methods in (('magnitude',METHODS),('raw',('local_only',))):
            if any(x.get('representation')==rep for x in stage_receipts):continue
            status.update({'state':'stage_gate','current_stage':rep,'current_job':None})
            atomic_json(OUTPUT/'status.json',status)
            with common.queue_lock(ROOT/'results/.t11_device.lock'):
                gate=_stage_gate(rep,jobs,OUTPUT,method_list=methods)
            if gate.get('passed') is not True:raise RuntimeError(f'{rep} smoke/recovery/replay gate failed')
            stage_receipts.append(gate)
            status.update({'state':'stage_gate_passed','stage_gate_passed':rep})
            atomic_json(OUTPUT/'status.json',status)
        gate_paths=[str(OUTPUT/'stage_gates'/rep/'receipt.json') for rep in ('magnitude','raw')]
        _record_launch(os.getpid(),matrix,gate_paths)
        timing_written=any(title in LUNA.read_bytes().decode('cp1252') for title in ('Objective 3 matrix timing update - 2026-12-18',))
        # Preserve the frozen matrix row order while holding the device lock
        # around exactly one full job at a time.
        for job in jobs:
            if job_id(job) in completed_ids:continue
            rep=job['representation']
            status.update({'state':'running','current_stage':rep,'current_job':job_id(job)})
            atomic_json(OUTPUT/'status.json',status)
            out,fold,cfg,init=_prepare_job(job)
            heartbeat_path=out/'heartbeat.json'
            common.atomic_json(heartbeat_path,{'state':'started','pid':os.getpid(),'job_id':job_id(job),'updated_at':time.time()})
            started=time.time()
            with common.queue_lock(ROOT/'results/.t11_device.lock'):
                if job['method']=='centralized':
                    metrics=run_centralized(fold,init,out,cfg,heartbeat=heartbeat_path,allow_existing_output=True)
                elif job['method']=='local_only':
                    metrics=run_local_only(fold,init,out,cfg,heartbeat=heartbeat_path,allow_existing_output=True)
                else:
                    from .controls_raw_matrix import _aggregation_observer
                    metrics=run_federated(fold,init,job['method'],out,cfg,heartbeat=heartbeat_path,
                        aggregation_observer=_aggregation_observer(out,fold,job['method']),
                        evaluate_known_self=False,allow_existing_output=True)
            elapsed=time.time()-started
            if metrics.get('target_evaluations')!=0:raise RuntimeError(f'Target evaluation detected: {job_id(job)}')
            audit=_audit_full_job(job,out,fold)
            row=_independent_summary(job,out,audit,elapsed)
            common.atomic_json(out/'job_completion.json',{'job_id':job_id(job),'wall_seconds':elapsed,
                'completed_at':time.time(),'peak_cuda_allocated_mb':row['peak_cuda_allocated_mb'],
                'audit_passed':True,'target_evaluations':0})
            new_cells.append(row)
            completed_ids.append(job_id(job));status['completed_job_ids']=list(completed_ids)
            common.atomic_json(out/'job_summary.json',row)
            status.update({'completed_jobs':len(new_cells),'completed_rounds':len(new_cells)*ROUNDS,
                'last_completed_job':job_id(job),'current_job':None})
            atomic_json(OUTPUT/'status.json',status)
            if not timing_written and len(new_cells)>=4:
                medians={}
                for method in METHODS:
                    samples=[x['wall_seconds'] for x in new_cells if x['method']==method]
                    if samples:medians[method]=statistics.median(samples)
                if 'fedbn' not in medians and 'fedavg' in medians:medians['fedbn']=medians['fedavg']
                if 'fedavg' not in medians and 'fedbn' in medians:medians['fedavg']=medians['fedbn']
                # The first four matrix rows cover local, centralized and FedAvg;
                # FedBN uses the observed FedAvg duration until its own timings accrue.
                counts={m:sum(x['method']==m for x in jobs) for m in METHODS}
                remaining=sum(max(0,counts[m]-sum(x['method']==m for x in new_cells))*medians[m] for m in METHODS if m in medians)
                projected=(time.time()-status['started_at']+remaining)/3600
                _record_timing(new_cells[:4],projected)
                timing_written=True
        reused_cells=_reuse_as_cells(prior)
        summary=_final_summary(new_cells,prior,prior_contract)
        summary['stage_gate_receipts']=[str(OUTPUT/'stage_gates'/r['representation']/'receipt.json') for r in stage_receipts]
        summary['new_job_records']=new_cells
        summary['review_export']={'source_review':'review/source_review.md','matrix_summary':'review/matrix_summary.json'}
        if len(new_cells)!=45 or status['completed_rounds']!=45*ROUNDS:
            raise RuntimeError('New 45-job final census failed')
        common.atomic_json(OUTPUT/'matrix_summary.json',summary)
        status.update({'state':'complete','current_stage':None,'current_job':None,
            'completed_at':time.time(),'completed_jobs':45,'completed_rounds':45*ROUNDS,
            'target_evaluations':0})
        atomic_json(OUTPUT/'status.json',status)
        stop.set();thread.join(timeout=2)
        _record_final(status,summary)
    except BaseException as exc:
        status.update({'state':'failed','error':repr(exc),'traceback':traceback.format_exc(),
            'failed_at':time.time(),'target_evaluations':0})
        atomic_json(OUTPUT/'failure.json',status);atomic_json(OUTPUT/'status.json',status)
        stop.set();thread.join(timeout=2)
        _record_final(status)
        raise


def main(resume=False):
    try:_supervisor(resume=resume)
    except BaseException as exc:
        if not OUTPUT.exists():
            body=f"Stopped before output creation: `{type(exc).__name__}: {exc}`. No new job launched. Targets remain closed and T08 stays open."
            _append_luna('Objective 3 magnitude/raw/local matrix - PRELAUNCH FAILURE - 2026-12-18',body)
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    main(resume=args.resume)
