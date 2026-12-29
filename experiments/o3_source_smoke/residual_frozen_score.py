"""Frozen residual checkpoint scoring for the approved O3 target protocol.

The command has a read-only gate phase and a detached scoring phase. It never
trains, adapts a checkpoint, selects from target data, or opens held-out test
artifacts outside the frozen evaluation manifest.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

from . import common
from .data import load_fold
from .residual_eval_structure import _array_sha as array_sha
from . import residual_eval_loader as loader
from .residual_fedavg_smoke import ARMS, make
from experiments.t11_core_confirmation.common import atomic_json, queue_lock

ROOT = common.ROOT
MANIFEST = ROOT / 'results/o3_residual_fedavg_eval_protocol_ws_r1/proposed_manifest_v2.json'
MANIFEST_SHA256 = 'dd027dcd8d5aee2294129e50c0badbc415c500a9b1b5d5a8b45adb05cb350cbb'
INVENTORY = ROOT / 'results/o3_residual_target_inventory_ws_r2/inventory.json'
STRUCTURE = ROOT / 'results/o3_residual_window_pair_preflight_ws_r1/structural_preflight.json'
CHECKPOINTS = ROOT / 'results/o3_residual_fedavg_closeout_ws_r1/checkpoint_inventory.json'
OUTPUT = ROOT / 'results/o3_residual_target_scores_ws_r2'
CONDITIONS = loader.CONDITIONS
SUBJECTS = loader.SUBJECTS
SEEDS = loader.SEEDS


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _safe_path(rel):
    path = (ROOT / Path(rel)).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError(f'Path escapes project root: {rel}')
    return path


def verify_checkpoint_identity(job, checkpoint_path, rule):
    """Reject a checkpoint unless its saved identity matches the matrix cell."""
    if rule not in ('best', 'latest'):
        raise ValueError(f'Unexpected checkpoint rule: {rule}')
    expected = job['best_checkpoint' if rule == 'best' else 'latest_checkpoint']
    if Path(expected).as_posix() != Path(checkpoint_path).as_posix():
        raise ValueError(f'Checkpoint path differs from inventory: {checkpoint_path}')
    path = _safe_path(checkpoint_path)
    expected_hash = job['best_sha256' if rule == 'best' else 'latest_sha256']
    actual_hash = sha256(path)
    if actual_hash.lower() != expected_hash.lower():
        raise ValueError(f'Checkpoint SHA-256 mismatch: {path}')
    cp = torch.load(path, map_location='cpu', weights_only=False)
    expected_round = job['best_round'] if rule == 'best' else 31
    if (cp.get('method'), cp.get('round'), cp.get('config', {}).get('model', {}).get('arm'),
        cp.get('config', {}).get('fold'), cp.get('config', {}).get('seed')) != (
            'fedavg', expected_round, job['arm'], job['fold'], job['seed']):
        raise ValueError(f'Checkpoint metadata identity mismatch: {path}')
    if not isinstance(cp.get('server'), dict) or not cp['server']:
        raise ValueError(f'Checkpoint has no model server state: {path}')
    return cp, actual_hash


def verify_file_inventory(manifest, inventory):
    if inventory.get('passed_inventory_presence') is not True:
        raise ValueError('Saved target inventory did not pass presence checks')
    if inventory.get('manifest_sha256', '').lower() != MANIFEST_SHA256:
        raise ValueError('Target inventory is bound to another manifest')
    expected = {}
    for group in manifest['target_artifact_map']:
        for item in group['recordings']:
            expected[item['original_expected_path']] = 'original_log'
            expected[item['cached_expected_path']] = 'cached_npz'
    records = inventory.get('records', [])
    if len(expected) != 34 or len(records) != 34 or len({r['path'].casefold() for r in records}) != 34:
        raise ValueError('Inventory does not contain 34 unique manifested files')
    by_path = {row['path']: row for row in records}
    if set(by_path) != set(expected):
        raise ValueError('Inventory file paths differ from frozen manifest')
    checked = []
    for rel, role in expected.items():
        row = by_path[rel]
        if row.get('role') != role or not row.get('exists') or not row.get('nonempty'):
            raise ValueError(f'Inventory role/presence mismatch: {rel}')
        actual = sha256(_safe_path(rel))
        if actual.lower() != row.get('first_observed_sha256', '').lower():
            raise ValueError(f'Input file SHA-256 changed since inventory: {rel}')
        checked.append({'path': rel, 'role': role, 'sha256': actual})
    return checked


def verify_input_structures(manifest, structural):
    if (structural.get('passed') is not True or
            structural.get('manifest_sha256', '').lower() != MANIFEST_SHA256 or
            structural.get('file_records_rechecked') != 34 or
            structural.get('subject_condition_groups') != 9 or
            structural.get('seed_pair_groups') != 27):
        raise ValueError('Saved structural receipt is incomplete or bound to another manifest')
    by_key = {(r['subject'], r['condition'], r['seed']): r for r in structural['groups']}
    if len(by_key) != 27:
        raise ValueError('Structural receipt does not contain 27 unique structures')
    checked = []
    for subject in SUBJECTS:
        for condition in CONDITIONS:
            for seed in SEEDS:
                paired = loader.load_paired_condition(manifest, ROOT, ROOT/'dataset/workstation_o1',
                                                       subject, seed, condition)
                part = paired['local_repair']
                expected = by_key[subject, condition, seed]
                key_tuples = [(int(s), str(c), str(r), int(start)) for s, c, r, start in
                              zip(part['subjects'], part['scenarios'], part['recordings'],
                                  part['window_starts'], strict=True)]
                observed = {
                    'keys_sha256': hashlib.sha256(json.dumps(key_tuples, separators=(',', ':')).encode()).hexdigest(),
                    'labels_sha256': array_sha(part['y'].numpy()),
                    'availability_sha256': array_sha(part['a']),
                    'normalized_input_sha256': array_sha(part['x'].numpy()),
                }
                for field, value in observed.items():
                    if value != expected[field]:
                        raise ValueError(f'Input structure changed for {subject}/{condition}/seed{seed}: {field}')
                checked.append({'subject': subject, 'condition': condition, 'seed': seed,
                                'windows': len(part['y']), **observed})
    return checked


def _source_validation(root, fold_id, arm, seed, saved_manifest):
    fold = load_fold(fold_id, 'mag_dot')
    validation = fold['validation_ideal']
    mean = torch.tensor(saved_manifest['mean'], dtype=torch.float32)
    std = torch.tensor(saved_manifest['std'], dtype=torch.float32)
    if not torch.equal(mean, fold['mean']) or not torch.equal(std, fold['std']):
        raise ValueError('Fold normalization differs from persisted source normalization')
    return validation


def source_replay(inventory):
    """Exact replay of stored source-validation logits and identities."""
    from .physical_fedavg_full import common as model_common
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; source replay gate stopped')
    model_common.configure('cuda')
    rows = []
    by_key = {(r['arm'], r['fold'], r['seed']): r for r in inventory['jobs']}
    for arm in ARMS:
        for fold_id in SUBJECTS:
            for seed in SEEDS:
                job = by_key[arm, fold_id, seed]
                norm_path = _safe_path(f'results/o3_residual_fedavg_full_ws_r1/{arm}/fold_{fold_id:02d}_seed_{seed}/source_manifest.json')
                norm = read(norm_path)
                for rule in ('best', 'latest'):
                    cp_path = job['best_checkpoint' if rule == 'best' else 'latest_checkpoint']
                    cp, cp_hash = verify_checkpoint_identity(job, cp_path, rule)
                    saved_mean = torch.as_tensor(norm['mean'], dtype=torch.float32)
                    saved_std = torch.as_tensor(norm['std'], dtype=torch.float32)
                    if not torch.equal(saved_mean, cp['mean']) or not torch.equal(saved_std, cp['std']):
                        raise ValueError(f'Checkpoint/source normalization mismatch: {cp_path}')
                    part = _source_validation(ROOT, fold_id, arm, seed, norm)
                    model = make(cp['server'], 'cuda', arm=arm)
                    model.eval()
                    from .common import evaluate_part
                    _, logits = evaluate_part(model, part, 'cuda')
                    saved_rel = job['replay_predictions'][rule]
                    saved_path = _safe_path(saved_rel)
                    with np.load(saved_path, allow_pickle=False) as saved:
                        expected_logits = np.asarray(saved['logits'])
                        labels_key = 'labels' if 'labels' in saved.files else 'labels'
                        expected_labels = np.asarray(saved[labels_key])
                        for key, part_key in (('subjects','subjects'),('recordings','recordings'),
                                              ('scenarios','scenarios'),('window_starts','window_starts')):
                            np.testing.assert_array_equal(saved[key], part[part_key])
                        np.testing.assert_array_equal(expected_labels, part['y'].numpy())
                        np.testing.assert_array_equal(expected_logits, logits)
                    rows.append({'arm': arm, 'subject': fold_id, 'seed': seed,
                                 'rule': rule, 'checkpoint_sha256': cp_hash,
                                 'source_windows': len(part['y']), 'exact_logits': True,
                                 'exact_window_identity': True})
                    del model, cp
    if len(rows) != 36:
        raise ValueError(f'Expected 36 exact source replay checks, found {len(rows)}')
    return rows


def preflight():
    if OUTPUT.exists():
        raise FileExistsError(f'Fresh Task 6 output required: {OUTPUT}')
    manifest_hash = sha256(MANIFEST)
    if manifest_hash.lower() != MANIFEST_SHA256:
        raise ValueError(f'Approved manifest mismatch: {manifest_hash}')
    manifest, inventory, structural, checkpoints = map(read, (MANIFEST, INVENTORY, STRUCTURE, CHECKPOINTS))
    if checkpoints.get('passed') is not True or len(checkpoints.get('jobs', [])) != 18 or checkpoints.get('checkpoint_file_count') != 36:
        raise ValueError('Saved checkpoint inventory is incomplete')
    files = verify_file_inventory(manifest, inventory)
    structures = verify_input_structures(manifest, structural)
    jobs = checkpoints['jobs']
    if {(j['arm'], j['fold'], j['seed']) for j in jobs} != {
            (arm, fold, seed) for arm in ARMS for fold in SUBJECTS for seed in SEEDS}:
        raise ValueError('Checkpoint inventory matrix is incomplete or duplicated')
    checkpoint_rows = []
    for job in jobs:
        for rule in ('best', 'latest'):
            rel = job['best_checkpoint' if rule == 'best' else 'latest_checkpoint']
            _, digest = verify_checkpoint_identity(job, rel, rule)
            checkpoint_rows.append({'arm': job['arm'], 'subject': job['fold'], 'seed': job['seed'],
                                    'rule': rule, 'path': rel, 'sha256': digest})
    return {'manifest_sha256': manifest_hash, 'input_files': files,
            'input_structures': structures, 'checkpoints': checkpoint_rows,
            'source_replay': source_replay(checkpoints),
            'target_inference_started': False}


def _score_one(model, part, device):
    model.eval()
    out = []
    with torch.inference_mode():
        for start in range(0, len(part['y']), common.BATCH_SIZE):
            end = min(start + common.BATCH_SIZE, len(part['y']))
            logits, _ = model(part['x'][start:end].to(device), part['a'][start:end].to(device))
            if logits.dtype != torch.float32 or not torch.isfinite(logits).all():
                raise FloatingPointError('Invalid frozen-checkpoint logits')
            out.append(logits.detach().cpu().numpy())
    logits = np.concatenate(out)
    predictions = logits.argmax(axis=1).astype(np.int64)
    y = part['y'].numpy().astype(np.int64, copy=False)
    support = np.bincount(y, minlength=33).astype(np.int64)
    confusion = np.zeros((33, 33), dtype=np.int64)
    np.add.at(confusion, (y, predictions), 1)
    true_positive = np.diag(confusion).astype(np.float64)
    denom = confusion.sum(0) + confusion.sum(1)
    f1 = np.divide(2 * true_positive, denom, out=np.zeros(33, dtype=np.float64), where=denom != 0)
    metrics = {'windows': len(y), 'accuracy': float(np.mean(predictions == y)),
               'macro_f1': float(f1.mean()), 'support': support.tolist(),
               'confusion': confusion.tolist(), 'classes': list(range(33))}
    return logits, predictions, metrics


def _save_prediction(path, part, logits, predictions):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, logits=logits, labels=part['y'].numpy(), predictions=predictions,
                        subjects=part['subjects'], recordings=part['recordings'],
                        scenarios=part['scenarios'], window_starts=part['window_starts'])


def _independent_metrics(labels, predictions):
    labels = np.asarray(labels, dtype=np.int64)
    predictions = np.asarray(predictions, dtype=np.int64)
    if labels.ndim != 1 or labels.shape != predictions.shape or not len(labels):
        raise ValueError('Invalid saved prediction vector shape')
    support = np.bincount(labels, minlength=33)
    confusion = np.zeros((33,33), dtype=np.int64)
    np.add.at(confusion, (labels, predictions), 1)
    denom = confusion.sum(0) + confusion.sum(1)
    f1 = np.divide(2*np.diag(confusion), denom, out=np.zeros(33,dtype=np.float64), where=denom!=0)
    return {'windows': len(labels), 'accuracy': float(np.mean(labels == predictions)),
            'macro_f1': float(f1.mean()), 'support': support.tolist(),
            'confusion': confusion.tolist(), 'classes': list(range(33))}


def run_evaluation():
    if not (OUTPUT/'gate_receipt.json').is_file():
        raise RuntimeError('Detached worker requires the passing parent gate receipt')
    status = {'state':'running','completed_results':0,'target_evaluations':0,
              'pid':os.getpid(),'started':time.time()}
    atomic_json(OUTPUT/'status.json', status)
    try:
        common.configure('cuda')
        manifest, inventory, checkpoints = read(MANIFEST), read(INVENTORY), read(CHECKPOINTS)
        # Revalidate saved identities immediately before inference.
        verify_file_inventory(manifest, inventory)
        verify_input_structures(manifest, read(STRUCTURE))
        jobs = {(j['arm'],j['fold'],j['seed']):j for j in checkpoints['jobs']}
        rows=[]
        for subject in SUBJECTS:
            for seed in SEEDS:
                paired = loader.load_paired_condition(manifest, ROOT, ROOT/'dataset/workstation_o1',subject,seed,'ideal')
                # Scoring order is condition-major in the frozen output matrix.
                for condition in CONDITIONS:
                    if condition != 'ideal':
                        paired = loader.load_paired_condition(manifest, ROOT, ROOT/'dataset/workstation_o1',subject,seed,condition)
                    for arm in ARMS:
                        part = paired[arm]
                        job = jobs[arm,subject,seed]
                        for rule in ('best','latest'):
                            rel = job['best_checkpoint' if rule=='best' else 'latest_checkpoint']
                            cp, digest = verify_checkpoint_identity(job,rel,rule)
                            model = make(cp['server'],'cuda',arm=arm)
                            model.eval()
                            logits,predictions,metrics = _score_one(model,part,'cuda')
                            pred_rel = Path('predictions')/arm/f'subject_{subject:02d}_seed_{seed}'/condition/f'{rule}.npz'
                            _save_prediction(OUTPUT/pred_rel,part,logits,predictions)
                            row={'arm':arm,'subject':subject,'seed':seed,'condition':condition,
                                 'rule':rule,'checkpoint_path':rel,'checkpoint_sha256':digest,
                                 'prediction_path':pred_rel.as_posix(),**metrics}
                            rows.append(row)
                            status.update(completed_results=len(rows),last_cell={k:row[k] for k in ('arm','subject','seed','condition','rule')})
                            atomic_json(OUTPUT/'status.json',status)
                            del model,cp
        if len(rows)!=108 or len({(r['arm'],r['subject'],r['seed'],r['condition'],r['rule']) for r in rows})!=108:
            raise ValueError('Scoring matrix is incomplete or duplicated')
        atomic_json(OUTPUT/'results.json',{'rows':rows,'target_evaluations':108})
        audit = independent_audit(rows)
        atomic_json(OUTPUT/'audit.json',audit)
        status.update(state='complete',target_evaluations=108,completed_results=108,finished=time.time())
        atomic_json(OUTPUT/'status.json',status)
    except BaseException as exc:
        status.update(state='stopped',error=repr(exc),finished=time.time())
        atomic_json(OUTPUT/'status.json',status)
        atomic_json(OUTPUT/'failure.json',{'error':repr(exc),'completed_results':status['completed_results']})
        raise


def independent_audit(rows):
    audited=[]
    for row in rows:
        path=_safe_path(OUTPUT/row['prediction_path'])
        with np.load(path,allow_pickle=False) as z:
            for key in ('logits','labels','predictions','subjects','recordings','scenarios','window_starts'):
                if key not in z.files: raise ValueError(f'Missing prediction field {key}: {path}')
            y=z['labels']; pred=z['predictions']; logits=z['logits']
            np.testing.assert_array_equal(logits.argmax(axis=1),pred)
            metrics=_independent_metrics(y,pred)
            np.testing.assert_array_equal(z['subjects'],np.full(len(y),row['subject']))
            np.testing.assert_array_equal(z['scenarios'],np.full(len(y),row['condition']))
        for field in ('windows','accuracy','macro_f1','support','confusion','classes'):
            if metrics[field]!=row[field]: raise ValueError(f'Independent metric audit mismatch {field}: {row}')
        audited.append({k:row[k] for k in ('arm','subject','seed','condition','rule','prediction_path')}|{'metrics_passed':True})
    if len(audited)!=108: raise ValueError('Expected 108 independently audited results')
    pairs=[]
    index={(r['arm'],r['subject'],r['seed'],r['condition'],r['rule']):r for r in rows}
    for subject in SUBJECTS:
        for seed in SEEDS:
            for condition in CONDITIONS:
                for rule in ('best','latest'):
                    local=index['local_repair',subject,seed,condition,rule]
                    graph=index['graph_repair',subject,seed,condition,rule]
                    pairs.append({'subject':subject,'seed':seed,'condition':condition,'rule':rule,
                                  'graph_minus_local_accuracy':graph['accuracy']-local['accuracy'],
                                  'graph_minus_local_macro_f1':graph['macro_f1']-local['macro_f1']})
    if len(pairs)!=54: raise ValueError('Expected 54 paired comparisons')
    summaries=[]
    for condition in CONDITIONS:
        for rule in ('best','latest'):
            for arm in ARMS:
                by_subject=[]
                for subject in SUBJECTS:
                    cells=[index[arm,subject,seed,condition,rule]['macro_f1'] for seed in SEEDS]
                    by_subject.append({'subject':subject,'seed_mean_macro_f1':float(np.mean(cells))})
                summaries.append({'arm':arm,'condition':condition,'rule':rule,'subjects':by_subject,
                                  'equal_subject_macro_f1':float(np.mean([x['seed_mean_macro_f1'] for x in by_subject]))})
    return {'passed':True,'model_results':len(audited),'paired_comparisons':len(pairs),
            'primary_rule':'best','secondary_rule':'latest','audited_results':audited,
            'paired':pairs,'summaries':summaries,'target_evaluations':108,
            'induced_interpretation':'descriptive only','historical_identity_verified':False}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    args=parser.parse_args(argv)
    if args.worker:
        run_evaluation()
        return
    with queue_lock(ROOT/'results/.t11_device.lock'):
        if OUTPUT.exists():
            raise FileExistsError(f'Fresh Task 6 output required: {OUTPUT}')
        try:
            gate=preflight()
        except BaseException as exc:
            OUTPUT.mkdir(parents=True,exist_ok=False)
            atomic_json(OUTPUT/'failure.json',{'stage':'preflight','error':repr(exc),
                                               'target_inference_started':False,
                                               'detached_worker_launched':False})
            raise
        OUTPUT.mkdir(parents=True,exist_ok=False)
        atomic_json(OUTPUT/'gate_receipt.json',gate)
        atomic_json(OUTPUT/'status.json',{'state':'gates_passed','target_inference_started':False,
                                          'pid':os.getpid(),'target_evaluations':0})
        # Launch one detached child after every gate is recorded.
        import subprocess
        try:
            log=(OUTPUT/'worker.log').open('x',encoding='utf-8')
            child=subprocess.Popen([sys.executable,'-u','-m','experiments.o3_source_smoke.residual_frozen_score','--worker'],cwd=ROOT,
                                   stdout=log,stderr=subprocess.STDOUT,close_fds=True,
                                   creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            atomic_json(OUTPUT/'launch.json',{'pid':child.pid,'command':[sys.executable,'-u','-m','experiments.o3_source_smoke.residual_frozen_score','--worker'],
                                              'detached':True,'output':OUTPUT.relative_to(ROOT).as_posix()})
            log.close()
        except BaseException as exc:
            atomic_json(OUTPUT/'failure.json',{'stage':'detached launch','error':repr(exc),
                                               'target_inference_started':False})
            raise
        print(json.dumps({'launched':True,'pid':child.pid,'output':str(OUTPUT)},indent=2))


if __name__=='__main__':
    main()
