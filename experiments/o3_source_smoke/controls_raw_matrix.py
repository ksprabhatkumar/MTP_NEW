"""Sequential 44-job, source-only Objective 3 control matrix supervisor."""
import copy
import hashlib
import json
import os
import platform
import random
import shutil
import sys
import threading
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from . import common
from .common import (ROOT, atomic_json, atomic_torch, configure, initial_state,
                     make_model, optimizer_for, order_generator, restore_rng,
                     rng_state, scheduler_for, seed_all, state_digest, train_pass)
from .data import load_fold, file_sha256
from .training import run_centralized, run_local_only, run_federated
from .pilot_checks import verify_first_aggregation
from summer_o3_federation import apply_local_state

MATRIX_PATH = ROOT / 'docs/agent_exchange/o3_controls_raw_matrix.json'
HANDOFF_PATH = ROOT / 'docs/agent_exchange/Luna_to_Astra.md'
OUTPUT = ROOT / 'results/o3_controls_raw_31r_ws_r1'
FOLDS = (2, 5, 15)
SEEDS = (13, 29, 47)
VALIDATION = {2: 3, 5: 8, 15: 16}
METHODS = {'mag_dot': ('centralized', 'local_only'),
           'raw': ('centralized', 'fedavg', 'fedbn')}
ROUNDS = 31
SMOKE_ROUNDS = 2


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _job_id(job):
    return f"{job['representation']}__{job['method']}__fold_{int(job['fold']):02d}__seed_{int(job['seed'])}"


def _job_path(job, root=OUTPUT):
    return root / 'jobs' / _job_id(job)


def _equal(a, b):
    if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
        return a.shape == b.shape and a.dtype == b.dtype and torch.equal(a.cpu(), b.cpu())
    if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
        return a.shape == b.shape and a.dtype == b.dtype and np.array_equal(a, b)
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(_equal(x, y) for x, y in zip(a, b))
    try:
        value = a == b
        return bool(value) if not isinstance(value, np.ndarray) else bool(value.all())
    except Exception:
        return False


def _manifest_jobs():
    matrix = _read(MATRIX_PATH)
    jobs = matrix.get('jobs')
    if not isinstance(jobs, list) or len(jobs) != 44:
        raise RuntimeError(f'Expected exactly 44 jobs in control matrix, got {len(jobs or [])}')
    normalized = []
    for item in jobs:
        rep = item.get('representation')
        method = item.get('method')
        fold, seed = int(item['fold']), int(item['seed'])
        if rep not in METHODS or method not in METHODS[rep] or fold not in FOLDS or seed not in SEEDS:
            raise RuntimeError(f'Unauthorized matrix route: {item}')
        if int(item.get('validation_subject', VALIDATION[fold])) != VALIDATION[fold]:
            raise RuntimeError(f'Validation route mismatch in matrix: {item}')
        normalized.append(dict(item, fold=fold, seed=seed, validation_subject=VALIDATION[fold]))
    ids = [_job_id(job) for job in normalized]
    if len(ids) != len(set(ids)):
        raise RuntimeError('Control matrix contains duplicate job identities')
    expected = {(r, f, s, m) for r, methods in METHODS.items() for f in FOLDS
                for s in SEEDS for m in methods}
    # The only omitted cell is the already completed matched mag+dot
    # centralized control (fold 2, seed 13), part of the 19 reuse records.
    expected.remove(('mag_dot', 2, 13, 'centralized'))
    actual = {(j['representation'], j['fold'], j['seed'], j['method']) for j in normalized}
    if actual != expected or len(expected) != 44:
        raise RuntimeError(f'Matrix does not match expected method/fold/seed coverage: missing={expected-actual}, extra={actual-expected}')
    return matrix, normalized


def _completed_reuse_inventory():
    """Pin the 18 accepted magnitude federated jobs and central (2,13) control."""
    rows = []
    pilot = ROOT / 'results/o3_ssm_source_pilot_31r_ws_r1'
    for method in ('fedavg', 'fedbn'):
        path = pilot / f'fold_02/{method}'
        audit = _read(pilot / 'pilot_audit.json')
        if not audit.get('passed') or audit.get('target_evaluations') != 0:
            raise RuntimeError('Original magnitude pilot audit is not clean')
        rows.append({'representation': 'mag_dot', 'fold': 2, 'seed': 13,
                     'method': method, 'path': str(path.relative_to(ROOT)),
                     'audit': str((pilot / 'pilot_audit.json').relative_to(ROOT)),
                     'reused': True})
    remaining = ROOT / 'results/o3_ssm_source_remaining_31r_ws_r1'
    status = _read(remaining / 'status.json')
    summary = _read(remaining / 'queue_summary.json')
    if status.get('state') != 'complete' or status.get('completed_jobs') != 16 \
            or summary.get('target_evaluations') != 0 or summary.get('completed_new_jobs') != 16:
        raise RuntimeError('Completed 16-job magnitude federated queue failed reuse gate')
    for pair in summary['pairs']:
        fold, seed = int(pair['fold']), int(pair['seed'])
        for method in ('fedavg', 'fedbn'):
            path = remaining / 'jobs' / f'fold_{fold:02d}_seed_{seed}' / f'fold_{fold:02d}' / method
            audit = remaining / 'jobs' / f'fold_{fold:02d}_seed_{seed}' / 'pilot_audit.json'
            if not _read(audit).get('passed'):
                raise RuntimeError(f'Reused magnitude job audit failed: {path}')
            rows.append({'representation': 'mag_dot', 'fold': fold, 'seed': seed,
                         'method': method, 'path': str(path.relative_to(ROOT)),
                         'audit': str(audit.relative_to(ROOT)), 'reused': True})
    control = ROOT / 'results/o3_ssm_central_control_ws_r2'
    control_audit = _read(control / 'replay_audit.json')
    if not control_audit.get('passed') or control_audit.get('target_evaluations') != 0:
        raise RuntimeError('Matched centralized (2,13) control replay audit failed')
    rows.append({'representation': 'mag_dot', 'fold': 2, 'seed': 13,
                 'method': 'centralized', 'path': str((control / 'full').relative_to(ROOT)),
                 'audit': str((control / 'replay_audit.json').relative_to(ROOT)),
                 'reused': True})
    if len(rows) != 19 or len({_job_id(x) for x in rows}) != 19:
        raise RuntimeError(f'Expected 19 unique compatible reuse records, got {len(rows)}')
    return rows


def _duplicate_gate(jobs, reused):
    reused_ids = {_job_id(row) for row in reused}
    planned = {_job_id(row) for row in jobs}
    if planned & reused_ids:
        raise RuntimeError(f'Planned and reused matrix jobs overlap: {sorted(planned & reused_ids)}')
    for job in jobs:
        path = _job_path(job)
        if path.exists():
            raise FileExistsError(f'Fresh output path already exists: {path}')
    if OUTPUT.exists():
        raise FileExistsError(f'Fresh matrix root already exists: {OUTPUT}')
    legacy = []
    t11 = ROOT/'results/t11_workstation_r2/full/jobs'
    if t11.exists():
        for path in sorted(t11.glob('ssm__none_clean__subject_*__seed_*')):
            latest=path/'latest.pt'
            if not latest.is_file(): continue
            state=torch.load(latest,map_location='cpu',weights_only=False)
            cfg=state.get('config',{})
            if cfg.get('arm')=='none_clean' and cfg.get('temporal')=='ssm' and cfg.get('features')=='mag_dot' and int(state.get('epoch',0))==ROUNDS:
                legacy.append({'path':str(path.relative_to(ROOT)),'subject':cfg.get('subject'),
                    'seed':cfg.get('seed'),'epochs':state.get('epoch'),
                    'classification':'historical T11 central reference, not a compatible O3 job',
                    'reason':'O3 completed-job reuse inventory designates only the separately audited 2/13 matched r2 control; the prior source review classified archived T11 central as a qualified reference, not an O3 matched control'})
    return {'passed': True, 'new_job_count': len(jobs), 'reused_job_count': len(reused),
            'new_ids': sorted(planned), 'reused_ids': sorted(reused_ids),
            'overlap': [], 'fresh_output_root': str(OUTPUT.relative_to(ROOT)),
            'historical_t11_candidates_reviewed_not_reused': legacy}


def _source_identity(fold):
    return {(x['recording'], int(x['subject']), x['scenario'], x['role'],
             int(x['windows']), x['sha256']) for x in fold['access_log']}


def _verify_raw_route(seed):
    mag = common.initial_state(seed, 'mag_dot')
    raw = common.initial_state(seed, 'raw')
    if not raw or not mag:
        raise RuntimeError('Empty model initialization')
    mismatches = []
    for key, value in raw.items():
        if key in mag and mag[key].shape == value.shape and not torch.equal(value, mag[key]):
            mismatches.append(key)
    raw_model = make_model(raw, 'cpu', 'raw')
    width = raw_model.encoder.gin_agg.nn[0].in_features
    widths = {'encoder.gin_agg.nn.0': raw_model.encoder.gin_agg.nn[0].in_features,
              'encoder.gin_att.nn.0': raw_model.encoder.gin_att.nn[0].in_features,
              'sender_encoder.0': raw_model.sender_encoder[0].in_features}
    if mismatches or width != 6 or set(widths.values()) != {6}:
        raise RuntimeError(f'Raw shared-weight/input-width gate failed: mismatches={mismatches[:8]}, widths={widths}')
    return {'passed': True, 'seed': seed, 'mag_dot_initial_sha256': state_digest(mag),
            'raw_initial_sha256': state_digest(raw), 'same_shaped_shared_tensors_equal': True,
            'input_widths': widths, 'raw_channels': ['ax','ay','az','gx','gy','gz']}


def _source_contract():
    reports = []
    for fold_id in FOLDS:
        mag = load_fold(fold_id, 'mag_dot')
        raw = load_fold(fold_id, 'raw')
        left, right = _source_identity(mag), _source_identity(raw)
        if left != right:
            raise RuntimeError(f'Source recording inventory differs by representation for fold {fold_id}')
        if not torch.equal(raw['mean'], torch.cat([raw['clients'][s]['train']['x_features']
                                                   for s in raw['client_subjects']]).mean((0, 1), keepdim=True)):
            raise RuntimeError(f'Raw training-only moments mismatch for fold {fold_id}')
        if any(not torch.equal(raw['clients'][s]['train']['x_features'],
                               raw['clients'][s]['train']['x_raw']) for s in raw['client_subjects']):
            raise RuntimeError(f'Raw data tensor is not direct source array for fold {fold_id}')
        for s in raw['client_subjects']:
            for key in ('y',):
                if not torch.equal(raw['clients'][s]['train'][key], mag['clients'][s]['train'][key]):
                    raise RuntimeError(f'Train labels differ by representation: fold {fold_id}, client {s}')
            for key in ('recordings','window_starts','subjects','scenarios'):
                if not np.array_equal(raw['clients'][s]['train'][key], mag['clients'][s]['train'][key]):
                    raise RuntimeError(f'Train window IDs differ by representation: fold {fold_id}, client {s}, {key}')
        if not torch.equal(raw['validation_ideal']['y'], mag['validation_ideal']['y']):
            raise RuntimeError(f'Validation labels differ by representation for fold {fold_id}')
        for key in ('recordings','window_starts','subjects','scenarios'):
            if not np.array_equal(raw['validation_ideal'][key], mag['validation_ideal'][key]):
                raise RuntimeError(f'Validation IDs differ by representation for fold {fold_id}, {key}')
        if raw['validation_ideal']['x'].shape[-1] != 6:
            raise RuntimeError(f'Raw validation feature width is not six for fold {fold_id}')
        reference_root = (ROOT / 'results/o3_ssm_source_pilot_31r_ws_r1'
            if fold_id == 2 else ROOT / 'results/o3_ssm_source_remaining_31r_ws_r1')
        reference = (reference_root / 'source_manifest.json' if fold_id == 2 else
            reference_root / 'jobs' / f'fold_{fold_id:02d}_seed_13' / 'source_manifest.json')
        manifest = _read(reference)
        prior_access = manifest.get('source_recording_window_access', manifest.get('source_access'))
        if {(x['recording'], int(x['subject']), x['scenario'], x['role'], int(x['windows']), x['sha256']) for x in prior_access} != left:
            raise RuntimeError(f'Mag+dot source inventory changed from completed artifacts for fold {fold_id}')
        if not torch.equal(mag['mean'], torch.tensor(manifest['mean'])) or not torch.equal(mag['std'], torch.tensor(manifest['std'])):
            raise RuntimeError(f'Mag+dot normalization moments changed from completed artifacts for fold {fold_id}')
        for seed in SEEDS:
            if fold_id == 2 and seed == 13:
                evidence=torch.load(reference_root/'fold_02/fedavg/round1_aggregation_evidence.pt',
                    map_location='cpu',weights_only=False)
                expected_digest=state_digest(evidence['incoming_server'])
            else:
                pair_manifest = _read(ROOT/'results/o3_ssm_source_remaining_31r_ws_r1'/
                    'jobs'/f'fold_{fold_id:02d}_seed_{seed}'/'source_manifest.json')
                expected_digest = pair_manifest['initial_state_sha256']
            if state_digest(initial_state(seed,'mag_dot')) != expected_digest:
                raise RuntimeError(f'Mag+dot initial digest changed from completed artifact: fold {fold_id}, seed {seed}')
        reports.append({'fold': fold_id, 'validation_subject': VALIDATION[fold_id],
            'recording_identity_count': len(left), 'source_training_windows': raw['counts']['train_windows'],
            'validation_windows': len(raw['validation_ideal']['y']), 'raw_moments_training_clients_only': True,
            'raw_tensor_equal_to_npz_source': True, 'heldout_test_npz_opened': False,
            'target_evaluations': 0})
    inits = [_verify_raw_route(seed) for seed in SEEDS]
    return {'passed': True, 'folds': reports, 'raw_initialization': inits,
            'access_scope': 'source ideal train, source self clients, source ideal validation only'}


def _config(job, stage='full'):
    base = common.smoke_config()
    base.update({'experiment': 'o3_controls_raw_matrix_r1', 'stage': stage,
        'model': {'arm': 'none_clean', 'temporal': 'ssm',
                  'representation': job['representation']},
        'methods': [job['method']], 'folds': [job['fold']], 'fold': job['fold'],
        'validation_subject': job['validation_subject'], 'seed': job['seed'],
        'rounds': ROUNDS, 'batch_size': 64, 'precision': 'fp32',
        'loss': 'clean_cross_entropy', 'target_evaluations': 0,
        'heldout_test_data_loaded': False,
        'scheduler': {'name': 'OneCycleLR', 'steps_per_round': 1, 'rounds': ROUNDS,
                      'pct_start': .3, 'div_factor': 1000., 'final_div_factor': 100.},
        'checkpoint_selection': {'centralized_fedavg_fedbn': 'best source-validation ideal fixed-33 macro-F1; strict improvement; earliest tie',
            'local_only': 'per-client best source-self macro-F1; missing self uses final round; fixed-final self metrics separately recorded'}})
    return base


def _model_check(initial, representation, sample):
    model = make_model(initial, 'cuda', representation)
    observed = int(sample['x'].shape[-1])
    expected_width={'raw':6,'magnitude':2,'mag_dot':5}[representation]
    if observed != expected_width:
        raise RuntimeError(f'{representation} source tensor width mismatch: {observed} != {expected_width}')
    projections = (model.encoder.gin_agg.nn[0], model.encoder.gin_att.nn[0], model.sender_encoder[0])
    if any(module.in_features != observed for module in projections):
        raise RuntimeError(f'Model input projections disagree with {representation} tensor width')
    with torch.inference_mode():
        logits, _ = model(sample['x'][:2].cuda(), sample['a'][:2].cuda())
    if tuple(logits.shape) != (min(2, len(sample['y'])), 33) or not torch.isfinite(logits).all():
        raise RuntimeError('Representation model forward check failed')
    del model
    torch.cuda.empty_cache()
    return {'passed': True, 'representation': representation,
            'tensor_width': observed, 'projection_widths': [x.in_features for x in projections],
            'logit_shape': list(logits.shape)}


def _exact_recovery(fold, initial, config, output, device='cuda'):
    """Exact one-update save/restore/replay gate on real source-only batches."""
    rep, method, seed = config['model']['representation'], config['methods'][0], int(config['seed'])
    subjects = list(fold['client_subjects']) if method == 'local_only' else [fold['client_subjects'][0]]
    recovery_rows = []
    output.mkdir(parents=True, exist_ok=True)
    for subject in subjects:
        label = f'client_{subject:02d}' if method == 'local_only' else 'shared_training'
        if method == 'centralized':
            from .training import _concatenate_training_clients
            part = _concatenate_training_clients(fold)
        else:
            part = fold['clients'][subject]['train']
        # Two batches keep the gate bounded while exercising shuffle state and
        # a real optimizer update with source arrays and the production model.
        part = {k: (v[:128] if hasattr(v, '__len__') and not isinstance(v, str) else v)
                for k, v in part.items()}
        seed_all(seed + (int(subject) * 1009 if method == 'local_only' else 0))
        model = make_model(initial, device, rep)
        opt = optimizer_for(model)
        sch = scheduler_for(opt, ROUNDS)
        gen = order_generator(seed, subject if method != 'centralized' else None)
        train_pass(model, opt, part, gen, device); sch.step()
        saved = {'model': common.clone_state(model.state_dict()),
                 'optimizer': copy.deepcopy(opt.state_dict()),
                 'scheduler': copy.deepcopy(sch.state_dict()), 'order': gen.get_state().clone(),
                 'rng': rng_state()}
        checkpoint_path = output / f'{label}.pt'
        atomic_torch(checkpoint_path, saved)
        saved = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        uninterrupted = train_pass(model, opt, part, gen, device); sch.step()
        expected = {'model': common.clone_state(model.state_dict()),
            'optimizer': copy.deepcopy(opt.state_dict()), 'scheduler': copy.deepcopy(sch.state_dict()),
            'order': gen.get_state().clone(), 'rng': rng_state()}
        resumed = make_model(initial, device, rep)
        resumed.load_state_dict(saved['model'], strict=True)
        opt2 = optimizer_for(resumed); sch2 = scheduler_for(opt2, ROUNDS)
        sch2.load_state_dict(saved['scheduler']); opt2.load_state_dict(saved['optimizer'])
        gen2 = order_generator(seed, subject if method != 'centralized' else None); gen2.set_state(saved['order'])
        restore_rng(saved['rng'])
        replay = train_pass(resumed, opt2, part, gen2, device); sch2.step()
        actual = {'model': common.clone_state(resumed.state_dict()),
            'optimizer': opt2.state_dict(), 'scheduler': sch2.state_dict(),
            'order': gen2.get_state().clone(), 'rng': rng_state()}
        comparisons = {key: _equal(expected[key], actual[key]) for key in expected}
        if uninterrupted['order_sha256'] != replay['order_sha256'] or not all(comparisons.values()):
            raise RuntimeError(f'Exact checkpoint recovery failed ({rep}/{method}/{label}): {comparisons}')
        recovery_rows.append({'client': int(subject) if method == 'local_only' else None,
            'passed': True, 'comparisons': comparisons,
            'uninterrupted_order_sha256': uninterrupted['order_sha256'],
            'replay_order_sha256': replay['order_sha256']})
        del model, resumed, opt, opt2, sch, sch2
        if device == 'cuda': torch.cuda.empty_cache()
    result = {'passed': True, 'representation': rep, 'method': method,
              'rounds_configured': ROUNDS, 'subjects_checked': len(recovery_rows),
              'per_client_restore_checked': method == 'local_only',
              'rows': recovery_rows, 'target_evaluations': 0}
    atomic_json(output / 'recovery.json', result)
    return result


def _aggregation_observer(out, fold, method):
    def observe(**r):
        if int(r['round_number']) != 1: return
        check = verify_first_aggregation(method=method, incoming=r['incoming_server'],
            client_states=r['client_states'], subject_ids=r['subject_ids'],
            observed_windows=r['observed_windows'], manifest_counts=r['manifest_counts'],
            outgoing=r['outgoing_server'], client_bn=r['client_bn'],
            source_reference=r['source_reference'], local_keys=r['local_bn_keys'])
        atomic_torch(out / 'round1_aggregation_evidence.pt', {
            'round': 1, 'method': method, 'subject_ids': r['subject_ids'],
            'observed_training_windows': r['observed_windows'],
            'incoming_server': r['incoming_server'],
            'client_pre_aggregation_states': {str(s): x for s, x in zip(r['subject_ids'], r['client_states'])},
            'outgoing_server': r['outgoing_server'], 'retained_client_bn': r['client_bn'],
            'source_validation_reference': r['source_reference'], 'local_bn_keys': r['local_bn_keys']})
        atomic_json(out / 'round1_aggregation_check.json', check)
        if not check.get('passed'): raise RuntimeError(f'Independent first aggregation failed: {check}')
    return observe


def _run_method(job, output, rounds=None):
    fold = load_fold(job['fold'], job['representation'])
    cfg = _config(job, 'smoke' if rounds else 'full')
    init = initial_state(job['seed'], job['representation'])
    _model_check(init, job['representation'], fold['clients'][fold['client_subjects'][0]]['train'])
    heartbeat = output / 'heartbeat.json'
    if job['method'] == 'centralized':
        metrics = run_centralized(fold, init, output, cfg, heartbeat=heartbeat, round_limit=rounds)
    elif job['method'] == 'local_only':
        metrics = run_local_only(fold, init, output, cfg, heartbeat=heartbeat, round_limit=rounds)
    else:
        metrics = run_federated(fold, init, job['method'], output, cfg, heartbeat=heartbeat,
            aggregation_observer=_aggregation_observer(output, fold, job['method']),
            evaluate_known_self=False, round_limit=rounds)
    return fold, cfg, metrics


def _replay_job(job, output, stage=False, fold=None):
    fold = fold if fold is not None else load_fold(job['fold'], job['representation'])
    rep, method, device = job['representation'], job['method'], 'cuda'
    metrics = _read(output / 'metrics.json')
    if metrics.get('target_evaluations') != 0 or int(metrics.get('rounds_executed', metrics.get('rounds', 0))) != (SMOKE_ROUNDS if stage else ROUNDS):
        raise RuntimeError(f'Wrong run length or target evaluation in {output}')
    rows = []
    if method == 'local_only':
        for subject in fold['client_subjects']:
            client_dir = output / 'clients' / f'{subject:02d}'
            best = torch.load(client_dir / 'best.pt', map_location='cpu', weights_only=False)
            final = torch.load(client_dir / 'latest.pt', map_location='cpu', weights_only=False)
            model = make_model(None, device, rep); model.load_state_dict(best['model']);
            known = fold['clients'][subject]['known_self']
            if known is not None:
                path = client_dir / 'predictions' / f'known_self/client_{subject:02d}.npz'
                replay, replay_logits = common.evaluate_part(model, known, device)
                saved = np.load(path, allow_pickle=False)
                values = replay
                if values['macro_f1'] != metrics['clients'][str(subject)]['known_client_self']['macro_f1']:
                    raise RuntimeError(f'Selected local-only replay score differs: {subject}')
                if not _equal(saved['logits'], replay_logits):
                    raise RuntimeError(f'Selected local-only prediction replay differs: client {subject}')
                if not _equal(saved['labels'], known['y'].numpy()) or not _equal(saved['recordings'], known['recordings']) or not _equal(saved['window_starts'], known['window_starts']):
                    raise RuntimeError(f'Local-only saved window IDs differ: client {subject}')
                final_path = client_dir / 'predictions' / 'fixed_final_known_self.npz'
                final_saved = np.load(final_path, allow_pickle=False)
                final_model = make_model(None, device, rep); final_model.load_state_dict(final['model'], strict=True)
                final_metric, final_logits = common.evaluate_part(final_model, known, device)
                if not _equal(final_saved['logits'], final_logits) or final_metric['macro_f1'] != metrics['clients'][str(subject)]['known_client_self_fixed_final']['macro_f1']:
                    raise RuntimeError(f'Fixed-final local-only replay differs: client {subject}')
                del final_model
                rows.append({'client': int(subject), 'selected_replay': True,
                             'selection_set_macro_f1': values['macro_f1']})
            else:
                if best.get('selection') is None or int(best['round']) != (SMOKE_ROUNDS if stage else ROUNDS):
                    raise RuntimeError(f'Missing-self client did not use fixed final fallback: {subject}')
                rows.append({'client': int(subject), 'selected_replay': 'fixed-final fallback'})
            if int(final['round']) != (SMOKE_ROUNDS if stage else ROUNDS):
                raise RuntimeError(f'Local-only latest checkpoint round mismatch: client {subject}')
            del model
    else:
        best = torch.load(output / 'best.pt', map_location='cpu', weights_only=False)
        model = make_model(None, device, rep)
        if method in ('fedavg', 'fedbn'):
            local_keys = frozenset(best.get('local_bn_keys', []))
            state = apply_local_state(best['server'], best['source_reference'], local_keys) if local_keys else best['server']
            model.load_state_dict(state, strict=True)
        else:
            model.load_state_dict(best['model'], strict=True)
        pred_path = output / 'predictions/source_validation_ideal.npz'
        pred_saved = np.load(pred_path, allow_pickle=False)
        replay_metric, replay_logits = common.evaluate_part(model, fold['validation_ideal'], device)
        if not _equal(pred_saved['logits'], replay_logits) or not _equal(pred_saved['labels'], fold['validation_ideal']['y'].numpy()):
            raise RuntimeError(f'Selected prediction replay differs for {_job_id(job)}')
        if not _equal(pred_saved['recordings'], fold['validation_ideal']['recordings']) or not _equal(pred_saved['window_starts'], fold['validation_ideal']['window_starts']):
            raise RuntimeError(f'Source validation IDs differ for {_job_id(job)}')
        if abs(replay_metric['macro_f1'] - metrics['source_validation_ideal']['macro_f1']) > 1e-12:
            raise RuntimeError(f'Selected replay score differs for {_job_id(job)}')
        latest = torch.load(output / 'latest.pt', map_location='cpu', weights_only=False)
        if int(latest['round']) != (SMOKE_ROUNDS if stage else ROUNDS):
            raise RuntimeError(f'latest checkpoint did not finish requested rounds: {_job_id(job)}')
        if method in ('fedavg', 'fedbn'):
            check_path = output / 'round1_aggregation_check.json'
            if not _read(check_path).get('passed'):
                raise RuntimeError(f'Missing/failed first-round aggregation audit: {_job_id(job)}')
        rows.append({'selected_replay': True, 'macro_f1': replay_metric['macro_f1'],
                     'prediction_count': len(pred_saved['labels'])})
    return {'passed': True, 'job_id': _job_id(job), 'method': method,
            'representation': rep, 'rows': rows, 'target_evaluations': 0}


def _stage_gate(rep, jobs, root, method_list=None):
    stage_root = root / 'stage_gates' / rep
    stage_root.mkdir(parents=True, exist_ok=False)
    fold = load_fold(2, rep)
    methods = tuple(method_list if method_list is not None else METHODS[rep])
    rows = []
    for method in methods:
        job = {'representation': rep, 'fold': 2, 'seed': 13, 'method': method,
               'validation_subject': VALIDATION[2]}
        out = stage_root / 'smoke' / method
        out.parent.mkdir(parents=True, exist_ok=True)
        cfg = _config(job, 'smoke')
        init = initial_state(13, rep)
        recovery = _exact_recovery(fold, init, cfg, stage_root / 'recovery' / method)
        if not recovery['passed']: raise RuntimeError(f'{rep}/{method}: exact recovery failed')
        smoke_fold, _, metrics = _run_method(job, out, SMOKE_ROUNDS)
        replay = _replay_job(job, out, stage=True)
        rows.append({'method': method, 'recovery': recovery, 'smoke': {
            'rounds_executed': metrics.get('rounds_executed', SMOKE_ROUNDS),
            'target_evaluations': metrics.get('target_evaluations', 0)}, 'replay': replay})
    receipt = {'passed': True, 'representation': rep, 'methods': rows,
               'rounds_configured': ROUNDS, 'smoke_rounds': SMOKE_ROUNDS,
               'source_fold': 2, 'target_evaluations': 0,
               'heldout_test_npz_opened': False}
    atomic_json(stage_root / 'receipt.json', receipt)
    return receipt


def _fingerprints(matrix, job):
    source_files = [ROOT / p for p in ('experiments/o3_source_smoke/common.py',
        'experiments/o3_source_smoke/data.py', 'experiments/o3_source_smoke/training.py',
        'experiments/o3_source_smoke/controls_raw_matrix.py', 'experiments/t10_temporal/model.py',
        'experiments/t12_representation/model.py', 'summer_o3_federation.py')]
    return {'matrix_sha256': file_sha256(MATRIX_PATH),
        'source_sha256': {p.relative_to(ROOT).as_posix(): file_sha256(p) for p in source_files},
        'fold_audit_sha256': file_sha256(ROOT / 'dataset/workstation_o1/audit.json'),
        'fold_preflight_sha256': file_sha256(ROOT / 'results/summer_o1_session_20261017_232945/training/fold_preflight.json'),
        'runtime': {'python': sys.version, 'platform': platform.platform(),
            'torch': torch.__version__, 'cuda': torch.version.cuda,
            'gpu': torch.cuda.get_device_name(0), 'precision': 'fp32'},
        'job_config': _config(job)}


def _launch_record():
    entry = f'''\n\n## Objective 3 controls/raw matrix - RUNNING - 2026-12-17\n\nStarted the detached sequential supervisor (PID {os.getpid()}) from the workstation project root with ` .\\Prabhat\\Scripts\\python.exe -m experiments.o3_source_smoke.controls_raw_matrix`. The fresh output is `results/o3_controls_raw_31r_ws_r1`; one GPU job at a time. Status, stage gate receipts, job checkpoints/predictions/logs/audits, and supervisor stdout/stderr are retained under that root and in `results/o3_controls_raw_31r_ws_r1.supervisor.log` / `.supervisor.err.log`.\n\nThe exact 44-job matrix and 19 compatible completed-job reuse records were checked for unique IDs and disjointness. Target evaluation remains pending; T08 remains OPEN. Stage smoke/recovery/replay gates run before each stage's jobs.\n'''
    with HANDOFF_PATH.open('ab') as f: f.write(entry.encode('cp1252'))
    if 'Objective 3 controls/raw matrix - RUNNING - 2026-12-17' not in HANDOFF_PATH.read_bytes().decode('cp1252'):
        raise RuntimeError('Luna_to_Astra launch entry did not read back')


def _final_record(status, summary=None):
    if status.get('state') == 'complete':
        details = ('Completed all 44 new 31-round jobs (1,364 job-rounds); all independent audits passed. '
                   'The 19 designated compatible jobs were reused. Target evaluation remains pending and T08 remains OPEN.')
    else:
        details = f"Stopped in state {status.get('state')}; failed job/stage: {status.get('current_job') or status.get('current_stage')}; error: {status.get('error')}"
    entry = f'''\n\n## Objective 3 controls/raw matrix - {status.get('state','UNKNOWN').upper()} - 2026-12-17\n\n{details}\n\nOutput root: `results/o3_controls_raw_31r_ws_r1`; full status: `status.json`; summary (if complete): `matrix_summary.json`; diagnostics and receipts are preserved in each stage/job folder. Supervisor PID: {status.get('pid')}; completed jobs: {status.get('completed_jobs',0)}/44; completed rounds: {status.get('completed_rounds',0)}/1364. Target evaluations: 0. T08 remains OPEN.\n'''
    with HANDOFF_PATH.open('ab') as f: f.write(entry.encode('cp1252'))
    if f"Objective 3 controls/raw matrix - {status.get('state','UNKNOWN').upper()} - 2026-12-17" not in HANDOFF_PATH.read_bytes().decode('cp1252'):
        raise RuntimeError('Luna_to_Astra final entry did not read back')


def _final_audit(job, out, fold=None):
    fold = fold if fold is not None else load_fold(job['fold'], job['representation'])
    audit = _replay_job(job, out, stage=False, fold=fold)
    expected = 15 if job['method'] == 'local_only' else 1
    checkpoint_count = len(list(out.glob('clients/*/best.pt'))) if job['method'] == 'local_only' else int((out/'best.pt').is_file())
    latest_count = len(list(out.glob('clients/*/latest.pt'))) if job['method'] == 'local_only' else int((out/'latest.pt').is_file())
    if checkpoint_count != expected or latest_count != expected:
        raise RuntimeError(f'Checkpoint inventory mismatch for {_job_id(job)}: {checkpoint_count}/{latest_count}, expected {expected}')
    dirs = [out / 'clients' / f'{s:02d}' for s in fold['client_subjects']] if job['method']=='local_only' else [out]
    for folder in dirs:
        latest = torch.load(folder/'latest.pt', map_location='cpu', weights_only=False)
        required = ({'optimizer_states','scheduler_states','order_generator_states','rng','history','mean','std'}
                    if job['method'] in ('fedavg','fedbn') else
                    {'optimizer','scheduler','order_generator','rng','history','mean','std'})
        if not required.issubset(latest):
            raise RuntimeError(f'Recovery metadata missing in {_job_id(job)}: {required-set(latest)}')
        if len(latest['history']) != ROUNDS or len((folder/'rounds.jsonl').read_text(encoding='utf-8').splitlines()) != ROUNDS:
            raise RuntimeError(f'History does not contain 31 epochs/rounds in {_job_id(job)}')
    if job['method'] in ('centralized','fedavg','fedbn'):
        initial_dig = _read(out/'source_manifest.json')['initial_state_sha256']
        audit['initial_state_sha256'] = initial_dig
    audit.update({'best_checkpoint_count': checkpoint_count, 'latest_checkpoint_count': latest_count,
                  'expected_checkpoint_pairs': expected, 'passed': True})
    atomic_json(out / 'independent_audit.json', audit)
    return audit


def _job_record(job, out):
    cfg = _config(job)
    fold = load_fold(job['fold'], job['representation'])
    initial = initial_state(job['seed'], job['representation'])
    out.mkdir(parents=True, exist_ok=False)
    atomic_json(out / 'config.json', cfg)
    atomic_json(out / 'fingerprints.json', _fingerprints(_read(MATRIX_PATH), job))
    atomic_json(out / 'source_manifest.json', {'fold': job['fold'],
        'validation_subject': job['validation_subject'], 'representation': job['representation'],
        'method': job['method'], 'seed': job['seed'], 'training_clients': list(fold['client_subjects']),
        'source_access': fold['access_log'], 'counts': fold['counts'],
        'normalization': fold['normalization'], 'mean': fold['mean'].tolist(), 'std': fold['std'].tolist(),
        'initial_state_sha256': state_digest(initial), 'target_evaluations': 0,
        'heldout_test_npz_opened': False})
    train_parts=[fold['clients'][s]['train'] for s in fold['client_subjects']]
    np.savez_compressed(out/'source_training_window_ids.npz',
        subject=np.concatenate([x['subjects'] for x in train_parts]),
        recording=np.concatenate([x['recordings'] for x in train_parts]),
        window_start=np.concatenate([x['window_starts'] for x in train_parts]),
        label=np.concatenate([x['y'].numpy() for x in train_parts]))
    supports={'source_ideal_validation': np.bincount(fold['validation_ideal']['y'].numpy(), minlength=33).tolist(),
        'known_client_self': {str(s): (None if fold['clients'][s]['known_self'] is None else
            np.bincount(fold['clients'][s]['known_self']['y'].numpy(), minlength=33).tolist()) for s in fold['client_subjects']}}
    atomic_json(out/'class_supports.json',supports)
    return fold, cfg, initial


def _job_summary(job, audit):
    m = _read(_job_path(job) / 'metrics.json')
    if job['method'] == 'local_only':
        return {'job_id': _job_id(job), 'representation': job['representation'],
            'fold': job['fold'], 'seed': job['seed'], 'method': job['method'],
            'selection_set_scores': {s: v['known_client_self_selection_set'] for s,v in m['clients'].items()},
            'fixed_final_scores': m['known_client_self_fixed_final'],
            'no_unseen_validation_endpoint': True, 'audit': audit}
    history = m['history']
    scores = [float(x['source_validation_ideal']['macro_f1']) for x in history]
    return {'job_id': _job_id(job), 'representation': job['representation'],
        'fold': job['fold'], 'seed': job['seed'], 'method': job['method'],
        'best_macro_f1': max(scores), 'best_round': scores.index(max(scores)) + 1,
        'final_macro_f1': scores[-1], 'audit': audit}


def _matrix_summary(jobs, summaries, reused, reused_summaries):
    # Paired central/federated source-ideal contrasts and local-only self
    # metrics stay separate by design.
    index = {(x['representation'], x['fold'], x['seed'], x['method']): x for x in summaries}
    pairs = []
    cross_rep_pairs = []
    all_index = dict(index)
    for row in reused_summaries:
        all_index[(row['representation'],row['fold'],row['seed'],row['method'])]=row
    for fold in FOLDS:
        for seed in SEEDS:
            raw_digests=[index[('raw',fold,seed,m)]['audit']['initial_state_sha256'] for m in METHODS['raw']]
            if len(set(raw_digests))!=1:
                raise RuntimeError(f'Raw methods do not share initialization for fold {fold}, seed {seed}')
            for rep, m1, m2 in [('raw','fedavg','fedbn')]:
                a, b = index[(rep, fold, seed, m1)], index[(rep, fold, seed, m2)]
                pairs.append({'representation': rep, 'fold': fold, 'validation_subject': VALIDATION[fold], 'seed': seed,
                    'fedbn_minus_fedavg_best': b['best_macro_f1']-a['best_macro_f1'],
                    'fedbn_minus_fedavg_final': b['final_macro_f1']-a['final_macro_f1']})
            for method in ('centralized','fedavg','fedbn'):
                raw=all_index[('raw',fold,seed,method)]
                mag=all_index[('mag_dot',fold,seed,method)]
                cross_rep_pairs.append({'method':method,'fold':fold,
                    'validation_subject':VALIDATION[fold],'seed':seed,
                    'raw_minus_mag_dot_best':raw['best_macro_f1']-mag['best_macro_f1'],
                    'raw_minus_mag_dot_final':raw['final_macro_f1']-mag['final_macro_f1']})
    means = {}
    for fold in FOLDS:
        rows=[p for p in pairs if p['fold']==fold]
        means[str(VALIDATION[fold])]={'seed_count':len(rows),
            'mean_fedbn_minus_fedavg_best':sum(x['fedbn_minus_fedavg_best'] for x in rows)/len(rows),
            'mean_fedbn_minus_fedavg_final':sum(x['fedbn_minus_fedavg_final'] for x in rows)/len(rows)}
    cross_means={}
    for fold in FOLDS:
        cross_means[str(VALIDATION[fold])] = {}
        for method in ('centralized','fedavg','fedbn'):
            rows=[x for x in cross_rep_pairs if x['fold']==fold and x['method']==method]
            cross_means[str(VALIDATION[fold])][method]={'seed_count':len(rows),
                'mean_raw_minus_mag_dot_best':sum(x['raw_minus_mag_dot_best'] for x in rows)/len(rows),
                'mean_raw_minus_mag_dot_final':sum(x['raw_minus_mag_dot_final'] for x in rows)/len(rows)}
    return {'expected_new_jobs':44,'completed_new_jobs':len(summaries),
        'expected_job_rounds':1364,'completed_job_rounds':sum(ROUNDS for _ in summaries),
        'reused_job_records':reused,'completed_jobs':summaries,
        'raw_fedbn_minus_fedavg_by_fold_seed':pairs,
        'raw_fedbn_minus_fedavg_seed_means_by_validation_subject':means,
        'raw_minus_mag_dot_by_method_fold_seed':cross_rep_pairs,
        'raw_minus_mag_dot_seed_means_by_validation_subject':cross_means,
        'local_only_known_client_self_scores': [x for x in summaries if x['method']=='local_only'],
        'magnitude_centralized_vs_reused_federated': 'all are source-ideal scores; local-only known-client self scores are reported separately',
        'target_evaluations':0,'heldout_test_files_opened':False,'t08_open':True}


def _run_supervisor():
    configure('cuda')
    with common.queue_lock(ROOT/'results/.t11_device.lock'):
        pass
    matrix, jobs = _manifest_jobs()
    reused = _completed_reuse_inventory()
    duplicate = _duplicate_gate(jobs, reused)
    disk = shutil.disk_usage(ROOT)
    # Conservative estimate uses observed production checkpoints and reserves
    # twice their expected footprint for predictions, logs, and summaries.
    fed_latest = (ROOT/'results/o3_ssm_source_pilot_31r_ws_r1/fold_02/fedavg/latest.pt').stat().st_size
    local_latest = (ROOT/'results/o3_ssm_source_smoke_ws_r1/fold_02/local_only/clients/01/latest.pt').stat().st_size
    estimated = int(2 * (18 * fed_latest + 9 * 15 * local_latest + 17 * 2_000_000))
    if disk.free < estimated:
        raise RuntimeError(f'Insufficient free disk: {disk.free} < conservative required {estimated}')
    OUTPUT.mkdir(parents=True, exist_ok=False)
    status = {'state':'preflight','pid':os.getpid(),'expected_jobs':44,'completed_jobs':0,
        'completed_rounds':0,'completed_job_ids':[],'target_evaluations':0,'keep_t08_open':True,
        'started_at':time.time(),'estimated_required_disk_bytes':estimated,'free_disk_bytes':disk.free}
    atomic_json(OUTPUT/'status.json',status)
    stop_heartbeat=threading.Event()
    def beat():
        while not stop_heartbeat.wait(20):
            atomic_json(OUTPUT/'supervisor_heartbeat.json', {
                'pid':os.getpid(),'state':status.get('state'),
                'current_stage':status.get('current_stage'),
                'current_job':status.get('current_job'),'updated_at':time.time()})
    heartbeat_thread=threading.Thread(target=beat,name='o3-matrix-heartbeat',daemon=True)
    heartbeat_thread.start()
    try:
        source = _source_contract()
        atomic_json(OUTPUT/'matrix.json',matrix)
        atomic_json(OUTPUT/'job_inventory.json',{'new_jobs':jobs,'reused_jobs':reused,'duplicate_gate':duplicate})
        atomic_json(OUTPUT/'source_contract.json',source)
        stage_summaries=[]
        summaries=[]
        completed=[]
        for rep in ('mag_dot','raw'):
            status.update({'state':'stage_gate','current_stage':rep,'completed_jobs':len(completed),
                           'completed_rounds':len(completed)*ROUNDS})
            atomic_json(OUTPUT/'status.json',status)
            with common.queue_lock(ROOT/'results/.t11_device.lock'):
                gate=_stage_gate(rep,jobs,OUTPUT)
            status.update({'state':'stage_gate_passed','stage_gate_passed':rep})
            atomic_json(OUTPUT/'status.json',status)
            stage_summaries.append(gate)
            if rep=='mag_dot':
                _launch_record()
            for job in jobs:
                if job['representation']!=rep: continue
                status.update({'state':'running','current_job':_job_id(job),'current_stage':rep})
                atomic_json(OUTPUT/'status.json',status)
                out=_job_path(job)
                fold,cfg,initial=_job_record(job,out)
                atomic_json(out/'heartbeat.json',{'state':'started','pid':os.getpid(),'updated':time.time(),'job_id':_job_id(job)})
                with common.queue_lock(ROOT/'results/.t11_device.lock'):
                    if job['method']=='centralized':
                        metrics=run_centralized(fold,initial,out,cfg,heartbeat=out/'heartbeat.json',allow_existing_output=True)
                    elif job['method']=='local_only':
                        metrics=run_local_only(fold,initial,out,cfg,heartbeat=out/'heartbeat.json',allow_existing_output=True)
                    else:
                        metrics=run_federated(fold,initial,job['method'],out,cfg,heartbeat=out/'heartbeat.json',
                            aggregation_observer=_aggregation_observer(out,fold,job['method']),evaluate_known_self=False,
                            allow_existing_output=True)
                if metrics.get('target_evaluations')!=0:
                    raise RuntimeError(f'Target evaluation detected in {_job_id(job)}')
                audit=_final_audit(job,out)
                summaries.append(_job_summary(job,audit))
                completed.append(_job_id(job))
                status['completed_job_ids']=list(completed)
                status.update({'completed_jobs':len(completed),'completed_rounds':len(completed)*ROUNDS,
                    'last_completed_job':_job_id(job),'current_job':None})
                atomic_json(OUTPUT/'status.json',status)
            if rep=='mag_dot':
                # Stage B gate and jobs continue under this same supervisor.
                continue
        reused_summaries=[]
        for row in reused:
            if row['method']=='local_only': continue
            m=_read(Path(row['path'])/'metrics.json')
            hist=m.get('history',[])
            scores=[float(x['source_validation_ideal']['macro_f1']) for x in hist]
            if not scores:
                score=m.get('source_validation_ideal',{}).get('macro_f1')
                scores=[float(score)]
            reused_summaries.append({'job_id':_job_id(row),'representation':row['representation'],
                'fold':row['fold'],'seed':row['seed'],'method':row['method'],
                'best_macro_f1':max(scores),'best_round':scores.index(max(scores))+1,
                'final_macro_f1':scores[-1],'reused':True})
        summary=_matrix_summary(jobs,summaries,reused,reused_summaries)
        summary['reused_source_ideal_scores']=reused_summaries
        if len(summaries)!=44 or status['completed_rounds']!=1364:
            raise RuntimeError(f'Matrix completion inventory mismatch: {len(summaries)} jobs')
        atomic_json(OUTPUT/'matrix_summary.json',summary)
        status.update({'state':'complete','current_stage':None,'current_job':None,
            'completed_at':time.time(),'target_evaluations':0})
        atomic_json(OUTPUT/'status.json',status)
        stop_heartbeat.set();heartbeat_thread.join(timeout=2)
        atomic_json(OUTPUT/'supervisor_heartbeat.json', {'pid':os.getpid(),'state':'complete','updated_at':time.time()})
        _final_record(status,summary)
    except BaseException as exc:
        status.update({'state':'failed','error':repr(exc),'traceback':traceback.format_exc(),
                       'failed_at':time.time(),'target_evaluations':0})
        atomic_json(OUTPUT/'failure.json',status);atomic_json(OUTPUT/'status.json',status)
        stop_heartbeat.set();heartbeat_thread.join(timeout=2)
        atomic_json(OUTPUT/'supervisor_heartbeat.json', {'pid':os.getpid(),'state':'failed','updated_at':time.time()})
        _final_record(status)
        raise


def main():
    try:
        _run_supervisor()
    except BaseException as exc:
        # Pre-output gates also get a durable handoff record.
        if not OUTPUT.exists():
            entry=f'''\n\n## Objective 3 controls/raw matrix - PRELAUNCH FAILURE - 2026-12-17\n\nThe authorized supervisor stopped before creating its output root. Error: `{type(exc).__name__}: {exc}`. No matrix training was started. Existing results were preserved. Target evaluation remains pending and T08 remains OPEN.\n'''
            with HANDOFF_PATH.open('ab') as f: f.write(entry.encode('cp1252'))
            if 'Objective 3 controls/raw matrix - PRELAUNCH FAILURE - 2026-12-17' not in HANDOFF_PATH.read_bytes().decode('cp1252'):
                raise RuntimeError('Prelaunch failure note did not read back') from exc
        raise


if __name__=='__main__':
    main()
