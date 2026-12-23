"""Nine-job source-only centralized SSM study with raw-vector RMS scaling."""
import argparse
import copy
import hashlib
import json
import math
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from experiments.o3_source_smoke import common
from experiments.o3_source_smoke.data import load_fold
from experiments.t11_core_confirmation.common import atomic_json, atomic_torch, queue_lock
from workstation_experiments import metric_values

ROOT = common.ROOT
FOLDS = (2, 5, 15)
SEEDS = (13, 29, 47)
VAL = {2: 3, 5: 8, 15: 16}
ROUNDS = 31
BATCH = 64
PROBE = ROOT / 'docs/reviews/next_stage_source_review/current_ssm_source.json'
REUSED_SMOKE = ROOT / 'results/tri_har_rms_source_ws_r2/smoke'
RAW_CONTROL = ROOT / 'results/o3_controls_raw_31r_ws_r1/jobs'


def _deadline_check(reserve=90):
    deadline = float(os.environ.get('MTP_QUEUE_DEADLINE_UTC', 'inf'))
    if deadline - time.time() < reserve:
        raise TimeoutError('20-hour queue deadline safety reserve reached; latest checkpoint preserved')


def fit_scales(raw, availability):
    """One uncentered RMS scale per location and accelerometer/gyroscope group."""
    raw = raw.to(torch.float64)
    scales = torch.empty((9, 6), dtype=torch.float64)
    counts = torch.empty((9, 2), dtype=torch.int64)
    for location in range(9):
        present = availability[:, location].bool()
        instants = int(present.sum()) * raw.shape[1]
        if instants <= 0:
            raise ValueError(f'No available training instants for location {location}')
        counts[location].fill_(instants)
        # Keep the reduction layout identical to the previously audited RMS smoke.
        location_values = raw[present, :, location, :]
        for modality, start in enumerate((0, 3)):
            square_sum = location_values[:, :, start:start + 3].square().sum()
            scale = torch.sqrt(square_sum / (3 * instants))
            if not torch.isfinite(scale) or scale <= 0:
                raise ValueError(f'Invalid RMS at location {location}, modality {modality}')
            scales[location, start:start + 3] = scale
    return scales, counts


def _scale_part(part, scales):
    out = dict(part)
    out['x'] = (part['x_raw'].to(torch.float64) /
                scales.view(1, 1, 9, 6)).to(torch.float32)
    out['x'] *= part['a'][:, None, :, None]
    return out


def build_fold(fold):
    source = load_fold(fold, 'raw')
    subjects = tuple(source['client_subjects'])
    raw = torch.cat([source['clients'][s]['train']['x_raw'] for s in subjects])
    available = torch.cat([source['clients'][s]['train']['a'] for s in subjects])
    scales, counts = fit_scales(raw, available)
    clients = {s: {'train': _scale_part(source['clients'][s]['train'], scales),
                   'known_self': (None if source['clients'][s]['known_self'] is None else
                                  _scale_part(source['clients'][s]['known_self'], scales))}
                for s in subjects}
    val = _scale_part(source['validation_ideal'], scales)
    expected = json.loads(PROBE.read_text(encoding='utf-8'))['folds'][str(fold)]['raw_vector_rms']
    observed = scales[:, [0, 3]].numpy()
    error = float(np.max(np.abs(observed - np.asarray(expected))))
    if error > 1e-10:
        raise RuntimeError(f'Fold {fold} RMS differs from pinned probe by {error}')
    ids = {str(s): _window_ids(clients[s]['train']) for s in subjects}
    manifest = {
        'fold': fold, 'validation_subject': VAL[fold], 'client_subjects': list(subjects),
        'training_windows': len(raw), 'validation_windows': len(val['y']),
        'training_window_ids_sha256_by_client': ids,
        'validation_window_ids_sha256': _window_ids(val),
        'source_access': source['access_log'], 'scales': scales.tolist(),
        'scale_counts_available_instants': counts.tolist(),
        'scale_formula': 'sqrt(sum(x^2 over available ideal training instants and 3 axes)/(3 * available instants)); no centering',
        'known_probe_max_abs_error': error, 'target_evaluations': 0,
        'heldout_test_npz_opened': False,
    }
    return dict(test_subject=fold, validation_subject=VAL[fold], client_subjects=subjects,
                clients=clients, validation_ideal=val, mean=torch.zeros_like(scales),
                std=scales, scales=scales, manifest=manifest)


def _window_ids(part):
    h = hashlib.sha256()
    for value in (part['subjects'], part['recordings'], part['window_starts'], part['y'].numpy()):
        if isinstance(value, np.ndarray):
            h.update(value.astype(value.dtype.newbyteorder('<'), copy=False).tobytes())
        else:
            h.update(np.ascontiguousarray(value).tobytes())
    return h.hexdigest()


def _train_data(fold):
    parts = [fold['clients'][s]['train'] for s in fold['client_subjects']]
    return {
        'x': torch.cat([p['x'] for p in parts]), 'a': torch.cat([p['a'] for p in parts]),
        'y': torch.cat([p['y'] for p in parts]),
        'recordings': np.concatenate([p['recordings'] for p in parts]),
        'subjects': np.concatenate([p['subjects'] for p in parts]),
        'window_starts': np.concatenate([p['window_starts'] for p in parts]),
        'scenarios': np.concatenate([p['scenarios'] for p in parts]),
    }


def _config(fold, seed, epochs=ROUNDS, stage='full'):
    return {'experiment': 'source_only_ssm_raw_vector_rms_r1', 'stage': stage,
            'model': {'arm': 'none_clean', 'temporal': 'ssm', 'representation': 'raw'},
            'normalization': 'per-location per-IMU uncentered scalar RMS from ideal training data',
            'fold': fold, 'validation_subject': VAL[fold], 'seed': seed,
            'epochs': epochs, 'rounds': epochs, 'batch_size': BATCH, 'precision': 'fp32',
            'loss': 'clean_cross_entropy', 'optimizer': 'Adam',
            'scheduler': {'name': 'OneCycleLR', 'steps_per_epoch': 1, 'epochs': epochs,
                          'pct_start': .3, 'div_factor': 1000., 'final_div_factor': 100.},
            'selection': 'earliest best ideal source-validation fixed-33 macro-F1',
            'target_evaluations': 0, 'heldout_test_data_loaded': False}


def _save_predictions(path, part, logits, labels):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, logits=logits, labels=labels, predictions=logits.argmax(-1),
                        subjects=part['subjects'], recordings=part['recordings'],
                        window_starts=part['window_starts'], scenarios=part['scenarios'])


def _evaluate_saved(model, part, path):
    metrics, logits = common.evaluate_part(model, part, 'cuda')
    labels = part['y'].numpy()
    _save_predictions(path, part, logits, labels)
    return metrics, logits


def _audit_job(job_dir, fold):
    best = torch.load(job_dir / 'best.pt', map_location='cpu', weights_only=False)
    latest = torch.load(job_dir / 'latest.pt', map_location='cpu', weights_only=False)
    if int(latest['round']) != ROUNDS or len(latest['history']) != ROUNDS:
        raise RuntimeError(f'Incomplete latest checkpoint: {job_dir}')
    train = _train_data(fold)
    ids = np.load(job_dir / 'source_training_window_ids.npz', allow_pickle=False)
    for name, expected in (('subjects', train['subjects']), ('recordings', train['recordings']),
                           ('window_starts', train['window_starts']), ('labels', train['y'].numpy())):
        if not np.array_equal(ids[name], expected): raise RuntimeError(f'Training IDs differ at {name}: {job_dir}')
    if not (job_dir / 'rounds.jsonl').is_file() or len((job_dir / 'rounds.jsonl').read_text(encoding='utf-8').splitlines()) != ROUNDS:
        raise RuntimeError(f'Incomplete epoch log: {job_dir}')
    if not {'optimizer', 'scheduler', 'order_generator', 'rng', 'history', 'scales'} <= latest.keys():
        raise RuntimeError(f'Recovery metadata missing from {job_dir}/latest.pt')
    model = common.make_model(best['model'], 'cuda', 'raw').eval()
    pred_path = job_dir / 'predictions' / 'source_validation_ideal.npz'
    metrics, logits = common.evaluate_part(model, fold['validation_ideal'], 'cuda')
    saved = np.load(pred_path, allow_pickle=False)
    if not np.array_equal(saved['logits'], logits) or not np.array_equal(saved['labels'], fold['validation_ideal']['y'].numpy()):
        raise RuntimeError(f'Source-validation replay mismatch: {job_dir}')
    if not np.array_equal(saved['subjects'], fold['validation_ideal']['subjects']) or not np.array_equal(saved['recordings'], fold['validation_ideal']['recordings']) or not np.array_equal(saved['window_starts'], fold['validation_ideal']['window_starts']):
        raise RuntimeError(f'Source-validation window IDs differ: {job_dir}')
    if metrics['macro_f1'] != best['source_validation_macro_f1']:
        raise RuntimeError(f'Source-validation metric replay mismatch: {job_dir}')
    scores = [float(row['source_validation_ideal']['macro_f1']) for row in latest['history']]
    if best['round'] != scores.index(max(scores)) + 1:
        raise RuntimeError(f'Best checkpoint is not earliest source-validation maximum: {job_dir}')
    del model
    return {'passed': True, 'audit_passed': True, 'target_evaluations': 0,
            'rounds': ROUNDS, 'best_round': best['round'], 'macro_f1': metrics['macro_f1'],
            'checkpoint_pairs': 1, 'source_validation_replay': True}


def _audit_job_smoke(job_dir, fold):
    best = torch.load(job_dir / 'best.pt', map_location='cpu', weights_only=False)
    latest = torch.load(job_dir / 'latest.pt', map_location='cpu', weights_only=False)
    if int(latest['round']) != 4 or len(latest['history']) != 4:
        raise RuntimeError(f'Incomplete four-epoch smoke: {job_dir}')
    train = _train_data(fold)
    ids = np.load(job_dir / 'source_training_window_ids.npz', allow_pickle=False)
    for name, expected in (('subjects', train['subjects']), ('recordings', train['recordings']),
                           ('window_starts', train['window_starts']), ('labels', train['y'].numpy())):
        if not np.array_equal(ids[name], expected): raise RuntimeError(f'Smoke training IDs differ at {name}')
    scales = torch.load(job_dir / 'normalization.pt', map_location='cpu', weights_only=False)['scales']
    if not torch.equal(scales, fold['scales']): raise RuntimeError('Fold-15 smoke RMS scales differ')
    model = common.make_model(best['model'], 'cuda', 'raw').eval()
    metrics, logits = common.evaluate_part(model, fold['validation_ideal'], 'cuda')
    saved = np.load(job_dir / 'predictions' / 'source_validation_ideal.npz', allow_pickle=False)
    part = fold['validation_ideal']
    checks = (np.array_equal(saved['logits'], logits),
              np.array_equal(saved['labels'], part['y'].numpy()),
              np.array_equal(saved['subjects'], part['subjects']),
              np.array_equal(saved['recordings'], part['recordings']),
              np.array_equal(saved['window_starts'], part['window_starts']),
              metrics['macro_f1'] == best['source_validation_macro_f1'])
    if not all(checks): raise RuntimeError(f'Smoke replay failed for {job_dir}: {checks}')
    del model
    return {'passed': True, 'audit_passed': True, 'target_evaluations': 0,
            'epochs_or_rounds': 4, 'source_validation_replay': True}


def _run_job(job, fold, root):
    job_started = time.time()
    job_dir = root / f'fold_{job["fold"]:02d}_seed_{job["seed"]}'
    job_dir.mkdir(parents=True, exist_ok=False)
    cfg = _config(job['fold'], job['seed'])
    init = common.initial_state(job['seed'], 'raw')
    common.seed_all(job['seed'])
    model = common.make_model(init, 'cuda', 'raw')
    optimizer = common.optimizer_for(model)
    scheduler = common.scheduler_for(optimizer, ROUNDS)
    generator = common.order_generator(job['seed'])
    train = _train_data(fold)
    history, best_score, best_round = [], -1., 0
    atomic_json(job_dir / 'config.json', cfg)
    atomic_json(job_dir / 'source_manifest.json', dict(fold['manifest'], seed=job['seed'],
        initial_state_sha256=common.state_digest(init)))
    np.savez_compressed(job_dir / 'source_training_window_ids.npz',
        subjects=train['subjects'], recordings=train['recordings'],
        window_starts=train['window_starts'], labels=train['y'].numpy())
    atomic_torch(job_dir / 'normalization.pt', {'scales': fold['scales'],
        'formula': fold['manifest']['scale_formula'], 'target_evaluations': 0})
    for epoch in range(1, ROUNDS + 1):
        _deadline_check()
        lr = float(optimizer.param_groups[0]['lr'])
        train_stats = common.train_pass(model, optimizer, train, generator, 'cuda')
        validation, logits = common.evaluate_part(model, fold['validation_ideal'], 'cuda')
        row = {'epoch': epoch, 'train': train_stats, 'source_validation_ideal': validation, 'lr_used': lr}
        history.append(row)
        if validation['macro_f1'] > best_score:
            best_score, best_round = validation['macro_f1'], epoch
            atomic_torch(job_dir / 'best.pt', {'model': common.clone_state(model.state_dict()),
                'round': epoch, 'source_validation_macro_f1': best_score, 'config': cfg,
                'scales': fold['scales'], 'initial_state_sha256': common.state_digest(init)})
            _save_predictions(job_dir / 'predictions' / 'source_validation_ideal.npz',
                              fold['validation_ideal'], logits, fold['validation_ideal']['y'].numpy())
        scheduler.step()
        state = {'round': epoch, 'model': common.clone_state(model.state_dict()),
                 'optimizer': copy.deepcopy(optimizer.state_dict()), 'scheduler': copy.deepcopy(scheduler.state_dict()),
                 'order_generator': generator.get_state().clone(), 'rng': common.rng_state(),
                 'history': copy.deepcopy(history), 'scales': fold['scales'], 'config': cfg,
                 'initial_state_sha256': common.state_digest(init)}
        atomic_torch(job_dir / 'latest.pt', state)
        common.save_jsonl(job_dir / 'rounds.jsonl', row)
        atomic_json(job_dir / 'heartbeat.json', {'epoch': epoch, 'updated': time.time(), 'pid': os.getpid()})
        print(f"raw-rms fold{job['fold']} seed{job['seed']} epoch{epoch}/31 f1={validation['macro_f1']:.5f}", flush=True)
    audit = _audit_job(job_dir, fold)
    atomic_json(job_dir / 'independent_audit.json', audit)
    metrics = {'fold': job['fold'], 'seed': job['seed'], 'best_round': best_round,
               'best_macro_f1': best_score, 'final_macro_f1': history[-1]['source_validation_ideal']['macro_f1'],
               'epochs': ROUNDS, 'wall_seconds': time.time() - job_started,
               'target_evaluations': 0, 'audit_passed': True}
    atomic_json(job_dir / 'job_summary.json', metrics)
    del model, optimizer, scheduler
    torch.cuda.empty_cache()
    return metrics


def _baseline_metrics(fold, seed):
    path = RAW_CONTROL / f"raw__centralized__fold_{fold['test_subject']:02d}__seed_{seed}"
    if not (path / 'metrics.json').is_file() or not (path / 'independent_audit.json').is_file():
        raise FileNotFoundError(f'Matched raw centralized reference missing: {path}')
    audit = json.loads((path / 'independent_audit.json').read_text(encoding='utf-8'))
    metrics = json.loads((path / 'metrics.json').read_text(encoding='utf-8'))
    if audit.get('passed') is not True or audit.get('target_evaluations') != 0 or metrics.get('target_evaluations') != 0:
        raise RuntimeError(f'Matched raw centralized reference failed audit: {path}')
    return {'path': str(path.relative_to(ROOT)), 'audit_passed': True,
        'best_macro_f1': metrics['source_validation_ideal']['macro_f1'],
        'final_macro_f1': metrics['history'][-1]['source_validation_ideal']['macro_f1']}


def _audit_reused_smoke(fold, fold_data, path):
    cfg = json.loads((path / 'config.json').read_text(encoding='utf-8'))
    if (cfg.get('model') != 'ssm_none_clean' or cfg.get('representation') != 'raw_vector_rms'
            or cfg.get('fold') != fold or cfg.get('seed') != 13 or cfg.get('batch_size') != BATCH
            or cfg.get('precision') != 'float32' or cfg.get('epochs') != 4):
        raise RuntimeError(f'Incompatible reused RMS SSM smoke: {path}')
    scales = torch.load(path / 'normalization.pt', map_location='cpu', weights_only=False)['scales']
    if not torch.equal(scales, fold_data['scales']):
        raise RuntimeError(f'Reused smoke RMS normalization differs: {path}')
    latest = torch.load(path / 'latest.pt', map_location='cpu', weights_only=False)
    best = torch.load(path / 'best.pt', map_location='cpu', weights_only=False)
    if int(latest['epoch']) != 4 or len(latest['history']) != 4:
        raise RuntimeError(f'Reused smoke did not finish four epochs: {path}')
    init = common.initial_state(13, 'raw')
    init_receipt = json.loads((path / 'initial_state.json').read_text(encoding='utf-8'))
    if init_receipt.get('sha256') != common.state_digest(init):
        raise RuntimeError(f'Reused smoke initialization digest differs: {path}')
    manifest = json.loads((path / 'source_manifest.json').read_text(encoding='utf-8'))
    if (manifest.get('test_subject') != fold or manifest.get('training_windows') != fold_data['manifest']['training_windows']
            or manifest.get('validation_windows') != fold_data['manifest']['validation_windows']
            or [x['recording'] for x in manifest.get('source_recording_window_access', [])] !=
               [x['recording'] for x in fold_data['manifest']['source_access']]):
        raise RuntimeError(f'Reused smoke source-window manifest differs: {path}')
    expected_orders = []
    generator = torch.Generator(device='cpu').manual_seed(10013)
    for _ in range(4):
        order = torch.randperm(fold_data['manifest']['training_windows'], generator=generator)
        expected_orders.append(hashlib.sha256(order.numpy().tobytes()).hexdigest())
    actual_orders = [row['order_sha256'] for row in latest['history']]
    if actual_orders != expected_orders:
        raise RuntimeError(f'Reused smoke sample-order hashes differ: {path}')
    if (latest['optimizer']['param_groups'][0]['lr'] is None or
            latest['scheduler']['total_steps'] != 4 or
            cfg.get('optimizer') != 'Adam' or cfg.get('lr') != 1e-4 or
            cfg.get('betas') != [.9, .999] or cfg.get('loss') != 'clean_cross_entropy'):
        raise RuntimeError(f'Reused smoke optimizer/schedule differs: {path}')
    model = common.make_model(best['model'], 'cuda', 'raw').eval()
    metrics, logits = common.evaluate_part(model, fold_data['validation_ideal'], 'cuda')
    saved = np.load(path / 'predictions_source_ideal.npz', allow_pickle=False)
    if (not np.array_equal(logits, saved['logits']) or
            not np.array_equal(saved['labels'], fold_data['validation_ideal']['y'].numpy()) or
            not np.array_equal(saved['subjects'], fold_data['validation_ideal']['subjects']) or
            not np.array_equal(saved['recordings'], fold_data['validation_ideal']['recordings']) or
            not np.array_equal(saved['window_starts'], fold_data['validation_ideal']['window_starts']) or
            metrics['macro_f1'] != best['macro_f1']):
        raise RuntimeError(f'Reused smoke prediction replay failed: {path}')
    del model
    return {'fold': fold, 'seed': 13, 'reused': True, 'epochs_or_rounds': 4,
            'audit_passed': True, 'audit_path': str(path.relative_to(ROOT)), 'target_evaluations': 0}


def _recovery_gate(fold):
    seed = 13
    train = _train_data(fold)
    part = {k: (v[:64] if torch.is_tensor(v) else v[:64]) for k, v in train.items()}
    initial = common.initial_state(seed, 'raw')
    def make():
        model = common.make_model(initial, 'cuda', 'raw')
        return model, common.optimizer_for(model), common.scheduler_for(common.optimizer_for(model), ROUNDS)
    # Build scheduler with the actual optimizer, preserving parameter ownership.
    common.seed_all(seed)
    model = common.make_model(initial, 'cuda', 'raw')
    optimizer = common.optimizer_for(model); scheduler = common.scheduler_for(optimizer, ROUNDS)
    generator = common.order_generator(seed)
    common.train_pass(model, optimizer, part, generator, 'cuda'); scheduler.step()
    checkpoint = {'model': common.clone_state(model.state_dict()), 'optimizer': copy.deepcopy(optimizer.state_dict()),
        'scheduler': copy.deepcopy(scheduler.state_dict()), 'generator': generator.get_state().clone(),
        'rng': common.rng_state()}
    common.train_pass(model, optimizer, part, generator, 'cuda'); scheduler.step()
    expected = {'model': common.clone_state(model.state_dict()), 'optimizer': copy.deepcopy(optimizer.state_dict()),
        'scheduler': copy.deepcopy(scheduler.state_dict()), 'generator': generator.get_state().clone(),
        'rng': common.rng_state()}
    del model, optimizer, scheduler
    common.seed_all(seed + 911)
    resumed = common.make_model(initial, 'cuda', 'raw'); opt2 = common.optimizer_for(resumed)
    sch2 = common.scheduler_for(opt2, ROUNDS)
    resumed.load_state_dict(checkpoint['model']); opt2.load_state_dict(checkpoint['optimizer'])
    sch2.load_state_dict(checkpoint['scheduler']); gen2 = common.order_generator(seed)
    gen2.set_state(checkpoint['generator']); common.restore_rng(checkpoint['rng'])
    common.train_pass(resumed, opt2, part, gen2, 'cuda'); sch2.step()
    actual = {'model': common.clone_state(resumed.state_dict()), 'optimizer': opt2.state_dict(),
        'scheduler': sch2.state_dict(), 'generator': gen2.get_state().clone(), 'rng': common.rng_state()}
    comparisons = {k: common_state_equal(expected[k], actual[k]) for k in expected}
    if not all(comparisons.values()): raise RuntimeError(f'RMS exact recovery failed: {comparisons}')
    return {'passed': True, 'comparisons': comparisons, 'target_evaluations': 0}


def common_state_equal(a, b):
    if torch.is_tensor(a) and torch.is_tensor(b):
        return a.shape == b.shape and a.dtype == b.dtype and torch.equal(a.cpu(), b.cpu())
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(common_state_equal(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
        return type(a) is type(b) and len(a) == len(b) and all(common_state_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, np.ndarray) and isinstance(b, np.ndarray): return np.array_equal(a, b)
    try: return bool(a == b)
    except Exception: return False


def run(output):
    output = Path(output).resolve(); output.mkdir(parents=True, exist_ok=False)
    common.configure('cuda')
    stage_status = {'state': 'preflight', 'pid': os.getpid(), 'target_evaluations': 0,
                    'expected_jobs': 9, 'completed_jobs': 0}
    atomic_json(output / 'status.json', stage_status)
    jobs = [{'fold': f, 'validation_subject': VAL[f], 'seed': s} for f in FOLDS for s in SEEDS]
    try:
        with queue_lock(ROOT / 'results/.t11_device.lock'):
            free_before = shutil.disk_usage(output).free
            if free_before < 2 * 1024**3: raise RuntimeError(f'Less than 2 GiB free before RMS stage: {free_before}')
            folds = {f: build_fold(f) for f in FOLDS}
            atomic_json(output / 'fold_preflight.json', {'passed': True,
                'folds': {str(f): x['manifest'] for f, x in folds.items()}, 'target_evaluations': 0})
            recovery = _recovery_gate(folds[2])
            atomic_json(output / 'recovery.json', recovery)
            smoke = []
            for f in (2, 5):
                smoke.append(_audit_reused_smoke(f, folds[f], REUSED_SMOKE / f'ssm_none_clean__fold_{f:02d}__seed_13'))
            # Finish the missing fold-15 smoke with the same four-epoch protocol.
            smoke_job = {'fold': 15, 'seed': 13}
            smoke_cfg = _config(15, 13, 4, 'smoke')
            smoke_dir = output / 'smoke' / 'fold_15_seed_13'; smoke_dir.mkdir(parents=True)
            _run_smoke(smoke_job, folds[15], smoke_dir, smoke_cfg)
            smoke.append({'fold': 15, 'seed': 13, 'reused': False, 'epochs_or_rounds': 4,
                          'audit_passed': True, 'target_evaluations': 0})
            atomic_json(output / 'smoke_audit.json', {'passed': True, 'jobs': smoke,
                'target_evaluations': 0})
            stage_status.update(state='running', gates_passed=True); atomic_json(output / 'status.json', stage_status)
            rows = []
            for i, job in enumerate(jobs, 1):
                _deadline_check(120)
                stage_status.update(current_job=f"fold_{job['fold']:02d}_seed_{job['seed']}", completed_jobs=i-1)
                atomic_json(output / 'status.json', stage_status)
                rows.append(_run_job(job, folds[job['fold']], output / 'jobs'))
                stage_status.update(completed_jobs=i, current_job=None)
                atomic_json(output / 'status.json', stage_status)
            expected = {(f, s) for f in FOLDS for s in SEEDS}
            actual = {(r['fold'], r['seed']) for r in rows}
            if actual != expected or any(not r['audit_passed'] for r in rows):
                raise RuntimeError('Nine-job RMS SSM audit census failed')
            paired = []
            for row in rows:
                baseline = _baseline_metrics(folds[row['fold']], row['seed'])
                paired.append({'fold': row['fold'], 'validation_subject': VAL[row['fold']],
                    'seed': row['seed'], 'rms_best': row['best_macro_f1'],
                    'raw_axis_best': baseline['best_macro_f1'],
                    'best_delta': row['best_macro_f1'] - baseline['best_macro_f1'],
                    'rms_final': row['final_macro_f1'], 'raw_axis_final': baseline['final_macro_f1'],
                    'final_delta': row['final_macro_f1'] - baseline['final_macro_f1'],
                    'raw_reference': baseline['path'], 'audit_passed': True})
            atomic_json(output / 'paired_summary.json', {'paired_rows': paired,
                'target_evaluations': 0, 'scope': 'source-ideal validation only'})
            audit = {'passed': True, 'target_evaluations': 0,
                     'jobs': [{'fold': r['fold'], 'seed': r['seed'], 'audit_passed': True,
                               'epochs_or_rounds': ROUNDS, 'best_macro_f1': r['best_macro_f1'],
                               'final_macro_f1': r['final_macro_f1']} for r in rows],
                     'smoke': smoke, 'recovery': recovery, 'paired_summary': 'paired_summary.json'}
            audit['disk_space'] = {'free_bytes_before': free_before,
                                   'free_bytes_after': shutil.disk_usage(output).free}
            atomic_json(output / 'stage_audit.json', audit)
            stage_status.update(state='complete', completed_jobs=9, completed_at=time.time())
            atomic_json(output / 'status.json', stage_status)
    except BaseException as exc:
        stage_status.update(state='stopped', error=repr(exc), failed_at=time.time())
        atomic_json(output / 'status.json', stage_status)
        raise


def _run_smoke(job, fold, job_dir, cfg):
    init = common.initial_state(job['seed'], 'raw'); common.seed_all(job['seed'])
    model = common.make_model(init, 'cuda', 'raw')
    optimizer = common.optimizer_for(model); scheduler = common.scheduler_for(optimizer, 4)
    generator = common.order_generator(job['seed']); train = _train_data(fold)
    history = []; best = -1.
    atomic_json(job_dir / 'config.json', cfg)
    train = _train_data(fold)
    atomic_json(job_dir / 'source_manifest.json', dict(fold['manifest'], seed=job['seed'],
        initial_state_sha256=common.state_digest(init)))
    atomic_torch(job_dir / 'normalization.pt', {'scales': fold['scales'],
        'formula': fold['manifest']['scale_formula'], 'target_evaluations': 0})
    np.savez_compressed(job_dir / 'source_training_window_ids.npz', subjects=train['subjects'],
        recordings=train['recordings'], window_starts=train['window_starts'], labels=train['y'].numpy())
    for epoch in range(1, 5):
        train_stats = common.train_pass(model, optimizer, train, generator, 'cuda')
        val, logits = common.evaluate_part(model, fold['validation_ideal'], 'cuda')
        history.append({'epoch': epoch, 'train': train_stats, 'source_validation_ideal': val})
        if val['macro_f1'] > best:
            best = val['macro_f1']; atomic_torch(job_dir / 'best.pt', {'model': common.clone_state(model.state_dict()), 'round': epoch, 'source_validation_macro_f1': best})
            _save_predictions(job_dir / 'predictions' / 'source_validation_ideal.npz', fold['validation_ideal'], logits, fold['validation_ideal']['y'].numpy())
        scheduler.step()
        atomic_torch(job_dir / 'latest.pt', {'round': epoch, 'model': common.clone_state(model.state_dict()), 'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(), 'order_generator': generator.get_state(), 'rng': common.rng_state(), 'history': copy.deepcopy(history)})
        common.save_jsonl(job_dir / 'rounds.jsonl', history[-1])
    result = _audit_job_smoke(job_dir, fold)
    atomic_json(job_dir / 'independent_audit.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True, type=Path)
    run(parser.parse_args().output)
