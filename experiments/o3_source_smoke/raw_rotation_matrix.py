"""Sequential 27-job source-only raw-axis rotation augmentation matrix.

Default invocation is read-only plan output. Full training requires both the
explicit --launch switch and a confirmation string.
"""
import argparse
import hashlib
import json
import os
import platform
import statistics
import shutil
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from . import common, training
from .common import ROOT, configure, initial_state, make_model, seed_all, state_digest
from .controls_raw_matrix import (
    _aggregation_observer, _config as base_config, _exact_recovery,
    _final_audit, _replay_job,
)
from .data import load_fold, file_sha256
from .raw_rotation_augmentation import AUGMENTATION_SPEC, augmented_train_pass


MATRIX_PATH = ROOT / 'docs/agent_exchange/o3_raw_rotation_aug_matrix.json'
OUTPUT = ROOT / 'results/o3_raw_rotation_aug_31r_ws_r2'
READINESS = ROOT / 'results/o3_raw_rotation_aug_readiness_r1'
LUNA = ROOT / 'docs/agent_exchange/Luna_to_Astra.md'
FOLDS = (2, 5, 15)
SEEDS = (13, 29, 47)
METHODS = ('centralized', 'fedavg', 'fedbn')
VALIDATION = {2: 3, 5: 8, 15: 16}
ROUNDS = 31
SMOKE_ROUNDS = 2
CONFIRM = 'RAW_ROTATION_AUG_REVIEWED_BY_USER'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def atomic_json(path, value):
    common.atomic_json(path, value)


def sha256(path):
    return file_sha256(path)


def job_id(job):
    return f"raw_rotation_aug__{job['method']}__fold_{int(job['fold']):02d}__seed_{int(job['seed'])}"


def matrix_jobs():
    matrix = read(MATRIX_PATH)
    jobs = matrix.get('jobs', [])
    expected = {(m, f, s) for m in METHODS for f in FOLDS for s in SEEDS}
    actual = {(x.get('method'), int(x.get('fold', -1)), int(x.get('seed', -1))) for x in jobs}
    if matrix.get('job_count') != 27 or len(jobs) != 27 or actual != expected:
        raise RuntimeError('Rotation matrix must contain exactly 27 method/fold/seed jobs')
    if any(x.get('representation') != 'raw' or
           int(x.get('validation_subject', -1)) != VALIDATION[int(x['fold'])] for x in jobs):
        raise RuntimeError('Rotation matrix has invalid raw representation or validation routing')
    return matrix, [dict(x, fold=int(x['fold']), seed=int(x['seed']),
                         validation_subject=int(x['validation_subject'])) for x in jobs]


def config_for(job, stage='full'):
    cfg = base_config(job, stage)
    cfg.update({'experiment': 'o3_raw_rotation_aug_matrix_r1',
        'augmentation': dict(AUGMENTATION_SPEC), 'target_evaluations': 0,
        'heldout_test_data_loaded': False})
    return cfg


def _rotation_context(fold):
    """Bind augmentation into the existing, otherwise unchanged O3 trainers."""
    mean, std = fold['mean'].detach().cpu(), fold['std'].detach().cpu()
    original_training = training.train_pass
    from . import controls_raw_matrix as controls
    original_controls = controls.train_pass

    def train_pass(model, optimizer, part, generator, device='cuda'):
        return augmented_train_pass(model, optimizer, part, generator, mean, std, device)

    class Context:
        def __enter__(self):
            training.train_pass = train_pass
            controls.train_pass = train_pass
            return train_pass

        def __exit__(self, exc_type, exc, tb):
            training.train_pass = original_training
            controls.train_pass = original_controls
            return False
    return Context()


def _source_preflight():
    rows = []
    for fold_id in FOLDS:
        fold = load_fold(fold_id, 'raw')
        if (fold['test_subject'] != fold_id or fold['validation_subject'] != VALIDATION[fold_id] or
                len(fold['client_subjects']) != 15 or
                any(x['scenario'] not in ('ideal', 'self') for x in fold['access_log']) or
                any(x['subject'] == fold_id for x in fold['access_log'])):
            raise RuntimeError(f'Source fold/isolation gate failed: {fold_id}')
        parts = [fold['clients'][s]['train'] for s in fold['client_subjects']]
        raw = torch.cat([x['x_raw'] for x in parts], dim=0)
        encoded = torch.cat([x['x_features'] for x in parts], dim=0)
        if raw.shape[-1] != 6 or not torch.equal(raw, encoded):
            raise RuntimeError(f'Raw representation does not equal original six axes: fold {fold_id}')
        probe = make_model(initial_state(13, 'raw'), 'cpu', 'raw')
        widths = [probe.encoder.gin_agg.nn[0].in_features,
                  probe.encoder.gin_att.nn[0].in_features,
                  probe.sender_encoder[0].in_features]
        if widths != [6, 6, 6]:
            raise RuntimeError(f'Raw SSM projection width differs: {widths}')
        rows.append({'fold': fold_id, 'validation_subject': VALIDATION[fold_id],
            'source_clients': 15, 'source_train_windows': int(fold['counts']['train_windows']),
            'source_validation_windows': int(fold['counts']['validation_ideal_windows']),
            'raw_six_axis_identity': True, 'projection_widths': widths,
            'target_evaluations': 0, 'heldout_test_npz_opened': False})
    return {'passed': True, 'folds': rows, 'target_evaluations': 0,
            'heldout_test_npz_opened': False}


def _run_source_gates(root):
    stage_root = root / 'stage_gate'
    stage_root.mkdir(parents=True, exist_ok=False)
    fold = load_fold(2, 'raw')
    rows = []
    for method in METHODS:
        job = {'representation': 'raw', 'method': method, 'fold': 2,
               'validation_subject': VALIDATION[2], 'seed': 13}
        cfg = config_for(job, 'full')
        init = initial_state(13, 'raw')
        method_root = stage_root / method
        method_root.mkdir(parents=True)
        with _rotation_context(fold):
            recovery = _exact_recovery(fold, init, cfg, method_root / 'recovery', device='cuda')
            out = method_root / 'smoke'
            heartbeat = out / 'heartbeat.json'
            if method == 'centralized':
                metrics = training.run_centralized(fold, init, out, cfg, heartbeat=heartbeat,
                    round_limit=SMOKE_ROUNDS)
            else:
                metrics = training.run_federated(fold, init, method, out, cfg, heartbeat=heartbeat,
                    aggregation_observer=_aggregation_observer(out, fold, method),
                    evaluate_known_self=False, round_limit=SMOKE_ROUNDS)
        if metrics.get('target_evaluations') != 0 or metrics.get('rounds_executed') != SMOKE_ROUNDS:
            raise RuntimeError(f'Rotation source smoke failed: {method}')
        replay = _replay_job(job, out, stage=True, fold=fold)
        rows.append({'method': method, 'recovery': recovery, 'smoke_rounds': SMOKE_ROUNDS,
                     'selected_prediction_replay': replay, 'target_evaluations': 0})
    receipt = {'passed': True, 'fold': 2, 'seed': 13, 'methods': rows,
        'rotation': AUGMENTATION_SPEC, 'target_evaluations': 0,
        'heldout_test_npz_opened': False}
    atomic_json(stage_root / 'receipt.json', receipt)
    return receipt


def _prepare_job(job, out):
    out.mkdir(parents=True, exist_ok=False)
    fold = load_fold(job['fold'], 'raw')
    cfg = config_for(job)
    init = initial_state(job['seed'], 'raw')
    access = fold['access_log']
    atomic_json(out / 'job.json', job)
    atomic_json(out / 'config.json', cfg)
    atomic_json(out / 'source_manifest.json', {
        'fold': job['fold'], 'validation_subject': job['validation_subject'],
        'representation': 'raw', 'method': job['method'], 'seed': job['seed'],
        'training_clients': list(fold['client_subjects']), 'counts': fold['counts'],
        'normalization': fold['normalization'], 'mean': fold['mean'].tolist(),
        'std': fold['std'].tolist(), 'source_recording_window_access': access,
        'initial_state_sha256': state_digest(init), 'target_evaluations': 0,
        'heldout_test_npz_opened': False, 'augmentation': AUGMENTATION_SPEC})
    atomic_json(out / 'fingerprints.json', {
        'matrix_sha256': sha256(MATRIX_PATH),
        'source_sha256': {p: sha256(ROOT / p) for p in (
            'experiments/o3_source_smoke/raw_rotation_matrix.py',
            'experiments/o3_source_smoke/raw_rotation_augmentation.py',
            'experiments/o3_source_smoke/training.py',
            'experiments/o3_source_smoke/common.py',
            'experiments/o3_source_smoke/data.py', 'o2_features.py')},
        'dataset_audit_sha256': sha256(ROOT / 'dataset/workstation_o1/audit.json'),
        'fold_preflight_sha256': sha256(ROOT / 'results/summer_o1_session_20261017_232945/training/fold_preflight.json'),
        'torch': torch.__version__, 'cuda': torch.version.cuda,
        'gpu': torch.cuda.get_device_name(0), 'job': job})
    parts = [fold['clients'][s]['train'] for s in fold['client_subjects']]
    np.savez_compressed(out / 'source_training_window_ids.npz',
        subject=np.concatenate([x['subjects'] for x in parts]),
        recording=np.concatenate([x['recordings'] for x in parts]),
        scenario=np.concatenate([x['scenarios'] for x in parts]),
        window_start=np.concatenate([x['window_starts'] for x in parts]),
        label=np.concatenate([x['y'].numpy() for x in parts]))
    atomic_json(out / 'class_supports.json', {
        'source_ideal_validation': np.bincount(fold['validation_ideal']['y'].numpy(), minlength=33).tolist(),
        'target_evaluations': 0})
    return fold, cfg, init


def _train_job(job, out):
    fold, cfg, init = _prepare_job(job, out)
    heartbeat = out / 'heartbeat.json'
    atomic_json(heartbeat, {'job_id': job_id(job), 'state': 'started',
                            'round': 0, 'pid': os.getpid(), 'updated': time.time()})
    started = time.time()
    with common.queue_lock(ROOT / 'results/.t11_device.lock'):
        with _rotation_context(fold):
            if job['method'] == 'centralized':
                metrics = training.run_centralized(fold, init, out, cfg, heartbeat=heartbeat, allow_existing_output=True)
            else:
                metrics = training.run_federated(fold, init, job['method'], out, cfg,
                    heartbeat=heartbeat,
                    aggregation_observer=_aggregation_observer(out, fold, job['method']),
                    evaluate_known_self=False, allow_existing_output=True)
    if metrics.get('target_evaluations') != 0:
        raise RuntimeError(f'Target evaluation detected: {job_id(job)}')
    audit = _final_audit(job, out, fold=fold)
    if audit.get('passed') is not True:
        raise RuntimeError(f'Independent audit failed: {job_id(job)}')
    latest = torch.load(out / 'latest.pt', map_location='cpu', weights_only=False)
    if latest.get('config', {}).get('augmentation') != AUGMENTATION_SPEC:
        raise RuntimeError(f'Latest checkpoint does not identify augmentation: {job_id(job)}')
    result = {'job_id': job_id(job), 'method': job['method'], 'fold': job['fold'],
        'seed': job['seed'], 'wall_seconds': time.time() - started,
        'best_macro_f1': metrics['source_validation_ideal']['macro_f1'],
        'best_round': metrics['best_round'],
        'final_macro_f1': metrics['history'][-1]['source_validation_ideal']['macro_f1'],
        'target_evaluations': 0, 'audit': audit, 'augmentation': AUGMENTATION_SPEC}
    atomic_json(out / 'job_summary.json', result)
    return result


def _append_luna(title, body):
    raw = LUNA.read_bytes().decode('cp1252')
    if title not in raw:
        with LUNA.open('ab') as f:
            f.write(f'\n\n## {title}\n\n{body}\n'.encode('cp1252'))
    check = LUNA.read_bytes().decode('cp1252')
    if title not in check or body.splitlines()[0] not in check[check.rfind(title):]:
        raise RuntimeError('Luna_to_Astra readback failed')


def build_readiness():
    matrix, jobs = matrix_jobs()
    source = _source_preflight()
    matrix, jobs = matrix_jobs()
    baseline = read(ROOT / 'results/o3_controls_raw_31r_ws_r1/matrix_summary.json')
    raw_rows = [r for r in baseline['completed_jobs'] if r.get('representation') == 'raw' and
                r.get('method') in METHODS]
    # The completed raw jobs' actual per-round timing is stored in their metrics.
    seconds = {m: [] for m in METHODS}
    pairs = {m: [] for m in METHODS}
    for m in METHODS:
        for j in jobs:
            if j['method'] != m:
                continue
            prior = ROOT / 'results/o3_controls_raw_31r_ws_r1/jobs' / (
                f"raw__{m}__fold_{j['fold']:02d}__seed_{j['seed']}")
            metrics = read(prior / 'metrics.json')
            duration = sum(float(x['train']['seconds']) if m == 'centralized' else float(x['seconds'])
                           for x in metrics['history'])
            seconds[m].append(duration)
            pairs[m].append((prior / 'best.pt').stat().st_size + (prior / 'latest.pt').stat().st_size)
    baseline_hours = sum(sum(v) for v in seconds.values()) / 3600
    median_pair_by_method = {m: int(statistics.median(v)) for m, v in pairs.items()}
    checkpoint_bytes = sum(9 * median_pair_by_method[m] for m in METHODS)
    storage_reserve = 1024 ** 3
    runtime_hours = round(baseline_hours * 1.05 + 0.5, 2)
    report = {'ready': True, 'training_launched': False,
        'target_evaluation_launched': False, 'job_count': len(jobs),
        'methods': list(METHODS), 'folds': list(FOLDS), 'seeds': list(SEEDS),
        'rounds': ROUNDS, 'source_preflight': source,
        'synthetic_test_command': '.\\Prabhat\\Scripts\\python.exe -m unittest tests.test_o3_raw_rotation_augmentation -v',
        'measured_baseline_raw_training_hours_27_jobs': round(baseline_hours, 2),
        'estimated_rotation_augmented_runtime_hours': runtime_hours,
        'timing_basis': '27 completed non-augmented raw central/FedAvg/FedBN jobs from controls/raw matrix; plus 5% augmentation allowance and 0.5h sequential gate/audit allowance',
        'measured_checkpoint_pair_median_bytes_by_method': median_pair_by_method,
        'estimated_best_latest_checkpoint_bytes': checkpoint_bytes,
        'storage_reserve_bytes': storage_reserve,
        'recommended_free_storage_bytes': checkpoint_bytes + storage_reserve,
        'currently_free_storage_bytes': shutil.disk_usage(ROOT).free,
        'output_root': str(OUTPUT.relative_to(ROOT)),
        'launch_command': '.\\Prabhat\\Scripts\\python.exe -m experiments.o3_source_smoke.raw_rotation_matrix --launch --confirm-full RAW_ROTATION_AUG_REVIEWED_BY_USER',
        'matrix_path': str(MATRIX_PATH.relative_to(ROOT)),
        'target_evaluations': 0, 't08_open': True}
    READINESS.mkdir(parents=True, exist_ok=False)
    atomic_json(READINESS / 'readiness.json', report)
    atomic_json(READINESS / 'matrix.json', matrix)
    saved = read(READINESS / 'readiness.json')
    if not saved.get('ready') or saved.get('job_count') != 27 or saved.get('training_launched'):
        raise RuntimeError('Readiness artifact readback failed')
    return saved


def run_matrix():
    configure('cuda')
    matrix, jobs = matrix_jobs()
    if OUTPUT.exists():
        raise FileExistsError(f'Fresh rotation queue output already exists: {OUTPUT}')
    # Synthetic transform/recovery regression suite is a hard launch gate.
    subprocess.run([sys.executable, '-m', 'unittest',
        'tests.test_o3_raw_rotation_augmentation', '-v'], cwd=ROOT, check=True)
    source_gate = _source_preflight()
    required_space = int(matrix.get('estimated_checkpoint_bytes', 0)) + int(matrix.get('storage_reserve_bytes', 0))
    if shutil.disk_usage(ROOT).free < required_space:
        raise RuntimeError(f'Insufficient storage: need {required_space} bytes free')
    OUTPUT.mkdir(parents=True, exist_ok=False)
    (OUTPUT / 'jobs').mkdir()
    atomic_json(OUTPUT / 'matrix.json', matrix)
    atomic_json(OUTPUT / 'source_preflight.json', source_gate)
    status = {'state': 'stage_gate', 'pid': os.getpid(), 'expected_jobs': 27,
        'completed_jobs': 0, 'completed_rounds': 0, 'job_ids': [],
        'target_evaluations': 0, 'started_at': time.time(),
        'keep_targets_closed': True, 'keep_t08_open': True}
    atomic_json(OUTPUT / 'status.json', status)
    stop = threading.Event()
    def heartbeat_loop():
        while not stop.wait(20):
            atomic_json(OUTPUT / 'supervisor_heartbeat.json', {
                'pid': os.getpid(), 'state': status['state'],
                'current_job': status.get('current_job'),
                'completed_jobs': status['completed_jobs'], 'updated': time.time()})
    worker = threading.Thread(target=heartbeat_loop, daemon=True)
    worker.start()
    try:
        with common.queue_lock(ROOT / 'results/.t11_device.lock'):
            stage = _run_source_gates(OUTPUT)
        status.update({'state': 'running', 'stage_gate_passed': True})
        atomic_json(OUTPUT / 'stage_gate_receipt.json', stage)
        atomic_json(OUTPUT / 'status.json', status)
        _append_luna('Raw-axis rotation augmentation 27-job queue r2 - RUNNING - 2026-12-19',
            f"Supervisor PID {os.getpid()} passed synthetic exact-recovery, source, smoke, replay and aggregation gates. Training output: `results/o3_raw_rotation_aug_31r_ws_r2`; 27 jobs will run sequentially. Targets remain closed; T08 stays open.")
        rows = []
        for job in jobs:
            status.update({'current_job': job_id(job), 'current_stage': job['method']})
            atomic_json(OUTPUT / 'status.json', status)
            row = _train_job(job, OUTPUT / 'jobs' / job_id(job))
            rows.append(row)
            status.update({'completed_jobs': len(rows), 'completed_rounds': len(rows) * ROUNDS,
                           'job_ids': [x['job_id'] for x in rows], 'current_job': None})
            atomic_json(OUTPUT / 'status.json', status)
        final = {'passed': len(rows) == 27 and all(x['audit'].get('passed') for x in rows),
            'job_count': len(rows), 'round_count': sum(ROUNDS for _ in rows),
            'jobs': rows, 'target_evaluations': 0, 'heldout_test_files_opened': False,
            't08_open': True}
        if not final['passed']:
            raise RuntimeError('Final 27-job audit census failed')
        atomic_json(OUTPUT / 'matrix_summary.json', final)
        status.update({'state': 'complete', 'completed_at': time.time(),
                       'current_job': None, 'completed_jobs': 27,
                       'completed_rounds': 27 * ROUNDS})
        atomic_json(OUTPUT / 'status.json', status)
        _append_luna('Raw-axis rotation augmentation 27-job queue r2 - COMPLETE - 2026-12-19',
            f"Completed 27/27 jobs (837 rounds); all independent audits passed. Results: `results/o3_raw_rotation_aug_31r_ws_r2`; targets remain closed and T08 stays open.")
    except BaseException as exc:
        status.update({'state': 'failed', 'error': repr(exc),
                       'traceback': traceback.format_exc(), 'failed_at': time.time()})
        atomic_json(OUTPUT / 'failure.json', status)
        atomic_json(OUTPUT / 'status.json', status)
        _append_luna('Raw-axis rotation augmentation 27-job queue r2 - FAILED - 2026-12-19',
            f"Stopped at `{status.get('current_job') or status.get('current_stage')}`: `{type(exc).__name__}: {exc}`. Partial output preserved at `results/o3_raw_rotation_aug_31r_ws_r2`; targets remain closed and T08 stays open.")
        raise
    finally:
        stop.set()
        worker.join(timeout=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--launch', action='store_true')
    parser.add_argument('--confirm-full')
    args = parser.parse_args()
    if args.launch:
        if args.confirm_full != CONFIRM:
            raise SystemExit(f'Full launch requires --confirm-full {CONFIRM}')
        run_matrix()
    else:
        print(json.dumps(build_readiness(), indent=2))


if __name__ == '__main__':
    main()
