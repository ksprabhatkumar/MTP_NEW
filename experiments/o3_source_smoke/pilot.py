"""Run only the fold-2 seed-13 31-round FedAvg/FedBN source pilot."""
import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import torch

from .common import (ROOT, atomic_json, atomic_torch, configure, initial_state,
                     queue_lock, smoke_config, state_digest)
from .data import load_fold, file_sha256
from .pilot_checks import verify_first_aggregation
from .training import run_federated
from .remaining_queue_utils import build_config, verify_source_isolation


def _first_round_observer(output, manifest, method):
    def observe(**record):
        if int(record['round_number']) != 1:
            return
        result = verify_first_aggregation(
            method=method, incoming=record['incoming_server'],
            client_states=record['client_states'], subject_ids=record['subject_ids'],
            observed_windows=record['observed_windows'],
            manifest_counts=record['manifest_counts'], outgoing=record['outgoing_server'],
            client_bn=record['client_bn'], source_reference=record['source_reference'],
            local_keys=record['local_bn_keys'])
        evidence = {
            'round': 1, 'method': method,
            'subject_ids': record['subject_ids'],
            'observed_training_windows': record['observed_windows'],
            'incoming_server': record['incoming_server'],
            'client_pre_aggregation_states': {
                str(s): state for s, state in zip(record['subject_ids'], record['client_states'])},
            'outgoing_server': record['outgoing_server'],
            'retained_client_bn': record['client_bn'],
            'source_validation_reference': record['source_reference'],
            'local_bn_keys': record['local_bn_keys'],
        }
        atomic_torch(output / 'round1_aggregation_evidence.pt', evidence)
        atomic_json(output / 'round1_aggregation_check.json', result)
        if not result['passed']:
            raise RuntimeError(f'{method} independent first aggregation check failed: {result}')
    return observe


def _validate_gates(recovery_path):
    smoke = ROOT / 'results/o3_ssm_source_smoke_ws_r1'
    required = {
        'smoke_audit': smoke / 'audit_r2.json',
        'source_preflight': ROOT / 'results/o3_ssm_source_checks_ws_r3/preflight.json',
        'gpu_recovery': ROOT / 'results/o3_ssm_gpu_recovery_ws_r3/receipt.json',
        'cpu_recovery': ROOT / 'results/o3_ssm_cpu_recovery_ws_r1/receipt.json',
        'smoke_gates': smoke / 'gate_receipts.json',
        'pilot_31r_recovery': recovery_path,
    }
    for label, path in required.items():
        if not path.is_file():
            raise FileNotFoundError(f'Missing required {label}: {path}')
    audit = json.loads(required['smoke_audit'].read_text(encoding='utf-8'))
    if not audit.get('passed') or audit.get('jobs_checked') != 12 \
            or audit.get('target_evaluations') != 0:
        raise RuntimeError('Passed 12-job smoke audit with zero target evaluations is required')
    preflight = json.loads(required['source_preflight'].read_text(encoding='utf-8'))
    cpu = json.loads(required['cpu_recovery'].read_text(encoding='utf-8'))
    gpu = json.loads(required['gpu_recovery'].read_text(encoding='utf-8'))
    recovery = json.loads(required['pilot_31r_recovery'].read_text(encoding='utf-8'))
    if not preflight.get('passed') or not preflight.get('zero_target_access'):
        raise RuntimeError('Source preflight gate failed')
    if not cpu.get('passed') or cpu.get('target_evaluated'):
        raise RuntimeError('CPU recovery gate failed')
    if not gpu.get('passed') or gpu.get('target_evaluated'):
        raise RuntimeError('GPU recovery gate failed')
    if not recovery.get('passed') or recovery.get('target_evaluations') != 0:
        raise RuntimeError('31-round boundary recovery gate failed')
    for method in ('fedavg', 'fedbn'):
        state = gpu['methods'][method]
        if not state.get('resume_exact') or not state.get('validation_logits_equal'):
            raise RuntimeError(f'GPU smoke recovery incomplete: {method}')
        state = recovery['methods'][method]
        if not state.get('checkpoint_resume_exact') or state.get('scheduler_total_steps') != 31:
            raise RuntimeError(f'31-round schedule recovery incomplete: {method}')
    summary = json.loads((smoke / 'run_summary.json').read_text(encoding='utf-8'))
    if summary.get('completed_jobs') != 12 or summary.get('completed_rounds') != 48 \
            or summary.get('target_evaluations') != 0:
        raise RuntimeError('Smoke summary is incomplete or has target evaluation')
    return required


def main(output, recovery_receipt, fold_id=2, seed=13):
    output = Path(output).resolve()
    recovery_receipt = Path(recovery_receipt).resolve()
    if not output.is_dir():
        raise FileNotFoundError('Fresh pilot folder with saved recovery gate is required')
    fold_id, seed = int(fold_id), int(seed)
    fold_name = f'fold_{fold_id:02d}'
    method_dirs = [output / fold_name / method for method in ('fedavg', 'fedbn')]
    if any(path.exists() for path in method_dirs):
        raise FileExistsError('Pilot method output already exists; refusing to overwrite')
    configure('cuda')
    gates = _validate_gates(recovery_receipt)
    recovery = json.loads(recovery_receipt.read_text(encoding='utf-8'))
    if int(recovery.get('fold', fold_id)) != fold_id or int(recovery.get('seed', seed)) != seed:
        raise RuntimeError(f'Exact recovery receipt is routed to another fold/seed: {recovery.get("fold")}/{recovery.get("seed")}')
    fold = load_fold(fold_id)
    isolation = verify_source_isolation(fold, fold_id)
    if not isolation['passed']:
        raise RuntimeError(f'Source isolation failed for fold {fold_id}: {isolation["errors"]}')
    config = build_config(fold_id, seed)
    for method in ('fedavg', 'fedbn'):
        method_dir = output / fold_name / method
        method_dir.parent.mkdir(parents=True, exist_ok=True)
        if method_dir.exists():
            raise FileExistsError(method_dir)
    initial = initial_state(seed)
    files = [ROOT / p for p in (
        'experiments/o3_source_smoke/pilot.py',
        'experiments/o3_source_smoke/pilot_checks.py',
        'experiments/o3_source_smoke/pilot_recovery.py',
        'experiments/o3_source_smoke/training.py',
        'experiments/o3_source_smoke/data.py',
        'experiments/o3_source_smoke/remaining_queue_utils.py',
        'experiments/t10_temporal/model.py',
        'summer_o3_federation.py')]
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(output / 'config.json', config)
    atomic_json(output / 'fingerprints.json', {
        'source_code_sha256': {p.relative_to(ROOT).as_posix(): file_sha256(p) for p in files},
        'source_audit_sha256': file_sha256(ROOT / 'dataset/workstation_o1/audit.json'),
        'fold_preflight_sha256': file_sha256(ROOT / 'results/summer_o1_session_20261017_232945/training/fold_preflight.json'),
        'pilot_recovery_receipt_sha256': file_sha256(recovery_receipt),
        'initial_state_sha256': state_digest(initial),
        'runtime': {'python': platform.python_version(), 'torch': torch.__version__,
                    'cuda': torch.version.cuda, 'device': torch.cuda.get_device_name(0)},
    })
    atomic_json(output / 'source_manifest.json', {
        'fold': fold_id, 'seed': seed, 'validation_subject': fold['validation_subject'],
        'training_clients': list(fold['client_subjects']), 'counts': fold['counts'],
        'normalization': fold['normalization'], 'mean': fold['mean'].tolist(),
        'std': fold['std'].tolist(), 'source_recording_window_access': fold['access_log'],
        'target_evaluations': 0, 'heldout_test_npz_opened': False,
        'source_isolation': isolation, 'initial_state_sha256': state_digest(initial)})
    gate_paths = {name: {'path': str(path), 'sha256': file_sha256(path)}
                  for name, path in gates.items()}
    atomic_json(output / 'gate_receipts.json', gate_paths)
    status = {'state': 'running', 'completed_jobs': 0, 'expected_jobs': 2,
              'completed_rounds': 0, 'expected_rounds': 62,
              'fold': fold_id, 'seed': seed,
              'target_evaluations': 0, 'started': time.time(),
              'device': torch.cuda.get_device_name(0), 'pid': os.getpid()}
    atomic_json(output / 'status.json', status)
    started = time.perf_counter()
    try:
        with queue_lock(ROOT / 'results/.t11_device.lock'):
            for method in ('fedavg', 'fedbn'):
                method_dir = output / fold_name / method
                heartbeat = method_dir / 'heartbeat.json'
                callback = _first_round_observer(method_dir, fold, method)
                result = run_federated(fold, initial, method, method_dir, config,
                    device='cuda', heartbeat=heartbeat,
                    aggregation_observer=callback, evaluate_known_self=False)
                if result.get('target_evaluations') != 0:
                    raise RuntimeError(f'{method}: target evaluation detected')
                status['completed_jobs'] += 1
                status['completed_rounds'] += 31
                status['last_completed_method'] = method
                atomic_json(output / 'status.json', status)
        status.update({'state': 'complete', 'elapsed_seconds': time.perf_counter() - started,
                       'completed_at': time.time()})
        atomic_json(output / 'status.json', status)
    except BaseException as exc:
        status.update({'state': 'failed', 'error': repr(exc),
                       'elapsed_seconds': time.perf_counter() - started})
        atomic_json(output / 'failure.json', status)
        atomic_json(output / 'status.json', status)
        raise
    print(json.dumps(status, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--recovery-receipt', type=Path, required=True)
    parser.add_argument('--fold', type=int, default=2)
    parser.add_argument('--seed', type=int, default=13)
    args = parser.parse_args()
    main(args.output, args.recovery_receipt, args.fold, args.seed)
