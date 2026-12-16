"""Run the frozen four-round source-only Objective 3 smoke."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

from .common import (FOLDS, METHODS, ROOT, atomic_json, configure,
                     initial_state, queue_lock, smoke_config, write_status)
from .data import load_fold, file_sha256
from .training import run_centralized, run_local_only, run_federated


def main(output, preflight=None, gpu_receipt=None):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f'Fresh smoke output required: {output}')
    preflight = Path(preflight or ROOT / 'results/o3_ssm_source_checks_ws_r1/preflight.json')
    gpu_receipt = Path(gpu_receipt or ROOT / 'results/o3_ssm_gpu_recovery_ws_r1/receipt.json')
    cpu_receipt = ROOT / 'results/o3_ssm_cpu_recovery_ws_r1/receipt.json'
    for path in (preflight, gpu_receipt, cpu_receipt):
        if not path.is_file():
            raise FileNotFoundError(f'Required gate evidence missing: {path}')
    pf = json.loads(preflight.read_text(encoding='utf-8'))
    gpu = json.loads(gpu_receipt.read_text(encoding='utf-8'))
    cpu = json.loads(cpu_receipt.read_text(encoding='utf-8'))
    if not pf.get('passed') or not gpu.get('passed') or not cpu.get('passed'):
        raise RuntimeError('A required source-only or checkpoint recovery gate failed')
    if pf.get('zero_target_access') is not True or gpu.get('target_evaluated') is not False:
        raise RuntimeError('Source-only gate evidence required')
    for method in ('fedavg', 'fedbn'):
        result = gpu['methods'][method]
        if (not all(result.get(k) is True for k in (
                'resume_exact', 'checkpoint_state_equal', 'validation_logits_equal'))
                or not (gpu_receipt.parent / result['checkpoint']).is_file()):
            raise RuntimeError(f'Incomplete GPU recovery evidence for {method}')
    configure('cuda')
    output.mkdir(parents=True)
    atomic_json(output / 'gate_receipts.json', {
        name: {'path': str(path.resolve()), 'sha256': file_sha256(path)}
        for name, path in [('source_preflight', preflight), ('gpu_recovery', gpu_receipt),
                           ('cpu_recovery', cpu_receipt)]})
    config = smoke_config()
    (output / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    status_path = output / 'status.json'
    status = {'state': 'running', 'completed_jobs': 0, 'expected_jobs': 12,
              'completed_rounds': 0, 'expected_rounds': 48,
              'target_evaluations': 0, 'device': torch.cuda.get_device_name(0),
              'config': config, 'started': time.time()}
    write_status(output, status)
    initial = initial_state(config['seed'])
    summary = []
    started = time.perf_counter()
    # Shared device lock prevents overlap with other CUDA experiment queues.
    try:
        with queue_lock(ROOT / 'results/.t11_device.lock'):
            for fold_id in FOLDS:
                fold = load_fold(fold_id)
                fold_dir = output / f'fold_{fold_id:02d}'
                fold_dir.mkdir()
                atomic_json(fold_dir / 'source_manifest.json', {
                    'test_subject_id_for_fold_definition_only': fold_id,
                    'validation_subject': fold['validation_subject'],
                    'training_clients': list(fold['client_subjects']),
                    'counts': fold['counts'], 'normalization': fold['normalization'],
                    'mean': fold['mean'].tolist(), 'std': fold['std'].tolist(),
                    'recording_window_access': fold['access_log'],
                    'source_fingerprint': fold['fold_fingerprint'],
                    'heldout_test_npz_opened': False, 'target_evaluations': 0,
                })
                for method in METHODS:
                    method_dir = fold_dir / method
                    heartbeat = method_dir / 'heartbeat.json'
                    method_started = time.perf_counter()
                    if method == 'centralized':
                        result = run_centralized(fold, initial, method_dir, config,
                                                 'cuda', heartbeat)
                    elif method == 'local_only':
                        result = run_local_only(fold, initial, method_dir, config,
                                                'cuda', heartbeat)
                    else:
                        result = run_federated(fold, initial, method, method_dir,
                                               config, 'cuda', heartbeat)
                    if result.get('target_evaluations') != 0:
                        raise RuntimeError('Unexpected target evaluation in smoke result')
                    summary.append({'fold': fold_id, 'method': method,
                                    'seconds': time.perf_counter() - method_started,
                                    'metrics_path': str((method_dir / 'metrics.json').relative_to(output))})
                    status['completed_jobs'] += 1
                    status['completed_rounds'] += 4
                    status['last_completed'] = {'fold': fold_id, 'method': method}
                    write_status(output, status)
        status.update({'state': 'complete', 'completed_at': time.time(),
                       'elapsed_seconds': time.perf_counter() - started,
                       'jobs': summary, 'source_audit_sha256': file_sha256(
                           ROOT / 'dataset/workstation_o1/audit.json'),
                       'fold_preflight_sha256': file_sha256(
                           ROOT / 'results/summer_o1_session_20261017_232945/training/fold_preflight.json')})
        atomic_json(output / 'run_summary.json', status)
        write_status(output, status)
    except BaseException as exc:
        status.update({'state': 'failed', 'failure': repr(exc),
                       'elapsed_seconds': time.perf_counter() - started})
        atomic_json(output / 'failure.json', status)
        write_status(output, status)
        raise
    print(json.dumps({'state': status['state'], 'jobs': status['completed_jobs'],
                      'rounds': status['completed_rounds'],
                      'elapsed_seconds': status['elapsed_seconds']}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--preflight', type=Path)
    parser.add_argument('--gpu-receipt', type=Path)
    args = parser.parse_args()
    main(args.output, args.preflight, args.gpu_receipt)
