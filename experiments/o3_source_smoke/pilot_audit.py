"""Independent audit and selected-checkpoint replay for the fold-2 31r pair."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

from .common import ROOT, atomic_json, configure
from .data import file_sha256
from .pilot_checks import verify_first_aggregation
from .review import source_validation_only, checkpoint_model, infer
from workstation_experiments import metric_values
from summer_o3_federation import weighted_state_average


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line]


def adam_steps(optimizer_state):
    return sorted({int(state['step'].item() if isinstance(state['step'], torch.Tensor)
                        else state['step'])
                   for state in optimizer_state.get('state', {}).values()
                   if 'step' in state})


def main(root):
    root = Path(root).resolve()
    audit_path = root / 'pilot_audit.json'
    if audit_path.exists():
        raise FileExistsError(audit_path)
    configure('cuda')
    status = read_json(root / 'status.json')
    manifest = read_json(root / 'source_manifest.json')
    errors, methods = [], {}
    if (status.get('state') != 'complete' or status.get('completed_jobs') != 2
            or status.get('completed_rounds') != 62 or status.get('target_evaluations') != 0):
        errors.append('pilot status or target boundary failed')
    if (manifest.get('fold') != 2 or manifest.get('validation_subject') != 3
            or len(manifest.get('training_clients', [])) != 15
            or manifest.get('target_evaluations') != 0
            or manifest.get('heldout_test_npz_opened') is not False):
        errors.append('pilot source manifest failed')

    validation = source_validation_only(2, dict(
        test_subject_id_for_fold_definition_only=2,
        validation_subject=manifest['validation_subject'],
        counts=manifest['counts'], mean=manifest['mean'], std=manifest['std']))
    labels = validation['y'].numpy()
    fold_results = {}
    for method in ('fedavg', 'fedbn'):
        job = root / 'fold_02' / method
        required = ('best.pt', 'latest.pt', 'metrics.json', 'communication.json',
                    'rounds.jsonl', 'heartbeat.json', 'round1_aggregation_check.json',
                    'round1_aggregation_evidence.pt', 'predictions/source_validation_ideal.npz')
        for name in required:
            if not (job / name).is_file():
                errors.append(f'{method}: missing {name}')
        if any(not (job / name).is_file() for name in required):
            continue
        log = read_jsonl(job / 'rounds.jsonl')
        if len(log) != 31 or [row['round'] for row in log] != list(range(1, 32)):
            errors.append(f'{method}: round history does not contain exactly 1..31')
        heartbeat = read_json(job / 'heartbeat.json')
        if heartbeat.get('round') != 31 or heartbeat.get('method') != method or heartbeat.get('fold') != 2:
            errors.append(f'{method}: final heartbeat mismatch')

        agg_check = read_json(job / 'round1_aggregation_check.json')
        evidence = torch.load(job / 'round1_aggregation_evidence.pt', map_location='cpu', weights_only=False)
        observed = evidence['observed_training_windows']
        subject_ids = evidence['subject_ids']
        checked = verify_first_aggregation(
            method, evidence['incoming_server'],
            [evidence['client_pre_aggregation_states'][str(s)] for s in subject_ids],
            subject_ids, observed, manifest['counts']['client_windows'],
            evidence['outgoing_server'], evidence['retained_client_bn'],
            evidence['source_validation_reference'], evidence['local_bn_keys'])
        if not agg_check.get('passed') or not checked.get('passed'):
            errors.append(f'{method}: independent first aggregation check failed')

        latest = torch.load(job / 'latest.pt', map_location='cpu', weights_only=False)
        best = torch.load(job / 'best.pt', map_location='cpu', weights_only=False)
        metrics = read_json(job / 'metrics.json')
        if latest.get('round') != 31 or len(latest.get('history', [])) != 31:
            errors.append(f'{method}: latest checkpoint is not round 31')
        for field in ('rng', 'mean', 'std', 'history', 'optimizer_states',
                      'scheduler_states', 'order_generator_states', 'server', 'client_bn'):
            if field not in latest:
                errors.append(f'{method}: latest missing {field}')
        if latest.get('config', {}).get('rounds') != 31:
            errors.append(f'{method}: latest config rounds mismatch')
        client_steps, scheduler_steps = {}, {}
        for sid in manifest['training_clients']:
            key = str(sid)
            expected = 31 * math.ceil(int(manifest['counts']['client_windows'][key]) / 64)
            steps = adam_steps(latest['optimizer_states'][key])
            client_steps[key] = steps
            if steps != [expected]:
                errors.append(f'{method}: optimizer steps mismatch for client {key}: {steps}/{expected}')
            scheduler = latest['scheduler_states'][key]
            scheduler_steps[key] = {'total_steps': scheduler.get('total_steps'),
                                     'last_epoch': scheduler.get('last_epoch')}
            if scheduler.get('total_steps') != 31 or scheduler.get('last_epoch') != 31:
                errors.append(f'{method}: scheduler state mismatch for client {key}')

        scores = [float(row['source_validation_ideal']['macro_f1']) for row in log]
        best_round = next(i + 1 for i, score in enumerate(scores) if score == max(scores))
        if best.get('round') != best_round or metrics.get('best_round') != best_round:
            errors.append(f'{method}: best-round selection mismatch')
        if len(metrics.get('history', [])) != 31:
            errors.append(f'{method}: metrics history length mismatch')
        for i, row in enumerate(log):
            if row['samples_this_round'] != int(manifest['counts']['train_windows']):
                errors.append(f'{method}: round {i+1} sample count mismatch')
            if len(row.get('client_update_norms_shared', {})) != 15:
                errors.append(f'{method}: round {i+1} lacks 15 shared client norms')
            if len(row.get('client_update_norms_local_bn', {})) != 15:
                errors.append(f'{method}: round {i+1} lacks 15 local BN update norms')

        comm = read_json(job / 'communication.json')
        logged_comm = sum(int(row['communication']['actual_protocol_bytes']) for row in log)
        if comm.get('actual_protocol_bytes') != logged_comm:
            errors.append(f'{method}: communication total differs from round logs')
        if method == 'fedbn' and comm.get('source_reference', {}).get('uplink_bytes_total') <= 0:
            errors.append('fedbn: missing source BN reference uplink cost')

        model = checkpoint_model(best, method, 'cuda')
        logits = infer(model, validation, 'cuda')
        predictions = logits.argmax(axis=1).astype(np.int64)
        computed = metric_values(labels, predictions, classes=list(range(33)))
        with np.load(job / 'predictions/source_validation_ideal.npz', allow_pickle=False) as pred:
            saved_logits, saved_labels, saved_predictions = pred['logits'], pred['labels'], pred['predictions']
            metadata_ok = (np.array_equal(pred['subjects'], validation['subjects'])
                and np.array_equal(pred['recordings'], validation['recordings'])
                and np.array_equal(pred['scenarios'], validation['scenarios'])
                and np.array_equal(pred['window_starts'], validation['window_starts']))
        exact_logits = (saved_logits.shape == logits.shape and saved_logits.dtype == logits.dtype
                        and np.array_equal(saved_logits, logits))
        if (not np.array_equal(saved_labels, labels) or not np.array_equal(saved_predictions, predictions)
                or not exact_logits or not metadata_ok):
            errors.append(f'{method}: selected prediction replay mismatch')
        best_score = float(metrics['source_validation_ideal']['macro_f1'])
        if abs(computed['macro_f1'] - best_score) > 1e-12:
            errors.append(f'{method}: recomputed source-validation score mismatch')

        bn_reference_check = None
        if method == 'fedbn':
            local_keys = latest['source_reference']
            states = [latest['client_bn'][str(s)] for s in manifest['training_clients']]
            counts = [int(manifest['counts']['client_windows'][str(s)])
                      for s in manifest['training_clients']]
            averaged = weighted_state_average(states, counts)
            bn_reference_check = {key: bool(torch.equal(averaged[key].cpu(),
                latest['source_reference'][key].cpu())) for key in latest['client_bn']['1']}
            if not all(bn_reference_check.values()):
                errors.append('fedbn: latest sample-weighted source BN reference mismatch')

        fold_results[method] = {
            'best_round': best_round, 'best_macro_f1': best_score,
            'final_macro_f1': scores[-1], 'recomputed_macro_f1': computed['macro_f1'],
            'predicted_class_coverage': int(len(np.unique(predictions))),
            'predicted_class_histogram': {str(i): int(n) for i, n in enumerate(
                np.bincount(predictions, minlength=33))},
            'source_validation_prediction_replay_exact': exact_logits and metadata_ok,
            'rounds': len(log), 'round1_aggregation_check': checked,
            'round1_aggregation_evidence_bytes': (job/'round1_aggregation_evidence.pt').stat().st_size,
            'total_communication_bytes': comm['actual_protocol_bytes'],
            'client_optimizer_steps': client_steps,
            'client_scheduler_states': scheduler_steps,
            'fedbn_latest_reference_checks': bn_reference_check,
            'max_round_peak_cuda_mb': max(float(row.get('peak_cuda_allocated_mb', 0)) for row in log),
        }

    report = {'passed': not errors and len(fold_results) == 2,
        'errors': errors, 'fold': 2, 'validation_subject': 3,
        'methods': fold_results, 'completed_jobs': status.get('completed_jobs'),
        'completed_rounds': status.get('completed_rounds'),
        'target_evaluations': 0, 'heldout_test_files_opened': False,
        'source_validation_recordings': validation['source_recordings'],
        'source_manifest_sha256': file_sha256(root/'source_manifest.json'),
        'first_aggregation_evidence_retained': True}
    atomic_json(audit_path, report)
    print(json.dumps(report, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == '__main__':
    main(sys.argv[1])
