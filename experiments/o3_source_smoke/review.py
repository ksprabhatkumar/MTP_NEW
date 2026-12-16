"""Read-only diagnostic review of the saved source-only O3 smoke."""
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from o2_features import features
from summer_o3_federation import apply_local_state, local_normalization_keys
from workstation_experiments import metric_values

from .common import (FOLDS, ROOT, configure, initial_state, make_model,
                     state_digest)
from .data import AUDIT_PATH, INVALID, file_sha256

SMOKE = ROOT / 'results/o3_ssm_source_smoke_ws_r1'
METHODS = ('centralized', 'fedavg', 'fedbn')
CLASSES = np.arange(33, dtype=np.int64)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line]


def source_validation_only(fold_id, manifest):
    """Open only the fold's source-ideal validation NPZ, never test/target data."""
    validation_subject = int(manifest['validation_subject'])
    if int(manifest['test_subject_id_for_fold_definition_only']) != fold_id:
        raise ValueError('Fold manifest identity mismatch')
    audit = read_json(AUDIT_PATH)
    rows = [row for row in audit['recordings']
            if int(row['subject']) == validation_subject
            and row['scenario'] == 'ideal' and row['source'] not in INVALID]
    if not rows:
        raise ValueError(f'No source-ideal validation rows for fold {fold_id}')
    xs, ys, avs, starts = [], [], [], []
    recordings, subjects, scenarios = [], [], []
    for row in rows:
        subject, scenario, source = int(row['subject']), row['scenario'], row['source']
        if subject == fold_id or scenario != 'ideal':
            raise AssertionError('Held-out or non-ideal file access blocked')
        path = ROOT / 'dataset/workstation_o1' / (Path(source).stem + '.npz')
        with np.load(path, allow_pickle=False) as archive:
            raw = np.asarray(archive['x'], dtype=np.float32)
            labels = np.asarray(archive['y'], dtype=np.int64)
            availability = np.asarray(archive['availability'], dtype=np.bool_)
            window_starts = np.asarray(archive['starts'], dtype=np.int64)
        if raw.shape != (len(labels), 50, 9, 6) or len(labels) != int(row['windows']):
            raise ValueError(f'Source validation dimensions differ: {source}')
        if availability.shape != (len(labels), 9) or window_starts.shape != (len(labels),):
            raise ValueError(f'Source validation metadata dimensions differ: {source}')
        if not np.isin(labels, CLASSES).all() or not availability.any(axis=1).all():
            raise ValueError(f'Invalid source validation values: {source}')
        encoded = features(torch.from_numpy(raw), 'mag_dot')
        xs.append(encoded)
        ys.append(labels)
        avs.append(availability)
        starts.append(window_starts)
        recordings.extend([source] * len(labels))
        subjects.extend([subject] * len(labels))
        scenarios.extend([scenario] * len(labels))
    x_features = torch.cat(xs)
    y = np.concatenate(ys)
    availability = np.concatenate(avs)
    mean = torch.tensor(manifest['mean'], dtype=torch.float32)
    std = torch.tensor(manifest['std'], dtype=torch.float32)
    x = ((x_features - mean) / std) * torch.from_numpy(availability)[:, None, :, None]
    if len(y) != int(manifest['counts']['validation_ideal_windows']):
        raise ValueError(f'Validation count mismatch in fold {fold_id}')
    return {
        'x': x.contiguous(), 'y': torch.from_numpy(y),
        'availability': torch.from_numpy(availability),
        'recordings': np.asarray(recordings), 'subjects': np.asarray(subjects),
        'scenarios': np.asarray(scenarios), 'window_starts': np.concatenate(starts),
        'source_recordings': [{'recording': row['source'], 'sha256': file_sha256(
            ROOT / 'dataset/workstation_o1' / (Path(row['source']).stem + '.npz')),
            'windows': int(row['windows'])} for row in rows],
    }


def checkpoint_model(checkpoint, method, device):
    if method == 'centralized':
        model = make_model(checkpoint['model'], device)
        return model
    server = checkpoint['server']
    if method == 'fedbn':
        local_keys = frozenset(checkpoint['local_bn_keys'])
        full_state = apply_local_state(server, checkpoint['source_reference'], local_keys)
        model = make_model(full_state, device)
        return model
    return make_model(server, device)


def infer(model, part, device='cuda'):
    model.eval()
    logits = []
    with torch.inference_mode():
        for start in range(0, len(part['y']), 64):
            stop = min(start + 64, len(part['y']))
            out, _ = model(part['x'][start:stop].to(device),
                           part['availability'][start:stop].to(device))
            logits.append(out.float().cpu().numpy())
    return np.concatenate(logits, axis=0)


def state_distance(left, right):
    common = sorted(set(left).intersection(right))
    diffs = [(left[key].detach().cpu().double() - right[key].detach().cpu().double())
             for key in common if left[key].is_floating_point()]
    if not diffs:
        return {'l2': 0.0, 'max_abs': 0.0, 'changed_elements': 0}
    flat = torch.cat([diff.reshape(-1) for diff in diffs])
    return {'l2': float(torch.linalg.vector_norm(flat)),
            'max_abs': float(flat.abs().max()),
            'changed_elements': int(torch.count_nonzero(flat).item())}


def optimizer_step_summary(opt_state):
    steps = sorted({int(value['step'].item() if isinstance(value['step'], torch.Tensor)
                        else value['step'])
                    for value in opt_state.get('state', {}).values() if 'step' in value})
    exp_avg_norms, exp_avg_sq_norms = [], []
    for value in opt_state.get('state', {}).values():
        if 'exp_avg' in value:
            exp_avg_norms.append(float(torch.linalg.vector_norm(value['exp_avg'].double())))
        if 'exp_avg_sq' in value:
            exp_avg_sq_norms.append(float(torch.linalg.vector_norm(value['exp_avg_sq'].double())))
    return {'distinct_parameter_step_values': steps,
            'parameter_state_count': len(opt_state.get('state', {})),
            'exp_avg_global_l2': math.sqrt(sum(x*x for x in exp_avg_norms)),
            'exp_avg_sq_global_l2': math.sqrt(sum(x*x for x in exp_avg_sq_norms))}


def trace_for(fold_id, method, manifest, smoke):
    job = smoke / f'fold_{fold_id:02d}' / method
    client_counts = {str(k): int(v) for k, v in manifest['counts']['client_windows'].items()}
    total_windows = int(manifest['counts']['train_windows'])
    if method == 'centralized':
        rows = read_jsonl(job / 'rounds.jsonl')
        rounds = []
        for row in rows:
            train = row['train']
            rounds.append({'round': row['round'], 'lr': row['lr_used'],
                           'windows_seen': train['windows'], 'optimizer_steps': train['batches'],
                           'weighted_train_loss': train['loss'],
                           'validation_macro_f1': row['source_validation_ideal']['macro_f1']})
        return {'rounds': rounds,
                'steps_per_round': [row['optimizer_steps'] for row in rounds],
                'total_optimizer_steps': sum(row['optimizer_steps'] for row in rounds),
                'windows_seen_total': sum(row['windows_seen'] for row in rounds),
                'client_updates_per_round': 0,
                'client_steps_per_round': None,
                'client_weights': {s: n / total_windows for s, n in client_counts.items()}}

    rows = read_jsonl(job / 'rounds.jsonl')
    rounds, weights = [], []
    for row in rows:
        clients = row['clients']
        if set(clients) != set(client_counts):
            raise ValueError(f'{method} fold {fold_id} does not record all clients')
        windows_sum = sum(int(entry['windows']) for entry in clients.values())
        if windows_sum != total_windows:
            raise ValueError(f'{method} fold {fold_id} round {row["round"]} count mismatch')
        loss = sum(int(clients[s]['windows']) * float(clients[s]['train']['loss'])
                   for s in clients) / windows_sum
        steps_by_client = {s: int(clients[s]['train']['batches']) for s in clients}
        lrs = {s: float(clients[s]['lr_used']) for s in clients}
        weights = {s: int(clients[s]['windows']) / windows_sum for s in clients}
        rounds.append({'round': row['round'], 'lr_by_client': lrs,
                       'all_client_lrs_identical': len(set(lrs.values())) == 1,
                       'windows_seen': windows_sum, 'optimizer_steps_by_client': steps_by_client,
                       'total_client_optimizer_steps': sum(steps_by_client.values()),
                       'weighted_train_loss': loss,
                       'validation_macro_f1': row['source_validation_ideal']['macro_f1'],
                       'logged_client_weights': row.get('source_reference', {}).get(
                           'weights_by_train_windows') if method == 'fedbn' else None})
    return {'rounds': rounds,
            'steps_per_client_per_round': rounds[0]['optimizer_steps_by_client'],
            'total_optimizer_steps': sum(row['total_client_optimizer_steps'] for row in rounds),
            'optimizer_steps_per_client_total': {
                s: sum(row['optimizer_steps_by_client'][s] for row in rounds) for s in client_counts},
            'windows_seen_total': sum(row['windows_seen'] for row in rounds),
            'client_updates_per_round': 15,
            'client_weights': weights,
            'client_weights_match_logged': all(
                method != 'fedbn' or round_row['logged_client_weights'] == client_counts
                for round_row in rounds)}


def inspect_bn(checkpoint, manifest):
    local = checkpoint['client_bn']
    reference = checkpoint['source_reference']
    counts = [int(manifest['counts']['client_windows'][str(s)])
              for s in manifest['training_clients']]
    subjects = [str(s) for s in manifest['training_clients']]
    if not local:
        raise ValueError('FedBN checkpoint has no client-local BN states')
    keys = sorted(next(iter(local.values())).keys())
    states = [{key: local[s][key] for key in keys} for s in subjects]
    # Reproduce the exact sample-weighted BN buffer reference at the saved round.
    from summer_o3_federation import weighted_state_average
    averaged = weighted_state_average(states, counts)
    equality = {key: torch.equal(averaged[key].cpu(), reference[key].cpu()) for key in keys}
    return {'keys': keys, 'weighted_reference_matches_client_bn_average': equality,
            'all_keys_match': all(equality.values()),
            'client_bn_state_digests': {s: state_digest(local[s]) for s in subjects},
            'source_reference_digest': state_digest({key: reference[key] for key in keys}),
            'per_client_bn_running_mean_l2': {
                s: float(torch.linalg.vector_norm(local[s][next(
                    key for key in keys if key.endswith('running_mean'))].double()))
                for s in subjects}}


def review_fold(fold_id, smoke, device, init):
    fold_dir = smoke / f'fold_{fold_id:02d}'
    manifest = read_json(fold_dir / 'source_manifest.json')
    part = source_validation_only(fold_id, manifest)
    labels = part['y'].numpy()
    supports = np.bincount(labels, minlength=33)
    majority_class = int(np.argmax(supports))
    baseline = metric_values(labels, np.full_like(labels, majority_class), classes=CLASSES.tolist())
    methods, stored_predictions = {}, {}
    for method in METHODS:
        job = fold_dir / method
        selected = torch.load(job / 'best.pt', map_location='cpu', weights_only=False)
        latest = torch.load(job / 'latest.pt', map_location='cpu', weights_only=False)
        model = checkpoint_model(selected, method, device)
        logits = infer(model, part, device)
        predictions = logits.argmax(axis=1).astype(np.int64)
        computed = metric_values(labels, predictions, classes=CLASSES.tolist())
        saved_path = job / 'predictions/source_validation_ideal.npz'
        with np.load(saved_path, allow_pickle=False) as archive:
            saved_logits = archive['logits']
            saved_labels = archive['labels']
            saved_predictions = archive['predictions']
            metadata_ok = (np.array_equal(archive['subjects'], part['subjects'])
                           and np.array_equal(archive['recordings'], part['recordings'])
                           and np.array_equal(archive['scenarios'], part['scenarios'])
                           and np.array_equal(archive['window_starts'], part['window_starts']))
        if not np.array_equal(saved_labels, labels):
            raise ValueError(f'Saved validation labels mismatch in fold {fold_id}/{method}')
        logits_equal = (saved_logits.shape == logits.shape and saved_logits.dtype == logits.dtype
                        and np.array_equal(saved_logits, logits))
        class_equal = np.array_equal(saved_predictions, predictions)
        round_log = read_jsonl(job / 'rounds.jsonl')
        trace = trace_for(fold_id, method, manifest, smoke)
        if method == 'centralized':
            val_rows = [row['source_validation_ideal']['macro_f1'] for row in round_log]
            optimizer = optimizer_step_summary(latest['optimizer'])
            selected_state = selected['model']
            latest_state = latest['model']
            local_latest = None
            local_step_details = None
            bn_info = None
        else:
            val_rows = [row['source_validation_ideal']['macro_f1'] for row in round_log]
            optimizer = None
            selected_state = selected['server']
            latest_state = latest['server']
            local_latest = latest['client_bn'] if method == 'fedbn' else None
            local_step_details = {s: optimizer_step_summary(state)
                                  for s, state in latest['optimizer_states'].items()}
            bn_info = inspect_bn(latest, manifest) if method == 'fedbn' else None
        model_initial = init
        model_delta = state_distance(selected_state, model_initial)
        best_latest_delta = state_distance(selected_state, latest_state)
        saved_score = float(read_json(job / 'metrics.json')['source_validation_ideal']['macro_f1'])
        saved_checkpoint_score = selected.get('source_validation_macro_f1')
        classes_hist = np.bincount(predictions, minlength=33)
        methods[method] = {
            'best_round': int(selected['round']),
            'round_validation_macro_f1': val_rows,
            'saved_selected_macro_f1': saved_score,
            'checkpoint_selected_macro_f1': saved_checkpoint_score,
            'recomputed_macro_f1': computed['macro_f1'],
            'recomputed_accuracy': computed['accuracy'],
            'recomputed_weighted_f1': computed['weighted_f1'],
            'score_absolute_difference': abs(computed['macro_f1'] - saved_score),
            'selected_prediction_matches_saved': bool(class_equal),
            'saved_logits_exact_match': bool(logits_equal),
            'saved_prediction_metadata_match': bool(metadata_ok),
            'saved_logits_max_abs_difference': float(np.max(np.abs(saved_logits - logits))),
            'predicted_class_histogram': {str(i): int(n) for i, n in enumerate(classes_hist)},
            'optimizer_trace': trace,
            'optimizer_checkpoint_steps': optimizer,
            'client_optimizer_checkpoint_steps': local_step_details,
            'server_selected_vs_initial_parameter_delta': model_delta,
            'selected_vs_latest_server_parameter_delta': best_latest_delta,
            'fedbn_latest_personal_bn_client_count': len(local_latest) if local_latest else 0,
            'fedbn_bn_inspection': bn_info,
            'selection_validation_history_matches_round_log': (
                len(val_rows) == 4 and all(math.isclose(a, b, rel_tol=0, abs_tol=1e-12)
                                           for a, b in zip(val_rows,
                                               [x['source_validation_ideal']['macro_f1']
                                                for x in round_log]))),
        }
        stored_predictions[method] = predictions
    return {'fold': fold_id, 'validation_subject': manifest['validation_subject'],
            'training_client_count': len(manifest['training_clients']),
            'train_window_count': manifest['counts']['train_windows'],
            'validation_windows': len(labels),
            'validation_recordings': part['source_recordings'],
            'true_class_support': {str(i): int(n) for i, n in enumerate(supports)},
            'majority_class': majority_class,
            'majority_class_baseline': {'accuracy': baseline['accuracy'],
                'macro_f1': baseline['macro_f1'], 'weighted_f1': baseline['weighted_f1']},
            'methods': methods}, stored_predictions


def main(output):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f'Fresh diagnostic output required: {output}')
    summary = read_json(SMOKE / 'run_summary.json')
    if summary['state'] != 'complete' or summary['completed_jobs'] != 12 \
            or summary['completed_rounds'] != 48 or summary['target_evaluations'] != 0:
        raise RuntimeError('Existing smoke summary is incomplete or includes target evaluation')
    configure('cuda')
    output.mkdir(parents=True)
    init = initial_state(13)
    all_folds, prediction_blocks = [], {}
    for fold in FOLDS:
        report, predictions = review_fold(fold, SMOKE, 'cuda', init)
        all_folds.append(report)
        for method, values in predictions.items():
            prediction_blocks[f'fold{fold}_{method}'] = values
    report = {
        'scope': 'read-only source-ideal validation diagnostics; no optimizer updates',
        'passed_reproduction': all(
            method['selected_prediction_matches_saved']
            and method['saved_logits_exact_match']
            and method['saved_prediction_metadata_match']
            and method['score_absolute_difference'] <= 1e-12
            for fold in all_folds for method in fold['methods'].values()),
        'target_evaluations': 0, 'heldout_test_files_opened': False,
        'smoke_run_summary': str((SMOKE / 'run_summary.json').relative_to(ROOT)),
        'smoke_run_summary_sha256': file_sha256(SMOKE / 'run_summary.json'),
        'source_audit_sha256': file_sha256(AUDIT_PATH),
        'folds': all_folds,
        'interpretation_limits': [
            'Round logs preserve learning rates, optimizer-step counts, windows, losses and validation F1.',
            'Checkpoints preserve final optimizer/BN state and selected/global weights, but not every client pre-aggregation model at each round.',
            'Therefore exact round-by-round server aggregation cannot be independently reconstructed from the saved smoke artifacts.',
            'The smoke has four rounds and cannot establish 31-round or full-training performance.',
        ],
    }
    (output / 'diagnostic.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    np.savez_compressed(output / 'recomputed_source_validation_predictions.npz', **prediction_blocks)
    lines = ['# Objective 3 saved-checkpoint diagnostic', '',
             f"Reproduction checks passed: {report['passed_reproduction']}",
             'Target evaluations: 0; held-out test files opened: false.', '',
             '| Fold | Method | Best round | Saved macro-F1 | Recomputed macro-F1 | Exact logits |',
             '|---:|---|---:|---:|---:|:---:|']
    for fold in all_folds:
        for method, value in fold['methods'].items():
            lines.append(f"| {fold['fold']} | {method} | {value['best_round']} | "
                         f"{value['saved_selected_macro_f1']:.6f} | "
                         f"{value['recomputed_macro_f1']:.6f} | {value['saved_logits_exact_match']} |")
    lines += ['', 'See `diagnostic.json` for round-level LR, loss, optimizer steps, aggregation weights, '
              'class histograms, true supports, majority baselines and state comparisons.', '',
              'Round-by-round per-client pre-aggregation model snapshots were not saved, so aggregate '
              'weight updates cannot be reconstructed exactly from this evidence.', '']
    (output / 'README.md').write_text('\n'.join(lines), encoding='utf-8')
    print(json.dumps({'output': str(output), 'passed_reproduction': report['passed_reproduction'],
                      'folds': len(all_folds), 'methods_per_fold': len(METHODS),
                      'target_evaluations': 0}, indent=2))
    if not report['passed_reproduction']:
        raise SystemExit(1)


if __name__ == '__main__':
    main(sys.argv[1])
