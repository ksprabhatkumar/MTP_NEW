"""Matched fold-2/seed-13 centralized control for the 31-round source pilot."""
import copy
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from .common import (ROOT, atomic_json, atomic_torch, clone_state, configure,
                     initial_state, make_model, optimizer_for, order_generator,
                     restore_rng, rng_state, scheduler_for, seed_all,
                     state_digest, train_pass, evaluate_part, queue_lock,
                     smoke_config)
from .data import load_fold
from .training import _concatenate_training_clients, run_centralized


OUTPUT = ROOT / 'results/o3_ssm_central_control_ws_r2'
PILOT = ROOT / 'results/o3_ssm_source_pilot_31r_ws_r1'


def _optimizer_equal(a, b):
    if a.keys() != b.keys():
        return False
    for key in a:
        if isinstance(a[key], torch.Tensor):
            if a[key].shape != b[key].shape or a[key].dtype != b[key].dtype or not torch.equal(a[key], b[key]):
                return False
        elif isinstance(a[key], dict):
            if not _optimizer_equal(a[key], b[key]):
                return False
        elif isinstance(a[key], (list, tuple)):
            if len(a[key]) != len(b[key]) or any(not _optimizer_equal({'x': x}, {'x': y}) for x, y in zip(a[key], b[key])):
                return False
        elif a[key] != b[key]:
            return False
    return True


def _window_id_digest(fold):
    ids = []
    for subject in fold['client_subjects']:
        part = fold['clients'][subject]['train']
        for recording, start, label in zip(part['recordings'], part['window_starts'], part['y'].tolist()):
            ids.append((int(subject), str(recording), int(start), int(label)))
    # Preserve the source loader's deterministic order and include the label in the identity audit.
    h = hashlib.sha256()
    for row in ids:
        h.update(json.dumps(row, separators=(',', ':')).encode('utf-8'))
        h.update(b'\n')
    return len(ids), h.hexdigest()


def verify_gates(fold, initial):
    manifest = json.loads((PILOT / 'source_manifest.json').read_text(encoding='utf-8'))
    recorded = {(x['recording'], int(x['subject']), x['scenario'], x['role'], int(x['windows']), x['sha256'])
                for x in manifest['source_recording_window_access']}
    current = {(x['recording'], int(x['subject']), x['scenario'], x['role'], int(x['windows']), x['sha256'])
               for x in fold['access_log']}
    if current != recorded:
        raise RuntimeError(f'Source recording/window inventory differs: missing={recorded-current}, extra={current-recorded}')
    if list(fold['client_subjects']) != manifest['training_clients']:
        raise RuntimeError('Training client membership differs from pilot')
    if fold['counts']['train_windows'] != manifest['counts']['train_windows']:
        raise RuntimeError('Training-window count differs from pilot')
    if not torch.equal(fold['mean'], torch.tensor(manifest['mean'])) or not torch.equal(fold['std'], torch.tensor(manifest['std'])):
        raise RuntimeError('Rebuilt normalization differs from persisted pilot normalization')
    pilot_cfg = json.loads((PILOT / 'config.json').read_text(encoding='utf-8'))
    if pilot_cfg['seed'] != 13 or pilot_cfg['rounds'] != 31 or pilot_cfg['batch_size'] != 64:
        raise RuntimeError('Pilot configuration is not the requested fold-2/seed-13/31-round reference')
    pilot_cfg_hash = json.loads((PILOT / 'fingerprints.json').read_text(encoding='utf-8'))['source_code_sha256']['experiments/o3_source_smoke/data.py']
    from .data import __file__ as loader_path
    from .data import file_sha256
    if file_sha256(loader_path) != pilot_cfg_hash:
        raise RuntimeError('Source loader code hash differs from completed pilot')
    digest = state_digest(initial)
    for method in ('fedavg', 'fedbn'):
        evidence = torch.load(PILOT / f'fold_02/{method}/round1_aggregation_evidence.pt', map_location='cpu', weights_only=False)
        if state_digest(evidence['incoming_server']) != digest:
            raise RuntimeError(f'Initial-state digest differs for pilot {method}')
        if not _optimizer_equal(initial, evidence['incoming_server']):
            raise RuntimeError(f'Initial-state tensors differ for pilot {method}')
    return {
        'passed': True,
        'source_window_identity': {
            'count': _window_id_digest(fold)[0],
            'ordered_subject_recording_start_label_sha256': _window_id_digest(fold)[1],
            'comparison_basis': 'exact pilot source recording inventory (29 entries, each file SHA256/window count/role) plus identical hashed pilot loader; pilot did not persist a per-window ID vector',
        },
        'recording_inventory_entries': len(current),
        'training_windows': fold['counts']['train_windows'],
        'pilot_normalization_exact': True,
        'initial_state_sha256': digest,
        'initial_state_equal_to_fedavg_and_fedbn_round1': True,
        'heldout_test_npz_opened': False,
        'target_evaluations': 0,
    }


def recovery_smoke(fold, initial, out, device):
    smoke = out / 'smoke'
    smoke.mkdir()
    train = _concatenate_training_clients(fold)
    seed_all(13)
    model = make_model(initial, device)
    optimizer = optimizer_for(model)
    scheduler = scheduler_for(optimizer, 31)
    generator = order_generator(13)
    history = []
    best_score = -1.0

    def record(epoch, train_stats, lr):
        nonlocal best_score
        val, _ = evaluate_part(model, fold['validation_ideal'], device)
        row = {'epoch': epoch, 'lr_used': lr, 'train': train_stats, 'source_validation_ideal': val}
        history.append(row)
        if val['macro_f1'] > best_score:
            best_score = val['macro_f1']
            atomic_torch(smoke / 'best.pt', {'model': clone_state(model.state_dict()), 'epoch': epoch,
                                             'score': best_score, 'mean': fold['mean'], 'std': fold['std']})
        return row

    lr1 = float(optimizer.param_groups[0]['lr'])
    row1 = record(1, train_pass(model, optimizer, train, generator, device), lr1)
    scheduler.step()
    state = {'model': clone_state(model.state_dict()), 'optimizer': optimizer.state_dict(),
             'scheduler': scheduler.state_dict(), 'order_generator': generator.get_state(),
             'rng': rng_state(), 'history': copy.deepcopy(history), 'epoch': 1}
    atomic_torch(smoke / 'latest.pt', state)
    saved = torch.load(smoke / 'latest.pt', map_location='cpu', weights_only=False)

    # Run epoch 2 uninterrupted, then restore epoch 1 and replay it exactly.
    lr2 = float(optimizer.param_groups[0]['lr'])
    uninterrupted = train_pass(model, optimizer, train, generator, device)
    scheduler.step()
    uninterrupted_model = clone_state(model.state_dict())
    uninterrupted_optimizer = copy.deepcopy(optimizer.state_dict())
    uninterrupted_scheduler = copy.deepcopy(scheduler.state_dict())
    uninterrupted_generator = generator.get_state().clone()
    uninterrupted_rng = rng_state()
    resumed = make_model(initial, device)
    resumed.load_state_dict(saved['model'], strict=True)
    resumed_optimizer = optimizer_for(resumed)
    resumed_scheduler = scheduler_for(resumed_optimizer, 31)
    # OneCycleLR construction initializes Adam's LR and momentum. Restore
    # the saved parameter groups only after that initialization has finished.
    resumed_scheduler.load_state_dict(saved['scheduler'])
    resumed_optimizer.load_state_dict(saved['optimizer'])
    if saved['optimizer']['param_groups'] != resumed_optimizer.state_dict()['param_groups']:
        raise RuntimeError('Restored optimizer parameter groups differ before epoch two')
    resumed_generator = order_generator(13)
    resumed_generator.set_state(saved['order_generator'])
    restore_rng(saved['rng'])
    replay = train_pass(resumed, resumed_optimizer, train, resumed_generator, device)
    resumed_scheduler.step()
    model_ok = state_digest(uninterrupted_model) == state_digest(resumed.state_dict())
    optimizer_ok = _optimizer_equal(uninterrupted_optimizer, resumed_optimizer.state_dict())
    scheduler_ok = uninterrupted_scheduler == resumed_scheduler.state_dict()
    order_ok = torch.equal(uninterrupted_generator, resumed_generator.get_state())
    restore_rng(uninterrupted_rng)
    if not (model_ok and optimizer_ok and scheduler_ok and order_ok):
        raise RuntimeError(f'Checkpoint recovery mismatch: model={model_ok}, optimizer={optimizer_ok}, scheduler={scheduler_ok}, order={order_ok}')
    if uninterrupted['order_sha256'] != replay['order_sha256']:
        raise RuntimeError('Checkpoint recovery sample order mismatch')
    model, optimizer, scheduler, generator = resumed, resumed_optimizer, resumed_scheduler, resumed_generator
    row2 = record(2, replay, lr2)
    atomic_torch(smoke / 'latest.pt', {'model': clone_state(model.state_dict()),
        'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
        'order_generator': generator.get_state(), 'rng': rng_state(),
        'history': copy.deepcopy(history), 'epoch': 2})
    atomic_json(smoke / 'recovery.json', {
        'passed': True, 'checkpoint_epoch': 1, 'replayed_epoch': 2,
        'model_exact': model_ok, 'optimizer_exact': optimizer_ok,
        'scheduler_exact': scheduler_ok, 'sample_order_state_exact': order_ok,
        'uninterrupted_train_order_sha256': uninterrupted['order_sha256'],
        'resumed_train_order_sha256': replay['order_sha256'], 'target_evaluations': 0,
    })
    with (smoke / 'epochs.jsonl').open('w', encoding='utf-8') as f:
        for row in (row1, row2):
            f.write(json.dumps(row, allow_nan=False) + '\n')
    if not (smoke / 'best.pt').is_file() or not (smoke / 'latest.pt').is_file():
        raise RuntimeError('Smoke checkpoint missing')
    # Verify selected checkpoint reload reproduces saved source-validation predictions exactly.
    best = torch.load(smoke / 'best.pt', map_location='cpu', weights_only=False)
    replay_model = make_model(initial, device)
    replay_model.load_state_dict(best['model'], strict=True)
    metrics, _ = evaluate_part(replay_model, fold['validation_ideal'], device,
                               smoke / 'source_validation_ideal.npz')
    if metrics['macro_f1'] != best['score']:
        raise RuntimeError('Smoke selected-checkpoint replay failed')
    atomic_json(smoke / 'metrics.json', {'passed': True, 'epochs': len(history),
                'best_epoch': best['epoch'], 'best_macro_f1': best['score'],
                'final_macro_f1': history[-1]['source_validation_ideal']['macro_f1'],
                'target_evaluations': 0})


def main():
    if OUTPUT.exists():
        raise FileExistsError(f'Refusing to overwrite {OUTPUT}')
    configure('cuda')
    fold = load_fold(2)
    # load_fold has already normalized the data. verify_gates compares its
    # independently computed moments against the persisted pilot values.
    initial = initial_state(13)
    gates = verify_gates(fold, initial)
    OUTPUT.mkdir(parents=True)
    atomic_json(OUTPUT / 'pretraining_gates.json', gates)
    cfg = smoke_config()
    cfg['scheduler']['rounds'] = 31
    cfg.update({'experiment': 'o3_ssm_matched_central_control', 'methods': ['centralized'],
                'folds': [2], 'rounds': 31,
                'checkpoint_selection': {'centralized': 'best source-validation ideal fixed-33 macro-F1; strict improvement; earliest tie'},
                'normalization_source': 'persisted pilot fold-2 normalization'})
    atomic_json(OUTPUT / 'config.json', cfg)
    recovery_smoke(fold, initial, OUTPUT, 'cuda')
    atomic_json(OUTPUT / 'smoke_status.json', {'state': 'passed', 'target_evaluations': 0})
    with queue_lock(ROOT / 'results/.t11_device.lock'):
        run_centralized(fold, initial, OUTPUT / 'full', cfg, device='cuda', heartbeat=OUTPUT / 'heartbeat.json')
    metrics = json.loads((OUTPUT / 'full/metrics.json').read_text(encoding='utf-8'))
    full = OUTPUT / 'full'
    best = torch.load(full / 'best.pt', map_location='cpu', weights_only=False)
    latest = torch.load(full / 'latest.pt', map_location='cpu', weights_only=False)
    if latest['round'] != 31 or [r['round'] for r in latest['history']] != list(range(1, 32)):
        raise RuntimeError('Incomplete centralized training history')
    selected = max(latest['history'], key=lambda r: r['source_validation_ideal']['macro_f1'])
    model = make_model(best['model'], 'cuda')
    replay, logits = evaluate_part(model, fold['validation_ideal'], 'cuda')
    with np.load(full / 'predictions/source_validation_ideal.npz') as archive:
        if (not np.array_equal(logits, archive['logits'])
                or not np.array_equal(logits.argmax(1), archive['predictions'])
                or selected['round'] != best['round']
                or replay['macro_f1'] != selected['source_validation_ideal']['macro_f1']):
            raise RuntimeError('Full selected checkpoint replay or selection mismatch')
    atomic_json(OUTPUT / 'replay_audit.json', {
        'passed': True, 'target_evaluations': 0,
        'best_round': metrics['best_round'],
        'best_macro_f1': metrics['source_validation_ideal']['macro_f1'],
        'final_macro_f1': metrics['history'][-1]['source_validation_ideal']['macro_f1'],
        'checkpoint_selection': 'best source-validation ideal fixed-33 macro-F1',
        'best_checkpoint_replayed': True,
    })
    print(json.dumps({'state': 'complete', 'output': str(OUTPUT),
                      'best_round': metrics['best_round'],
                      'best_macro_f1': metrics['source_validation_ideal']['macro_f1'],
                      'final_macro_f1': metrics['history'][-1]['source_validation_ideal']['macro_f1']}, indent=2))


if __name__ == '__main__':
    main()
