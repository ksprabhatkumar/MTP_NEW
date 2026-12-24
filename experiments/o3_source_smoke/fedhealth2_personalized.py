"""Source-only FedHealth-2-inspired personalized SSM adaptation for REALDISP."""
import argparse
import copy
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from . import common
from .data import load_fold
from .fedhealth2_weights import client_weights
from experiments.t11_core_confirmation.common import atomic_json, atomic_torch, queue_lock
from summer_o3_federation import (apply_local_state, local_normalization_keys,
                                  weighted_state_average)
from workstation_experiments import metric_values

ROOT = common.ROOT
FOLDS = (2, 5, 15)
SEEDS = (13, 29, 47)
VAL = {2: 3, 5: 8, 15: 16}
ROUNDS = 31
WARMUP = 3
SELF_WEIGHT = 0.5
BASE_PILOT = ROOT / 'results/o3_ssm_source_pilot_31r_ws_r1'
BASE_REMAINING = ROOT / 'results/o3_ssm_source_remaining_31r_ws_r1'


def _check_deadline(reserve=120):
    deadline = float(os.environ.get('MTP_QUEUE_DEADLINE_UTC', 'inf'))
    if deadline - time.time() < reserve:
        raise TimeoutError('20-hour queue safety reserve reached; completed-round checkpoint preserved')


def _baseline_path(fold, seed):
    if fold == 2 and seed == 13:
        return BASE_PILOT / 'fold_02' / 'fedbn'
    return BASE_REMAINING / 'jobs' / f'fold_{fold:02d}_seed_{seed}' / f'fold_{fold:02d}' / 'fedbn'


def _window_ids(part):
    return {'subjects': np.asarray(part['subjects']).copy(),
            'recordings': np.asarray(part['recordings']).copy(),
            'window_starts': np.asarray(part['window_starts']).copy(),
            'labels': part['y'].cpu().numpy().copy()}


def _window_hash(part):
    h = __import__('hashlib').sha256()
    for key, value in _window_ids(part).items():
        arr = np.ascontiguousarray(value)
        h.update(key.encode('ascii')); h.update(str(arr.dtype).encode('ascii'))
        h.update(str(arr.shape).encode('ascii')); h.update(arr.tobytes())
    return h.hexdigest()


def _assert_ids_equal(a, b):
    for key in ('subjects', 'recordings', 'window_starts', 'labels'):
        if not np.array_equal(a[key], b[key]):
            raise RuntimeError(f'Known-self window IDs/labels differ at {key}')


def _bn_stat_keys(local_keys):
    means = [k for k in local_keys if k.endswith('running_mean')]
    vars_ = [k for k in local_keys if k.endswith('running_var')]
    if len(means) != 1 or len(vars_) != 1:
        raise RuntimeError(f'Expected exactly one encoder BN running-mean/variance pair, got {means}/{vars_}')
    return means[0], vars_[0]


def derive_personal_weights(states, subjects, local_keys, self_weight=SELF_WEIGHT):
    if list(subjects) != sorted(subjects) or len(states) != len(subjects):
        raise ValueError('Personalization requires states ordered by sorted client subject IDs')
    mean_key, var_key = _bn_stat_keys(local_keys)
    means = np.stack([states[s][mean_key].detach().cpu().numpy() for s in subjects])
    variances = np.stack([states[s][var_key].detach().cpu().numpy() for s in subjects])
    distances, weights = client_weights(means, variances, self_weight)
    if not np.isfinite(weights).all() or not np.allclose(weights.sum(1), 1, rtol=0, atol=1e-12):
        raise RuntimeError('Personalized rows are not finite unit-sum weights')
    return distances, weights


def personalize_snapshot(sender_states, weights, trainable_keys):
    """Receiver-specific trainable weights from one immutable sender snapshot."""
    n = len(sender_states)
    if weights.shape != (n, n): raise ValueError('Weight matrix does not match sender snapshot')
    snapshot = [{k: v.detach().cpu().clone() for k, v in state.items()} for state in sender_states]
    receivers = []
    for receiver in range(n):
        state = {k: v.clone() for k, v in snapshot[receiver].items()}
        for key in trainable_keys:
            if not snapshot[0][key].is_floating_point():
                raise TypeError(f'Personalized trainable key is not floating point: {key}')
            values = [snapshot[sender][key].to(torch.float64) * float(weights[receiver, sender])
                      for sender in range(n)]
            state[key] = torch.stack(values).sum(0).to(dtype=snapshot[receiver][key].dtype)
        receivers.append(state)
    return receivers


def _snapshot_context(ctx):
    return {
        'round': ctx['round'],
        'client_states': {str(s): common.clone_state(v) for s, v in ctx['client_states'].items()},
        'client_bn': {str(s): common.clone_state(v) for s, v in ctx['client_bn'].items()},
        'server': None if ctx['server'] is None else common.clone_state(ctx['server']),
        'optimizer_states': {str(s): copy.deepcopy(ctx['optimizers'][s].state_dict()) for s in ctx['subjects']},
        'scheduler_states': {str(s): copy.deepcopy(ctx['schedulers'][s].state_dict()) for s in ctx['subjects']},
        'order_generator_states': {str(s): ctx['generators'][s].get_state().clone() for s in ctx['subjects']},
        'rng': common.rng_state(),
        'weight_matrix': None if ctx['weights'] is None else ctx['weights'].copy(),
        'weight_distances': None if ctx['distances'] is None else ctx['distances'].copy(),
    }


def _load_context(ctx, saved):
    ctx['round'] = saved['round']
    ctx['client_states'] = {int(s): common.clone_state(v) for s, v in saved['client_states'].items()}
    ctx['client_bn'] = {int(s): common.clone_state(v) for s, v in saved['client_bn'].items()}
    ctx['server'] = None if saved['server'] is None else common.clone_state(saved['server'])
    for s in ctx['subjects']:
        ctx['optimizers'][s].load_state_dict(saved['optimizer_states'][str(s)])
        ctx['schedulers'][s].load_state_dict(saved['scheduler_states'][str(s)])
        ctx['generators'][s].set_state(saved['order_generator_states'][str(s)])
    ctx['weights'] = None if saved['weight_matrix'] is None else np.asarray(saved['weight_matrix']).copy()
    ctx['distances'] = None if saved['weight_distances'] is None else np.asarray(saved['weight_distances']).copy()
    common.restore_rng(saved['rng'])


def _new_context(fold, seed):
    subjects = list(sorted(fold['client_subjects']))
    common.seed_all(seed)
    initial = common.initial_state(seed, 'mag_dot')
    model = common.make_model(initial, 'cuda', 'mag_dot')
    local_keys = local_normalization_keys(model)
    trainable = [name for name, _ in model.named_parameters() if name not in local_keys]
    mean_key, var_key = _bn_stat_keys(local_keys)
    if not (mean_key.startswith('encoder.') and var_key.startswith('encoder.')):
        raise RuntimeError('Personalization statistics are not from the encoder BN')
    optimizers = {s: common.optimizer_for(model) for s in subjects}
    schedulers = {s: common.scheduler_for(optimizers[s], ROUNDS) for s in subjects}
    generators = {s: common.order_generator(seed, s) for s in subjects}
    client_states = {s: common.clone_state(initial) for s in subjects}
    client_bn = {s: {k: initial[k].clone() for k in local_keys} for s in subjects}
    ctx = dict(fold=fold, seed=seed, subjects=subjects, local_keys=local_keys,
        trainable_keys=trainable, model=model, initial=initial, server=common.clone_state(initial),
        fixed_buffer_keys=[k for k in initial if k not in local_keys and k not in trainable],
        client_states=client_states, client_bn=client_bn, optimizers=optimizers,
        schedulers=schedulers, generators=generators, weights=None, distances=None, round=0)
    return ctx


def _round_step(ctx, round_number, *, aggregation_audit=None):
    fold, subjects, model = ctx['fold'], ctx['subjects'], ctx['model']
    counts = [int(fold['counts']['client_windows'][str(s)]) for s in subjects]
    states, stats = [], {}
    for subject in subjects:
        if round_number <= WARMUP:
            incoming = apply_local_state(ctx['server'], ctx['client_bn'][subject], ctx['local_keys'])
        else:
            incoming = ctx['client_states'][subject]
        model.load_state_dict(incoming, strict=True)
        optimizer = ctx['optimizers'][subject]
        train = common.train_pass(model, optimizer, fold['clients'][subject]['train'],
                                  ctx['generators'][subject], 'cuda')
        ctx['schedulers'][subject].step()
        updated = common.clone_state(model.state_dict())
        states.append(updated)
        ctx['client_bn'][subject] = {k: updated[k].clone() for k in ctx['local_keys']}
        stats[str(subject)] = train
    if round_number <= WARMUP:
        server = weighted_state_average(states, counts, ctx['local_keys'], ctx['server'])
        ctx['server'] = common.clone_state(server)
        ctx['client_states'] = {
            s: apply_local_state(server, ctx['client_bn'][s], ctx['local_keys']) for s in subjects}
        if round_number == WARMUP:
            ctx['distances'], ctx['weights'] = derive_personal_weights(
                ctx['client_bn'], subjects, ctx['local_keys'], SELF_WEIGHT)
    else:
        # Each personalized row reads the same post-local-pass immutable snapshot.
        ctx['client_states'] = dict(zip(subjects,
            personalize_snapshot(states, ctx['weights'], ctx['trainable_keys'])))
        if aggregation_audit is not None:
            aggregation_audit(ctx, states)
    for subject in subjects:
        for key in ctx['fixed_buffer_keys']:
            if not torch.equal(ctx['client_states'][subject][key], ctx['initial'][key]):
                raise RuntimeError(f'Fixed architecture buffer changed: {key}, client {subject}')
    ctx['round'] = round_number
    return stats


def _ctx_exact(a, b):
    keys = ('client_states', 'client_bn', 'server', 'optimizer_states',
            'scheduler_states', 'order_generator_states', 'rng', 'weight_matrix', 'weight_distances')
    return {key: _exact(a[key], b[key]) for key in keys}


def _exact(a, b):
    if torch.is_tensor(a) and torch.is_tensor(b):
        return a.shape == b.shape and a.dtype == b.dtype and torch.equal(a.cpu(), b.cpu())
    if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
        return a.shape == b.shape and a.dtype == b.dtype and np.array_equal(a, b)
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_exact(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(_exact(x, y) for x, y in zip(a, b))
    try: return bool(a == b)
    except Exception: return False


def _recovery_smoke(fold, output):
    ctx = _new_context(fold, 13)
    history = []
    for r in range(1, 5):
        stats = _round_step(ctx, r)
        history.append({'round': r, 'client_train': stats,
                        'aggregation': 'FedBN' if r <= WARMUP else 'personalized_fedhealth2'})
        cp = _snapshot_context(ctx); cp['history'] = copy.deepcopy(history)
        atomic_torch(output / 'latest.pt', cp)
        common.save_jsonl(output / 'rounds.jsonl', history[-1])
    saved = _snapshot_context(ctx)
    saved['history'] = copy.deepcopy(history)
    atomic_torch(output / 'recovery_round4.pt', saved)
    stats = _round_step(ctx, 5)
    history.append({'round': 5, 'client_train': stats, 'aggregation': 'personalized_fedhealth2'})
    expected = _snapshot_context(ctx)
    expected['history'] = copy.deepcopy(history)
    atomic_torch(output / 'latest.pt', expected)
    common.save_jsonl(output / 'rounds.jsonl', history[-1])
    _load_context(ctx, saved)
    _round_step(ctx, 5)
    actual = _snapshot_context(ctx)
    comparisons = _ctx_exact(expected, actual)
    if not all(comparisons.values()):
        raise RuntimeError(f'Post-warmup exact recovery failed: {comparisons}')
    atomic_torch(output / 'recovery_round5.pt', actual)
    audit = _audit_personalized_smoke(output, fold, ctx['subjects'])
    atomic_json(output / 'independent_audit.json', audit)
    receipt = {'passed': True, 'round_four_checkpoint': 'recovery_round4.pt',
        'round_five_replay': 'recovery_round5.pt', 'comparisons': comparisons,
        'target_evaluations': 0}
    atomic_json(output / 'recovery.json', receipt)
    # Replay final smoke personalization on all available known-client self windows.
    metrics, _ = _evaluate_personalized(ctx, output / 'predictions')
    atomic_json(output / 'metrics.json', {'round': 5, 'clients': metrics, 'target_evaluations': 0})
    return {'passed': True, 'fold': 2, 'seed': 13, 'rounds': 5,
            'recovery_passed': True, 'replay_passed': True, 'target_evaluations': 0}


def _audit_personalized_smoke(output, fold, subjects):
    latest = torch.load(output / 'latest.pt', map_location='cpu', weights_only=False)
    if latest['round'] != 5 or len(latest['history']) != 5:
        raise RuntimeError('Five-round personalized smoke checkpoint incomplete')
    model = common.make_model(None, 'cuda', 'mag_dot')
    rows = []
    for subject in subjects:
        part = fold['clients'][subject]['known_self']
        if part is None:
            rows.append({'client': subject, 'available': False}); continue
        model.load_state_dict(latest['client_states'][str(subject)], strict=True)
        path = output / 'predictions' / f'client_{subject:02d}.npz'
        metrics, logits = common.evaluate_part(model, part, 'cuda', str(path))
        saved = np.load(path, allow_pickle=False)
        if (not np.array_equal(saved['logits'], logits) or
                not np.array_equal(saved['labels'], part['y'].numpy()) or
                not np.array_equal(saved['subjects'], part['subjects']) or
                not np.array_equal(saved['recordings'], part['recordings']) or
                not np.array_equal(saved['window_starts'], part['window_starts'])):
            raise RuntimeError(f'Five-round smoke replay/window mismatch for client {subject}')
        rows.append({'client': subject, 'available': True, 'support': len(part['y']),
                     'macro_f1': metrics['macro_f1'], 'replay_passed': True})
    del model
    return {'passed': True, 'audit_passed': True, 'rounds': 5, 'clients': rows,
            'target_evaluations': 0}


def _evaluate_personalized(ctx, prediction_root):
    prediction_root.mkdir(parents=True, exist_ok=True)
    rows = {}
    for subject in ctx['subjects']:
        part = ctx['fold']['clients'][subject]['known_self']
        if part is None:
            rows[str(subject)] = None
            continue
        ctx['model'].load_state_dict(ctx['client_states'][subject], strict=True)
        path = prediction_root / f'client_{subject:02d}.npz'
        metrics, logits = common.evaluate_part(ctx['model'], part, 'cuda', str(path))
        ids = _window_ids(part)
        saved = np.load(path, allow_pickle=False)
        _assert_ids_equal(ids, {'subjects': saved['subjects'], 'recordings': saved['recordings'],
            'window_starts': saved['window_starts'], 'labels': saved['labels']})
        rows[str(subject)] = dict(metrics, support=len(part['y']), prediction_file=path.name,
                                  window_ids_sha256=_window_hash(part))
    return rows, None


def _check_reference_record(metrics, audit, fold, seed, path):
    def require(condition, field):
        if not condition:
            raise RuntimeError(f'Invalid FedBN reference {field} at {path}')

    require(metrics.get('method') == 'fedbn', 'method')
    require(audit.get('passed') is True and audit.get('errors') == [], 'audit verdict')
    require(audit.get('heldout_test_files_opened') is False, 'source-only audit')
    for record in (metrics, audit):
        require(record.get('fold') == fold and record.get('validation_subject') == VAL[fold],
                'fold identity')
        require(type(record.get('target_evaluations')) is int and record['target_evaluations'] == 0,
                'target evaluation count')
    if (fold, seed) != (2, 13) or 'seed' in audit:
        require(audit.get('seed') == seed, 'audit seed')
    require(metrics.get('rounds') == ROUNDS, 'metrics round count')
    if 'rounds_executed' in metrics:
        require(metrics['rounds_executed'] == ROUNDS, 'conflicting round counts')
    history = metrics.get('history')
    require(isinstance(history, list) and all(isinstance(row, dict) for row in history)
            and [row.get('round') for row in history] == list(range(1, ROUNDS + 1)),
            'executed round history')
    method = audit.get('methods', {}).get('fedbn', {})
    require(method.get('rounds') == ROUNDS and method.get('source_validation_prediction_replay_exact') is True,
            'method-specific audit')


def _baseline_compare(fold, seed, output):
    path = _baseline_path(fold['test_subject'], seed)
    if not (path / 'latest.pt').is_file() or not (path / 'metrics.json').is_file():
        raise FileNotFoundError(f'Matching round-31 FedBN control absent: {path}')
    receipt = (BASE_PILOT / 'pilot_audit.json' if fold['test_subject'] == 2 and seed == 13
               else BASE_REMAINING / 'jobs' / f"fold_{fold['test_subject']:02d}_seed_{seed}" / 'pilot_audit.json')
    if not receipt.is_file(): raise FileNotFoundError(f'Matching FedBN audit missing: {receipt}')
    audit = json.loads(receipt.read_text(encoding='utf-8'))
    base_metrics = json.loads((path / 'metrics.json').read_text(encoding='utf-8'))
    _check_reference_record(base_metrics, audit, fold['test_subject'], seed, path)
    if not (fold['test_subject'] == 2 and seed == 13):
        manifest_path = path.parents[1] / 'source_manifest.json'
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        initial_digest = common.state_digest(common.initial_state(seed, 'mag_dot'))
        if (manifest.get('fold') != fold['test_subject'] or manifest.get('seed') != seed
                or manifest.get('validation_subject') != VAL[fold['test_subject']]
                or manifest.get('initial_state_sha256') != initial_digest
                or manifest.get('target_evaluations') != 0
                or list(manifest.get('training_clients', [])) != list(fold['client_subjects'])):
            raise RuntimeError(f'FedBN reference source/init manifest differs: {manifest_path}')
    saved = torch.load(path / 'latest.pt', map_location='cpu', weights_only=False)
    if int(saved.get('round', -1)) != ROUNDS:
        raise RuntimeError(f'FedBN reference did not save round 31: {path}')
    model = common.make_model(None, 'cuda', 'mag_dot')
    local_keys = local_normalization_keys(model)
    scores = {}
    pred_root = output / 'baseline_fedbn_predictions'; pred_root.mkdir(parents=True, exist_ok=True)
    for subject in fold['client_subjects']:
        part = fold['clients'][subject]['known_self']
        if part is None:
            scores[str(subject)] = None; continue
        local = saved['client_bn'][str(subject)]
        state = apply_local_state(saved['server'], local, local_keys)
        model.load_state_dict(state, strict=True)
        path_out = pred_root / f'client_{subject:02d}.npz'
        metrics, _ = common.evaluate_part(model, part, 'cuda', str(path_out))
        scores[str(subject)] = dict(metrics, support=len(part['y']),
                                    window_ids_sha256=_window_hash(part))
    del model
    return {'source_path': str(path.relative_to(ROOT)), 'round': ROUNDS,
            'scores': scores, 'target_evaluations': 0}


def _run_job(job, fold, output, baseline, *, uniform_reference=None, permutation_seed=None):
    job_started = time.time()
    job_dir = output / 'jobs' / f'fold_{job["fold"]:02d}_seed_{job["seed"]}'
    job_dir.mkdir(parents=True, exist_ok=False)
    cfg = {'experiment': 'fedhealth2_personalized_ssm_realdisp_r1',
        'representation': 'mag_dot', 'method': 'f_fedhealth2_adaptation',
        'fold': job['fold'], 'validation_subject': VAL[job['fold']], 'seed': job['seed'],
        'rounds': ROUNDS, 'fedbn_warmup_rounds': WARMUP, 'self_weight': SELF_WEIGHT,
        'batch_size': 64, 'precision': 'fp32', 'one_local_pass_per_client_per_round': True,
        'selection': 'fixed round-31 known-client self; no unseen-client endpoint',
        'target_evaluations': 0}
    if uniform_reference is not None:
        from .uniform_peer_smoke import audit_round_four, uniform_weights
        cfg.update(experiment='uniform_peer_control', method='uniform_peer')
    if permutation_seed is not None:
        if uniform_reference is None:
            raise ValueError('Permuted control requires a matched similarity reference')
        from .permuted_peer_smoke import audit_receivers, reassign
        audit_round_four = audit_receivers
        cfg.update(experiment='permuted_peer_control', method='permuted_peer', permutation_seed=permutation_seed)
    ctx = _new_context(fold, job['seed'])
    initial_digest = common.state_digest(ctx['initial'])
    atomic_json(job_dir / 'config.json', cfg)
    atomic_json(job_dir / 'source_manifest.json', {
        'fold': job['fold'], 'validation_subject': VAL[job['fold']], 'seed': job['seed'],
        'client_subjects': ctx['subjects'], 'source_access': fold['access_log'],
        'initial_state_sha256': initial_digest, 'counts': fold['counts'],
        'normalization': fold['normalization'], 'target_evaluations': 0,
        'heldout_test_npz_opened': False})
    atomic_json(job_dir / 'baseline_fedbn.json', baseline)
    if uniform_reference is not None:
        def read_manifest(directory):
            return json.loads((directory / 'source_manifest.json').read_text())
        if read_manifest(job_dir) != read_manifest(uniform_reference):
            raise ValueError(f'Source manifest differs at {job_dir}')
    atomic_json(job_dir / 'personalization.json', {
        'rule': ('half self and permuted BN-similarity peer weights' if permutation_seed is not None
                 else 'half self and equal peer weights after three FedBN rounds' if uniform_reference is not None
                 else 'fixed matrix from encoder BN running means and variances after three ordinary FedBN rounds'),
        'self_weight': SELF_WEIGHT, 'client_order': ctx['subjects'], 'warmup_rounds': WARMUP})
    history = []
    round_times = []
    for round_number in range(1, ROUNDS + 1):
        _check_deadline(120)
        start = time.perf_counter()
        stats = _round_step(ctx, round_number, aggregation_audit=(
            audit_round_four if uniform_reference is not None and round_number == 4 else None))
        elapsed = time.perf_counter() - start
        round_times.append(elapsed)
        row = {'round': round_number, 'client_train': stats, 'seconds': elapsed,
               'aggregation': 'FedBN' if round_number <= WARMUP else (
                   cfg['method'] if uniform_reference is not None else 'personalized_fedhealth2'),
               'target_evaluations': 0}
        if round_number == WARMUP:
            if uniform_reference is not None:
                reference = json.loads((uniform_reference / 'client_weights.json').read_text())
                if reference['subjects'] != ctx['subjects'] or len(ctx['subjects']) != 15:
                    raise ValueError('Warm-up client order differs')
                np.testing.assert_array_equal(ctx['weights'], reference['weights'])
                if permutation_seed is None:
                    ctx['weights'] = uniform_weights(15)
                else:
                    ctx['weights'], mapping = reassign(ctx['weights'], ctx['subjects'], permutation_seed)
                    atomic_json(job_dir / 'peer_assignment.json', mapping)
                ctx['distances'] = None
            atomic_json(job_dir / 'client_weights.json', {
                'subjects': ctx['subjects'], 'self_weight': SELF_WEIGHT,
                'distances': None if ctx['distances'] is None else ctx['distances'].tolist(), 'weights': ctx['weights'].tolist(),
                'bn_running_mean_key': _bn_stat_keys(ctx['local_keys'])[0],
                'bn_running_var_key': _bn_stat_keys(ctx['local_keys'])[1]})
        history.append(row)
        checkpoint = _snapshot_context(ctx)
        checkpoint.update(config=cfg, history=copy.deepcopy(history), initial_state_sha256=initial_digest)
        atomic_torch(job_dir / 'latest.pt', checkpoint)
        common.save_jsonl(job_dir / 'rounds.jsonl', row)
        atomic_json(job_dir / 'heartbeat.json', {'round': round_number, 'pid': os.getpid(), 'updated': time.time()})
        print(f"personalized fold{job['fold']} seed{job['seed']} round{round_number}/{ROUNDS}", flush=True)
    metrics, _ = _evaluate_personalized(ctx, job_dir / 'predictions' / 'known_self')
    comparison = _paired_scores(metrics, baseline['scores'])
    atomic_json(job_dir / 'metrics.json', {'method': cfg['method'],
        'fold': job['fold'], 'seed': job['seed'], 'rounds': ROUNDS,
        'known_client_self_fixed_final': metrics, 'paired_fedbn': comparison,
        'communication': _communication(ctx, history), 'target_evaluations': 0})
    final = _snapshot_context(ctx)
    final.update(config=cfg, history=copy.deepcopy(history), initial_state_sha256=initial_digest)
    atomic_torch(job_dir / 'best.pt', final)  # Fixed round-31 endpoint, not a validation-selected checkpoint.
    audit = _audit_personalized(job_dir, fold, ctx['subjects'])
    atomic_json(job_dir / 'independent_audit.json', audit)
    record = {'fold': job['fold'], 'seed': job['seed'], 'audit_passed': True,
        'epochs_or_rounds': ROUNDS, 'known_client_self': metrics,
        'paired_fedbn': comparison, 'round_times_seconds': round_times,
        'wall_seconds': time.time() - job_started,
        'target_evaluations': 0}
    atomic_json(job_dir / 'job_summary.json', record)
    del ctx['model']
    torch.cuda.empty_cache()
    return record


def _paired_scores(personal, baseline):
    rows = {}
    for subject, p in personal.items():
        b = baseline.get(subject)
        if p is None or b is None:
            rows[subject] = {'available': False, 'personal': p is not None, 'fedbn': b is not None}
            continue
        rows[subject] = {'available': True, 'support': p['support'],
            'personal_accuracy': p['accuracy'], 'fedbn_accuracy': b['accuracy'],
            'accuracy_delta': p['accuracy'] - b['accuracy'],
            'personal_macro_f1': p['macro_f1'], 'fedbn_macro_f1': b['macro_f1'],
            'macro_f1_delta': p['macro_f1'] - b['macro_f1']}
        if p['window_ids_sha256'] != b['window_ids_sha256']:
            raise RuntimeError(f'Personalized/FedBN self-window mismatch for client {subject}')
    return rows


def _communication(ctx, history):
    model_bytes = sum(v.numel() * v.element_size() for v in ctx['initial'].values())
    local_bytes = sum(ctx['initial'][k].numel() * ctx['initial'][k].element_size() for k in ctx['local_keys'])
    shared_param_bytes = sum(dict(ctx['initial'])[k].numel() * dict(ctx['initial'])[k].element_size()
                             for k in ctx['trainable_keys'])
    n = len(ctx['subjects'])
    stats_bytes = sum(ctx['initial'][k].numel() * ctx['initial'][k].element_size()
                      for k in _bn_stat_keys(ctx['local_keys']))
    warmup = WARMUP * (2 * n * (model_bytes - local_bytes) + n * local_bytes)
    personalized_rounds = (ROUNDS - WARMUP) * (n * shared_param_bytes + n * shared_param_bytes)
    # The statistics already travel in the round-three FedBN local-BN uplink;
    # do not count them twice. Only the frozen N x N matrix is an added downlink.
    personalization_once = n * n * 8
    return {'rounds': ROUNDS, 'warmup_fedbn_bytes': warmup,
        'bn_statistics_exchange_bytes': n * stats_bytes,
        'bn_statistics_included_in_warmup_fedbn_bytes': True,
        'weight_matrix_downlink_bytes': n * n * 8,
        'personalized_shared_uplink_bytes': (ROUNDS - WARMUP) * n * shared_param_bytes,
        'personalized_shared_downlink_bytes': (ROUNDS - WARMUP) * n * shared_param_bytes,
        'personalization_once_bytes': personalization_once,
        'estimated_total_protocol_bytes': warmup + personalized_rounds + personalization_once,
        'shared_parameter_bytes_per_client': shared_param_bytes,
        'local_bn_state_bytes_per_client': local_bytes,
        'modeled_protocol': 'each sender shared trainable state uplink once; one personalized shared-state downlink per receiver and round'}


def _audit_personalized(job_dir, fold, subjects):
    latest = torch.load(job_dir / 'latest.pt', map_location='cpu', weights_only=False)
    best = torch.load(job_dir / 'best.pt', map_location='cpu', weights_only=False)
    if int(latest['round']) != ROUNDS or len(latest['history']) != ROUNDS:
        raise RuntimeError(f'Personalized checkpoint is not round 31: {job_dir}')
    if int(best['round']) != ROUNDS or best['weight_matrix'] is None:
        raise RuntimeError(f'Fixed round-31 personalized checkpoint missing: {job_dir}')
    required = {'client_states', 'client_bn', 'optimizer_states', 'scheduler_states',
                'order_generator_states', 'rng', 'weight_matrix', 'history'}
    if not required.issubset(latest):
        raise RuntimeError(f'Personalized recovery metadata missing: {required-set(latest)}')
    if latest['weight_matrix'] is None or not np.allclose(np.asarray(latest['weight_matrix']).sum(1), 1, atol=1e-12, rtol=0):
        raise RuntimeError(f'Invalid frozen personalization matrix: {job_dir}')
    rows = []
    model = common.make_model(None, 'cuda', 'mag_dot')
    for i, subject in enumerate(subjects):
        part = fold['clients'][subject]['known_self']
        if part is None:
            rows.append({'client': subject, 'available': False}); continue
        model.load_state_dict(latest['client_states'][str(subject)], strict=True)
        pred_path = job_dir / 'predictions' / 'known_self' / f'client_{subject:02d}.npz'
        metrics, logits = common.evaluate_part(model, part, 'cuda')
        saved = np.load(pred_path, allow_pickle=False)
        ids = _window_ids(part)
        _assert_ids_equal(ids, {'subjects': saved['subjects'], 'recordings': saved['recordings'],
            'window_starts': saved['window_starts'], 'labels': saved['labels']})
        if not np.array_equal(saved['logits'], logits):
            raise RuntimeError(f'Personalized prediction replay mismatch for client {subject}')
        rows.append({'client': subject, 'available': True, 'support': len(part['y']),
                     'macro_f1': metrics['macro_f1'], 'replay_passed': True})
    del model
    return {'passed': True, 'audit_passed': True, 'rounds': ROUNDS,
        'clients': rows, 'target_evaluations': 0}


def run(output):
    output = Path(output).resolve(); output.mkdir(parents=True, exist_ok=False)
    common.configure('cuda')
    status = {'state': 'preflight', 'pid': os.getpid(), 'expected_jobs': 9,
              'completed_jobs': 0, 'target_evaluations': 0}
    atomic_json(output / 'status.json', status)
    try:
        with queue_lock(ROOT / 'results/.t11_device.lock'):
            free_before = shutil.disk_usage(output).free
            if free_before < 5 * 1024**3: raise RuntimeError(f'Less than 5 GiB free before personalized stage: {free_before}')
            folds = {f: load_fold(f, 'mag_dot') for f in FOLDS}
            references = {}
            for f in FOLDS:
                for seed in SEEDS:
                    references[f'{f}:{seed}'] = _baseline_compare(
                        folds[f], seed,
                        output / 'preflight_references' / f'fold_{f:02d}_seed_{seed}')
            # Verify weight semantics and fixed architecture preservation using actual model states.
            ctx = _new_context(folds[2], 13)
            ids = ctx['subjects']; states = {s: ctx['client_bn'][s] | {k: v for k, v in ctx['initial'].items() if k not in ctx['local_keys']} for s in ids}
            distances, weights = derive_personal_weights(states, ids, ctx['local_keys'], SELF_WEIGHT)
            test_agg = personalize_snapshot([states[s] for s in ids], weights, ctx['trainable_keys'])
            if not np.allclose(weights.sum(1), 1, rtol=0, atol=1e-12) or not np.allclose(np.diag(weights), SELF_WEIGHT):
                raise RuntimeError('Personalization row/self weight gate failed')
            atomic_json(output / 'preflight.json', {'passed': True, 'client_order': ids,
                'weight_shape': list(weights.shape), 'row_sum_max_error': float(np.max(abs(weights.sum(1)-1))),
                'self_weight': SELF_WEIGHT, 'trainable_parameter_count': len(ctx['trainable_keys']),
                'local_bn_keys': sorted(ctx['local_keys']), 'baseline_references': references,
                'target_evaluations': 0})
            # Identical BN signatures split non-self mass equally and preserve the fixed diagonal.
            tie_means = np.zeros((3, 2), dtype=np.float64)
            tie_vars = np.ones((3, 2), dtype=np.float64)
            tie_distances, tie_weights = client_weights(tie_means, tie_vars, SELF_WEIGHT)
            expected_ties = np.full((3, 3), .25); np.fill_diagonal(expected_ties, SELF_WEIGHT)
            if (not np.array_equal(tie_distances, np.zeros((3, 3))) or
                    not np.allclose(tie_weights, expected_ties) or
                    not np.allclose(np.diag(tie_weights), SELF_WEIGHT)):
                raise RuntimeError('Identical-client personalization tie gate failed')
            del ctx
            smoke_dir = output / 'smoke' / 'fold_02_seed_13'; smoke_dir.mkdir(parents=True)
            smoke = _recovery_smoke(folds[2], smoke_dir)
            atomic_json(output / 'smoke_audit.json', smoke)
            status.update(state='running', gates_passed=True); atomic_json(output / 'status.json', status)
            rows = []
            jobs = [{'fold': f, 'seed': s} for f in FOLDS for s in SEEDS]
            for i, job in enumerate(jobs, 1):
                _check_deadline(120)
                status.update(current_job=f"fold_{job['fold']:02d}_seed_{job['seed']}", completed_jobs=i-1)
                atomic_json(output / 'status.json', status)
                baseline = references[f"{job['fold']}:{job['seed']}"]
                rows.append(_run_job(job, folds[job['fold']], output, baseline))
                status.update(completed_jobs=i, current_job=None); atomic_json(output / 'status.json', status)
            expected = {(f, s) for f in FOLDS for s in SEEDS}
            if {(r['fold'], r['seed']) for r in rows} != expected or any(not r['audit_passed'] for r in rows):
                raise RuntimeError('Personalized nine-job audit census failed')
            paired_by_fold = {}
            for fold_id in FOLDS:
                fold_rows = [r for r in rows if r['fold'] == fold_id]
                clients = sorted({c for r in fold_rows for c, pair in r['paired_fedbn'].items()
                                  if pair.get('available')})
                client_means = {}
                for client in clients:
                    pairs = [r['paired_fedbn'][client] for r in fold_rows
                             if r['paired_fedbn'].get(client, {}).get('available')]
                    client_means[client] = {
                        'seeds_available': len(pairs),
                        'support': pairs[0]['support'],
                        'mean_personal_accuracy': float(np.mean([p['personal_accuracy'] for p in pairs])),
                        'mean_fedbn_accuracy': float(np.mean([p['fedbn_accuracy'] for p in pairs])),
                        'mean_accuracy_delta': float(np.mean([p['accuracy_delta'] for p in pairs])),
                        'mean_personal_macro_f1': float(np.mean([p['personal_macro_f1'] for p in pairs])),
                        'mean_fedbn_macro_f1': float(np.mean([p['fedbn_macro_f1'] for p in pairs])),
                        'mean_macro_f1_delta': float(np.mean([p['macro_f1_delta'] for p in pairs])),
                    }
                all_pairs = [pair for r in fold_rows for pair in r['paired_fedbn'].values()
                             if pair.get('available')]
                paired_by_fold[str(fold_id)] = {
                    'validation_subject': VAL[fold_id], 'seed_count': len(fold_rows),
                    'per_client_seed_means': client_means,
                    'equal_client_then_seed_mean_accuracy_delta': float(np.mean([
                        np.mean([r['paired_fedbn'][c]['accuracy_delta'] for r in fold_rows
                                 if r['paired_fedbn'].get(c, {}).get('available')]) for c in clients])),
                    'equal_client_then_seed_mean_macro_f1_delta': float(np.mean([
                        np.mean([r['paired_fedbn'][c]['macro_f1_delta'] for r in fold_rows
                                 if r['paired_fedbn'].get(c, {}).get('available')]) for c in clients])),
                    'paired_client_job_rows': len(all_pairs), 'missing_clients': sorted(
                        set(map(str, folds[fold_id]['client_subjects'])) - set(clients))}
            atomic_json(output / 'paired_summary.json', {'paired_by_fold': paired_by_fold,
                'target_evaluations': 0, 'primary_endpoint': 'round-31 known-client self macro-F1',
                'seed_averaging': 'within fold, then equal-weight available source clients'})
            stage_audit = {'passed': True, 'target_evaluations': 0,
                'jobs': [{'fold': r['fold'], 'seed': r['seed'], 'audit_passed': True,
                          'epochs_or_rounds': ROUNDS} for r in rows],
                'smoke': smoke, 'personalized_vs_fedbn': rows,
                'paired_summary': 'paired_summary.json',
                'disk_space': {'free_bytes_before': free_before,
                               'free_bytes_after': shutil.disk_usage(output).free}}
            atomic_json(output / 'stage_audit.json', stage_audit)
            status.update(state='complete', completed_jobs=9, completed_at=time.time())
            atomic_json(output / 'status.json', status)
    except BaseException as exc:
        status.update(state='stopped', error=repr(exc), failed_at=time.time())
        atomic_json(output / 'status.json', status)
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True, type=Path)
    run(parser.parse_args().output)
