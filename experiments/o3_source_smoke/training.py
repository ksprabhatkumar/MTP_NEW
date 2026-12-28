"""Four-round clean-CE training for the four source-only O3 methods."""
import copy
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .common import (
    BATCH_SIZE, CLIP_NORM, LR, ROUNDS, SEED, atomic_json, atomic_torch,
    clone_state, communication_template, evaluate_part, make_model,
    optimizer_for, order_generator, rng_state, restore_rng, save_jsonl,
    scheduler_for, seed_all, state_digest, train_pass, write_status,
)
from summer_o3_federation import (
    apply_local_state, local_normalization_keys, weighted_state_average,
)


def _tensor_metrics_path(method_dir, name):
    path = method_dir / 'predictions' / name
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _record_client_metrics(model, fold, subject, method_dir, device='cuda'):
    part = fold['clients'][subject]['known_self']
    if part is None:
        return None
    metrics, _ = evaluate_part(
        model, part, device,
        _tensor_metrics_path(method_dir, f'known_self/client_{subject:02d}.npz'))
    return metrics


def run_centralized(fold, initial, output, config, device='cuda', heartbeat=None,
                    round_limit=None, allow_existing_output=False):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=allow_existing_output)
    seed_all(config['seed'])
    representation = config.get('model', {}).get('representation', 'mag_dot')
    model = make_model(initial, device, representation)
    optimizer = optimizer_for(model)
    scheduler = scheduler_for(optimizer, config['rounds'])
    generator = order_generator(config['seed'])
    best_score, best_round = -1.0, 0
    history = []
    train = _concatenate_training_clients(fold)
    rounds_to_run = int(config['rounds'] if round_limit is None else round_limit)
    if not 1 <= rounds_to_run <= int(config['rounds']):
        raise ValueError(f'Invalid round_limit={round_limit}')
    for round_number in range(1, rounds_to_run + 1):
        if device == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        lr_used = float(optimizer.param_groups[0]['lr'])
        train_stats = train_pass(model, optimizer, train, generator, device)
        validation, _ = evaluate_part(model, fold['validation_ideal'], device)
        score = validation['macro_f1']
        row = {
            'round': round_number, 'train': train_stats,
            'source_validation_ideal': validation, 'lr_used': lr_used,
            'samples_this_round': len(train['y']),
        }
        history.append(row)
        if score > best_score:
            best_score, best_round = score, round_number
            atomic_torch(output / 'best.pt', {
                'method': 'centralized', 'model': clone_state(model.state_dict()),
                'round': round_number, 'source_validation_macro_f1': score,
                'config': config, 'mean': fold['mean'], 'std': fold['std'],
            })
        scheduler.step()
        state = {
            'method': 'centralized', 'round': round_number,
            'model': clone_state(model.state_dict()),
            'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
            'order_generator': generator.get_state(), 'rng': rng_state(),
            'history': copy.deepcopy(history), 'config': config,
            'mean': fold['mean'], 'std': fold['std'],
        }
        atomic_torch(output / 'latest.pt', state)
        save_jsonl(output / 'rounds.jsonl', row)
        if heartbeat is not None:
            atomic_json(heartbeat, {'round': round_number, 'method': 'centralized',
                                    'fold': fold['test_subject'], 'pid': os.getpid(),
                                    'updated': time.time()})
        print(f"fold{fold['test_subject']} centralized round{round_number}/{config['rounds']} "
              f"source_ideal_f1={score:.5f}", flush=True)

    best = torch.load(output / 'best.pt', map_location='cpu', weights_only=False)
    model.load_state_dict(best['model'])
    source_val, _ = evaluate_part(
        model, fold['validation_ideal'], device,
        _tensor_metrics_path(output, 'source_validation_ideal.npz'))
    known = {}
    for subject in fold['client_subjects']:
        known[str(subject)] = _record_client_metrics(model, fold, subject, output, device)
    result = {
        'method': 'centralized', 'fold': fold['test_subject'],
        'validation_subject': fold['validation_subject'],
        'client_count': len(fold['client_subjects']), 'rounds': config['rounds'],
        'rounds_executed': rounds_to_run,
        'best_round': best_round, 'selection_metric': 'source_validation_ideal_macro_f1',
        'source_validation_ideal': source_val, 'known_client_self': known,
        'history': history, 'communication': {'total_bytes': 0,
            'server_to_client_bytes': 0, 'client_to_server_bytes': 0},
        'target_evaluations': 0,
    }
    atomic_json(output / 'metrics.json', result)
    return result


def _concatenate_training_clients(fold):
    subjects = fold['client_subjects']
    clients = [fold['clients'][subject]['train'] for subject in subjects]
    output = {}
    for key in ('x', 'y', 'a'):
        output[key] = torch.cat([part[key] for part in clients], dim=0)
    output['recordings'] = np.concatenate([part['recordings'] for part in clients])
    output['subjects'] = np.concatenate([part['subjects'] for part in clients])
    output['window_starts'] = np.concatenate([part['window_starts'] for part in clients])
    output['scenarios'] = np.concatenate([part['scenarios'] for part in clients])
    return output


def run_local_only(fold, initial, output, config, device='cuda', heartbeat=None,
                   round_limit=None, allow_existing_output=False):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=allow_existing_output)
    client_results = {}
    fixed_final_self = {}
    representation = config.get('model', {}).get('representation', 'mag_dot')
    rounds_to_run = int(config['rounds'] if round_limit is None else round_limit)
    if not 1 <= rounds_to_run <= int(config['rounds']):
        raise ValueError(f'Invalid round_limit={round_limit}')
    counts = fold['counts']['client_windows']
    all_rounds = {str(r): 0 for r in range(1, config['rounds'] + 1)}
    for subject in fold['client_subjects']:
        client_dir = output / 'clients' / f'{subject:02d}'
        client_dir.mkdir(parents=True, exist_ok=False)
        seed_all(config['seed'] + int(subject) * 1009)
        model = make_model(initial, device, representation)
        optimizer = optimizer_for(model)
        scheduler = scheduler_for(optimizer, config['rounds'])
        generator = order_generator(config['seed'], subject)
        part = fold['clients'][subject]['train']
        known = fold['clients'][subject]['known_self']
        best_score, best_round, history = -1.0, 0, []
        for round_number in range(1, rounds_to_run + 1):
            if device == 'cuda':
                torch.cuda.reset_peak_memory_stats()
            lr_used = float(optimizer.param_groups[0]['lr'])
            train_stats = train_pass(model, optimizer, part, generator, device)
            validation = None
            if known is not None:
                validation, _ = evaluate_part(model, known, device)
                score = validation['macro_f1']
                if score > best_score:
                    best_score, best_round = score, round_number
                    atomic_torch(client_dir / 'best.pt', {
                        'method': 'local_only', 'client': subject,
                        'model': clone_state(model.state_dict()), 'round': round_number,
                        'known_client_self_macro_f1': score, 'config': config,
                        'mean': fold['mean'], 'std': fold['std'],
                    })
            else:
                score = None
            scheduler.step()
            row = {'round': round_number, 'train': train_stats,
                   'known_client_self_validation': validation,
                   'lr_used': lr_used, 'samples_this_round': len(part['y'])}
            history.append(row)
            all_rounds[str(round_number)] += len(part['y'])
            atomic_torch(client_dir / 'latest.pt', {
                'method': 'local_only', 'client': subject,
                'model': clone_state(model.state_dict()),
                'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
                'round': round_number, 'history': copy.deepcopy(history),
                'order_generator': generator.get_state(), 'rng': rng_state(),
                'config': config, 'mean': fold['mean'], 'std': fold['std'],
            })
            save_jsonl(client_dir / 'rounds.jsonl', row)
            if heartbeat is not None:
                atomic_json(heartbeat, {'round': round_number, 'method': 'local_only',
                    'fold': fold['test_subject'], 'client': subject, 'pid': os.getpid(),
                    'updated': time.time()})
            if score is not None:
                print(f"fold{fold['test_subject']} local_only client{subject} "
                      f"round{round_number}/{config['rounds']} self_f1={score:.5f}", flush=True)
        if not (client_dir / 'best.pt').exists():
            # This source client has no valid self recording. It still has a
            # known-client model; retain the fixed final-round checkpoint.
            best_round = rounds_to_run
            atomic_torch(client_dir / 'best.pt', {
                'method': 'local_only', 'client': subject,
                'model': clone_state(model.state_dict()), 'round': best_round,
                'selection': 'fixed final round; no valid source-self recording',
                'config': config, 'mean': fold['mean'], 'std': fold['std'],
            })
        # Preserve fixed-final-epoch known-client metrics separately from the
        # selected self-validation checkpoint metrics.
        if known is not None:
            final_path = client_dir / 'predictions' / 'fixed_final_known_self.npz'
            final_path.parent.mkdir(parents=True, exist_ok=True)
            fixed_final_self[str(subject)], _ = evaluate_part(model, known, device, final_path)
        else:
            fixed_final_self[str(subject)] = None
        best = torch.load(client_dir / 'best.pt', map_location='cpu', weights_only=False)
        model.load_state_dict(best['model'])
        known_metrics = _record_client_metrics(model, fold, subject, client_dir, device)
        client_results[str(subject)] = {
            'train_windows_per_round': int(counts[str(subject)]),
            'best_round': int(best['round']),
            'selection': best.get('selection', 'best source-client self macro-F1'),
            'known_client_self': known_metrics,
            'known_client_self_selection_set': known_metrics,
            'known_client_self_fixed_final': fixed_final_self[str(subject)],
            'history': history,
            'checkpoint_dir': f'clients/{subject:02d}',
        }
        del model, optimizer, scheduler
        if device == 'cuda':
            torch.cuda.empty_cache()
    result = {
        'method': 'local_only', 'fold': fold['test_subject'],
        'validation_subject': fold['validation_subject'],
        'client_count': len(fold['client_subjects']), 'rounds': config['rounds'],
        'rounds_executed': rounds_to_run,
        'source_validation_ideal': None,
        'source_validation_note': 'No local-only checkpoint exists for the never-trained validation subject.',
        'clients': client_results,
        'known_client_self_fixed_final': fixed_final_self,
                'samples_per_round_across_clients': all_rounds,
        'communication': {'total_bytes': 0, 'server_to_client_bytes': 0,
                          'client_to_server_bytes': 0},
        'target_evaluations': 0,
    }
    atomic_json(output / 'metrics.json', result)
    return result


def _optimizer_bundles(model, subjects, rounds):
    optimizers = {subject: optimizer_for(model) for subject in subjects}
    schedulers = {subject: scheduler_for(optimizers[subject], rounds)
                  for subject in subjects}
    return optimizers, schedulers


def _save_federated_state(path, method, round_number, server, client_bn,
                          source_reference, optimizers, schedulers, generators,
                          history, config, fold):
    atomic_torch(path, {
        'method': method, 'round': round_number,
        'server': clone_state(server), 'client_bn': {
            str(s): clone_state(state) for s, state in client_bn.items()},
        'source_reference': clone_state(source_reference),
        'optimizer_states': {str(s): optimizers[s].state_dict() for s in optimizers},
        'scheduler_states': {str(s): schedulers[s].state_dict() for s in schedulers},
        'order_generator_states': {str(s): generators[s].get_state() for s in generators},
        'rng': rng_state(), 'history': copy.deepcopy(history), 'config': config,
        'mean': fold['mean'], 'std': fold['std'],
    })


def _update_l2(before, after, exclude=()):
    excluded = set(exclude)
    accum = 0.0
    for key, value in before.items():
        if key in excluded or not value.is_floating_point():
            continue
        diff = value.detach().cpu().double() - after[key].detach().cpu().double()
        accum += float(torch.sum(diff * diff))
    return accum ** 0.5


def run_federated(fold, initial, method, output, config, device='cuda', heartbeat=None,
                  aggregation_observer=None, evaluate_known_self=True,
                  round_limit=None, allow_existing_output=False, model_factory=None):
    if method not in ('fedavg', 'fedbn'):
        raise ValueError(method)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=allow_existing_output)
    seed_all(config['seed'])
    representation = config.get('model', {}).get('representation', 'mag_dot')
    model = (make_model(initial, device, representation) if model_factory is None
             else model_factory(initial, device))
    subjects = list(fold['client_subjects'])
    counts = [int(fold['counts']['client_windows'][str(s)]) for s in subjects]
    local_keys = local_normalization_keys(model) if method == 'fedbn' else frozenset()
    server = clone_state(initial)
    client_bn = {s: {key: server[key].clone() for key in local_keys}
                 for s in subjects} if local_keys else {}
    optimizers, schedulers = _optimizer_bundles(model, subjects, config['rounds'])
    if any(schedulers[s].total_steps != int(config['rounds']) for s in subjects):
        raise RuntimeError('A client OneCycle scheduler does not match configured rounds')
    generators = {s: order_generator(config['seed'], s) for s in subjects}
    template = communication_template(server, local_keys, subjects)
    best_score, best_round = -1.0, 0
    history, round_communication = [], []

    rounds_to_run = int(config['rounds'] if round_limit is None else round_limit)
    if rounds_to_run < 1 or rounds_to_run > int(config['rounds']):
        raise ValueError(f'Invalid round_limit={round_limit} for configured {config["rounds"]} rounds')
    for round_number in range(1, rounds_to_run + 1):
        if device == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        incoming_server = clone_state(server)
        states, client_stats = [], {}
        for subject in subjects:
            if local_keys:
                model_state = apply_local_state(server, client_bn[subject], local_keys)
            else:
                model_state = server
            model.load_state_dict(model_state, strict=True)
            optimizer = optimizers[subject]
            scheduler = schedulers[subject]
            optimizer.load_state_dict(optimizer.state_dict())
            lr_used = float(optimizer.param_groups[0]['lr'])
            train_stats = train_pass(model, optimizer,
                                     fold['clients'][subject]['train'],
                                     generators[subject], device)
            scheduler.step()
            updated = clone_state(model.state_dict())
            states.append(updated)
            if local_keys:
                client_bn[subject] = {key: updated[key].clone() for key in local_keys}
            client_stats[str(subject)] = {
                'train': train_stats, 'lr_used': lr_used,
                'windows': len(fold['clients'][subject]['train']['y']),
            }

        if local_keys:
            server = weighted_state_average(states, counts, local_keys, server)
            bn_average = weighted_state_average(states, counts)
            source_reference = clone_state(server)
            for key in local_keys:
                source_reference[key] = bn_average[key].clone()
        else:
            server = weighted_state_average(states, counts)
            source_reference = clone_state(server)

        # Optional read-only observer sees the production inputs and outputs.
        # It runs after this round's aggregation and before any later round.
        if aggregation_observer is not None:
            aggregation_observer(
                round_number=round_number, method=method,
                incoming_server=incoming_server, client_states=states,
                subject_ids=subjects,
                observed_windows=[len(fold['clients'][s]['train']['y'])
                                  for s in subjects],
                manifest_counts=fold['counts']['client_windows'],
                outgoing_server=clone_state(server),
                client_bn={str(s): clone_state(v) for s, v in client_bn.items()},
                source_reference=clone_state(source_reference),
                local_bn_keys=sorted(local_keys))

        validation_state = (apply_local_state(server, source_reference, local_keys)
                            if local_keys else server)
        model.load_state_dict(validation_state, strict=True)
        validation, _ = evaluate_part(model, fold['validation_ideal'], device)
        score = validation['macro_f1']
        if method == 'fedavg':
            up = len(subjects) * template['model_state_bytes']
            down = len(subjects) * template['model_state_bytes']
            bn_reference_up = 0
        else:
            up = len(subjects) * template['shared_state_bytes_per_client']
            bn_reference_up = len(subjects) * template['local_bn_state_bytes_per_client']
            down = len(subjects) * template['shared_state_bytes_per_client']
        comm = {
            'round': round_number, 'server_to_clients_bytes': down,
            'clients_to_server_shared_bytes': up,
            'source_bn_reference_client_to_server_bytes': bn_reference_up,
            'actual_protocol_bytes': down + up + bn_reference_up,
        }
        round_communication.append(comm)
        row = {
            'round': round_number, 'source_validation_ideal': validation,
            'clients': client_stats, 'samples_this_round': sum(counts),
            'seconds': time.perf_counter() - started,
            'peak_cuda_allocated_mb': torch.cuda.max_memory_allocated(device) / 2**20
                                      if device == 'cuda' else 0.0,
            'communication': comm,
            'source_reference': {
                'rule': 'sample-weighted average of each source client BN state',
                'weights_by_train_windows': {str(s): int(c) for s, c in zip(subjects, counts)},
                'local_bn_keys': sorted(local_keys),
                'bn_bytes_per_client': template['local_bn_state_bytes_per_client'],
                'aggregate_reference_state_digest': state_digest(
                    {k: source_reference[k] for k in local_keys}) if local_keys else None,
            } if local_keys else None,
            'client_update_norms_shared': {
                str(subject): _update_l2(incoming_server, state, local_keys)
                for subject, state in zip(subjects, states)},
            'client_update_norms_local_bn': {
                str(subject): _update_l2(
                    {key: incoming_server[key] for key in local_keys},
                    {key: state[key] for key in local_keys}) if local_keys else 0.0
                for subject, state in zip(subjects, states)},
            'aggregate_update_norm': _update_l2(incoming_server, server, local_keys),
        }
        history.append(row)
        if score > best_score:
            best_score, best_round = score, round_number
            atomic_torch(output / 'best.pt', {
                'method': method, 'server': clone_state(server),
                'client_bn': {str(s): clone_state(v) for s, v in client_bn.items()},
                'source_reference': clone_state(source_reference),
                'round': round_number, 'source_validation_macro_f1': score,
                'local_bn_keys': sorted(local_keys), 'config': config,
                'mean': fold['mean'], 'std': fold['std'],
            })
        _save_federated_state(output / 'latest.pt', method, round_number,
            server, client_bn, source_reference, optimizers, schedulers,
            generators, history, config, fold)
        save_jsonl(output / 'rounds.jsonl', row)
        if heartbeat is not None:
            atomic_json(heartbeat, {'round': round_number, 'method': method,
                'fold': fold['test_subject'], 'pid': os.getpid(), 'updated': time.time()})
        print(f"fold{fold['test_subject']} {method} round{round_number}/{config['rounds']} "
              f"source_ideal_f1={score:.5f}", flush=True)

    best = torch.load(output / 'best.pt', map_location='cpu', weights_only=False)
    if local_keys:
        eval_state = apply_local_state(best['server'], best['source_reference'], local_keys)
    else:
        eval_state = best['server']
    model.load_state_dict(eval_state, strict=True)
    source_val, _ = evaluate_part(
        model, fold['validation_ideal'], device,
        _tensor_metrics_path(output, 'source_validation_ideal.npz'))
    known = {}
    if evaluate_known_self:
        for subject in subjects:
            client_state = apply_local_state(best['server'], best['client_bn'][str(subject)], local_keys) if local_keys else best['server']
            model.load_state_dict(client_state, strict=True)
            known[str(subject)] = _record_client_metrics(model, fold, subject, output, device)

    actual_bytes = sum(item['actual_protocol_bytes'] for item in round_communication)
    reference_delivery = template['local_bn_state_bytes_per_client'] if local_keys else 0
    communication = {
        'rule': 'full state exchange for FedAvg; shared state exchange for FedBN',
        'model_state_bytes': template['model_state_bytes'],
        'shared_state_bytes_per_client': template['shared_state_bytes_per_client'],
        'local_bn_state_bytes_per_client': template['local_bn_state_bytes_per_client'],
        'rounds': round_communication,
        'actual_protocol_bytes': actual_bytes,
        'source_reference': {
            'rule': 'sample-weighted client BN buffers, client-to-server once per round',
            'local_bn_keys': sorted(local_keys),
            'bytes_per_client_upload': template['local_bn_state_bytes_per_client'],
            'client_count': len(subjects),
            'uplink_bytes_total': sum(x['source_bn_reference_client_to_server_bytes']
                                      for x in round_communication),
            'one_unseen_endpoint_reference_delivery_bytes': reference_delivery,
            'delivery_is_deployment_cost_not_a_target_evaluation': True,
        } if local_keys else None,
    }
    result = {
        'method': method, 'fold': fold['test_subject'],
        'validation_subject': fold['validation_subject'],
        'client_count': len(subjects), 'rounds': config['rounds'],
        'rounds_executed': rounds_to_run,
        'client_scheduler_total_steps': {str(s): int(schedulers[s].total_steps)
                                         for s in subjects},
        'best_round': best_round, 'selection_metric': 'source_validation_ideal_macro_f1',
        'source_validation_ideal': source_val, 'known_client_self': known,
        'history': history, 'communication': communication,
        'target_evaluations': 0,
        'source_bn_reference_rule': communication['source_reference'],
    }
    atomic_json(output / 'communication.json', communication)
    atomic_json(output / 'metrics.json', result)
    return result


def _missing_self_count(fold):
    return sum(fold['clients'][s]['known_self'] is None for s in fold['client_subjects'])
