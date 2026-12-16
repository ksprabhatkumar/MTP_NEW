"""Small CUDA round-boundary recovery for FedAvg and FedBN."""
import json
import sys
from pathlib import Path

import torch
import numpy as np

from .common import (atomic_json, atomic_torch, clone_state, configure,
                     initial_state, make_model, optimizer_for, scheduler_for,
                     order_generator, rng_state, restore_rng, seed_all,
                     state_digest, train_pass, evaluate_part, state_bytes)
from .data import load_fold
from .compare import exact_equal
from summer_o3_federation import (apply_local_state, local_normalization_keys,
                                  weighted_state_average)

ROOT = Path(__file__).resolve().parents[2]


def do_round(model, server, bn, clients, subjects, counts, opts, scheds, gens,
             local_keys, device):
    states = []
    for subject in subjects:
        state = apply_local_state(server, bn[subject], local_keys) if local_keys else server
        model.load_state_dict(state)
        train_pass(model, opts[subject], clients[subject], gens[subject], device)
        scheds[subject].step()
        state = clone_state(model.state_dict())
        states.append(state)
        if local_keys:
            bn[subject] = {k: state[k].clone() for k in local_keys}
    if local_keys:
        server = weighted_state_average(states, counts, local_keys, server)
        avg = weighted_state_average(states, counts)
        reference = clone_state(server)
        for key in local_keys:
            reference[key] = avg[key].clone()
    else:
        server = weighted_state_average(states, counts)
        reference = clone_state(server)
    return server, bn, reference


def snapshot(server, bn, reference, opts, scheds, gens):
    return {'server': clone_state(server),
            'bn': {str(s): clone_state(bn[s]) for s in bn},
            'reference': clone_state(reference),
            'opts': {str(s): opts[s].state_dict() for s in opts},
            'scheds': {str(s): scheds[s].state_dict() for s in scheds},
            'gens': {str(s): gens[s].get_state() for s in gens}, 'rng': rng_state()}


def main(out):
    out = Path(out).resolve()
    if out.exists():
        raise FileExistsError(out)
    configure('cuda')
    fold = load_fold(2)
    subjects = [fold['client_subjects'][0], fold['client_subjects'][3]]
    clients = {}
    for s, n in zip(subjects, (3, 5)):
        part = fold['clients'][s]['train']
        clients[s] = {k: (v[:n].clone() if isinstance(v, torch.Tensor)
                          else v[:n].copy()) for k, v in part.items()}
    counts = [3, 5]
    initial = initial_state()
    results = {}
    out.mkdir(parents=True)
    for method in ('fedavg', 'fedbn'):
        seed_all(13013)
        model = make_model(initial, 'cuda')
        keys = local_normalization_keys(model) if method == 'fedbn' else frozenset()
        server = clone_state(initial)
        bn = {s: {k: server[k].clone() for k in keys} for s in subjects} if keys else {}
        opts = {s: optimizer_for(model) for s in subjects}
        scheds = {s: scheduler_for(opts[s], 4) for s in subjects}
        gens = {s: order_generator(13, s) for s in subjects}
        server, bn, ref = do_round(model, server, bn, clients, subjects, counts,
                                   opts, scheds, gens, keys, 'cuda')
        round1 = snapshot(server, bn, ref, opts, scheds, gens)
        atomic_torch(out / f'{method}_round1.pt', {'round': 1, **round1,
                       'method': method, 'local_bn_keys': sorted(keys)})
        # uninterrupted round two reference
        server2, bn2 = clone_state(server), {s: clone_state(v) for s, v in bn.items()}
        server2, bn2, ref2 = do_round(model, server2, bn2, clients, subjects, counts,
                                      opts, scheds, gens, keys, 'cuda')
        uninterrupted = snapshot(server2, bn2, ref2, opts, scheds, gens)
        val_state = apply_local_state(server2, ref2, keys) if keys else server2
        model.load_state_dict(val_state)
        logits_a = evaluate_part(model, fold['validation_ideal'], 'cuda')[1]
        # Restore checkpoint into fresh state and replay round two.
        payload = torch.load(out / f'{method}_round1.pt', map_location='cpu', weights_only=False)
        model = make_model(initial, 'cuda')
        server2 = clone_state(payload['server']); bn2 = {
            int(s): clone_state(v) for s, v in payload['bn'].items()}
        opts = {s: optimizer_for(model) for s in subjects}
        scheds = {s: scheduler_for(opts[s], 4) for s in subjects}
        for s in subjects:
            opts[s].load_state_dict(payload['opts'][str(s)])
            scheds[s].load_state_dict(payload['scheds'][str(s)])
        gens = {s: order_generator(13, s) for s in subjects}
        for s in subjects:
            gens[s].set_state(payload['gens'][str(s)])
        restore_rng(payload['rng'])
        server2, bn2, ref2 = do_round(model, server2, bn2, clients, subjects, counts,
                                      opts, scheds, gens, keys, 'cuda')
        resumed = snapshot(server2, bn2, ref2, opts, scheds, gens)
        val_state = apply_local_state(server2, ref2, keys) if keys else server2
        model.load_state_dict(val_state)
        logits_b = evaluate_part(model, fold['validation_ideal'], 'cuda')[1]
        checkpoint_exact = exact_equal(uninterrupted, resumed)
        logits_exact = (logits_a.shape == logits_b.shape
                        and logits_a.dtype == logits_b.dtype
                        and np.array_equal(logits_a, logits_b))
        exact = checkpoint_exact and logits_exact
        results[method] = {'rounds': 2, 'resume_exact': bool(exact),
            'checkpoint_state_equal': bool(checkpoint_exact),
            'validation_logits_equal': bool(logits_exact),
            'checkpoint': f'{method}_round1.pt',
            'checkpoint_bytes': (out / f'{method}_round1.pt').stat().st_size,
            'local_bn_keys': sorted(keys), 'target_evaluated': False}
        if not exact:
            raise RuntimeError(f'GPU recovery mismatch for {method}')
    report = {'passed': all(x['resume_exact'] for x in results.values()),
              'device': torch.cuda.get_device_name(0),
              'model': 'mag_dot/ssm/none_clean', 'client_windows': dict(zip(map(str, subjects), counts)),
              'methods': results, 'scope': 'GPU round-boundary recovery',
              'target_evaluated': False}
    atomic_json(out / 'receipt.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    requested = Path(sys.argv[1]).resolve()
    existed_before = requested.exists()
    try:
        main(requested)
    except BaseException as error:
        if not existed_before:
            requested.mkdir(parents=True, exist_ok=True)
            atomic_json(requested / 'failure.json', {
                'passed': False, 'error': repr(error),
                'device': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                'preserved_partial_artifacts': sorted(p.name for p in requested.iterdir()),
            })
        raise
