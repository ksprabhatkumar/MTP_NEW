"""Round-boundary exact recovery diagnostic using the 31-round scheduler."""
import json
import sys
from pathlib import Path

import torch

from .common import (ROOT, atomic_json, atomic_torch, clone_state, configure,
                     initial_state, make_model, optimizer_for, scheduler_for,
                     order_generator, restore_rng, rng_state, seed_all)
from .data import load_fold
from .gpu_recovery import do_round, snapshot
from .compare import exact_equal
from .remaining_queue_utils import verify_source_isolation


def main(out, fold_id=2, seed=13):
    fold_id, seed = int(fold_id), int(seed)
    out = Path(out).resolve()
    if out.exists():
        raise FileExistsError(out)
    configure('cuda')
    out.mkdir(parents=True)
    fold = load_fold(fold_id)
    isolation = verify_source_isolation(fold, fold_id)
    if not isolation['passed']:
        raise RuntimeError(f'Source isolation failed: {isolation["errors"]}')
    subjects = [fold['client_subjects'][0], fold['client_subjects'][3]]
    clients = {}
    for subject, n in zip(subjects, (3, 5)):
        part = fold['clients'][subject]['train']
        clients[subject] = {key: (value[:n].clone() if isinstance(value, torch.Tensor)
                                  else value[:n].copy()) for key, value in part.items()}
    counts = [3, 5]
    initial = initial_state(seed)
    results = {}
    for method in ('fedavg', 'fedbn'):
        seed_all(31000 + seed)
        model = make_model(initial, 'cuda')
        from summer_o3_federation import local_normalization_keys
        keys = local_normalization_keys(model) if method == 'fedbn' else frozenset()
        server = clone_state(initial)
        bn = {s: {k: server[k].clone() for k in keys} for s in subjects} if keys else {}
        opts = {s: optimizer_for(model) for s in subjects}
        scheds = {s: scheduler_for(opts[s], 31) for s in subjects}
        gens = {s: order_generator(seed, s) for s in subjects}
        if any(scheds[s].total_steps != 31 for s in subjects):
            raise RuntimeError(f'{method} scheduler total_steps is not 31')
        server, bn, ref = do_round(model, server, bn, clients, subjects, counts,
                                   opts, scheds, gens, keys, 'cuda')
        saved = snapshot(server, bn, ref, opts, scheds, gens)
        path = out / f'{method}_round1.pt'
        atomic_torch(path, {'round': 1, 'method': method, 'server': server,
            'client_bn': {str(s): v for s, v in bn.items()}, 'source_reference': ref,
            'optimizers': saved['opts'], 'schedulers': saved['scheds'],
            'generators': saved['gens'], 'rng': saved['rng'],
            'scheduler_total_steps': {str(s): scheds[s].total_steps for s in subjects}})
        # Continue uninterrupted through round two.
        server_a, bn_a = clone_state(server), {s: clone_state(v) for s, v in bn.items()}
        server_a, bn_a, ref_a = do_round(model, server_a, bn_a, clients, subjects,
            counts, opts, scheds, gens, keys, 'cuda')
        continuous = snapshot(server_a, bn_a, ref_a, opts, scheds, gens)
        payload = torch.load(path, map_location='cpu', weights_only=False)
        model_b = make_model(initial, 'cuda')
        server_b = clone_state(payload['server'])
        bn_b = {int(s): clone_state(v) for s, v in payload['client_bn'].items()}
        opts_b = {s: optimizer_for(model_b) for s in subjects}
        sched_b = {s: scheduler_for(opts_b[s], 31) for s in subjects}
        gen_b = {s: order_generator(seed, s) for s in subjects}
        for s in subjects:
            opts_b[s].load_state_dict(payload['optimizers'][str(s)])
            sched_b[s].load_state_dict(payload['schedulers'][str(s)])
            gen_b[s].set_state(payload['generators'][str(s)])
        restore_rng(payload['rng'])
        server_b, bn_b, ref_b = do_round(model_b, server_b, bn_b, clients, subjects,
            counts, opts_b, sched_b, gen_b, keys, 'cuda')
        resumed = snapshot(server_b, bn_b, ref_b, opts_b, sched_b, gen_b)
        exact = exact_equal(continuous, resumed)
        results[method] = {'passed': bool(exact), 'rounds': 2,
            'scheduler_total_steps': 31, 'client_windows': dict(zip(map(str, subjects), counts)),
            'checkpoint': path.name, 'checkpoint_bytes': path.stat().st_size,
            'checkpoint_resume_exact': bool(exact)}
        if not exact:
            raise RuntimeError(f'{method} 31-round scheduler recovery mismatch')
    report = {'passed': all(r['passed'] for r in results.values()),
              'device': torch.cuda.get_device_name(0), 'seed': seed,
              'fold': fold_id, 'validation_subject': fold['validation_subject'],
              'model': 'mag_dot/ssm/none_clean', 'methods': results,
              'source_isolation': isolation, 'target_evaluations': 0}
    atomic_json(out / 'receipt.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--fold', type=int, default=2)
    parser.add_argument('--seed', type=int, default=13)
    args = parser.parse_args()
    main(args.output, args.fold, args.seed)
