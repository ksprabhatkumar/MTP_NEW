"""Smoke-only control for assignment of BN similarity weights to specific peers."""
import argparse
import json
import time

import numpy as np
import torch

from . import common
from .uniform_peer_smoke import _smoke
from .uniform_peer_full import OUTPUT as UNIFORM
from .rms_personalized_queue import check_receipt
from experiments.t11_core_confirmation.common import atomic_json, queue_lock

OUTPUT = common.ROOT / 'results/fedhealth2_permuted_peer_smoke_ws_r1'
PERMUTATION_SEED = 1


def reassign(weights, subjects, permutation_seed=PERMUTATION_SEED):
    n = len(subjects)
    if n < 3 or subjects != sorted(set(subjects)) or weights.shape != (n, n):
        raise ValueError('Invalid peer identities or matrix')
    if not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError('Invalid peer weights')
    np.testing.assert_array_equal(weights.diagonal(), np.full(n, .5))
    np.testing.assert_allclose(weights.sum(1), 1, atol=1e-12, rtol=0)
    out = weights.copy()
    mapping = {}
    for i, subject in enumerate(subjects):
        peers = [j for j in range(n) if j != i]
        sources = peers.copy()
        rng = np.random.Generator(np.random.PCG64([permutation_seed, subject]))
        # Sattolo shuffle: a single cycle on the non-self sender positions.
        for j in range(len(sources)-1, 0, -1):
            k = int(rng.integers(j))
            sources[j], sources[k] = sources[k], sources[j]
        out[i, peers] = weights[i, sources]
        mapping[subject] = {subjects[j]: subjects[k] for j, k in zip(peers, sources)}
    if np.array_equal(out, weights):
        raise ValueError('Control did not change any effective peer assignment')
    return out, mapping


def audit_receivers(ctx, senders):
    for i, subject in enumerate(ctx['subjects']):
        for key, own in senders[i].items():
            expected = own
            if key in ctx['trainable_keys']:
                terms = [s[key].double() * float(ctx['weights'][i, j]) for j, s in enumerate(senders)]
                expected = torch.stack(terms).sum(0).to(own.dtype)
            torch.testing.assert_close(ctx['client_states'][subject][key], expected, rtol=0, atol=0)


def confirm_checkpoint_pairs():
    receipt = json.loads((UNIFORM / 'stage_audit.json').read_text())
    check_receipt(receipt)
    pairs = []
    for row in receipt['jobs']:
        name = f"fold_{row['fold']:02d}_seed_{row['seed']}"
        path = UNIFORM / 'jobs' / name
        for file in ('best.pt', 'latest.pt'):
            saved = torch.load(path / file, map_location='cpu', weights_only=False)
            cfg = saved['config']
            if (saved['round'], cfg['fold'], cfg['seed'], cfg['method']) != (
                    31, row['fold'], row['seed'], 'uniform_peer'):
                raise ValueError(f'Unexpected checkpoint identity: {path / file}')
            if [r['round'] for r in saved['history']] != list(range(1, 32)):
                raise ValueError(f'Incomplete history: {path / file}')
            del saved
        pairs.append(name)
    return pairs


def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    with queue_lock(common.ROOT / 'results/.t11_device.lock'):
        OUTPUT.mkdir(exist_ok=False)
        start = time.monotonic()
        try:
            atomic_json(OUTPUT / 'checkpoint_inventory.json', dict(pairs=confirm_checkpoint_pairs()))
            common.configure('cuda')
            atomic_json(OUTPUT / 'config.json', dict(fold=2, seed=13, schedule_rounds=31,
                        smoke_rounds=5, permutation_seed=PERMUTATION_SEED, warmup=3,
                        representation='mag_dot', full_authorized=False))
            receipt = _smoke(OUTPUT, peer_mapping=reassign, receiver_audit=audit_receivers)
            atomic_json(OUTPUT / 'smoke_audit.json', dict(receipt, elapsed_seconds=time.monotonic()-start))
        except Exception as exc:
            atomic_json(OUTPUT / 'failure.json', dict(error=repr(exc)))
            raise


if __name__ == '__main__':
    main()
