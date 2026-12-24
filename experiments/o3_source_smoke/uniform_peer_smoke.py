"""Five-round workstation smoke for the matched uniform-peer control."""
import argparse
import json
import time

import numpy as np
import torch

from . import common
from .data import load_fold
from .fedhealth2_personalized import (
    _ctx_exact, _evaluate_personalized, _load_context, _new_context, _round_step,
    _snapshot_context,
)
from experiments.t11_core_confirmation.common import atomic_json, atomic_torch, queue_lock

OUTPUT = common.ROOT / 'results/fedhealth2_uniform_peer_smoke_ws_r2'
REFERENCE = common.ROOT / 'results/fedhealth2_personalized_ws_r4/jobs/fold_02_seed_13'


def uniform_weights(n):
    if n < 2:
        raise ValueError('At least two clients required')
    weights = np.full((n, n), 0.5 / (n - 1), dtype=np.float64)
    np.fill_diagonal(weights, 0.5)
    return weights


def audit_round_four(ctx, senders):
    # Verify the peer-mean identity before rounding, then verify the stored
    # tensor bit for bit using the specified sender order and coefficients.
    for i, subject in enumerate(ctx['subjects']):
        received = ctx['client_states'][subject]
        for key, own in senders[i].items():
            if key in ctx['trainable_keys']:
                peers = torch.stack([s[key].double() for j, s in enumerate(senders) if j != i])
                ideal = 0.5 * own.double() + 0.5 * peers.mean(0)
                peer_weight = 0.5 / len(peers)
                terms = [state[key].double() * (0.5 if j == i else peer_weight)
                         for j, state in enumerate(senders)]
                weighted = torch.stack(terms).sum(0)
                torch.testing.assert_close(weighted, ideal, rtol=1e-7, atol=1e-12)
                torch.testing.assert_close(received[key], weighted.to(own.dtype), rtol=0, atol=0,
                                           msg=lambda m: f'Round 4 client {subject}, {key}: {m}')
            elif not torch.equal(received[key], own):
                raise ValueError(f'Client {subject} changed local state {key}')


def _smoke(output, *, peer_mapping=None, receiver_audit=audit_round_four):
    fold = load_fold(2, 'mag_dot')
    reference = _new_context(fold, 13)
    manifest = dict(fold=2, seed=13, validation_subject=fold['validation_subject'],
                    client_subjects=reference['subjects'], source_access=fold['access_log'],
                    initial_state_sha256=common.state_digest(reference['initial']),
                    counts=fold['counts'], normalization=fold['normalization'],
                    target_evaluations=0, heldout_test_npz_opened=False)
    atomic_json(output / 'source_manifest.json', manifest)
    if manifest != json.loads((REFERENCE / 'source_manifest.json').read_text()):
        raise ValueError('Source manifest differs from the r4 reference')
    np.savez(output / 'normalization.npz', mean=fold['mean'].numpy(), std=fold['std'].numpy())
    for r in (1, 2, 3):
        _round_step(reference, r)
    warm = _snapshot_context(reference)
    del reference
    archived = json.loads((REFERENCE / 'client_weights.json').read_text())
    np.testing.assert_array_equal(warm['weight_matrix'], archived['weights'])
    ctx = _new_context(fold, 13)
    if len(ctx['subjects']) != 15 or ctx['subjects'] != archived['subjects']:
        raise ValueError('Client identities differ')
    for r in (1, 2, 3, 4, 5):
        stats = _round_step(ctx, r, aggregation_audit=receiver_audit if r == 4 else None)
        common.save_jsonl(output / 'rounds.jsonl', dict(round=r, client_train=stats))
        if r == 3:
            checks = _ctx_exact(warm, _snapshot_context(ctx))
            if not all(checks.values()):
                raise RuntimeError(f'Warm-up parity failed: {checks}')
            atomic_json(output / 'warmup_audit.json', dict(passed=True, comparisons=checks))
            del warm
            if peer_mapping is None:
                ctx['weights'] = uniform_weights(15)
            else:
                ctx['weights'], mapping = peer_mapping(ctx['weights'], ctx['subjects'])
                atomic_json(output / 'peer_assignment.json', mapping)
            ctx['distances'] = None
            atomic_json(output / 'weights.json', dict(subjects=ctx['subjects'], weights=ctx['weights'].tolist()))
        if r == 4:
            atomic_torch(output / 'round4.pt', _snapshot_context(ctx))
    final = _snapshot_context(ctx)
    atomic_torch(output / 'latest.pt', final)
    original = output / 'predictions'
    scores, _ = _evaluate_personalized(ctx, original)
    _load_context(ctx, torch.load(output / 'round4.pt', map_location='cpu', weights_only=False))
    _round_step(ctx, 5)
    recovery = _ctx_exact(final, _snapshot_context(ctx))
    if not all(recovery.values()):
        raise RuntimeError(f'Round-five recovery failed: {recovery}')
    replay = output / 'replay'
    _evaluate_personalized(ctx, replay)
    files = sorted(original.glob('*.npz'))
    expected = {f'client_{s:02d}.npz' for s in ctx['subjects'] if fold['clients'][s]['known_self'] is not None}
    if not expected or any({p.name for p in d.glob('*.npz')} != expected for d in (original, replay)):
        raise RuntimeError('Incomplete known-client replay')
    for path in files:
        with np.load(path, allow_pickle=False) as first, np.load(replay / path.name, allow_pickle=False) as second:
            if set(first.files) != set(second.files):
                raise RuntimeError('Replay archive fields differ')
            for key in first.files:
                np.testing.assert_array_equal(first[key], second[key])
    return dict(passed=True, rounds=5, warmup_checks=checks, round4_receivers_verified=15,
                recovery=recovery, clients_replayed=len(files), scores=scores,
                full_jobs_started=0, target_evaluations=0)


def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    with queue_lock(common.ROOT / 'results/.t11_device.lock'):
        OUTPUT.mkdir(parents=True, exist_ok=False)
        started = time.monotonic()
        try:
            common.configure('cuda')
            atomic_json(OUTPUT / 'config.json', dict(fold=2, seed=13, representation='mag_dot',
                        schedule_rounds=31, smoke_rounds=5, warmup=3, self_weight=0.5,
                        peer_rule='uniform', full_authorized=False))
            receipt = _smoke(OUTPUT)
            receipt['elapsed_seconds'] = time.monotonic() - started
            receipt['artifact_bytes_before_receipt'] = sum(p.stat().st_size for p in OUTPUT.rglob('*') if p.is_file())
            atomic_json(OUTPUT / 'smoke_audit.json', receipt)
        except Exception as exc:
            atomic_json(OUTPUT / 'failure.json', dict(error=repr(exc), elapsed_seconds=time.monotonic()-started))
            raise


if __name__ == '__main__':
    main()
