"""Two source-only FedAvg rounds on the fixed physical graph, fold 2 seed 13."""
import argparse
import time

import numpy as np
import torch

from . import common
from .compare import exact_equal
from .data import load_fold
from .gpu_recovery import do_round, snapshot
from summer_o3_federation import local_normalization_keys, weighted_state_average
from .remaining_queue_utils import verify_source_isolation
from experiments.t10_temporal.model import TemporalFactorial
from experiments.t11_core_confirmation.common import atomic_json, atomic_torch, queue_lock

OUTPUT = common.ROOT / 'results/o3_physical_fedavg_smoke_ws_r1'


def physical_model(initial, device):
    # This T11 arm name selects fixed physical spatial mixing. The trainer
    # supplies ordinary clean CE and never calls the T11 robust objective.
    model = TemporalFactorial('physical_robust', 'ssm').to(device)
    model.load_state_dict(initial, strict=True)
    return model


@torch.no_grad()
def verify_edges(model, x):
    model.eval()
    edges = model.physical.clone()
    edges.fill_diagonal_(0)
    receiver, sender = (edges > 0).nonzero()[0].tolist()
    a = torch.ones(x.shape[0], 9, dtype=torch.bool, device=x.device)
    perturbed = x.clone()
    perturbed[:,:,sender] += 1
    def delta():
        return (model.local_encode(x,a)[:,:,receiver] -
                model.local_encode(perturbed,a)[:,:,receiver]).abs().max().item()
    active = delta()
    a[:,sender] = False
    if not np.isfinite(active) or active <= 0 or delta() != 0:
        raise ValueError('Physical edge or unavailable-sender isolation failed')
    return dict(receiver=receiver, sender=sender, active_delta=active, masked_delta=0)


def run(fold, output, device='cuda', *, local_bn=False, model_factory=physical_model, edge_probe=verify_edges):
    subjects = sorted(fold['client_subjects'])
    clients = {s:fold['clients'][s]['train'] for s in subjects}
    counts = [len(clients[s]['y']) for s in subjects]
    initial = common.initial_state(13)
    common.seed_all(13)
    model = model_factory(initial, device)
    edge = edge_probe(model, clients[subjects[0]]['x'][:4].to(device))
    opts = {s:common.optimizer_for(model) for s in subjects}
    sched = {s:common.scheduler_for(opts[s],31) for s in subjects}
    gens = {s:common.order_generator(13,s) for s in subjects}
    keys = local_normalization_keys(model) if local_bn else frozenset()
    if local_bn and not keys:
        raise RuntimeError('FedBN requires local normalization state')
    bn_initial = {s:{k:initial[k].clone() for k in keys} for s in subjects} if local_bn else {}
    def advance(server, client_bn):
        updated, bn, ref = do_round(model, server, client_bn, clients, subjects, counts, opts, sched,
                                    gens, keys, device)
        if local_bn:
            average = weighted_state_average([bn[s] for s in subjects], counts)
            for k in keys:
                if not torch.equal(updated[k],initial[k]) or not torch.equal(ref[k],average[k]):
                    raise RuntimeError(f'FedBN local/reference check failed for {k}')
        return snapshot(updated, bn, ref, opts, sched, gens)
    def advance_saved(saved):
        return advance(saved['server'], {int(s):v for s,v in saved['bn'].items()})
    first = advance(initial, bn_initial)
    atomic_torch(output/'round1.pt', first)
    second = advance_saved(first)
    atomic_torch(output/'latest.pt', second)
    model.load_state_dict(second['reference'])
    scores, logits = common.evaluate_part(model, fold['validation_ideal'], device, output/'source_ideal.npz')
    first = torch.load(output/'round1.pt', map_location='cpu', weights_only=False)
    for s in subjects:
        opts[s].load_state_dict(first['opts'][str(s)])
        sched[s].load_state_dict(first['scheds'][str(s)])
        gens[s].set_state(first['gens'][str(s)])
    common.restore_rng(first['rng'])
    replay = advance_saved(first)
    expected = torch.load(output/'latest.pt', map_location='cpu', weights_only=False)
    # Deserialize replay to CPU as well so nested optimizer tensors are comparable.
    atomic_torch(output/'round2_replay.pt', replay)
    actual = torch.load(output/'round2_replay.pt', map_location='cpu', weights_only=False)
    if not exact_equal(expected, actual):
        raise ValueError('Round-two recovery state differs')
    model.load_state_dict(actual['reference'])
    _, reproduced = common.evaluate_part(model, fold['validation_ideal'], device)
    np.testing.assert_array_equal(logits, reproduced)
    return dict(passed=True, rounds=2, counts=dict(zip(subjects,counts)), edge=edge,
                method='fedbn' if local_bn else 'fedavg', local_bn_keys=sorted(keys),
                recovered_exactly=True, prediction_replay_exact=True, source_ideal=scores,
                initial_digest=common.state_digest(initial), full_jobs=0, target_evaluations=0)


def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    with queue_lock(common.ROOT/'results/.t11_device.lock'):
        OUTPUT.mkdir(exist_ok=False)
        start = time.monotonic()
        try:
            common.configure('cuda')
            fold = load_fold(2,'mag_dot')
            isolation = verify_source_isolation(fold,2)
            if not isolation['passed']:
                raise ValueError(isolation['errors'])
            atomic_json(OUTPUT/'manifest.json',dict(fold=2, seed=13, source=fold['fold_fingerprint'],
                        isolation=isolation, counts=fold['counts'], method='fedavg',
                        spatial='physical', loss='clean_ce', schedule_rounds=31))
            receipt = run(fold,OUTPUT)
            atomic_json(OUTPUT/'smoke_audit.json',dict(receipt,elapsed_seconds=time.monotonic()-start))
        except Exception as exc:
            atomic_json(OUTPUT/'failure.json',dict(error=repr(exc)))
            raise


if __name__=='__main__':
    main()
