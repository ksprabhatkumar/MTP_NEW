"""Paired source-only FedAvg smoke for receiver-local and cross-sensor residual repair."""
import argparse
from functools import partial
import time

import torch

from . import common
from .data import load_fold
from .physical_fedavg_smoke import run
from .remaining_queue_utils import verify_source_isolation
from experiments.t10_temporal.model import TemporalFactorial

OUTPUT = common.ROOT / 'results/o3_residual_fedavg_smoke_ws_r1'
ARMS = ('local_repair','graph_repair')


def make(initial, device, *, arm):
    model = TemporalFactorial(arm,'ssm').to(device)
    model.load_state_dict(initial, strict=True)
    return model


@torch.no_grad()
def probe(model, x):
    model.eval()
    a = torch.ones(x.shape[0],9,dtype=torch.bool,device=x.device)
    changed = x.clone()
    changed[:,:,1] += 1
    def delta():
        def inspect(inputs):
            _, _, d = model(inputs,a,return_diagnostics=True)
            if torch.count_nonzero(d['correction']):
                raise ValueError('Expected zero initial residual correction')
            return d['message'][:,:,0]
        return (inspect(changed)-inspect(x)).abs().max().item()
    active = delta()
    a[:,1] = False
    if not (0 <= active < float('inf')) or (active > 0) != (model.arm=='graph_repair') or delta() != 0:
        raise ValueError(f'Unexpected sender influence for {model.arm}: {active}')
    return dict(message_delta=active, masked_delta=0, initial_correction_zero=True)


def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    with common.queue_lock(common.ROOT/'results/.t11_device.lock'):
        OUTPUT.mkdir(exist_ok=False)
        start = time.monotonic()
        try:
            common.configure('cuda')
            fold = load_fold(2,'mag_dot')
            isolation = verify_source_isolation(fold,2)
            if not isolation['passed']:
                raise RuntimeError(isolation['errors'])
            common.atomic_json(OUTPUT/'manifest.json',dict(source=fold['fold_fingerprint'],isolation=isolation,
                fold=2,seed=13,arms=ARMS,loss='clean_ce',schedule_rounds=31,method='fedavg'))
            rows = {}
            for arm in ARMS:
                dest=OUTPUT/arm
                dest.mkdir()
                row=run(fold,dest,model_factory=partial(make,arm=arm),edge_probe=probe)
                latest=torch.load(dest/'latest.pt',map_location='cpu',weights_only=False)
                norm=latest['server']['repair_output.weight'].norm().item()
                if not 0 < norm < float('inf'):
                    raise ValueError(f'Residual projection failed to update for {arm}')
                rows[arm]=dict(row,projection_norm=norm)
                common.atomic_json(dest/'receipt.json',rows[arm])
            if rows[ARMS[0]]['initial_digest'] != rows[ARMS[1]]['initial_digest']:
                raise ValueError('Initialization differs')
            common.atomic_json(OUTPUT/'smoke_audit.json',dict(passed=True,arms=rows,full_jobs=0,
                elapsed_seconds=time.monotonic()-start,target_evaluations=0))
        except Exception as exc:
            common.atomic_json(OUTPUT/'failure.json',dict(error=repr(exc)))
            raise


if __name__=='__main__':
    main()
