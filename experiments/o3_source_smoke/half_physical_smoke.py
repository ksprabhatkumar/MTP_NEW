"""Source-only FedAvg engineering smoke with half-strength physical messages."""
import argparse
import time
import torch

from . import common
from .physical_fedavg_smoke import physical_model, run
from .remaining_queue_utils import verify_source_isolation
from .data import load_fold

OUTPUT = common.ROOT / 'results/o3_half_physical_fedavg_smoke_ws_r1'


def half_model(initial, device):
    model = physical_model(initial, device)
    model.physical_message_scale = 0.5
    return model


@torch.no_grad()
def verify_scale(x, a, device):
    initial = common.initial_state(13)
    model = half_model(initial, device).eval()
    control = common.make_model(initial, device).eval()
    observed = []
    handle = model.encoder.register_forward_pre_hook(lambda module, args: observed.append(args[1].clone()))
    try:
        for scale in (1., .5, 0.):
            model.physical_message_scale = scale
            local = model.local_encode(x,a)
    finally:
        handle.remove()
    if not observed[0].any() or observed[2].any():
        raise ValueError('Invalid full or zero physical adjacency')
    torch.testing.assert_close(observed[1], observed[0]*.5, rtol=0, atol=0)
    torch.testing.assert_close(local, control.local_encode(x,a), rtol=0, atol=0)


def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    with common.queue_lock(common.ROOT/'results/.t11_device.lock'):
        OUTPUT.mkdir(exist_ok=False)
        started = time.monotonic()
        try:
            common.configure('cuda')
            fold = load_fold(2,'mag_dot')
            isolation = verify_source_isolation(fold,2)
            if not isolation['passed']:
                raise RuntimeError(isolation['errors'])
            part = fold['validation_ideal']
            verify_scale(part['x'][:4].cuda(),part['a'][:4].cuda(),'cuda')
            common.atomic_json(OUTPUT/'config.json', dict(fold=2, seed=13, method='fedavg',
                schedule_rounds=31, physical_message_scale=.5, loss='clean_ce',
                source=fold['fold_fingerprint'], isolation=isolation))
            result = run(fold,OUTPUT,model_factory=half_model)
            common.atomic_json(OUTPUT/'smoke_audit.json',dict(result,scale_gate_passed=True,
                physical_message_scale=.5,elapsed_seconds=time.monotonic()-started))
        except Exception as exc:
            common.atomic_json(OUTPUT/'failure.json',dict(error=repr(exc)))
            raise


if __name__=='__main__':
    main()
