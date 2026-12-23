"""Profile a fixed source batch. This entry point cannot launch the training queue."""
import argparse
import sys
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch
from torch.nn import functional as F

from . import tri_har_rms as run


@contextmanager
def timed(rows, name):
    torch.cuda.synchronize()
    start = perf_counter()
    yield
    torch.cuda.synchronize()
    rows[name] = perf_counter() - start


def to_cpu(value):
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: to_cpu(v) for k, v in value.items()}
    if isinstance(value, list):
        return [to_cpu(x) for x in value]
    return value


def trial(name, batch, original):
    run.seed_everything(13)
    model = run._model(dict(model=name, seed=13), 'cuda').train()
    opt, _ = run._optimizer(model, 31)
    opt.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats()
    times = {}
    with timed(times, 'copy_and_cast'):
        x = run._input(name, batch['x'], 'cuda')
        a = batch['a'].cuda()
        y = batch['y'].cuda()
    with timed(times, 'forward_and_loss'):
        logits, _ = model(x, a)
        loss = F.cross_entropy(logits, y)
        if not torch.isfinite(loss):
            raise FloatingPointError(name)
    with timed(times, 'backward_and_clip'):
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), run.CLIP, error_if_nonfinite=True)
    with timed(times, 'adam'):
        opt.step()
    with timed(times, 'parameter_finiteness'):
        finite = (all(torch.isfinite(p).all() for p in model.parameters())
                  if original else run._parameters_finite(model))
        if not finite:
            raise FloatingPointError(name)
    return (dict(seconds=times, peak_bytes=torch.cuda.max_memory_allocated()),
            dict(model=run._state_cpu(model), optimizer=to_cpu(opt.state_dict()),
                 logits=logits.detach().cpu(), rng=run.rng_state()))


def profile(output, test_activation_memory=False):
    output.mkdir(parents=True, exist_ok=False)
    run.configure('cuda')
    torch.backends.cudnn.deterministic = True
    run.verify_sources()
    data = run.build_fold(2)['train']
    order = torch.randperm(len(data['y']), generator=torch.Generator().manual_seed(10013))
    batch = {k: data[k][order[:64]] for k in ('x', 'a', 'y')}
    with run.queue_lock(run.ROOT / 'results/.t11_device.lock'):
        for name in run.MODELS:
            old, reference = trial(name, batch, True)
            new, candidate = trial(name, batch, False)
            checks = {k: run._equal(reference[k], candidate[k]) for k in reference}
            run.atomic_json(output / f'{name}.json', dict(original=old, candidate=new,
                exact=checks, gpu=torch.cuda.get_device_name(), batch_size=64,
                target_evaluations=0, scope='single batch per implementation; cold/warm effects possible'))
            if not all(checks.values()):
                raise RuntimeError(f'{name} parity failed: {checks}')
            if test_activation_memory and name == 'trihar_locwise':
                # Isolated diagnostic: keep the original chunk boundaries and
                # store activations. Recomputed BatchNorm buffers may differ.
                module = sys.modules['_t13_tri.models.tri_har_locwise']
                with patch.object(module, 'checkpoint', lambda fn, x, **kwargs: fn(x)):
                    variant, saved = trial(name, batch, False)
                parity = {k: run._equal(candidate[k], saved[k]) for k in candidate}
                changed = [k for k in saved['model']
                           if not run._equal(candidate['model'][k], saved['model'][k])]
                run.atomic_json(output / 'saved_activations.json', dict(
                    trial=variant, exact=parity, changed_state_keys=changed,
                    production_enabled=False))
                if not all(parity.values()):
                    raise RuntimeError('Saved-activation candidate failed exact parity')
            del reference, candidate


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--test-activation-memory', action='store_true')
    args = parser.parse_args()
    profile(args.output, args.test_activation_memory)
