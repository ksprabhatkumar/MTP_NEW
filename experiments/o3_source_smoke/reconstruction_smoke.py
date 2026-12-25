"""Bounded paired source-only optimizer/recovery smoke for masked reconstruction."""
import argparse
import time

import torch
from torch import nn
from torch.nn import functional as F

from . import common
from .data import load_fold
from .fedhealth2_personalized import _exact
from .permuted_peer_full import OUTPUT as PREVIOUS
from .uniform_peer_full import read, check_receipt
from experiments.t11_core_confirmation.common import atomic_json, atomic_torch, queue_lock

OUTPUT = common.ROOT / 'results/ssm_masked_reconstruction_smoke_ws_r1'


def verify_pairs():
    top = read(PREVIOUS / 'stage_audit.json')
    if (top['passed'], top['jobs'], top['rounds'], top['target_evaluations']) != (True, 36, 1116, 0):
        raise ValueError('Invalid permuted-peer completion receipt')
    checked = []
    for assignment in range(1, 5):
        root = PREVIOUS / f'assignment_{assignment}'
        receipt = read(root / 'stage_audit.json')
        check_receipt(receipt)
        for row in receipt['jobs']:
            f, s = row['fold'], row['seed']
            d = root / 'jobs' / f'fold_{f:02d}_seed_{s}'
            best = torch.load(d/'best.pt', map_location='cpu', weights_only=False)
            latest = torch.load(d/'latest.pt', map_location='cpu', weights_only=False)
            for state in (best, latest):
                cfg = state['config']
                if (cfg['permutation_seed'], cfg['fold'], cfg['seed'], cfg['method'], state['round']) != (
                        assignment, f, s, 'permuted_peer', 31):
                    raise ValueError(f'Checkpoint identity failed at {d}')
                if [r['round'] for r in state['history']] != list(range(1,32)):
                    raise ValueError(f'Round history failed at {d}')
            if not _exact(best['client_states'], latest['client_states']):
                raise ValueError(f'Fixed-final model mismatch at {d}')
            checked.append(str(d.relative_to(PREVIOUS)))
            del best, latest
    return checked


class ReconstructionProbe(nn.Module):
    def __init__(self, device, seed=13):
        super().__init__()
        self.backbone = common.make_model(common.initial_state(seed), device)
        self.decoder = nn.Linear(self.backbone.mamba.d_model, 9*5).to(device)

    def forward(self, x, visible):
        temporal = []
        handle = self.backbone.mamba.register_forward_hook(lambda mod, args, out: temporal.append(out))
        try:
            logits, _ = self.backbone(x.masked_fill(~visible[:, None, :, None], 0), visible)
        finally:
            handle.remove()
        return logits, self.decoder(temporal[0]).reshape_as(x)


def hide_one(available, generator):
    if (available.sum(1) < 2).any():
        raise ValueError('Smoke requires two available sensors per selected window')
    index = torch.multinomial(available.float(), 1, generator=generator)
    visible = available.clone()
    visible.scatter_(1, index, False)
    return visible


def run_arm(fold, batch, weight, directory, device="cuda"):
    directory.mkdir()
    model = ReconstructionProbe(device)
    optimizer = common.optimizer_for(model)
    mask_rng = torch.Generator().manual_seed(13001)
    x, a, y = batch
    def step():
        model.train()
        visible = hide_one(a, mask_rng).to(device)
        target = x.to(device)
        logits, recon = model(target, visible)
        hidden = (a.to(device) & ~visible)[:, None, :, None].expand_as(target)
        ce = F.cross_entropy(logits, y.to(device))
        mse = F.mse_loss(recon[hidden], target[hidden])
        loss = ce + weight*mse
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        decoder_grad = model.decoder.weight.grad.norm().item()
        if not torch.isfinite(loss) or ((decoder_grad > 0) != (weight > 0)):
            raise RuntimeError('Invalid loss or decoder gradient')
        nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        return dict(ce=ce.item(), mse=mse.item(), decoder_grad=decoder_grad,
                    hidden_ids=(a.to(device) & ~visible).long().argmax(1).tolist())
    def snapshot():
        return dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                    rng=common.rng_state(), mask_rng=mask_rng.get_state(), weight=weight)
    first = step()
    atomic_torch(directory/'step1.pt', snapshot())
    second = step()
    atomic_torch(directory/'latest.pt', snapshot())
    saved = torch.load(directory/'step1.pt', map_location='cpu', weights_only=False)
    model.load_state_dict(saved['model'])
    optimizer.load_state_dict(saved['optimizer'])
    common.restore_rng(saved['rng'])
    mask_rng.set_state(saved['mask_rng'])
    replay = step()
    expected = torch.load(directory/'latest.pt', map_location='cpu', weights_only=False)
    if second != replay or not _exact(expected, snapshot()):
        raise RuntimeError('Second optimizer step did not reproduce exactly')
    # Bounded deterministic ideal-source validation forward after recovery.
    v = fold['validation_ideal']
    model.eval()
    with torch.inference_mode():
        logits, _ = model(v['x'][:64].to(device), v['a'][:64].to(device))
        logits2, _ = model(v['x'][:64].to(device), v['a'][:64].to(device))
    if not torch.equal(logits, logits2) or not torch.isfinite(logits).all():
        raise RuntimeError('Validation forward failed')
    atomic_torch(directory/'validation.pt', dict(logits=logits.cpu(), labels=v['y'][:64]))
    return [first, second]


def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    with queue_lock(common.ROOT/'results/.t11_device.lock'):
        OUTPUT.mkdir(exist_ok=False)
        start = time.monotonic()
        try:
            atomic_json(OUTPUT/'checkpoint_inventory.json', dict(pairs=verify_pairs()))
            common.configure('cuda')
            fold = load_fold(2, 'mag_dot')
            parts = [fold['clients'][s]['train'] for s in sorted(fold['client_subjects'])]
            # Same small batch in both arms, drawn only from source ideal recordings.
            parts = [{k: p[k][p['a'].sum(1)>=2][:5] for k in ('x','a','y')} for p in parts]
            batch = tuple(torch.cat([p[k] for p in parts])[:64] for k in ('x','a','y'))
            if len(batch[2]) != 64:
                raise ValueError('Insufficient eligible source windows')
            atomic_json(OUTPUT/'protocol.json', dict(fold=2, seed=13, source=fold['fold_fingerprint'],
                        batch_size=64, steps=2, weights=[0,.01], target_evaluations=0))
            control = run_arm(fold, batch, 0., OUTPUT/'masked_ce')
            aux = run_arm(fold, batch, .01, OUTPUT/'masked_ce_reconstruction')
            if control[0]['ce'] != aux[0]['ce'] or any(a['hidden_ids'] != b['hidden_ids'] for a,b in zip(control,aux)):
                raise ValueError('Matched initialization or masks failed')
            atomic_json(OUTPUT/'smoke_audit.json',dict(passed=True, control=control, auxiliary=aux,
                        target_evaluations=0, full_jobs=0, elapsed_seconds=time.monotonic()-start))
        except Exception as exc:
            atomic_json(OUTPUT/'failure.json', dict(error=repr(exc)))
            raise


if __name__ == '__main__':
    main()
