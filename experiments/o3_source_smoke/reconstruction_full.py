"""Matched masked-sensor reconstruction ablation, source ideal only."""
import argparse
import hashlib
import os
import shutil
import time
from statistics import mean

import numpy as np
import torch
from torch.nn import functional as F

from . import common
from .data import load_fold
from .reconstruction_smoke import OUTPUT as SMOKE, ReconstructionProbe, hide_one
from .uniform_peer_full import read
from experiments.t11_core_confirmation.common import atomic_json, atomic_torch, queue_lock

OUTPUT = common.ROOT / 'results/ssm_masked_reconstruction_full_ws_r1'
SEEDS = (13, 29, 47)
EPOCHS = 31


def preflight():
    receipt = read(SMOKE/'smoke_audit.json')
    arms = receipt['control'], receipt['auxiliary']
    pairs = read(SMOKE/'checkpoint_inventory.json')['pairs']
    expected = {f'assignment_{a}/jobs/fold_{f:02d}_seed_{s}' for a in range(1, 5)
                for f in common.FOLDS for s in SEEDS}
    normalized = {p.replace(chr(92), '/') for p in pairs}
    if (not receipt['passed'] or receipt['target_evaluations'] != 0 or receipt['full_jobs'] != 0
            or len(pairs) != 36 or normalized != expected or any(len(v) != 2 for v in arms)
            or arms[0][0]['ce'] != arms[1][0]['ce']):
        raise ValueError('Smoke receipt or checkpoint inventory incomplete')
    for control, aux in zip(*arms):
        if (control['hidden_ids'] != aux['hidden_ids'] or control['decoder_grad'] != 0
                or not np.isfinite(aux['decoder_grad']) or aux['decoder_grad'] <= 0):
            raise ValueError('Smoke mask or gradient gate failed')


def mask_batch(a, rng):
    visible = a.clone()
    eligible = a.sum(1) >= 2
    if eligible.any():
        visible[eligible] = hide_one(a[eligible], rng)
    return visible


def validation_views(v, fold):
    eligible = v['a'].sum(1) >= 2
    if not eligible.any():
        raise ValueError('No eligible masked validation windows')
    masked = {k: v[k][eligible] if torch.is_tensor(v[k]) else v[k][eligible.numpy()]
              for k in ('x','a','y','subjects','recordings','scenarios','window_starts')}
    masked['a'] = mask_batch(masked['a'], torch.Generator().manual_seed(9000 + fold))
    return dict(clean=v, masked=masked)


def run_arm(directory, train, views, seed, weight, reference=None, device='cuda', epochs=EPOCHS, deadline=float('inf')):
    directory.mkdir(parents=True, exist_ok=False)
    model = ReconstructionProbe(device, seed)
    opt = common.optimizer_for(model)
    schedule = common.scheduler_for(opt, EPOCHS)
    order_rng = common.order_generator(seed)
    mask_rng = torch.Generator().manual_seed(seed+13000)
    init = common.state_digest(model.state_dict())
    if reference and init != reference['init']:
        raise ValueError('Paired initialization differs')
    x, a, y = train
    best = -1.
    history = []
    for epoch in range(1, epochs+1):
        started = time.monotonic()
        model.train()
        order = torch.randperm(len(y), generator=order_rng)
        digest = hashlib.sha256(order.numpy().tobytes())
        ce_total = mse_total = hidden_count = 0
        first_ce = None
        for idx in order.split(common.BATCH_SIZE):
            if time.time() >= deadline-120:
                raise TimeoutError('Workstation time reserve reached')
            avail = a[idx]
            visible = mask_batch(avail, mask_rng)
            digest.update(visible.numpy().tobytes())
            inputs = x[idx].to(device)
            logits, recon = model(inputs, visible.to(device))
            ce = F.cross_entropy(logits, y[idx].to(device))
            hidden = (avail & ~visible).to(device)[:,None,:,None].expand_as(inputs)
            count = int(hidden.sum())
            mse = F.mse_loss(recon[hidden], inputs[hidden]) if count else recon.sum()*0
            if first_ce is None:
                first_ce = ce.item()
            loss = ce + weight*mse
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite training loss')
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            ce_total += ce.item()*len(idx)
            mse_total += mse.item()*count
            hidden_count += count
        schedule.step()
        scores = {}
        logits_by_view = {}
        for name, part in views.items():
            metrics, logits_by_view[name] = common.evaluate_part(model, part, device)
            scores[name] = {k: metrics[k] for k in ('macro_f1','accuracy','loss')}
        row = dict(epoch=epoch, training_digest=digest.hexdigest(), first_ce=first_ce,
                   train_ce=ce_total/len(y), hidden_elements=hidden_count,
                   train_hidden_mse=mse_total/max(1,hidden_count), validation=scores,
                   seconds=time.monotonic()-started)
        if reference:
            other = reference['history'][epoch-1]
            if row['training_digest'] != other['training_digest'] or (epoch == 1 and first_ce != other['first_ce']):
                raise ValueError('Paired batch order, mask or initial classification loss differs')
        history.append(row)
        improved = scores['clean']['macro_f1'] > best
        if improved:
            best = scores['clean']['macro_f1']
            best_epoch = epoch
            selected = {k: arr.copy() for k,arr in logits_by_view.items()}
        state = dict(epoch=epoch, best_epoch=best_epoch, best_clean_f1=best, seed=seed, weight=weight,
                     model=model.state_dict(), optimizer=opt.state_dict(), scheduler=schedule.state_dict(),
                     order_rng=order_rng.get_state(), mask_rng=mask_rng.get_state(), rng=common.rng_state())
        atomic_torch(directory/'latest.pt', state)
        if improved:
            atomic_torch(directory/'best.pt', state)
        common.save_jsonl(directory/'epochs.jsonl', row)
        atomic_json(directory/'heartbeat.json', dict(epoch=epoch, updated=time.time()))
    final = torch.load(directory/'latest.pt', map_location='cpu', weights_only=False)
    saved = torch.load(directory/'best.pt', map_location='cpu', weights_only=False)
    expected = 1+int(np.argmax([r['validation']['clean']['macro_f1'] for r in history]))
    if saved['epoch'] != expected or final['epoch'] != epochs or final['best_epoch'] != expected:
        raise ValueError('Checkpoint selection/epoch mismatch')
    model.load_state_dict(saved['model'])
    for name, part in views.items():
        _, replay = common.evaluate_part(model, part, device, directory/f'{name}.npz')
        np.testing.assert_array_equal(replay, selected[name])
    result = dict(passed=True, seed=seed, weight=weight, epochs=epochs, init=init, best_epoch=expected,
                  selected=history[expected-1]['validation'], history=history, target_evaluations=0)
    atomic_json(directory/'audit.json', result)
    return result


def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    preflight()
    with queue_lock(common.ROOT/'results/.t11_device.lock'):
        OUTPUT.mkdir(exist_ok=False)
        status = dict(state='running', completed_jobs=0, expected_jobs=18, target_evaluations=0, pid=os.getpid())
        deadline = min(time.time()+20*3600, float(os.environ.get('MTP_QUEUE_DEADLINE_UTC', 'inf')))
        status['deadline_utc'] = deadline
        try:
            common.configure('cuda')
            if shutil.disk_usage(OUTPUT).free < 5*1024**3:
                raise RuntimeError('Less than 5 GiB free')
            pairs = []
            for f in common.FOLDS:
                fold = load_fold(f,'mag_dot')
                parts = [fold['clients'][s]['train'] for s in sorted(fold['client_subjects'])]
                train = tuple(torch.cat([p[k] for p in parts]) for k in ('x','a','y'))
                views = validation_views(fold['validation_ideal'], f)
                root = OUTPUT/f'fold_{f:02d}'
                root.mkdir()
                atomic_json(root/'manifest.json',dict(source=fold['fold_fingerprint'], counts=fold['counts'],
                            validation_subject=fold['validation_subject'], masked_windows=len(views['masked']['y']),
                            single_available_training_windows=int((train[1].sum(1)==1).sum())))
                np.savez_compressed(root/'fold_inputs.npz', mean=fold['mean'].numpy(), std=fold['std'].numpy(),
                                    validation_visible=views['masked']['a'].numpy(),
                                    recordings=views['masked']['recordings'], starts=views['masked']['window_starts'])
                del parts, fold
                for seed in SEEDS:
                    control = None
                    for name, weight in [('masked_ce',0.),('masked_ce_reconstruction',.01)]:
                        status.update(current_job=[f, seed, name])
                        atomic_json(OUTPUT/'status.json', status)
                        result = run_arm(root/f'seed_{seed}'/name, train, views, seed, weight, control,
                                         deadline=deadline)
                        status['completed_jobs'] += 1
                        if control is None:
                            control = result
                    pairs.append(dict(fold=f, seed=seed, delta={
                        view:{m:result['selected'][view][m]-control['selected'][view][m]
                              for m in ('macro_f1','accuracy')} for view in views}))
                    atomic_json(OUTPUT/'paired_results.json',pairs)
                del train, views
            fold_means = {f:mean(p['delta']['masked']['macro_f1'] for p in pairs if p['fold']==f)
                          for f in common.FOLDS}
            atomic_json(OUTPUT/'stage_audit.json',dict(passed=True, jobs=status['completed_jobs'], pairs=len(pairs),
                        masked_f1_delta_by_fold=fold_means, equal_fold_delta=mean(fold_means.values()),
                        target_evaluations=0))
            status.update(state='complete', current_job=None)
        except BaseException as exc:
            status.update(state='stopped', error=repr(exc))
            raise
        finally:
            atomic_json(OUTPUT/'status.json',status)


if __name__ == '__main__':
    main()
