"""Source-only TRI-HAR versus raw-vector RMS centralized matrix.

The launcher performs pinned-source and source-only gates, deterministic GPU
parity/recovery and batch-64 memory checks, six bounded smoke jobs, an
independent smoke audit, then the frozen 18-job queue sequentially.
"""
import argparse
import copy
import hashlib
import json
import os
import random
import shutil
import sys
import threading
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.o3_source_smoke import common as o3
from experiments.o3_source_smoke.data import load_fold
from experiments.t10_temporal.model import optimizer_groups
from experiments.t11_core_confirmation.common import atomic_json, atomic_torch, queue_lock
from experiments.t13_comparators.author import ROOT, verify_sources
from experiments.t13_comparators.model import Comparator
from experiments.t13_comparators.protocol import configure, environment, source_hashes
from workstation_experiments import metric_values

MATRIX = ROOT / 'docs/agent_exchange/tri_har_rms_source_matrix.json'
KNOWN_PROBE = ROOT / 'docs/reviews/next_stage_source_review/current_ssm_source.json'
OUTPUT = ROOT / 'results/tri_har_rms_source_ws_r2'
LUNA = ROOT / 'docs/agent_exchange/Luna_to_Astra.md'
FOLDS = (2, 5, 15)
VALIDATION = {2: 3, 5: 8, 15: 16}
SEEDS = (13, 29, 47)
MODELS = ('ssm_none_clean', 'trihar_locwise')
SMOKE_EPOCHS = 4
FULL_EPOCHS = 31
BATCH = 64
LR = 1e-4
BETAS = (0.9, 0.999)
EPS = 1e-8
CLIP = 1.0
PARITY_ATOL = 1e-6
SCALE_COMMUTE_ATOL = 1e-10
ROTATION_SEED = 130047


def digest_jsonable(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def tensor_digest(state):
    h = hashlib.sha256()
    for key in sorted(state):
        value = state[key].detach().cpu().contiguous()
        h.update(key.encode()); h.update(str(value.dtype).encode()); h.update(str(tuple(value.shape)).encode())
        h.update(value.numpy().tobytes())
    return h.hexdigest()


def matrix_jobs(stage='full'):
    data = json.loads(MATRIX.read_text(encoding='utf-8'))
    jobs = data.get('jobs')
    expected = {(f, s, m) for f in FOLDS for s in SEEDS for m in MODELS}
    actual = {(int(j['fold']), int(j['seed']), j['model']) for j in jobs or []}
    if len(jobs or []) != 18 or actual != expected:
        raise RuntimeError(f'Frozen matrix must contain exactly 18 distinct jobs: missing={expected-actual}, extra={actual-expected}')
    if data.get('representation') != 'raw_vector_rms' or data.get('augmentation') != 'none' \
            or int(data.get('epochs', 0)) != FULL_EPOCHS or int(data.get('batch_size', 0)) != BATCH \
            or data.get('target_evaluations') != 0:
        raise RuntimeError('Frozen TRI-HAR/RMS matrix protocol fields changed')
    out = []
    for raw in jobs:
        fold, seed = int(raw['fold']), int(raw['seed'])
        if fold not in FOLDS or seed not in SEEDS or raw['model'] not in MODELS \
                or int(raw.get('validation_subject', -1)) != VALIDATION[fold]:
            raise RuntimeError(f'Invalid matrix route: {raw}')
        out.append(dict(fold=fold, validation_subject=VALIDATION[fold], seed=seed,
                        model=raw['model'], precision=raw['precision']))
    if len({job_id(j) for j in out}) != 18:
        raise RuntimeError('Duplicate frozen job identity')
    return data, out if stage == 'full' else [j for j in out if j['seed'] == 13]


def job_id(job):
    return f"{job['model']}__fold_{int(job['fold']):02d}__seed_{int(job['seed'])}"


def config(job, epochs, stage):
    return dict(experiment='tri_har_raw_vector_rms_source_r2', stage=stage,
        model=job['model'], representation='raw_vector_rms', fold=job['fold'],
        validation_subject=job['validation_subject'], seed=job['seed'], epochs=epochs,
        batch_size=BATCH, precision='float64' if job['model'] == 'trihar_locwise' else 'float32',
        loss='clean_cross_entropy', optimizer='Adam', optimizer_groups='T10 model-aware decay groups',
        lr=LR, betas=list(BETAS), eps=EPS, clip_norm=CLIP,
        scheduler=dict(name='OneCycleLR', steps_per_epoch=1, epochs=epochs,
                       pct_start=.3, div_factor=1000., final_div_factor=100.),
        sample_order_seed=job['seed'] + 10000,
        selection='ideal source-validation fixed-33 macro-F1; strict improvement; earliest maximum',
        target_evaluations=0, heldout_test_npz_opened=False)


def _cat_meta(parts):
    return {key: np.concatenate([part[key] for part in parts])
            for key in ('recordings', 'window_starts', 'subjects', 'scenarios')}


def fit_rms(raw, availability):
    """Nine locations x accel/gyro RMS, training-only and availability masked."""
    if raw.ndim != 4 or tuple(raw.shape[1:]) != (50, 9, 6):
        raise ValueError(f'Expected source raw windows [N,50,9,6], got {tuple(raw.shape)}')
    if availability.shape != (len(raw), 9):
        raise ValueError('Source availability mask shape mismatch')
    x = raw.to(torch.float64)
    scales = torch.empty((9, 6), dtype=torch.float64)
    counts = torch.empty(9, dtype=torch.int64)
    for loc in range(9):
        available = availability[:, loc].bool()
        instant_count = int(available.sum()) * 50
        if instant_count <= 0:
            raise ValueError(f'No available training instants for location {loc}')
        counts[loc] = instant_count
        loc_values = x[available, :, loc, :]
        for start in (0, 3):
            square_sum = loc_values[:, :, start:start+3].square().sum()
            value = torch.sqrt(square_sum / (3 * instant_count))
            if not torch.isfinite(value) or value <= 0:
                raise ValueError(f'Invalid positive raw RMS at location {loc}, channels {start}:{start+3}')
            scales[loc, start:start+3] = value
    return scales, counts


def scale_part(part, scales):
    raw = part['x_raw'].to(torch.float64)
    x = raw / scales[None, None, :, :]
    x = x * part['a'][:, None, :, None]
    if not torch.isfinite(x).all():
        raise FloatingPointError('Nonfinite RMS-scaled source data')
    return dict(x=x.contiguous(), y=part['y'].long().contiguous(),
                a=part['a'].bool().contiguous(), **_cat_meta([part]))


def build_fold(fold):
    source = load_fold(fold, 'raw')
    train_parts = [source['clients'][s]['train'] for s in source['client_subjects']]
    raw = torch.cat([p['x_raw'] for p in train_parts])
    availability = torch.cat([p['a'] for p in train_parts])
    scales, instant_counts = fit_rms(raw, availability)
    train_raw = dict(x_raw=raw, y=torch.cat([p['y'] for p in train_parts]),
                     a=availability, **{k: np.concatenate([p[k] for p in train_parts])
                     for k in ('recordings', 'window_starts', 'subjects', 'scenarios')})
    validation_raw = source['validation_ideal']
    train = scale_part(train_raw, scales)
    validation = scale_part(validation_raw, scales)
    expected = json.loads(KNOWN_PROBE.read_text(encoding='utf-8'))['folds'][str(fold)]['raw_vector_rms']
    observed = scales[:, [0, 3]].tolist()
    max_probe_error = float(np.max(np.abs(np.asarray(observed) - np.asarray(expected))))
    if max_probe_error > 1e-10:
        raise RuntimeError(f'Fold {fold} RMS differs from pinned source-only probe by {max_probe_error}')
    if train['x'].shape[-1] != 6 or validation['x'].shape[-1] != 6:
        raise RuntimeError('RMS feature path changed the six raw vector channels')
    for name, part in (('training', train), ('validation', validation)):
        if part['y'].numel() == 0 or int(part['y'].min()) < 0 or int(part['y'].max()) >= 33:
            raise RuntimeError(f'Invalid fixed-33 class mapping in fold {fold} {name} labels')
    if not torch.equal(train['y'], train_raw['y']):
        raise RuntimeError('RMS scaling changed source training labels/order')
    access = source['access_log']
    if any(int(x['subject']) == fold or x['scenario'] not in ('ideal', 'self') for x in access):
        raise RuntimeError('Held-out or non-source recording appeared in source access log')
    if any(x['role'] == 'source_validation_ideal' and int(x['subject']) != VALIDATION[fold] for x in access):
        raise RuntimeError('Validation recording routing mismatch')
    manifest = dict(test_subject=fold,
        client_subjects=list(source['client_subjects']), training_windows=len(train['y']),
        validation_windows=len(validation['y']), source_recording_window_access=access,
        training_window_id_sha256=digest_jsonable({k: train_raw[k].tolist() for k in ('recordings','window_starts','subjects','scenarios')}),
        validation_window_id_sha256=digest_jsonable({k: validation[k].tolist() for k in ('recordings','window_starts','subjects','scenarios')}),
        scale_formula='sqrt(sum(x^2 over available source-ideal training instants and three axes)/(3*available instant count)); no centering',
        scales_by_location_accel_gyro=observed, scale_counts_available_instants=instant_counts.tolist(),
        known_probe_max_abs_error=max_probe_error, fit_subjects=sorted(set(train_raw['subjects'].tolist())),
        validation_subject=VALIDATION[fold], heldout_test_npz_opened=False, target_evaluations=0,
        source_fingerprint=source['fold_fingerprint'])
    if fold in manifest['fit_subjects'] or VALIDATION[fold] in manifest['fit_subjects']:
        raise RuntimeError('Validation or held-out subject included in RMS fitting')
    del source, train_parts, raw, availability, train_raw
    return dict(train=train, validation=train_validation_alias(validation), scales=scales,
                manifest=manifest)


def train_validation_alias(part):
    return part


def rotate_locations(x, rotations):
    out = x.clone()
    for start in (0, 3):
        vectors = x[..., start:start+3]
        out[..., start:start+3] = torch.einsum('lij,btlj->btli', rotations, vectors)
    return out


def random_rotations(seed, device):
    generator = torch.Generator(device='cpu').manual_seed(int(seed))
    q = torch.randn((9, 4), generator=generator, dtype=torch.float64)
    q = q / q.norm(dim=-1, keepdim=True)
    w, x, y, z = q.unbind(-1)
    rows = torch.stack((1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
                        2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
                        2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)), dim=-1)
    return rows.reshape(9, 3, 3).to(device)


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def rng_state():
    return dict(cpu=torch.get_rng_state().clone(), cuda=[x.clone() for x in torch.cuda.get_rng_state_all()],
                python=random.getstate(), numpy=np.random.get_state())


def restore_rng(state):
    torch.set_rng_state(state['cpu']); torch.cuda.set_rng_state_all(state['cuda'])
    random.setstate(state['python']); np.random.set_state(state['numpy'])


def _model(job, device):
    if job['model'] == 'trihar_locwise':
        return Comparator('trihar', 'raw', job['seed']).to(device)
    if job['model'] == 'ssm_none_clean':
        state = o3.initial_state(job['seed'], 'raw')
        model = o3.make_model(state, device, 'raw')
        widths = (model.encoder.gin_agg.nn[0].in_features,
                  model.encoder.gin_att.nn[0].in_features, model.sender_encoder[0].in_features)
        if set(widths) != {6}:
            raise RuntimeError(f'Raw SSM projection width mismatch: {widths}')
        return model
    raise ValueError(job['model'])


def _optimizer(model, epochs):
    opt = torch.optim.Adam(optimizer_groups(model), lr=LR, betas=BETAS,
                           eps=EPS, foreach=False, fused=False)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, steps_per_epoch=1,
        epochs=epochs, pct_start=.3, div_factor=1000., final_div_factor=100.)
    return opt, scheduler


def _input(model_name, x, device):
    dtype = torch.float64 if model_name == 'trihar_locwise' else torch.float32
    return x.to(device=device, dtype=dtype, non_blocking=False)


def _forward(model, model_name, x, availability, device):
    xx = _input(model_name, x, device)
    aa = availability.to(device)
    if model_name == 'trihar_locwise':
        logits, _ = model(xx, aa)
    else:
        logits, _ = model(xx, aa)
    return logits


def _train_batch(model, model_name, opt, x, a, y, device):
    model.train(); opt.zero_grad(set_to_none=True)
    logits = _forward(model, model_name, x, a, device)
    labels = y.to(device)
    loss = F.cross_entropy(logits, labels)
    if not torch.isfinite(loss):
        raise FloatingPointError(f'Nonfinite {model_name} cross-entropy')
    loss.backward()
    grad = torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP, error_if_nonfinite=True)
    opt.step()
    if not _parameters_finite(model):
        raise FloatingPointError(f'Nonfinite {model_name} parameters after optimizer step')
    return float(loss.detach()), float(grad.detach())


def _parameters_finite(model):
    # Keep the per-parameter checks on device until a single host read.
    return bool(torch.stack([torch.isfinite(p.detach()).all()
                             for p in model.parameters()]).all())


def _state_cpu(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def _equal(a, b):
    if torch.is_tensor(a) and torch.is_tensor(b):
        return a.shape == b.shape and a.dtype == b.dtype and torch.equal(a.cpu(), b.cpu())
    if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
        return a.shape == b.shape and a.dtype == b.dtype and np.array_equal(a, b)
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(_equal(x, y) for x, y in zip(a, b))
    try:
        value = a == b
        return bool(value) if not isinstance(value, np.ndarray) else bool(value.all())
    except Exception:
        return False


def _parity_and_invariance(fold_data, out):
    """Pinned author adapter parity, masks, invariant rotations and commutation."""
    device = 'cuda'
    data = fold_data['validation']
    x = data['x'][:2].to(device); a = data['a'][:2].to(device)
    seed_everything(13)
    model = Comparator('trihar', 'raw', 13).to(device).eval()
    if any(p.dtype != torch.float64 for p in model.parameters()):
        raise RuntimeError('Pinned TRI-HAR author core is not running in the required FP64 precision')
    author = copy.deepcopy(model.core).eval()
    input_x = model.author_input(x, a)
    logits_adapter, _ = model(x, a)
    logits_author = author(input_x)
    torch.testing.assert_close(logits_adapter, logits_author, rtol=0, atol=PARITY_ATOL)
    logits_adapter.sum().backward(); logits_author.sum().backward()
    grad_errors = []
    for (name, p), (other, q) in zip(model.core.named_parameters(), author.named_parameters()):
        if name != other: raise RuntimeError('Author and adapter parameter order differs')
        if p.grad is not None:
            torch.testing.assert_close(p.grad, q.grad, rtol=0, atol=PARITY_ATOL)
            grad_errors.append(float((p.grad-q.grad).abs().max()))
    if not grad_errors and any(p.grad is not None for p in model.core.parameters()):
        raise RuntimeError('Missing TRI-HAR gradient parity records')
    max_gradient_error = max(grad_errors, default=0.)
    del model, author
    torch.cuda.empty_cache()

    # Masking is checked for both models. Logits must ignore an unavailable
    # sensor even when that raw channel content is perturbed.
    for name in MODELS:
        job = dict(model=name, fold=2, validation_subject=3, seed=13)
        current = _model(job, device).eval()
        wanted_dtype = torch.float64 if name == 'trihar_locwise' else torch.float32
        if any(p.dtype != wanted_dtype for p in current.parameters()):
            raise RuntimeError(f'Precision mismatch for {name}: expected {wanted_dtype}')
        xx = data['x'][:2].to(device); aa = data['a'][:2].to(device).clone()
        if name == 'trihar_locwise': xx = xx.double()
        else: xx = xx.float()
        if aa[0].sum() > 1:
            loc = int(torch.where(aa[0])[0][-1]); aa[0, loc] = False
        changed = xx.clone(); changed[0, :, ~aa[0], :] = 1e5
        with torch.inference_mode():
            base = current(xx, aa)[0]; masked = current(changed, aa)[0]
        torch.testing.assert_close(base, masked, rtol=0, atol=PARITY_ATOL)
        if not torch.isfinite(base).all(): raise FloatingPointError(f'Nonfinite {name} parity logits')
        if name == 'trihar_locwise':
            rotations = random_rotations(ROTATION_SEED, device)
            rotated = rotate_locations(xx, rotations)
            with torch.inference_mode(): rotated_logits = current(rotated, aa)[0]
            torch.testing.assert_close(base, rotated_logits, rtol=0, atol=PARITY_ATOL)
        del current
        torch.cuda.empty_cache()

    # Scale and independent per-location rotation commute for isotropic scalar
    # scales. Use one dedicated, fixed SO(3) generator, same Q for accel/gyro.
    rotations = random_rotations(ROTATION_SEED, device)
    scales = fold_data['scales'].to(device)
    raw = torch.randn((2, 50, 9, 6), generator=torch.Generator(device='cpu').manual_seed(ROTATION_SEED), dtype=torch.float64).to(device)
    lhs = rotate_locations(raw / scales[None, None], rotations)
    rhs = rotate_locations(raw, rotations) / scales[None, None]
    torch.testing.assert_close(lhs, rhs, rtol=0, atol=SCALE_COMMUTE_ATOL)
    report = dict(passed=True, device='cuda', author_adapter_logits_atol=PARITY_ATOL,
        author_adapter_max_abs_logit_error=float((logits_adapter-logits_author).abs().max()) if logits_adapter.numel() else 0.,
        author_adapter_max_abs_gradient_error=max_gradient_error,
        models=list(MODELS), finite_logits=True, mask_perturbation_atol=PARITY_ATOL,
        trihar_independent_location_rotation_atol=PARITY_ATOL,
        rotation_generator_seed=ROTATION_SEED, rotation_matrix_dtype='float64',
        scale_rotation_commutation_atol=SCALE_COMMUTE_ATOL,
        scalar_ssm_rotation_invariance_asserted=False, target_evaluations=0)
    atomic_json(out / 'gpu_parity.json', report)
    return report


def _recovery_and_memory(fold_data, out):
    rows = []
    device = 'cuda'
    part = fold_data['train']
    for name in MODELS:
        job = dict(model=name, fold=2, validation_subject=3, seed=13)
        seed_everything(13)
        model = _model(job, device)
        opt, sch = _optimizer(model, FULL_EPOCHS)
        order_gen = torch.Generator(device='cpu').manual_seed(13 + 10000)
        order = torch.randperm(len(part['y']), generator=order_gen)
        torch.cuda.reset_peak_memory_stats()
        loss1, grad1 = _train_batch(model, name, opt, part['x'][order[:64]],
                                    part['a'][order[:64]], part['y'][order[:64]], device)
        first = dict(model=_state_cpu(model), optimizer=copy.deepcopy(opt.state_dict()),
                     scheduler=copy.deepcopy(sch.state_dict()), order=order.clone(),
                     order_rng=order_gen.get_state().clone(), rng=rng_state())
        checkpoint = out / f'recovery_{name}.pt'
        atomic_torch(checkpoint, first)
        peak = int(torch.cuda.max_memory_allocated(device))
        loss_expected, grad_expected = _train_batch(model, name, opt, part['x'][order[64:128]],
                                                     part['a'][order[64:128]], part['y'][order[64:128]], device)
        expected = dict(model=_state_cpu(model), optimizer=copy.deepcopy(opt.state_dict()),
                        scheduler=copy.deepcopy(sch.state_dict()), order_rng=order_gen.get_state().clone(),
                        rng=rng_state())
        del model, opt, sch
        torch.cuda.empty_cache()
        saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
        resumed = _model(job, device)
        resumed.load_state_dict(saved['model'], strict=True)
        opt2, sch2 = _optimizer(resumed, FULL_EPOCHS)
        opt2.load_state_dict(saved['optimizer']); sch2.load_state_dict(saved['scheduler'])
        order2 = saved['order']; order_gen2 = torch.Generator(device='cpu'); order_gen2.set_state(saved['order_rng'])
        restore_rng(saved['rng'])
        loss_actual, grad_actual = _train_batch(resumed, name, opt2, part['x'][order2[64:128]],
                                                part['a'][order2[64:128]], part['y'][order2[64:128]], device)
        actual = dict(model=_state_cpu(resumed), optimizer=opt2.state_dict(),
                      scheduler=sch2.state_dict(), order_rng=order_gen2.get_state().clone(), rng=rng_state())
        comps = {key: _equal(expected[key], actual[key]) for key in expected}
        if not all(comps.values()) or loss_actual != loss_expected or grad_actual != grad_expected:
            raise RuntimeError(f'Exact interrupted-step recovery failed for {name}: {comps}, loss {loss_expected}/{loss_actual}, grad {grad_expected}/{grad_actual}')
        rows.append(dict(model=name, passed=True, comparisons=comps,
            first_batch_loss=loss1, first_batch_grad_norm=grad1,
            resumed_batch_loss=loss_actual, resumed_batch_grad_norm=grad_actual,
            batch_size=BATCH, peak_cuda_allocated_bytes=peak,
            peak_cuda_allocated_mb=peak/2**20, checkpoint=str(checkpoint.relative_to(out))))
        del resumed, opt2, sch2
        torch.cuda.empty_cache()
    report = dict(passed=True, device='cuda', rows=rows,
                  exact_equality=True, target_evaluations=0)
    atomic_json(out / 'recovery_memory.json', report)
    return report


def evaluate(model, name, part, device):
    model.eval(); logits = []
    with torch.inference_mode():
        for start in range(0, len(part['y']), BATCH):
            stop = min(start+BATCH, len(part['y']))
            logits.append(_forward(model, name, part['x'][start:stop], part['a'][start:stop], device).cpu())
    all_logits = torch.cat(logits)
    if not torch.isfinite(all_logits).all(): raise FloatingPointError('Nonfinite source validation logits')
    labels = part['y'].cpu().numpy(); values = all_logits.numpy(); predictions = values.argmax(-1)
    metrics = metric_values(labels, predictions, classes=list(range(33)))
    return metrics, values, predictions


def _save_predictions(path, data, logits, predictions):
    np.savez_compressed(path, logits=logits, labels=data['y'].cpu().numpy(), predictions=predictions,
        recordings=data['recordings'], window_starts=data['window_starts'],
        subjects=data['subjects'], scenarios=data['scenarios'])


def train_job(job, data, root, epochs, stage, status):
    job_path = root / job_id(job)
    job_path.mkdir(parents=True, exist_ok=False)
    cfg = config(job, epochs, stage)
    seed_everything(job['seed'])
    model = _model(job, 'cuda')
    init_digest = tensor_digest(_state_cpu(model))
    opt, sch = _optimizer(model, epochs)
    order_gen = torch.Generator(device='cpu').manual_seed(job['seed'] + 10000)
    history = []; best = -1.; best_epoch = 0
    atomic_json(job_path / 'config.json', cfg)
    atomic_json(job_path / 'source_manifest.json', data['manifest'])
    atomic_torch(job_path / 'normalization.pt', dict(scales=data['scales'].clone(),
        formula=data['manifest']['scale_formula'], counts=data['manifest']['scale_counts_available_instants']))
    atomic_json(job_path / 'initial_state.json', dict(sha256=init_digest, model=job['model'], seed=job['seed']))
    start_all = time.perf_counter()
    for epoch in range(1, epochs+1):
        start = time.perf_counter(); model.train()
        lr_used = float(opt.param_groups[0]['lr'])
        order = torch.randperm(len(data['train']['y']), generator=order_gen)
        loss_sum = grad_sum = 0.; correct = 0
        for batch_start in range(0, len(order), BATCH):
            ix = order[batch_start:batch_start+BATCH]
            loss, grad = _train_batch(model, job['model'], opt, data['train']['x'][ix],
                data['train']['a'][ix], data['train']['y'][ix], 'cuda')
            loss_sum += loss*len(ix); grad_sum += grad*len(ix)
        val, logits, predictions = evaluate(model, job['model'], data['validation'], 'cuda')
        score = float(val['macro_f1'])
        if score > best:
            best, best_epoch = score, epoch
            atomic_torch(job_path/'best.pt', dict(model=_state_cpu(model), epoch=epoch,
                macro_f1=score, config=cfg, scales=data['scales'].clone(),
                source_manifest_sha256=digest_jsonable(data['manifest'])))
        sch.step()
        row = dict(epoch=epoch, train_loss=loss_sum/len(order), train_grad_norm=grad_sum/len(order),
            val_ideal=val, order_sha256=hashlib.sha256(order.numpy().tobytes()).hexdigest(),
            lr_used=lr_used, seconds=time.perf_counter()-start,
            peak_cuda_allocated_mb=torch.cuda.max_memory_allocated('cuda')/2**20)
        history.append(row)
        checkpoint = dict(model=_state_cpu(model), optimizer=copy.deepcopy(opt.state_dict()),
            scheduler=copy.deepcopy(sch.state_dict()), config=cfg, epoch=epoch, best=best,
            best_epoch=best_epoch, history=copy.deepcopy(history), scales=data['scales'].clone(),
            source_manifest_sha256=digest_jsonable(data['manifest']), order_rng=order_gen.get_state().clone(),
            rng=rng_state(), initialization_sha256=init_digest)
        atomic_torch(job_path/'latest.pt', checkpoint)
        with (job_path/'epochs.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(row, allow_nan=False)+'\n')
        atomic_json(job_path/'heartbeat.json', dict(job_id=job_id(job), state='running',
            epoch=epoch, pid=os.getpid(), updated=time.time()))
        status['completed_epochs'] = int(status.get('completed_epochs', 0)) + 1
        status.update(current_job=job_id(job), current_epoch=epoch)
        atomic_json(OUTPUT/'status.json', status)
        print(job_id(job), 'epoch', epoch, 'source_val_macro_f1', score, flush=True)
    best_state = torch.load(job_path/'best.pt', map_location='cpu', weights_only=False)
    model.load_state_dict(best_state['model'], strict=True)
    val, logits, predictions = evaluate(model, job['model'], data['validation'], 'cuda')
    _save_predictions(job_path/'predictions_source_ideal.npz', data['validation'], logits, predictions)
    atomic_json(job_path/'job_summary.json', dict(job=job, config=cfg, best_epoch=best_epoch,
        best_macro_f1=best, final_macro_f1=history[-1]['val_ideal']['macro_f1'],
        replay_macro_f1=val['macro_f1'], parameters=sum(p.numel() for p in model.parameters()),
        elapsed_seconds=time.perf_counter()-start_all, target_evaluations=0))
    atomic_json(job_path/'heartbeat.json', dict(job_id=job_id(job), state='complete',
        epoch=epochs, pid=os.getpid(), updated=time.time()))
    del model, opt, sch
    torch.cuda.empty_cache()
    from experiments.t13_comparators.tri_har_rms_audit import audit_job
    return audit_job(job_path, job, data, stage)


def compare_baseline():
    path = ROOT/'results/o3_controls_raw_31r_ws_r1/matrix_summary.json'
    summary = json.loads(path.read_text(encoding='utf-8'))
    if summary.get('target_evaluations') != 0 or summary.get('heldout_test_files_opened') is not False:
        raise RuntimeError('Raw centralized secondary comparison does not certify source-only evaluation')
    rows = [r for r in summary.get('completed_jobs', [])
            if r.get('representation') == 'raw' and r.get('method') == 'centralized']
    expected = {(f, s) for f in FOLDS for s in SEEDS}
    actual = {(int(r['fold']), int(r['seed'])) for r in rows}
    if actual != expected or any(not r.get('audit', {}).get('passed') or r.get('audit', {}).get('target_evaluations') != 0 for r in rows):
        raise RuntimeError('Audited axis-standardized raw centralized secondary comparison is incomplete')
    return {f"{int(r['fold'])}:{int(r['seed'])}": dict(best_macro_f1=r['best_macro_f1'],
            final_macro_f1=r['final_macro_f1'], audit_passed=True, path=str(path.relative_to(ROOT))) for r in rows}


def _append_luna(title, body):
    with LUNA.open('a', encoding='utf-8') as stream:
        stream.write(f'\n\n## {title}\n\n{body}\n')


def _independent_summary(full_rows, baseline):
    keyed = {(r['fold'], r['seed'], r['model']): r for r in full_rows}
    paired = []
    for fold in FOLDS:
        for seed in SEEDS:
            tri = keyed[(fold, seed, 'trihar_locwise')]
            ssm = keyed[(fold, seed, 'ssm_none_clean')]
            base = baseline[f'{fold}:{seed}']
            paired.append(dict(fold=fold, validation_subject=VALIDATION[fold], seed=seed,
                trihar_best=tri['best_macro_f1'], ssm_rms_best=ssm['best_macro_f1'],
                trihar_minus_ssm_rms_best=tri['best_macro_f1']-ssm['best_macro_f1'],
                trihar_final=tri['final_macro_f1'], ssm_rms_final=ssm['final_macro_f1'],
                trihar_minus_ssm_rms_final=tri['final_macro_f1']-ssm['final_macro_f1'],
                o3_axis_standardized_raw_best=base['best_macro_f1'],
                ssm_rms_minus_axis_standardized_best=ssm['best_macro_f1']-base['best_macro_f1'],
                o3_axis_standardized_raw_final=base['final_macro_f1'],
                ssm_rms_minus_axis_standardized_final=ssm['final_macro_f1']-base['final_macro_f1']))
    means = []
    for fold in FOLDS:
        group = [r for r in paired if r['fold'] == fold]
        means.append(dict(fold=fold, validation_subject=VALIDATION[fold], seeds=list(SEEDS),
            trihar_minus_ssm_rms_best_mean=float(np.mean([r['trihar_minus_ssm_rms_best'] for r in group])),
            trihar_minus_ssm_rms_final_mean=float(np.mean([r['trihar_minus_ssm_rms_final'] for r in group])),
            ssm_rms_minus_axis_standardized_best_mean=float(np.mean([r['ssm_rms_minus_axis_standardized_best'] for r in group])),
            ssm_rms_minus_axis_standardized_final_mean=float(np.mean([r['ssm_rms_minus_axis_standardized_final'] for r in group]))))
    return dict(paired_rows=paired, seed_means_by_validation_subject=means,
                target_evaluations=0, t08_open=True)


def run_matrix():
    configure('cuda')
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if OUTPUT.exists(): raise FileExistsError(f'Fresh TRI-HAR/RMS output exists: {OUTPUT}')
    verify_sources()
    matrix, full_jobs = matrix_jobs('full')
    smoke_jobs = matrix_jobs('smoke')[1]
    roots = OUTPUT
    roots.mkdir(parents=True, exist_ok=False)
    (roots/'gates').mkdir(); (roots/'smoke').mkdir(); (roots/'jobs').mkdir()
    fp = dict(sources=source_hashes(), environment=environment('cuda'),
        matrix_sha256=file_sha256(MATRIX), known_probe_sha256=file_sha256(KNOWN_PROBE))
    status = dict(state='source_preflight', pid=os.getpid(), expected_jobs=18,
        completed_jobs=0, completed_epochs=0, target_evaluations=0,
        heldout_test_npz_opened=False, keep_targets_closed=True, keep_t08_open=True,
        started_at=time.time(), current_job=None)
    atomic_json(OUTPUT/'status.json', status)
    stop = threading.Event()
    def heartbeat_loop():
        while not stop.wait(20):
            atomic_json(OUTPUT/'supervisor_heartbeat.json', dict(pid=os.getpid(),
                state=status['state'], current_job=status.get('current_job'),
                completed_jobs=status['completed_jobs'], completed_epochs=status['completed_epochs'],
                updated=time.time()))
    thread = threading.Thread(target=heartbeat_loop, daemon=True); thread.start()
    try:
        # The process holds the common device lock across gates, smoke and full
        # queue so no other workstation experiment can race the measured GPU.
        with queue_lock(ROOT/'results/.t11_device.lock'):
            atomic_json(OUTPUT/'matrix.json', dict(source=matrix, smoke_epochs=SMOKE_EPOCHS,
                full_epochs=FULL_EPOCHS, output=str(OUTPUT.relative_to(ROOT))))
            atomic_json(OUTPUT/'fingerprint.json', fp)
            gate = dict(passed=False, frozen_matrix_jobs=18, smoke_jobs=6,
                thresholds=dict(parity_atol=PARITY_ATOL, scale_commute_atol=SCALE_COMMUTE_ATOL,
                    rotation_seed=ROTATION_SEED), source_folds=[])
            fold_cache = {}
            for fold in FOLDS:
                data = build_fold(fold)
                fold_cache[fold] = data
                gate['source_folds'].append(dict(fold=fold, **data['manifest']))
                atomic_json(OUTPUT/'gates'/f'source_fold_{fold}.json', data['manifest'])
            atomic_json(OUTPUT/'gates'/'source_scaling.json', dict(passed=True,
                folds=gate['source_folds'], known_probe=str(KNOWN_PROBE.relative_to(ROOT)), target_evaluations=0))
            status['state'] = 'gpu_parity_recovery_memory'; atomic_json(OUTPUT/'status.json', status)
            parity = _parity_and_invariance(fold_cache[2], OUTPUT/'gates')
            recovery = _recovery_and_memory(fold_cache[2], OUTPUT/'gates')
            gate.update(passed=True, gpu_parity=parity, recovery_memory=recovery,
                device=environment('cuda'), target_evaluations=0)
            atomic_json(OUTPUT/'gates'/'gate_receipt.json', gate)
            # Actual free space and checkpoint size are recorded after model
            # allocation/step confirms the frozen batch-64 precision fits.
            tri_parameters = sum(p.numel() for p in _model(dict(model='trihar_locwise',fold=2,validation_subject=3,seed=13),'cpu').parameters())
            estimated_model_bytes = tri_parameters * 8
            estimated_required = int(18 * (estimated_model_bytes * 4 + 64*1024*1024) + 1024**3)
            free = shutil.disk_usage(ROOT).free
            if free < estimated_required:
                raise RuntimeError(f'Insufficient disk space: {free} free, estimated reserve {estimated_required}')
            gate['storage'] = dict(free_bytes=free, estimated_required_bytes=estimated_required,
                trihar_parameters=tri_parameters, estimated_checkpoint_bytes_per_trihar_job=estimated_model_bytes*4)
            atomic_json(OUTPUT/'gates'/'gate_receipt.json', gate)
            status.update(state='smoke', completed_smoke_jobs=0); atomic_json(OUTPUT/'status.json', status)
            smoke_rows=[]; smoke_start=time.perf_counter()
            for job in smoke_jobs:
                data = fold_cache[job['fold']]
                status.update(current_job=job_id(job), current_epoch=0)
                atomic_json(OUTPUT/'status.json', status)
                result = train_job(job, data, OUTPUT/'smoke', SMOKE_EPOCHS, 'smoke', status)
                smoke_rows.append(result); status['completed_smoke_jobs']=len(smoke_rows)
                status['current_job']=None; status.pop('current_epoch', None)
                atomic_json(OUTPUT/'status.json', status)
            from experiments.t13_comparators.tri_har_rms_audit import audit
            smoke_audit = audit(OUTPUT/'smoke', 'smoke', fold_cache)
            atomic_json(OUTPUT/'smoke'/'audit.json', smoke_audit)
            elapsed = time.perf_counter()-smoke_start
            if not smoke_audit.get('passed') or len(smoke_rows) != 6:
                raise RuntimeError('Independent TRI-HAR/RMS smoke audit failed')
            per_model = {}
            for name in MODELS:
                seconds = [sum(x['seconds'] for x in r['history'])/SMOKE_EPOCHS
                    for r in smoke_rows if r['model']==name]
                per_model[name] = dict(epoch_seconds_by_fold=seconds,
                    mean_epoch_seconds=float(np.mean(seconds)))
            estimate_seconds = sum(per_model[name]['mean_epoch_seconds']*FULL_EPOCHS*9 for name in MODELS)
            eta = dict(measured_smoke_seconds=elapsed, model_epoch_times=per_model,
                estimated_full_training_seconds=estimate_seconds,
                estimated_full_training_hours=estimate_seconds/3600,
                estimate_plus_15_percent_hours=estimate_seconds*1.15/3600,
                timing_basis='three-fold, four-epoch GPU smoke means per model x 31 epochs x nine fold/seed jobs, plus separately reported 15% overhead')
            atomic_json(OUTPUT/'smoke'/'receipt.json', dict(passed=True, stage='smoke', jobs_passed=6,
                epochs_per_job=SMOKE_EPOCHS, audit_passed=True, fingerprint=fp,
                measured_eta=eta, target_evaluations=0))
            atomic_json(OUTPUT/'measured_eta.json', eta)
            baseline = compare_baseline()
            status.update(state='running', completed_jobs=0, completed_epochs=0,
                          current_job=None, smoke_audit_passed=True)
            atomic_json(OUTPUT/'status.json', status)
            launch_text = (f"Supervisor PID {os.getpid()} passed pinned-source, source-only RMS, GPU parity, masking, "
                f"independent-location rotation, scale-commutation, exact-recovery and batch-64 memory gates. "
                f"Six four-epoch smoke jobs passed independent replay audit. Measured ETA: {eta['estimated_full_training_hours']:.2f} h "
                f"({eta['estimate_plus_15_percent_hours']:.2f} h with 15% overhead). Full jobs are starting sequentially in "
                f"`{OUTPUT.relative_to(ROOT).as_posix()}/jobs`; targets remain closed and T08 stays open.")
            _append_luna('TRI-HAR/raw-vector RMS source matrix - RUNNING - 2026-12-21', launch_text)
            full_rows=[]; (OUTPUT/'jobs').mkdir(exist_ok=True)
            for job in full_jobs:
                status.update(current_job=job_id(job), current_epoch=0); atomic_json(OUTPUT/'status.json', status)
                result=train_job(job, fold_cache[job['fold']], OUTPUT/'jobs', FULL_EPOCHS, 'full', status)
                full_rows.append(result)
                status['completed_jobs']=len(full_rows); status['completed_epochs']=len(full_rows)*FULL_EPOCHS
                status['current_job']=None; status.pop('current_epoch', None)
                atomic_json(OUTPUT/'status.json', status)
            if dict(sources=source_hashes(), environment=environment('cuda'),
                    matrix_sha256=file_sha256(MATRIX), known_probe_sha256=file_sha256(KNOWN_PROBE)) != fp:
                raise RuntimeError('Source code or GPU environment fingerprint changed during the queue')
            full_audit=audit(OUTPUT/'jobs','full',fold_cache)
            if not full_audit.get('passed') or len(full_rows)!=18:
                raise RuntimeError('Independent full queue audit failed')
            atomic_json(OUTPUT/'audit.json', full_audit)
            paired=_independent_summary(full_rows,baseline)
            atomic_json(OUTPUT/'paired_summary.json',paired)
            atomic_json(OUTPUT/'matrix_summary.json',dict(passed=True,job_count=18,
                completed_epochs=558,full_audit_passed=True,smoke_audit_passed=True,
                measured_eta=eta,paired_summary='paired_summary.json',target_evaluations=0,
                heldout_test_npz_opened=False,t08_open=True))
            status.update(state='complete', completed_jobs=18, completed_epochs=558,
                current_job=None, current_epoch=None, target_evaluations=0, completed_at=time.time())
            atomic_json(OUTPUT/'status.json',status)
            _append_luna('TRI-HAR/raw-vector RMS source matrix - COMPLETE - 2026-12-21',
                f"Completed 18/18 jobs (558 epochs); independent replay audits passed. Results: `{OUTPUT.relative_to(ROOT).as_posix()}`. Measured ETA and paired subject/seed deltas are in `measured_eta.json` and `paired_summary.json`. Targets remain closed; T08 stays open.")
    except BaseException as exc:
        status.update(state='failed', error=f'{type(exc).__name__}: {exc}', failed_at=time.time())
        atomic_json(OUTPUT/'status.json', status)
        atomic_json(OUTPUT/'failure.json', dict(error=f'{type(exc).__name__}: {exc}', traceback=traceback.format_exc(),
            current_job=status.get('current_job'), completed_jobs=status.get('completed_jobs',0),
            target_evaluations=0, preserved_output=str(OUTPUT.relative_to(ROOT))))
        _append_luna('TRI-HAR/raw-vector RMS source matrix - FAILED - 2026-12-21',
            f"Stopped on `{type(exc).__name__}: {exc}`; partial evidence is preserved in `{OUTPUT.relative_to(ROOT).as_posix()}`. No automatic retry. Targets remain closed; T08 stays open.")
        raise
    finally:
        stop.set(); thread.join(timeout=2)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--launch', action='store_true')
    args=parser.parse_args()
    if not args.launch:
        matrix,_=matrix_jobs('full')
        print(json.dumps(dict(jobs=18,output=str(OUTPUT.relative_to(ROOT)),matrix=matrix),indent=2))
        return
    run_matrix()


if __name__=='__main__':
    main()
