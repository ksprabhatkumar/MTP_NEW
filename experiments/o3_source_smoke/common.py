"""Frozen Objective 3 source-only smoke settings and checkpoint helpers."""
import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np
import torch

from experiments.t10_temporal.model import TemporalFactorial, optimizer_groups
from experiments.t11_core_confirmation.common import atomic_json, atomic_torch, queue_lock
from summer_o3_federation import (apply_local_state, local_normalization_keys,
                                  round_communication_bytes, state_bytes,
                                  weighted_state_average)


ROOT = Path(__file__).resolve().parents[2]
METHODS = ('centralized', 'local_only', 'fedavg', 'fedbn')
FOLDS = (2, 5, 15)
SEED = 13
ROUNDS = 4
BATCH_SIZE = 64
LR = 1e-4
BETAS = (0.9, 0.999)
EPS = 1e-8
WEIGHT_DECAY = 5e-4
CLIP_NORM = 1.0
MODEL_SPEC = {'arm': 'none_clean', 'temporal': 'ssm', 'representation': 'mag_dot'}


def smoke_config():
    return {
        'experiment': 'o3_current_ssm_source_smoke_r1',
        'model': MODEL_SPEC.copy(), 'methods': list(METHODS),
        'folds': list(FOLDS), 'seed': SEED, 'rounds': ROUNDS,
        'batch_size': BATCH_SIZE, 'precision': 'fp32',
        'loss': 'clean_cross_entropy', 'optimizer': 'Adam',
        'optimizer_groups': 'experiments.t10_temporal.model.optimizer_groups',
        'lr': LR, 'betas': list(BETAS), 'eps': EPS,
        'weight_decay': WEIGHT_DECAY, 'clip_norm': CLIP_NORM,
        'scheduler': {'name': 'OneCycleLR', 'steps_per_round': 1,
                      'rounds': ROUNDS, 'pct_start': .3,
                      'div_factor': 1000., 'final_div_factor': 100.},
        'client_participation': 'all 15 source clients, one local pass per round',
        'checkpoint_selection': {
            'centralized_fedavg_fedbn': 'best source-validation ideal fixed-33 macro-F1; strict improvement; earliest tie',
            'local_only': 'best per-client source-self macro-F1; client with no self source uses final round',
        },
        'heldout_test_data_loaded': False,
        'target_evaluations': 0,
    }


def configure(device='cuda'):
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; stop before GPU recovery or smoke')
    if torch.__version__.split('+')[0] != '2.5.1':
        raise RuntimeError(f'Expected workstation torch 2.5.1; got {torch.__version__}')
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    if device == 'cuda':
        torch.backends.cudnn.deterministic = True


def seed_all(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def optimizer_for(model):
    return torch.optim.Adam(optimizer_groups(model), lr=LR, betas=BETAS,
                            eps=EPS, foreach=False, fused=False)


def scheduler_for(optimizer, rounds=ROUNDS):
    return torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=LR, steps_per_epoch=1, epochs=rounds,
        pct_start=.3, div_factor=1000., final_div_factor=100.)


def clone_state(state):
    return {key: value.detach().cpu().clone() for key, value in state.items()}


def state_digest(state):
    digest = hashlib.sha256()
    for key in sorted(state):
        value = state[key].detach().cpu().contiguous()
        digest.update(key.encode('utf-8'))
        digest.update(str(value.dtype).encode('ascii'))
        digest.update(str(tuple(value.shape)).encode('ascii'))
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def rng_state():
    return {
        'cpu': torch.get_rng_state().clone(),
        'cuda': [state.clone() for state in torch.cuda.get_rng_state_all()]
                if torch.cuda.is_available() else [],
        'python': random.getstate(), 'numpy': np.random.get_state(),
    }


def restore_rng(state):
    torch.set_rng_state(state['cpu'])
    if state['cuda']:
        torch.cuda.set_rng_state_all(state['cuda'])
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])


def make_model(initial_state=None, device='cuda', representation='mag_dot'):
    if representation in ('raw', 'magnitude'):
        # Reuse T12's audited representation-specific SSM input projection
        # while leaving shared T10/T11 modules and optimizer groups intact.
        from experiments.t12_representation.model import TemporalFactorial as RawTemporalFactorial
        import os
        previous = os.environ.get('MTP_T12_REPRESENTATION')
        os.environ['MTP_T12_REPRESENTATION'] = representation
        try:
            model = RawTemporalFactorial('none_clean', 'ssm')
        finally:
            if previous is None:
                os.environ.pop('MTP_T12_REPRESENTATION', None)
            else:
                os.environ['MTP_T12_REPRESENTATION'] = previous
    elif representation == 'mag_dot':
        model = TemporalFactorial('none_clean', 'ssm')
    else:
        raise ValueError(f'Unsupported O3 representation: {representation}')
    if initial_state is not None:
        model.load_state_dict(initial_state, strict=True)
    expected_width = {'raw': 6, 'magnitude': 2, 'mag_dot': 5}[representation]
    projections = (model.encoder.gin_agg.nn[0], model.encoder.gin_att.nn[0],
                   model.sender_encoder[0])
    if any(int(layer.in_features) != expected_width for layer in projections):
        raise RuntimeError(f'{representation} SSM projection width differs from {expected_width}')
    return model.to(device)


def initial_state(seed=SEED, representation='mag_dot'):
    seed_all(seed)
    model = make_model(representation=representation, device='cpu')
    state = clone_state(model.state_dict())
    if representation in ('raw', 'magnitude'):
        # Share every same-shaped weight with the same-seed mag+dot SSM;
        # input-projection matrices are representation specific. Biases and
        # all downstream tensors therefore match.
        shared = initial_state(seed, 'mag_dot')
        for name, value in state.items():
            if name in shared and shared[name].shape == value.shape:
                state[name] = shared[name].clone()
    return state


def order_generator(seed, client=None):
    value = seed + 10000 if client is None else seed + 10000 + int(client) * 1009
    return torch.Generator(device='cpu').manual_seed(value)


def train_pass(model, optimizer, part, generator, device='cuda'):
    model.train()
    count = len(part['y'])
    order = torch.randperm(count, generator=generator)
    order_hash = hashlib.sha256(order.numpy().tobytes()).hexdigest()
    total_loss = 0.0
    correct = 0
    grad_total = 0.0
    peak_before = torch.cuda.max_memory_allocated(device) if device == 'cuda' else 0
    started = __import__('time').perf_counter()
    for start in range(0, count, BATCH_SIZE):
        indexes = order[start:start + BATCH_SIZE]
        x = part['x'][indexes].to(device)
        y = part['y'][indexes].to(device)
        availability = part['a'][indexes].to(device)
        optimizer.zero_grad(set_to_none=True)
        logits, _ = model(x, availability)
        loss = torch.nn.functional.cross_entropy(logits, y)
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite Objective 3 clean CE loss')
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_NORM,
                                               error_if_nonfinite=True)
        optimizer.step()
        total_loss += float(loss.detach()) * len(y)
        correct += int((logits.argmax(-1) == y).sum())
        grad_total += float(grad) * len(y)
    if device == 'cuda':
        torch.cuda.synchronize()
    return {
        'windows': count, 'batches': (count + BATCH_SIZE - 1) // BATCH_SIZE,
        'loss': total_loss / count, 'accuracy': correct / count,
        'mean_grad_norm': grad_total / count, 'order_sha256': order_hash,
        'seconds': __import__('time').perf_counter() - started,
        'peak_cuda_allocated_mb': max(0, torch.cuda.max_memory_allocated(device) - peak_before) / 2**20
                                  if device == 'cuda' else 0.0,
    }


def evaluate_part(model, part, device='cuda', save_path=None):
    from workstation_experiments import metric_values
    model.eval()
    logits_all, labels_all = [], []
    with torch.inference_mode():
        for start in range(0, len(part['y']), BATCH_SIZE):
            stop = min(start + BATCH_SIZE, len(part['y']))
            x = part['x'][start:stop].to(device)
            availability = part['a'][start:stop].to(device)
            logits, _ = model(x, availability)
            if logits.dtype != torch.float32 or not torch.isfinite(logits).all():
                raise FloatingPointError('Invalid source-only evaluation logits')
            logits_all.append(logits.detach().cpu().numpy())
            labels_all.append(part['y'][start:stop].numpy())
    logits = np.concatenate(logits_all)
    labels = np.concatenate(labels_all)
    predictions = logits.argmax(-1)
    metrics = metric_values(labels, predictions)
    metrics['loss'] = float(torch.nn.functional.cross_entropy(
        torch.from_numpy(logits), torch.from_numpy(labels)))
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            save_path, logits=logits, labels=labels, predictions=predictions,
            subjects=part['subjects'], recordings=part['recordings'],
            scenarios=part['scenarios'], window_starts=part['window_starts'])
    return metrics, logits


def write_status(path, status):
    value = dict(status, pid=os.getpid(), updated=__import__('datetime').datetime.now().astimezone().isoformat())
    atomic_json(path / 'status.json', value)


def model_bytes(state, local_keys=()):
    return state_bytes(state, local_keys)


def communication_template(state, local_keys, clients):
    full = model_bytes(state)
    local = model_bytes(state, set(state) - set(local_keys))
    shared = full - local
    count = len(clients)
    return {
        'model_state_bytes': full, 'shared_state_bytes_per_client': shared,
        'local_bn_state_bytes_per_client': local,
        'fedavg': {'server_to_clients_per_round': count * full,
                   'clients_to_server_per_round': count * full,
                   'total_per_round': 2 * count * full},
        'fedbn': {'server_to_clients_per_round': count * shared,
                  'clients_to_server_shared_per_round': count * shared,
                  'source_bn_reference_uplink_per_round': count * local,
                  'total_per_round': 2 * count * shared + count * local,
                  'one_unseen_endpoint_reference_downlink_bytes': local},
    }


def new_output(path):
    path = Path(path).resolve()
    if path.exists():
        raise FileExistsError(f'Fresh output required: {path}')
    return path


def save_jsonl(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8', buffering=1) as stream:
        stream.write(json.dumps(row, allow_nan=False) + '\n')


__all__ = [
    'ROOT', 'METHODS', 'FOLDS', 'SEED', 'ROUNDS', 'BATCH_SIZE', 'LR',
    'BETAS', 'EPS', 'WEIGHT_DECAY', 'CLIP_NORM', 'MODEL_SPEC',
    'TemporalFactorial', 'optimizer_groups', 'local_normalization_keys',
    'apply_local_state', 'round_communication_bytes', 'weighted_state_average',
    'atomic_json', 'atomic_torch', 'queue_lock', 'smoke_config', 'configure',
    'seed_all', 'optimizer_for', 'scheduler_for', 'clone_state', 'state_digest',
    'rng_state', 'restore_rng', 'make_model', 'initial_state', 'order_generator',
    'train_pass', 'evaluate_part', 'write_status', 'communication_template',
    'new_output', 'save_jsonl',
]

