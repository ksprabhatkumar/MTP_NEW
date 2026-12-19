"""Raw-axis SO(3) augmentation for source-only O3 training."""
import hashlib
import time

import torch
import torch.nn.functional as F

from o2_features import random_rotations, rotate_raw
from .common import BATCH_SIZE, CLIP_NORM


AUGMENTATION_SPEC = {
    'name': 'raw_axis_so3_per_window_sensor',
    'raw_channels': {'acceleration': [0, 1, 2], 'gyroscope': [3, 4, 5]},
    'rotation': 'same proper SO(3) matrix for acceleration and gyroscope at each sensor/window',
    'sampling': 'independent Haar-uniform quaternion per sampled window and sensor',
    'placement': 'rotate raw axes before persisted source-training normalization',
    'validation': 'no augmentation',
    'rng': 'torch global CPU/CUDA RNG persisted in latest checkpoint',
}


def rotate_normalized_raw(x, availability, mean, std, rotations):
    """Rotate normalized [B,T,9,6] samples in raw space, then renormalize."""
    if x.ndim != 4 or int(x.shape[-1]) != 6:
        raise ValueError('Expected normalized raw input [B,T,N,6]')
    if availability.shape != (len(x), x.shape[2]):
        raise ValueError('Availability must have shape [B,N]')
    if mean.shape != (1, 1, x.shape[2], 6) or std.shape != mean.shape:
        raise ValueError('Raw normalization moments must have shape [1,1,N,6]')
    if rotations.shape != (len(x), x.shape[2], 3, 3):
        raise ValueError('Rotations must have shape [B,N,3,3]')
    device = x.device
    mean, std = mean.to(device), std.to(device)
    physical_raw = x * std + mean
    rotated = rotate_raw(physical_raw, rotations.to(device))
    normalized = (rotated - mean) / std
    return normalized * availability.to(device)[:, None, :, None]


def random_rotate_normalized_raw(x, availability, mean, std, generator=None):
    rotation = random_rotations(len(x), int(x.shape[2]), x.device, generator=generator)
    return rotate_normalized_raw(x, availability, mean, std, rotation), rotation


def augmented_train_pass(model, optimizer, part, order_generator, mean, std, device='cuda'):
    """One existing O3 train pass with per-window, per-sensor SO(3) augmentation."""
    model.train()
    count = len(part['y'])
    order = torch.randperm(count, generator=order_generator)
    order_hash = hashlib.sha256(order.numpy().tobytes()).hexdigest()
    total_loss = 0.0
    correct = 0
    grad_total = 0.0
    peak_before = torch.cuda.max_memory_allocated(device) if device == 'cuda' else 0
    started = time.perf_counter()
    for start in range(0, count, BATCH_SIZE):
        indexes = order[start:start + BATCH_SIZE]
        x = part['x'][indexes].to(device)
        availability = part['a'][indexes].to(device)
        x, _ = random_rotate_normalized_raw(x, availability, mean, std)
        y = part['y'][indexes].to(device)
        optimizer.zero_grad(set_to_none=True)
        logits, _ = model(x, availability)
        loss = F.cross_entropy(logits, y)
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite Objective 3 rotation-augmented clean CE loss')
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
        'seconds': time.perf_counter() - started,
        'peak_cuda_allocated_mb': max(0, torch.cuda.max_memory_allocated(device) - peak_before) / 2**20
                                  if device == 'cuda' else 0.0,
        'augmentation': AUGMENTATION_SPEC['name'],
    }


def bind_training_pass(fold):
    """Temporarily bind this pass into the unchanged O3 training routines."""
    from . import training
    original = training.train_pass
    mean, std = fold['mean'].detach().cpu(), fold['std'].detach().cpu()

    def train_pass(model, optimizer, part, generator, device='cuda'):
        return augmented_train_pass(model, optimizer, part, generator, mean, std, device)

    class Binding:
        def __enter__(self):
            training.train_pass = train_pass
            return train_pass

        def __exit__(self, exc_type, exc, tb):
            training.train_pass = original
            return False

    return Binding()
