"""Load only fold source clients and source validation recordings."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from o2_features import features

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / 'dataset' / 'workstation_o1'
AUDIT_PATH = CACHE / 'audit.json'
FOLD_PATH = ROOT / 'results/summer_o1_session_20261017_232945/training/fold_preflight.json'
INVALID = {'subject6_self.log', 'subject13_self.log', 'subject15_mutual4.log'}
TEST_SUBJECTS = (2, 5, 15)
VALIDATION = {2: 3, 5: 8, 15: 16}


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _load_recording(row, role, test_subject, access_log, representation='mag_dot'):
    source = row['source']
    subject = int(row['subject'])
    scenario = row['scenario']
    if subject == test_subject:
        raise AssertionError(f'Attempted held-out test recording access: {source}')
    if scenario not in ('ideal', 'self'):
        raise AssertionError(f'Non-source placement is forbidden: {source}')
    path = CACHE / (Path(source).stem + '.npz')
    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=False) as archive:
        required = {'x', 'y', 'availability', 'starts'}
        if not required.issubset(archive.files):
            raise ValueError(f'{source}: missing arrays {sorted(required-set(archive.files))}')
        raw_np = np.asarray(archive['x'], dtype=np.float32)
        labels_np = np.asarray(archive['y'], dtype=np.int64)
        availability_np = np.asarray(archive['availability'], dtype=np.bool_)
        starts_np = np.asarray(archive['starts'], dtype=np.int64)
    if len(labels_np) != int(row['windows']) or raw_np.shape != (len(labels_np), 50, 9, 6):
        raise ValueError(f'{source}: cache shape/count differs from audit')
    if availability_np.shape != (len(labels_np), 9) or starts_np.shape != (len(labels_np),):
        raise ValueError(f'{source}: metadata shape differs')
    if not np.isin(labels_np, np.arange(33)).all() or not np.isfinite(raw_np).all():
        raise ValueError(f'{source}: invalid source samples')
    if not availability_np.any(axis=1).all():
        raise ValueError(f'{source}: a source window has no available sensor')
    raw = torch.from_numpy(raw_np)
    # ``raw`` preserves all original axes. Magnitude and mag+dot use the
    # established feature extractor; magnitude is its first two channels.
    encoded = (raw if representation == 'raw' else features(raw, representation)).contiguous()
    part = {
        'x_raw': raw,
        'x_features': encoded,
        'y': torch.from_numpy(labels_np),
        'a': torch.from_numpy(availability_np),
        'recordings': np.full(len(labels_np), source, dtype='U64'),
        'window_starts': starts_np.copy(),
        'subjects': np.full(len(labels_np), subject, dtype=np.int64),
        'scenarios': np.full(len(labels_np), scenario, dtype='U16'),
    }
    access_log.append({
        'recording': source, 'subject': subject, 'scenario': scenario,
        'role': role, 'windows': len(labels_np), 'sha256': file_sha256(path),
    })
    return part


def _concat(parts):
    if not parts:
        return None
    result = {}
    for key in ('x_raw', 'x_features', 'y', 'a'):
        result[key] = torch.cat([part[key] for part in parts], dim=0)
    for key in ('recordings', 'window_starts', 'subjects', 'scenarios'):
        result[key] = np.concatenate([part[key] for part in parts])
    return result


def _normalize(part, mean, std):
    if part is None:
        return None
    x = (part['x_features'] - mean) / std
    part = dict(part)
    part['x'] = x * part['a'][:, None, :, None]
    if not torch.isfinite(part['x']).all():
        raise FloatingPointError('Nonfinite normalized source inputs')
    return part


def load_fold(test_subject, representation='mag_dot'):
    """Build one strictly source-only fold; never opens held-out test NPZs."""
    test_subject = int(test_subject)
    if representation not in ('raw', 'mag_dot', 'magnitude'):
        raise ValueError(f'Unsupported O3 representation: {representation}')
    if test_subject not in TEST_SUBJECTS:
        raise ValueError(test_subject)
    frozen = json.loads(FOLD_PATH.read_text(encoding='utf-8'))[str(test_subject)]
    validation_subject = int(frozen['validation_subject'])
    if validation_subject != VALIDATION[test_subject]:
        raise ValueError(f'Validation subject changed in fold {test_subject}')
    client_subjects = tuple(sorted(int(s) for s in frozen['train_subjects']))
    if len(client_subjects) != 15 or test_subject in client_subjects or validation_subject in client_subjects:
        raise ValueError(f'Invalid client membership for fold {test_subject}')
    if set(client_subjects) != set(range(1, 18)) - {test_subject, validation_subject}:
        raise ValueError(f'Client membership differs from the frozen fold {test_subject}')

    audit = json.loads(AUDIT_PATH.read_text(encoding='utf-8'))
    access_log = []
    rows = audit['recordings']
    clients = {subject: {'train_parts': [], 'self_parts': []}
               for subject in client_subjects}
    validation_parts = []
    for row in rows:
        subject = int(row['subject'])
        scenario = row['scenario']
        source = row['source']
        if source in INVALID:
            continue
        if subject in clients and scenario == 'ideal':
            clients[subject]['train_parts'].append(
                _load_recording(row, 'source_ideal_train', test_subject, access_log, representation))
        elif subject in clients and scenario == 'self':
            clients[subject]['self_parts'].append(
                _load_recording(row, 'source_client_self', test_subject, access_log, representation))
        elif subject == validation_subject and scenario == 'ideal':
            validation_parts.append(
                _load_recording(row, 'source_validation_ideal', test_subject, access_log, representation))

    for subject, entry in clients.items():
        entry['train'] = _concat(entry.pop('train_parts'))
        entry['known_self'] = _concat(entry.pop('self_parts'))
        if entry['train'] is None or len(entry['train']['y']) == 0:
            raise ValueError(f'Empty source ideal client {subject} in fold {test_subject}')
    validation_raw = _concat(validation_parts)
    if validation_raw is None or not len(validation_raw['y']):
        raise ValueError(f'Empty source ideal validation for fold {test_subject}')

    # Match T11/O2 source normalization: feature moments over source ideal
    # training windows and time only, with correction=1, before availability mask.
    train_features = torch.cat([clients[s]['train']['x_features'] for s in client_subjects])
    mean = train_features.mean(dim=(0, 1), keepdim=True)
    std = train_features.std(dim=(0, 1), keepdim=True).clamp_min(1e-6)
    if not torch.isfinite(mean).all() or not torch.isfinite(std).all() or not (std > 0).all():
        raise ValueError('Invalid source-train feature moments')
    total_train_windows = sum(len(clients[s]['train']['y']) for s in client_subjects)
    if total_train_windows != int(frozen['counts']['train']):
        raise ValueError(f'Fold {test_subject} source train-window count mismatch')
    if len(validation_raw['y']) != int(frozen['counts']['val_ideal']):
        raise ValueError(f'Fold {test_subject} source validation count mismatch')
    for subject in client_subjects:
        clients[subject]['train'] = _normalize(clients[subject]['train'], mean, std)
        clients[subject]['known_self'] = _normalize(clients[subject]['known_self'], mean, std)
    validation = _normalize(validation_raw, mean, std)

    loaded_subjects = {item['subject'] for item in access_log}
    loaded_scenarios = {item['scenario'] for item in access_log}
    if test_subject in loaded_subjects or loaded_scenarios.intersection({'induced'}):
        raise AssertionError('Zero-target-access gate failed')
    return {
        'test_subject': test_subject,
        'validation_subject': validation_subject,
        'client_subjects': client_subjects,
        'clients': clients,
        'validation_ideal': validation,
        'mean': mean,
        'std': std,
        'normalization': {
            'source': 'all source ideal training clients only',
            'feature_mode': representation, 'shape': list(mean.shape),
            'correction': 1, 'windows': total_train_windows,
            'time_steps_per_window': 50,
            'observations_per_sensor_feature': total_train_windows * 50,
        },
        'access_log': access_log,
        'counts': {
            'train_windows': total_train_windows,
            'validation_ideal_windows': len(validation['y']),
            'client_windows': {str(s): len(clients[s]['train']['y']) for s in client_subjects},
            'client_self_windows': {str(s): (0 if clients[s]['known_self'] is None
                                                else len(clients[s]['known_self']['y']))
                                    for s in client_subjects},
        },
        'fold_fingerprint': {
            'audit_sha256': file_sha256(AUDIT_PATH),
            'fold_preflight_sha256': file_sha256(FOLD_PATH),
            'recording_hashes': {entry['recording']: entry['sha256']
                                 for entry in access_log},
        },
    }
