"""Frozen routing and source-isolation helpers for the remaining O3 jobs."""
from copy import deepcopy

from .common import smoke_config

AUTHORIZED_PAIRS = ((2, 29), (2, 47), (5, 13), (5, 29), (5, 47),
                    (15, 13), (15, 29), (15, 47))
VALIDATION_SUBJECT = {2: 3, 5: 8, 15: 16}


def pair_id(fold, seed):
    return f'fold_{int(fold):02d}_seed_{int(seed)}'


def job_id(fold, seed, method):
    if method not in ('fedavg', 'fedbn'):
        raise ValueError(method)
    return f'{pair_id(fold, seed)}_{method}'


def build_config(fold, seed):
    fold, seed = int(fold), int(seed)
    if fold not in VALIDATION_SUBJECT or seed not in (13, 29, 47):
        raise ValueError(f'Unauthorized fold/seed route: {(fold, seed)}')
    config = deepcopy(smoke_config())
    config.update({
        'experiment': 'o3_ssm_federated_remaining_31r',
        'model': {'arm': 'none_clean', 'temporal': 'ssm', 'representation': 'mag_dot'},
        'methods': ['fedavg', 'fedbn'], 'folds': [fold], 'fold': fold,
        'validation_subject': VALIDATION_SUBJECT[fold], 'seed': seed, 'rounds': 31,
        'batch_size': 64, 'precision': 'fp32', 'target_evaluations': 0,
        'heldout_test_data_loaded': False,
        'scheduler': {'name': 'OneCycleLR', 'steps_per_round': 1, 'rounds': 31,
                      'pct_start': .3, 'div_factor': 1000., 'final_div_factor': 100.},
    })
    return config


def verify_source_isolation(fold, test_subject):
    test_subject = int(test_subject)
    errors = []
    if int(fold['test_subject']) != test_subject:
        errors.append('loaded fold identity differs from requested test subject')
    if test_subject in fold['client_subjects']:
        errors.append('held-out subject is included among clients')
    if int(fold['validation_subject']) in fold['client_subjects']:
        errors.append('validation subject is included among clients')
    if len(fold['client_subjects']) != 15:
        errors.append('expected exactly 15 source training clients')
    for entry in fold['access_log']:
        if int(entry['subject']) == test_subject:
            errors.append('held-out subject appears in source access log')
        if entry['scenario'] not in ('ideal', 'self'):
            errors.append('non-source scenario appears in source access log')
        if entry['scenario'] == 'induced':
            errors.append('target/induced recording accessed')
    if fold['counts']['train_windows'] != sum(fold['counts']['client_windows'].values()):
        errors.append('source client windows do not sum to fold training count')
    return {'passed': not errors, 'errors': errors,
            'fold': test_subject, 'validation_subject': int(fold['validation_subject']),
            'source_recordings_accessed': len(fold['access_log']),
            'training_clients': list(fold['client_subjects']),
            'training_windows': int(fold['counts']['train_windows']),
            'heldout_test_npz_opened': False, 'target_evaluations': 0}
