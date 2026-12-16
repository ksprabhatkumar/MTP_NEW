"""Independent first-aggregation checks for the 31-round source pilot."""
from collections import OrderedDict

import torch


def independently_aggregate(states, counts, exclude=(), preserved=None):
    if not states or len(states) != len(counts) or any(int(c) <= 0 for c in counts):
        raise ValueError('Aggregation inputs/counts invalid')
    excluded = set(exclude)
    total = sum(int(c) for c in counts)
    result = OrderedDict()
    for key in states[0]:
        ref = states[0][key]
        if key in excluded:
            if preserved is None:
                raise ValueError('Excluded local keys need server reference')
            result[key] = preserved[key].detach().cpu().clone()
        elif ref.is_floating_point():
            acc = torch.zeros(ref.shape, dtype=torch.float64)
            for state, count in zip(states, counts):
                if state[key].shape != ref.shape or state[key].dtype != ref.dtype:
                    raise ValueError(f'Client tensor shape/dtype differs: {key}')
                acc.add_(state[key].detach().cpu().double(), alpha=int(count) / total)
            result[key] = acc.to(dtype=ref.dtype)
        else:
            value = round(sum(int(state[key]) * int(count)
                              for state, count in zip(states, counts)) / total)
            result[key] = torch.tensor(value, dtype=ref.dtype)
    return result


def compare_state(expected, actual, exclude=(), preserved=None):
    errors = []
    if tuple(expected) != tuple(actual):
        return {'passed': False, 'errors': ['state keys/order differ'], 'max_abs_error': None}
    local = set(exclude)
    max_abs = 0.0
    for key in expected:
        left, right = expected[key].detach().cpu(), actual[key].detach().cpu()
        if left.shape != right.shape or left.dtype != right.dtype:
            errors.append(f'{key}: shape/dtype differ')
        elif key in local:
            if not torch.equal(left, right):
                errors.append(f'{key}: server-local value was not preserved exactly')
        elif left.is_floating_point():
            error = float((left.double() - right.double()).abs().max())
            max_abs = max(max_abs, error)
            if not torch.allclose(left, right, rtol=1e-6, atol=1e-7):
                errors.append(f'{key}: independent weighted mean differs')
        elif not torch.equal(left, right):
            errors.append(f'{key}: integer aggregation differs')
    return {'passed': not errors, 'errors': errors, 'max_abs_error': max_abs}


def verify_first_aggregation(method, incoming, client_states, subject_ids,
                             observed_windows, manifest_counts, outgoing,
                             client_bn, source_reference, local_keys):
    errors = []
    if subject_ids != sorted((int(s) for s in manifest_counts)):
        errors.append('subject IDs differ from manifest client list')
    for subject, observed in zip(subject_ids, observed_windows):
        if int(observed) != int(manifest_counts[str(subject)]):
            errors.append(f'client {subject}: observed sample count differs from manifest')
    if len(client_states) != 15 or len(observed_windows) != 15:
        errors.append('expected 15 source client states/counts')
    if sum(map(int, observed_windows)) != sum(map(int, manifest_counts.values())):
        errors.append('observed aggregate sample count differs from manifest total')
    expected = independently_aggregate(client_states, observed_windows,
        exclude=local_keys if method == 'fedbn' else (), preserved=incoming)
    server_check = compare_state(expected, outgoing,
        exclude=local_keys if method == 'fedbn' else (), preserved=incoming)
    if not server_check['passed']:
        errors.extend(server_check['errors'])
    bn_checks = {}
    if method == 'fedbn':
        for sid, state in zip(subject_ids, client_states):
            retained = client_bn[str(sid)]
            for key in local_keys:
                if not torch.equal(retained[key].cpu(), state[key].cpu()):
                    errors.append(f'client {sid}: retained BN differs for {key}')
        expected_reference = independently_aggregate(client_states, observed_windows)
        for key in local_keys:
            left, right = expected_reference[key].cpu(), source_reference[key].cpu()
            ok = (left.shape == right.shape and left.dtype == right.dtype
                  and (torch.equal(left, right) if not left.is_floating_point()
                       else torch.allclose(left, right, rtol=1e-6, atol=1e-7)))
            bn_checks[key] = {'passed': bool(ok), 'max_abs_error':
                float((left.double()-right.double()).abs().max()) if left.is_floating_point() else 0.0}
            if not ok:
                errors.append(f'source BN reference differs for {key}')
        for key in outgoing:
            if key not in local_keys and not torch.equal(
                    outgoing[key].cpu(), source_reference[key].cpu()):
                errors.append(f'source reference shared state differs from server for {key}')
    return {'passed': not errors, 'errors': errors,
            'server_aggregation': server_check,
            'fedbn_bn_reference_checks': bn_checks,
            'observed_total_windows': int(sum(map(int, observed_windows))),
            'client_count': len(subject_ids)}
