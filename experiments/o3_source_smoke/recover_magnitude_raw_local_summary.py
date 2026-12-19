"""Recover the completed 108-cell O3 summary without starting any training."""
import hashlib
import json
import time
from pathlib import Path

import torch

from . import magnitude_raw_local_matrix as matrix


ROOT = matrix.ROOT
OUTPUT = ROOT / 'results/o3_magnitude_raw_local_recovery_r2'


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def recover():
    source_status = matrix.read(matrix.OUTPUT / 'status.json')
    _, expected_jobs = matrix._matrix_jobs()
    expected_ids = {matrix.job_id(j) for j in expected_jobs}
    if (source_status.get('completed_jobs') != 45 or
            source_status.get('completed_rounds') != 45 * matrix.ROUNDS or
            set(source_status.get('completed_job_ids', [])) != expected_ids or
            source_status.get('last_completed_job') != matrix.job_id(expected_jobs[-1])):
        raise RuntimeError('Saved supervisor status does not show all 45 jobs complete')
    if source_status.get('error') != "KeyError(13)":
        raise RuntimeError('Expected the recorded final-summary KeyError; refusing unknown failed state')
    if source_status.get('target_evaluations') != 0 or source_status.get('keep_targets_closed') is not True:
        raise RuntimeError('Saved supervisor status does not preserve target isolation')

    matrix_spec, jobs = matrix._matrix_jobs()
    prior, reuse_gate = matrix._reuse_inventory()
    contract = matrix.read(matrix.OUTPUT / 'source_contract' / 'receipt.json')
    if contract.get('passed') is not True:
        raise RuntimeError('Saved source representation contract did not pass')
    new_cells = []
    pair_roots = []
    for job in jobs:
        out = matrix.job_output(job)
        audit = matrix.read(out / 'independent_audit.json')
        completion = matrix.read(out / 'job_completion.json')
        row = matrix.read(out / 'job_summary.json')
        config = matrix.read(out / 'config.json')
        manifest = matrix.read(out / 'source_manifest.json')
        if (audit.get('passed') is not True or audit.get('target_evaluations') != 0 or
                completion.get('audit_passed') is not True or completion.get('target_evaluations') != 0 or
                row.get('job_id') != matrix.job_id(job) or row.get('audit', {}).get('passed') is not True or
                row.get('audit', {}).get('target_evaluations') != 0):
            raise RuntimeError(f'Completion/audit receipt mismatch: {matrix.job_id(job)}')
        if (config.get('model', {}).get('representation') != job['representation'] or
                int(config.get('fold', -1)) != job['fold'] or int(config.get('seed', -1)) != job['seed'] or
                config.get('methods') != [job['method']] or int(config.get('rounds', -1)) != matrix.ROUNDS or
                int(manifest.get('fold', -1)) != job['fold'] or manifest.get('method') != job['method'] or
                manifest.get('representation') != job['representation'] or
                manifest.get('heldout_test_npz_opened') is not False):
            raise RuntimeError(f'Job config/manifest route mismatch: {matrix.job_id(job)}')
        if int(audit.get('expected_checkpoint_pairs', 0)) != (15 if job['method'] == 'local_only' else 1):
            raise RuntimeError(f'Independent checkpoint-pair audit count mismatch: {matrix.job_id(job)}')
        row = dict(row, source_path=str(out.relative_to(ROOT)),
                   audit_path=str((out / 'independent_audit.json').relative_to(ROOT)))
        if job['method'] == 'local_only':
            metrics = matrix.read(out / 'metrics.json')
            row['client_metrics'] = {
                'selection_set_scores': {s: v.get('known_client_self_selection_set')
                                         for s, v in metrics['clients'].items()},
                'fixed_final_scores': metrics['known_client_self_fixed_final']}
        new_cells.append(row)
        pair_roots.append((job, out, audit))

    if len(new_cells) != 45 or len(prior) != 63 or reuse_gate.get('completed_cells') != 63:
        raise RuntimeError(f'Expected 45 new plus 63 reused cells, got {len(new_cells)}+{len(prior)}')
    summary = matrix._final_summary(new_cells, prior, contract)
    summary.update({'recovery_only': True, 'training_relaunched': False,
        'recovered_from_status': '45/45 jobs completed; supervisor failed only during final summary assembly',
        'source_r1_preserved': True, 'reuse_gate': reuse_gate,
        'stage_gate_receipts': [str(matrix.OUTPUT / 'stage_gates' / rep / 'receipt.json')
                                for rep in ('magnitude', 'raw')],
        'review_export': {'source_review': 'review/source_review.md',
                          'matrix_summary': 'review/matrix_summary.json'}})
    if (summary.get('completed_cells') != 108 or summary.get('new_jobs') != 45 or
            summary.get('reused_cells') != 63 or summary.get('source_ideal_endpoint_count') != 81 or
            summary.get('local_only_endpoint_count') != 27):
        raise RuntimeError('Recovered matrix census or endpoint count mismatch')

    # Build a fresh independent best/latest inventory from the 108-cell source paths.
    cells = summary['cells']
    if len(cells) != 108:
        raise RuntimeError('Recovered summary does not contain 108 cells')
    checkpoint_rows = []
    expected_pairs = 0
    total_bytes = 0
    for cell in cells:
        root = ROOT / cell['source_path']
        if cell['method'] == 'local_only':
            clients = sorted((root / 'clients').glob('*'))
            if len(clients) != 15:
                raise RuntimeError(f'Local-only cell does not have 15 clients: {root}')
            folders = clients
        else:
            folders = [root]
        for folder in folders:
            best, latest = folder / 'best.pt', folder / 'latest.pt'
            if not best.is_file() or not latest.is_file():
                raise RuntimeError(f'Missing best/latest pair: {folder}')
            best_size, latest_size = best.stat().st_size, latest.stat().st_size
            if best_size <= 0 or latest_size <= 0:
                raise RuntimeError(f'Empty checkpoint: {folder}')
            # Load one file at a time to verify serialized latest checkpoint state and epoch count.
            latest_state = torch.load(latest, map_location='cpu', weights_only=False)
            step = int(latest_state.get('round', latest_state.get('epoch', -1)))
            if step != matrix.ROUNDS:
                raise RuntimeError(f'Latest checkpoint is not at round 31: {latest}')
            if not isinstance(latest_state.get('rng'), dict) or not latest_state.get('history'):
                raise RuntimeError(f'Latest checkpoint lacks RNG/history: {latest}')
            del latest_state
            checkpoint_rows.append({'job_id': cell['job_id'],
                'client': folder.name if cell['method'] == 'local_only' else None,
                'representation': cell['representation'], 'fold': cell['fold'],
                'seed': cell['seed'], 'method': cell['method'],
                'best_path': str(best.relative_to(ROOT)), 'best_bytes': best_size,
                'latest_path': str(latest.relative_to(ROOT)), 'latest_bytes': latest_size,
                'best_sha256': sha256(best), 'latest_sha256': sha256(latest),
                'latest_round': step})
            total_bytes += best_size + latest_size
            expected_pairs += 1
    if expected_pairs != 486 or len(checkpoint_rows) != 486:
        raise RuntimeError(f'Expected 486 checkpoint pairs, found {expected_pairs}')
    if sum(c['method'] == 'local_only' for c in cells) != 27:
        raise RuntimeError('Expected 27 local-only cells in full matrix')

    OUTPUT.mkdir(parents=True, exist_ok=False)
    result = {'passed': True, 'created_at_unix': time.time(),
        'source_root': str(matrix.OUTPUT.relative_to(ROOT)), 'source_r1_modified': False,
        'summary': summary, 'checkpoint_inventory': {
            'passed': True, 'expected_pairs': 486, 'verified_pairs': expected_pairs,
            'local_only_cells': 27, 'local_client_pairs': 405,
            'centralized_federated_pairs': 81, 'checkpoint_bytes': total_bytes,
            'rows': checkpoint_rows}}
    matrix.atomic_json(OUTPUT / 'matrix_summary_recovered.json', summary)
    matrix.atomic_json(OUTPUT / 'checkpoint_inventory_486.json', result['checkpoint_inventory'])
    matrix.atomic_json(OUTPUT / 'recovery_receipt.json', {k: v for k, v in result.items() if k != 'summary' and k != 'checkpoint_inventory'})
    # Read back artifacts and reassert persisted census.
    saved = matrix.read(OUTPUT / 'matrix_summary_recovered.json')
    inventory = matrix.read(OUTPUT / 'checkpoint_inventory_486.json')
    if saved.get('completed_cells') != 108 or inventory.get('verified_pairs') != 486:
        raise RuntimeError('Recovery outputs failed readback')
    return {'summary': saved, 'checkpoint_inventory': inventory,
            'output': str(OUTPUT.relative_to(ROOT))}


if __name__ == '__main__':
    result = recover()
    print(json.dumps({'output': result['output'],
        'summary': {k: result['summary'].get(k) for k in (
            'expected_cells', 'completed_cells', 'new_jobs', 'reused_cells',
            'source_ideal_endpoint_count', 'local_only_endpoint_count',
            'target_evaluations', 'heldout_test_files_opened', 't08_open')},
        'checkpoint_inventory': {k: result['checkpoint_inventory'].get(k) for k in (
            'passed', 'expected_pairs', 'verified_pairs', 'local_only_cells',
            'local_client_pairs', 'centralized_federated_pairs', 'checkpoint_bytes')}}, indent=2))
