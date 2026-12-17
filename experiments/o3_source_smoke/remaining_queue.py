"""Sequential, audited launcher for the remaining 16 Objective 3 pilot jobs."""
import json
import os
import time
import traceback
from collections import defaultdict
from pathlib import Path

import torch

from .common import ROOT, atomic_json, configure, initial_state, state_digest, queue_lock
from .data import load_fold, file_sha256
from .gpu_recovery import do_round
from .pilot import _first_round_observer, _validate_gates, main as run_pair
from .pilot_audit import main as audit_pair
from .pilot_recovery import main as run_recovery
from .remaining_queue_utils import (AUTHORIZED_PAIRS, build_config, job_id,
                                    pair_id, verify_source_isolation)
from .training import run_federated


OUTPUT = ROOT / 'results/o3_ssm_source_remaining_31r_ws_r1'
PILOT = ROOT / 'results/o3_ssm_source_pilot_31r_ws_r1'
CONTROL = ROOT / 'results/o3_ssm_central_control_ws_r2'
METHODS = ('fedavg', 'fedbn')


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _verify_prior_gates():
    recovery = PILOT / 'gates/round_boundary_31r/receipt.json'
    gates = _validate_gates(recovery)
    pilot_audit = _read(PILOT / 'pilot_audit.json')
    if (not pilot_audit.get('passed') or pilot_audit.get('completed_jobs') != 2
            or pilot_audit.get('completed_rounds') != 62
            or pilot_audit.get('target_evaluations') != 0):
        raise RuntimeError('Original two-job pilot audit is not a passed zero-target audit')
    control_audit = _read(CONTROL / 'replay_audit.json')
    if not control_audit.get('passed') or control_audit.get('target_evaluations') != 0:
        raise RuntimeError('Matched centralized r2 replay audit failed')
    if OUTPUT.exists():
        raise FileExistsError(f'Remaining queue output must be fresh: {OUTPUT}')
    return {'prior_gate_receipts': {k: str(v) for k, v in gates.items()},
            'pilot_audit': str(PILOT / 'pilot_audit.json'),
            'central_control_audit': str(CONTROL / 'replay_audit.json')}


def _verify_no_duplicate_jobs():
    targets = set(AUTHORIZED_PAIRS)
    duplicates, unresolved = [], []
    for latest in (ROOT / 'results').rglob('latest.pt'):
        method_dir = latest.parent
        fold_dir = method_dir.parent
        if method_dir.name not in METHODS or not fold_dir.name.startswith('fold_'):
            continue
        try:
            fold_id = int(fold_dir.name.split('_')[1])
        except (IndexError, ValueError):
            continue
        if not any(pair[0] == fold_id for pair in targets):
            continue
        pair_root = fold_dir.parent
        config_path = pair_root / 'config.json'
        if not config_path.is_file():
            unresolved.append(str(latest))
            continue
        try:
            config = _read(config_path)
        except Exception:
            unresolved.append(str(latest))
            continue
        seeds = set()
        if isinstance(config.get('folds'), list) and fold_id in config['folds']:
            seeds.add(int(config.get('seed', -1)))
        if config.get('fold') == fold_id:
            seeds.add(int(config.get('seed', -1)))
        if int(config.get('rounds', 0)) >= 31:
            for pair in targets:
                if pair[0] == fold_id and pair[1] in seeds and pair_root != OUTPUT:
                    duplicates.append({'pair': list(pair), 'method': method_dir.name,
                                        'latest': str(latest), 'config': str(config_path)})
    if unresolved:
        raise RuntimeError(f'Could not identify existing fold artifacts; duplicate gate unresolved: {unresolved}')
    if duplicates:
        raise RuntimeError(f'Authorized jobs already have full artifacts: {duplicates}')
    return {'passed': True, 'authorized_pair_count': len(targets),
            'new_job_count': 2 * len(targets), 'duplicates': duplicates,
            'unresolved_candidate_artifacts': unresolved,
            'reused_pilot_pair': [2, 13], 'centralized_control_reused': True}


def _routing_and_isolation_contract():
    routing = []
    for fold_id, seed in AUTHORIZED_PAIRS:
        cfg = build_config(fold_id, seed)
        if (cfg['fold'] != fold_id or cfg['folds'] != [fold_id]
                or cfg['seed'] != seed or cfg['rounds'] != 31
                or cfg['validation_subject'] != {2: 3, 5: 8, 15: 16}[fold_id]):
            raise RuntimeError(f'Non-default fold/seed routing failed for {(fold_id, seed)}')
        for method in METHODS:
            job_id(fold_id, seed, method)
        routing.append({'pair': [fold_id, seed], 'pair_id': pair_id(fold_id, seed),
                        'job_ids': [job_id(fold_id, seed, m) for m in METHODS],
                        'validation_subject': cfg['validation_subject']})
    seed_digests = {}
    for seed in (13, 29, 47):
        first, second = state_digest(initial_state(seed)), state_digest(initial_state(seed))
        if first != second:
            raise RuntimeError(f'Same-seed initialization is not reproducible: {seed}')
        seed_digests[str(seed)] = first
    if len(set(seed_digests.values())) != 3:
        raise RuntimeError('Initialization did not change across seeds')
    source = []
    for fold_id in (2, 5, 15):
        loaded = load_fold(fold_id)
        report = verify_source_isolation(loaded, fold_id)
        if not report['passed']:
            raise RuntimeError(f'Source isolation failed for fold {fold_id}: {report["errors"]}')
        source.append(report)
    ids = [job['job_ids'][i] for job in routing for i in range(2)]
    if len(ids) != 16 or len(set(ids)) != 16:
        raise RuntimeError('Authorized job IDs are not 16 unique identifiers')
    return {'passed': True, 'routing': routing, 'job_ids': ids,
            'same_seed_initialization_digests': seed_digests,
            'source_isolation_by_fold': source,
            'paired_methods_receive_one_shared_initial_state': True}


def _production_first_aggregation_preflight(root):
    fold_id, seed = 5, 29
    fold = load_fold(fold_id)
    isolation = verify_source_isolation(fold, fold_id)
    if not isolation['passed']:
        raise RuntimeError(f'Preflight source isolation failed: {isolation["errors"]}')
    config = build_config(fold_id, seed)
    initial = initial_state(seed)
    results = {}
    for method in METHODS:
        out = root / f'fold_{fold_id:02d}' / method
        callback = _first_round_observer(out, fold, method)
        with queue_lock(ROOT / 'results/.t11_device.lock'):
            run_federated(fold, initial, method, out, config, device='cuda',
                          aggregation_observer=callback, evaluate_known_self=False,
                          round_limit=1)
        checked = _read(out / 'round1_aggregation_check.json')
        latest = torch.load(out / 'latest.pt', map_location='cpu', weights_only=False)
        if not checked.get('passed') or latest.get('round') != 1:
            raise RuntimeError(f'{method} bounded production aggregation gate failed')
        if latest['config'].get('fold') != fold_id or latest['config'].get('seed') != seed:
            raise RuntimeError(f'{method} preflight checkpoint fold/seed route mismatch')
        results[method] = {'aggregation_passed': True, 'round': 1,
                            'observed_total_windows': checked['observed_total_windows'],
                            'initial_state_sha256': state_digest(initial)}
    if results['fedavg']['initial_state_sha256'] != results['fedbn']['initial_state_sha256']:
        raise RuntimeError('Preflight FedAvg/FedBN initialization mismatch')
    return {'passed': True, 'fold': fold_id, 'seed': seed,
            'scheduler_total_steps': 31, 'methods': results,
            'target_evaluations': 0}


def _summarize_pair(pair_root, fold_id, seed):
    methods = {}
    for method in METHODS:
        m = _read(pair_root / f'fold_{fold_id:02d}' / method / 'metrics.json')
        vals = [float(x['source_validation_ideal']['macro_f1']) for x in m['history']]
        methods[method] = {'best_macro_f1': max(vals), 'best_round': vals.index(max(vals)) + 1,
                           'final_macro_f1': vals[-1],
                           'target_evaluations': m['target_evaluations']}
    return {'fold': fold_id, 'seed': seed,
            'validation_subject': {2: 3, 5: 8, 15: 16}[fold_id],
            'methods': methods,
            'fedbn_minus_fedavg_best': methods['fedbn']['best_macro_f1'] - methods['fedavg']['best_macro_f1'],
            'fedbn_minus_fedavg_final': methods['fedbn']['final_macro_f1'] - methods['fedavg']['final_macro_f1']}


def main():
    configure('cuda')
    prior = _verify_prior_gates()
    duplicate_gate = _verify_no_duplicate_jobs()
    OUTPUT.mkdir(parents=True)
    status_path = OUTPUT / 'status.json'
    status = {'state': 'preflight', 'expected_jobs': 16, 'completed_jobs': 0,
              'expected_pairs': 8, 'completed_pairs': 0, 'completed_rounds': 0,
              'target_evaluations': 0, 'keep_t08_open': True,
              'started_at': time.time()}
    atomic_json(status_path, status)
    try:
        contract = _routing_and_isolation_contract()
        atomic_json(OUTPUT / 'prior_gates.json', prior)
        atomic_json(OUTPUT / 'duplicate_gate.json', duplicate_gate)
        atomic_json(OUTPUT / 'preflight/route_source_contract.json', contract)
        recovery_path = OUTPUT / 'preflight/nondefault_recovery'
        run_recovery(recovery_path, fold_id=5, seed=29)
        recovery = _read(recovery_path / 'receipt.json')
        if (not recovery.get('passed') or recovery.get('fold') != 5
                or recovery.get('seed') != 29 or recovery.get('target_evaluations') != 0):
            raise RuntimeError('Non-default exact recovery gate failed')
        status.update({'state': 'preflight_first_aggregation', 'preflight_recovery_passed': True})
        atomic_json(status_path, status)
        first_agg = _production_first_aggregation_preflight(OUTPUT / 'preflight/production_round1')
        atomic_json(OUTPUT / 'preflight/production_round1/receipt.json', first_agg)
        status.update({'state': 'running', 'preflight_first_aggregation_passed': True,
                       'current_pair': None})
        atomic_json(status_path, status)

        pair_summaries = []
        for pair_index, (fold_id, seed) in enumerate(AUTHORIZED_PAIRS, 1):
            pair_root = OUTPUT / 'jobs' / pair_id(fold_id, seed)
            if pair_root.exists():
                raise FileExistsError(f'Refusing to reuse pair output: {pair_root}')
            pair_root.mkdir(parents=True)
            gates_dir = pair_root / 'gates'
            gates_dir.mkdir()
            status.update({'current_pair': [fold_id, seed], 'current_pair_index': pair_index,
                           'state': 'running'})
            atomic_json(status_path, status)
            recovery_out = gates_dir / 'round_boundary_31r'
            run_recovery(recovery_out, fold_id=fold_id, seed=seed)
            recovery_json = _read(recovery_out / 'receipt.json')
            if (not recovery_json.get('passed') or recovery_json.get('fold') != fold_id
                    or recovery_json.get('seed') != seed):
                raise RuntimeError(f'Exact recovery failed for {(fold_id, seed)}')
            run_pair(pair_root, recovery_out / 'receipt.json', fold_id, seed)
            audit_pair(pair_root)
            audit = _read(pair_root / 'pilot_audit.json')
            if not audit.get('passed') or audit.get('target_evaluations') != 0:
                raise RuntimeError(f'Independent audit failed for {(fold_id, seed)}')
            summary = _summarize_pair(pair_root, fold_id, seed)
            pair_summaries.append(summary)
            status['completed_pairs'] += 1
            status['completed_jobs'] += 2
            status['completed_rounds'] += 62
            status['last_completed_pair'] = [fold_id, seed]
            atomic_json(status_path, status)

        by_validation = defaultdict(list)
        for item in pair_summaries:
            by_validation[str(item['validation_subject'])].append(item)
        means = {}
        for validation, rows in by_validation.items():
            means[validation] = {
                'seed_count': len(rows),
                'mean_fedbn_minus_fedavg_best': sum(x['fedbn_minus_fedavg_best'] for x in rows) / len(rows),
                'mean_fedbn_minus_fedavg_final': sum(x['fedbn_minus_fedavg_final'] for x in rows) / len(rows),
            }
        summary = {'authorized_new_jobs': 16, 'reused_pilot_jobs': 2,
                   'pilot_pair_reused': [2, 13], 'centralized_control_reused': [2, 13],
                   'completed_new_jobs': status['completed_jobs'],
                   'completed_rounds': status['completed_rounds'],
                   'pairs': pair_summaries, 'paired_deltas_mean_by_validation_subject': means,
                   'target_evaluations': 0, 'heldout_test_files_opened': False,
                   'other_jobs_pending': True, 't08_open': True}
        atomic_json(OUTPUT / 'queue_summary.json', summary)
        status.update({'state': 'complete', 'current_pair': None,
                       'completed_at': time.time(), 'target_evaluations': 0})
        atomic_json(status_path, status)
        print(json.dumps(summary, indent=2))
    except BaseException as exc:
        status.update({'state': 'failed', 'error': repr(exc),
                       'traceback': traceback.format_exc(), 'failed_at': time.time()})
        atomic_json(OUTPUT / 'failure.json', status)
        atomic_json(status_path, status)
        raise


if __name__ == '__main__':
    main()
