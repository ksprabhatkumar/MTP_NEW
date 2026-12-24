"""Fixed source-only nine-job uniform-peer ablation on the workstation."""
import argparse
import json
import os
import shutil
import time
from statistics import mean

from . import common
from .data import load_fold
from .fedhealth2_personalized import FOLDS, SEEDS, _run_job
from .rms_personalized_queue import check_receipt
from .uniform_peer_smoke import OUTPUT as SMOKE
from experiments.t11_core_confirmation.common import atomic_json, queue_lock

RESULTS = common.ROOT / 'results'
REFERENCE = RESULTS / 'fedhealth2_personalized_ws_r4'
OUTPUT = RESULTS / 'fedhealth2_uniform_peer_full_ws_r1'
STATE_KEYS = set('client_states client_bn server optimizer_states scheduler_states order_generator_states rng weight_matrix weight_distances'.split())


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def check_smoke(receipt):
    expected = dict(passed=True, rounds=5, round4_receivers_verified=15, clients_replayed=13,
                    target_evaluations=0, full_jobs_started=0)
    if any(receipt.get(key) != value for key, value in expected.items()):
        raise ValueError('Incomplete r2 smoke receipt')
    for name in ('warmup_checks', 'recovery'):
        checks = receipt[name]
        if set(checks) != STATE_KEYS or any(value is not True for value in checks.values()):
            raise ValueError(f'Incomplete r2 {name}')


def pair_scores(similar, uniform, fedbn):
    if not similar.keys() == uniform.keys() == fedbn.keys() or len(similar) != 15:
        raise ValueError('Client census differs')
    rows = {}
    for client, sim in similar.items():
        uni, base = uniform[client], fedbn[client]
        if sim is None and uni is None and base is None:
            rows[client] = None
            continue
        if any(score is None for score in (sim, uni, base)):
            raise ValueError(f'Missing paired client {client}')
        for key in ('window_ids_sha256', 'support'):
            if not sim[key] == uni[key] == base[key]:
                raise ValueError(f'Paired {key} differs for client {client}')
        row = dict(support=sim['support'], window_ids_sha256=sim['window_ids_sha256'])
        for metric in ('macro_f1', 'accuracy'):
            row[metric] = dict(similarity=sim[metric], uniform=uni[metric], fedbn=base[metric],
                               similarity_minus_uniform=sim[metric]-uni[metric],
                               uniform_minus_fedbn=uni[metric]-base[metric])
        rows[client] = row
    if sum(v is not None for v in rows.values()) != 13:
        raise ValueError('Unexpected source-self coverage')
    return rows


def references():
    check_smoke(read(SMOKE / 'smoke_audit.json'))
    check_receipt(read(REFERENCE / 'stage_audit.json'))
    refs = {}
    for f in FOLDS:
        for s in SEEDS:
            directory = REFERENCE / 'jobs' / f'fold_{f:02d}_seed_{s}'
            audit = read(directory / 'independent_audit.json')
            metrics = read(directory / 'metrics.json')
            base = read(directory / 'baseline_fedbn.json')
            if (audit['passed'] is not True or audit['rounds'] != 31 or audit['target_evaluations'] != 0
                    or (metrics['fold'], metrics['seed'], metrics['rounds'], metrics['target_evaluations'],
                        metrics['method']) != (f, s, 31, 0, 'f_fedhealth2_adaptation')
                    or base['round'] != 31 or base['target_evaluations'] != 0):
                raise ValueError(f'Invalid archived control: {directory}')
            sim = metrics['known_client_self_fixed_final']
            pair_scores(sim, sim, base['scores'])
            refs[f, s] = (directory, sim, base)
    return refs


def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    refs = references()
    with queue_lock(RESULTS / '.t11_device.lock'):
        OUTPUT.mkdir(exist_ok=False)
        status = dict(completed_jobs=0, target_evaluations=0, pid=os.getpid())
        try:
            common.configure('cuda')
            if shutil.disk_usage(OUTPUT).free < 5 * 1024**3:
                raise RuntimeError('Less than 5 GiB free')
            deadline = min(time.time()+20*3600, float(os.environ.get('MTP_QUEUE_DEADLINE_UTC', 'inf')))
            os.environ['MTP_QUEUE_DEADLINE_UTC'] = str(deadline)
            status.update(state='running', deadline_utc=deadline)
            jobs, comparisons, fold_means = [], {}, {}
            for f in FOLDS:
                fold = load_fold(f, 'mag_dot')
                fold_pairs = []
                for s in SEEDS:
                    directory, sim, base = refs[f, s]
                    job = dict(fold=f, seed=s)
                    status.update(current_job=job)
                    atomic_json(OUTPUT / 'status.json', status)
                    record = _run_job(job, fold, OUTPUT, base, uniform_reference=directory)
                    rows = pair_scores(sim, record['known_client_self'], base['scores'])
                    if fold_pairs and any((v is None) != (fold_pairs[0][k] is None) for k,v in rows.items()):
                        raise ValueError('Client coverage differs across seeds')
                    fold_pairs.append(rows)
                    comparisons[directory.name] = rows
                    jobs.append(dict(job, audit_passed=record['audit_passed'], epochs_or_rounds=record['epochs_or_rounds']))
                    atomic_json(OUTPUT / 'paired_clients.json', comparisons)
                    status.update(completed_jobs=len(jobs))
                    atomic_json(OUTPUT / 'status.json', status)
                fold_means[f] = {metric: mean(mean(rows[k][metric]['similarity_minus_uniform']
                                    for rows in fold_pairs) for k,v in fold_pairs[0].items() if v is not None)
                                 for metric in ('macro_f1', 'accuracy')}
            receipt = dict(passed=True, jobs=jobs, target_evaluations=0)
            check_receipt(receipt)
            atomic_json(OUTPUT / 'paired_summary.json', dict(contrast='similarity minus uniform',
                        fold_means=fold_means, equal_fold_mean={k: mean(v[k] for v in fold_means.values())
                        for k in ('macro_f1', 'accuracy')}))
            atomic_json(OUTPUT / 'stage_audit.json', receipt)
            status.update(state='complete', current_job=None)
        except BaseException as exc:
            status.update(state='stopped', error=repr(exc))
            raise
        finally:
            atomic_json(OUTPUT / 'status.json', status)


if __name__ == '__main__':
    main()
