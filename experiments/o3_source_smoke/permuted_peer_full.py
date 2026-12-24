"""Source-only sensitivity study with four prespecified peer assignments."""
import argparse
import os
import shutil
import time
from statistics import mean

import numpy as np

from . import common
from .data import load_fold
from .fedhealth2_personalized import FOLDS, SEEDS, _run_job
from .permuted_peer_smoke import OUTPUT as SMOKE, reassign
from .uniform_peer_full import RESULTS, check_receipt, check_smoke, pair_scores, read, references
from experiments.t11_core_confirmation.common import atomic_json, queue_lock

ASSIGNMENTS = (1, 2, 3, 4)
OUTPUT = RESULTS / 'fedhealth2_permuted_peer_4x9_ws_r1'


def preflight():
    refs = references()
    check_smoke(read(SMOKE / 'smoke_audit.json'))
    cfg = read(SMOKE / 'config.json')
    if (cfg['fold'], cfg['seed'], cfg['permutation_seed']) != (2, 13, 1):
        raise ValueError('Smoke identity differs')
    names = sorted(d.name for d, _, _ in refs.values())
    if sorted(read(SMOKE / 'checkpoint_inventory.json')['pairs']) != names:
        raise ValueError('Incomplete uniform-peer checkpoint inventory')
    for (fold, seed), (directory, _, _) in refs.items():
        ref = read(directory / 'client_weights.json')
        weights = np.array(ref['weights'])
        matrices = []
        for assignment in ASSIGNMENTS:
            matrix, _ = reassign(weights, ref['subjects'], assignment)
            np.testing.assert_array_equal(np.sort(matrix, axis=1), np.sort(weights, axis=1))
            if any(np.array_equal(matrix, prior) for prior in matrices):
                raise ValueError('Duplicate effective assignment')
            matrices.append(matrix)
        if (fold, seed) == (2, 13):
            tested = read(SMOKE / 'weights.json')
            if tested['subjects'] != ref['subjects']:
                raise ValueError('Smoke client order differs')
            np.testing.assert_array_equal(matrices[0], tested['weights'])
    return refs


def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    refs = preflight()
    with queue_lock(RESULTS / '.t11_device.lock'):
        OUTPUT.mkdir(exist_ok=False)
        started = time.time()
        status = dict(state='running', completed_jobs=0, expected_jobs=36, target_evaluations=0)
        try:
            common.configure('cuda')
            if shutil.disk_usage(OUTPUT).free < 10 * 1024**3:
                raise RuntimeError('Less than 10 GiB free')
            deadline = min(started + 20*3600, float(os.environ.get('MTP_QUEUE_DEADLINE_UTC', 'inf')))
            os.environ['MTP_QUEUE_DEADLINE_UTC'] = str(deadline)
            status.update(deadline_utc=deadline, pid=os.getpid())
            summaries = {}
            for assignment in ASSIGNMENTS:
                root = OUTPUT / f'assignment_{assignment}'
                rows, fold_means = [], {}
                for fold_id in FOLDS:
                    fold = load_fold(fold_id, 'mag_dot')
                    deltas = []
                    for seed in SEEDS:
                        job = dict(fold=fold_id, seed=seed)
                        status.update(current_job=dict(job, assignment=assignment))
                        atomic_json(OUTPUT / 'status.json', status)
                        directory, similar, base = refs[fold_id, seed]
                        record = _run_job(job, fold, root, base, uniform_reference=directory,
                                          permutation_seed=assignment)
                        paired = pair_scores(similar, record['known_client_self'], base['scores'])
                        available = [r for r in paired.values() if r is not None]
                        # The shared pairing helper calls its candidate "uniform".
                        # Save the actual method name throughout this study.
                        for r in available:
                            for metric in ('accuracy', 'macro_f1'):
                                values = r[metric]
                                values['permuted'] = values.pop('uniform')
                                values['similarity_minus_permuted'] = values.pop('similarity_minus_uniform')
                                values['permuted_minus_fedbn'] = values.pop('uniform_minus_fedbn')
                        atomic_json(root/'jobs'/directory.name/'paired_clients.json', paired)
                        deltas.append({m: mean(r[m]['similarity_minus_permuted'] for r in available)
                                       for m in ('accuracy', 'macro_f1')})
                        rows.append(dict(job, audit_passed=record['audit_passed'],
                                         epochs_or_rounds=record['epochs_or_rounds']))
                        status['completed_jobs'] += 1
                        atomic_json(OUTPUT / 'status.json', status)
                    fold_means[fold_id] = {m: mean(v[m] for v in deltas) for m in deltas[0]}
                    del fold
                receipt = dict(passed=True, jobs=rows, target_evaluations=0)
                check_receipt(receipt)
                atomic_json(root / 'stage_audit.json', receipt)
                summaries[assignment] = fold_means
                atomic_json(OUTPUT / 'assignment_fold_means.json', summaries)
            overall = {m: mean(v[m] for folds in summaries.values() for v in folds.values())
                       for m in ('accuracy', 'macro_f1')}
            atomic_json(OUTPUT / 'stage_audit.json', dict(passed=True, jobs=status['completed_jobs'],
                        rounds=36*31, target_evaluations=0, similarity_minus_permuted=overall))
            status.update(state='complete', current_job=None)
        except BaseException as exc:
            status.update(state='stopped', error=repr(exc))
            raise
        finally:
            atomic_json(OUTPUT / 'status.json', dict(status, elapsed_seconds=time.time()-started))


if __name__ == '__main__':
    main()
