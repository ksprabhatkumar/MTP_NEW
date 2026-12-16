"""Independent evidence audit for the Objective 3 source-only smoke."""
import json
import argparse
from pathlib import Path

import torch

from .common import FOLDS, METHODS, ROOT, atomic_json


def main(output, report=None):
    output = Path(output).resolve()
    failures, checked = [], []
    for fold in FOLDS:
        fold_dir = output / f'fold_{fold:02d}'
        manifest = json.loads((fold_dir / 'source_manifest.json').read_text(encoding='utf-8'))
        if manifest['heldout_test_npz_opened'] or manifest['target_evaluations'] != 0:
            failures.append(f'fold{fold}: heldout/target access flag')
        if len(manifest['training_clients']) != 15:
            failures.append(f'fold{fold}: client count')
        for method in METHODS:
            job = fold_dir / method
            metric_path = job / 'metrics.json'
            if not metric_path.is_file():
                failures.append(f'fold{fold}/{method}: missing metrics')
                continue
            result = json.loads(metric_path.read_text(encoding='utf-8'))
            if result.get('target_evaluations') != 0 or result.get('rounds') != 4:
                failures.append(f'fold{fold}/{method}: target/round metadata')
            if method == 'local_only':
                for client in manifest['training_clients']:
                    cdir = job / 'clients' / f'{client:02d}'
                    for name in ('latest.pt', 'best.pt', 'rounds.jsonl'):
                        if not (cdir / name).is_file():
                            failures.append(f'fold{fold}/{method}/client{client}: missing {name}')
                    if (cdir / 'latest.pt').is_file():
                        state = torch.load(cdir / 'latest.pt', map_location='cpu', weights_only=False)
                        if state.get('round') != 4 or len(state.get('history', [])) != 4:
                            failures.append(f'fold{fold}/{method}/client{client}: incomplete latest')
                        required = {'model', 'optimizer', 'scheduler', 'rng', 'mean', 'std', 'history'}
                        if not required.issubset(state):
                            failures.append(f'fold{fold}/{method}/client{client}: checkpoint fields')
                if result.get('source_validation_ideal') is not None:
                    failures.append(f'fold{fold}: local-only evaluated unseen validation subject')
            else:
                files = ['latest.pt', 'best.pt', 'rounds.jsonl']
                if method == 'centralized':
                    communication = result.get('communication') or {}
                    for key in ('total_bytes', 'server_to_client_bytes', 'client_to_server_bytes'):
                        if type(communication.get(key)) is not int or communication[key] != 0:
                            failures.append(f'fold{fold}/{method}: invalid {key}')
                else:
                    files.append('communication.json')
                for name in files:
                    if not (job / name).is_file():
                        failures.append(f'fold{fold}/{method}: missing {name}')
                if (job / 'latest.pt').is_file():
                    state = torch.load(job / 'latest.pt', map_location='cpu', weights_only=False)
                    if state.get('round') != 4 or len(state.get('history', [])) != 4:
                        failures.append(f'fold{fold}/{method}: latest not at round 4')
                    required = {'rng', 'mean', 'std', 'history'}
                    if method == 'centralized':
                        required.update(('model', 'optimizer', 'scheduler'))
                    else:
                        required.update(('optimizer_states', 'scheduler_states'))
                    if not required.issubset(state):
                        failures.append(f'fold{fold}/{method}: latest checkpoint fields')
                if not result.get('source_validation_ideal'):
                    failures.append(f'fold{fold}/{method}: missing source validation metrics')
            checked.append({'fold': fold, 'method': method})
    passed = not failures and len(checked) == 12
    audit = {'passed': passed, 'jobs_checked': len(checked),
             'expected_jobs': 12, 'failures': failures,
             'heldout_test_loaded': False, 'target_evaluations': 0,
             'methods': list(METHODS), 'folds': list(FOLDS)}
    with Path(report or output / 'audit.json').open('x', encoding='utf-8') as stream:
        json.dump(audit, stream, indent=2)
    print(json.dumps(audit, indent=2))
    if not passed:
        raise SystemExit(1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    main(args.output, args.report)
