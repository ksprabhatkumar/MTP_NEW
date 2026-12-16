"""Independent evidence audit for the Objective 3 source-only smoke."""
import json
import sys
from pathlib import Path

import torch

from .common import FOLDS, METHODS, ROOT, atomic_json


def main(output):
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
                for name in ('latest.pt', 'best.pt', 'rounds.jsonl', 'communication.json'):
                    if not (job / name).is_file():
                        failures.append(f'fold{fold}/{method}: missing {name}')
                if (job / 'latest.pt').is_file():
                    state = torch.load(job / 'latest.pt', map_location='cpu', weights_only=False)
                    if state.get('round') != 4 or len(state.get('history', [])) != 4:
                        failures.append(f'fold{fold}/{method}: latest not at round 4')
                    required = {'optimizer_states', 'scheduler_states', 'rng', 'mean', 'std', 'history'}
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
    atomic_json(output / 'audit.json', audit)
    print(json.dumps(audit, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == '__main__':
    main(sys.argv[1])
