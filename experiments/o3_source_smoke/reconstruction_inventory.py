"""Read the completed workstation checkpoints without opening any dataset."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from experiments.t11_core_confirmation.common import atomic_json

RESULTS = Path(__file__).resolve().parents[2] / 'results'
SOURCE = RESULTS / 'ssm_masked_reconstruction_full_ws_r1'
OUTPUT = RESULTS / 'ssm_masked_reconstruction_checkpoint_review_ws_r1'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def check_file(path, seed, weight, epoch, best_epoch, best_score):
    saved = torch.load(path, map_location='cpu', weights_only=False)
    for key, expected in dict(seed=seed, weight=weight, epoch=epoch, best_epoch=best_epoch,
                              best_clean_f1=best_score).items():
        if saved[key] != expected:
            raise ValueError(f'{key} differs from the job audit')
    if not saved['model'] or not saved['optimizer']['state'] or not saved['optimizer']['param_groups']:
        raise ValueError('Empty model or optimizer state')
    if saved['scheduler']['last_epoch'] != epoch:
        raise ValueError('Scheduler epoch differs')
    for key in ('order_rng', 'mask_rng'):
        torch.Generator().set_state(saved[key])
    rng = saved['rng']
    torch.Generator().set_state(rng['cpu'])
    if not rng['cuda'] or not rng['python'] or not len(rng['numpy']):
        raise ValueError('Incomplete workstation RNG record')
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    return dict(bytes=path.stat().st_size, sha256=digest, epoch=epoch)


def inventory(source, output):
    output.mkdir(exist_ok=False)
    report = dict(passed=False, completed_pairs=0, files=[], target_evaluations=0)
    current = source / 'stage_audit.json'
    try:
        top = read(current)
        if (top['passed'], top['jobs'], top['pairs'], top['target_evaluations']) != (True,18,9,0):
            raise ValueError('Incomplete queue receipt')
        for fold in (2,5,15):
            for seed in (13,29,47):
                for arm, weight in [('masked_ce',0.), ('masked_ce_reconstruction',.01)]:
                    job = source / f'fold_{fold:02d}' / f'seed_{seed}' / arm
                    current = job/'audit.json'
                    audit = read(current)
                    history = audit['history']
                    if ([r['epoch'] for r in history] != list(range(1,32))
                            or (audit['passed'], audit['seed'], audit['weight'], audit['target_evaluations'])
                            != (True,seed,weight,0)):
                        raise ValueError('Job audit or epoch history differs')
                    best = max(history, key=lambda r: r['validation']['clean']['macro_f1'])
                    if best['epoch'] != audit['best_epoch']:
                        raise ValueError('Selected epoch differs')
                    for name, epoch in [('best',best['epoch']), ('latest',31)]:
                        current = job/f'{name}.pt'
                        info = check_file(current, seed, weight, epoch, best['epoch'],
                                          best['validation']['clean']['macro_f1'])
                        report['files'].append(dict(path=current.relative_to(source).as_posix(), passed=True, **info))
                    report['completed_pairs'] += 1
        report['passed'] = True
    except Exception as exc:
        report.update(failed_path=current.relative_to(source).as_posix(), error=repr(exc))
        raise
    finally:
        atomic_json(output/'inventory.json', report)


if __name__ == '__main__':
    argparse.ArgumentParser(description=__doc__).parse_args()
    inventory(SOURCE, OUTPUT)
