"""Sequential workstation entry point for the RMS and personalized SSM studies."""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from experiments.t11_core_confirmation.common import atomic_json

ROOT = Path(__file__).resolve().parents[2]
STAGES = (
    ('ssm_rms', 'experiments.t13_comparators.ssm_rms_only'),
    ('personalized', 'experiments.o3_source_smoke.fedhealth2_personalized'),
)


def check_receipt(receipt):
    expected = {(fold, seed) for fold in (2, 5, 15) for seed in (13, 29, 47)}
    rows = receipt['jobs']
    if (receipt.get('passed') is not True or receipt.get('target_evaluations') != 0
            or len(rows) != 9 or {(r['fold'], r['seed']) for r in rows} != expected
            or any(r.get('audit_passed') is not True or r.get('epochs_or_rounds') != 31 for r in rows)):
        raise ValueError('Incomplete or failed nine-job stage audit')


def run(output):
    for _, module in STAGES:
        if not ROOT.joinpath(*module.split('.')).with_suffix('.py').is_file():
            raise FileNotFoundError(f'Implement and validate both stage adapters before launch: {module}')
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    deadline = time.time() + 20 * 3600
    env = dict(os.environ, MTP_QUEUE_DEADLINE_UTC=str(deadline))
    state = dict(deadline_utc=deadline, completed=[], pid=os.getpid())
    try:
        for name, module in STAGES:
            state.update(state='running', stage=name)
            atomic_json(output / 'status.json', state)
            with (output / f'{name}.log').open('x', encoding='utf-8') as log:
                subprocess.run([sys.executable, '-u', '-m', module, '--output', str(output/name)],
                               cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                               check=True, timeout=max(0, deadline-time.time()-60))
            check_receipt(json.loads((output/name/'stage_audit.json').read_text(encoding='utf-8')))
            state['completed'].append(name)
        state.update(state='complete')
    except BaseException as exc:
        state.update(state='stopped', error=repr(exc))
        raise
    finally:
        atomic_json(output / 'status.json', state)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    run(parser.parse_args().output)
