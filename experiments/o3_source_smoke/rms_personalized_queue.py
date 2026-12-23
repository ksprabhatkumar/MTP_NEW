"""Sequential workstation entry point for the RMS and personalized SSM studies."""
import argparse
import datetime
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

from experiments.t11_core_confirmation.common import atomic_json

ROOT = Path(__file__).resolve().parents[2]
LUNA = ROOT / 'docs/agent_exchange/Luna_to_Astra.md'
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
    state = dict(deadline_utc=deadline, completed=[], pid=os.getpid(),
                 started_at=time.time(), target_evaluations=0,
                 keep_tri_har_paused=True, keep_targets_closed=True, keep_t08_open=True,
                 stage_timings_seconds={})
    atomic_json(output / 'status.json', dict(state, state='launching'))
    date = datetime.date.today().isoformat()
    _record_luna(f'RMS-to-FedHealth2 sequential queue - LAUNCHED - {date}',
        f"Supervisor PID {os.getpid()} started once in `{output.relative_to(ROOT).as_posix()}` with a 20-hour combined wall cap. Stage A is SSM raw-vector RMS (9 jobs); Stage B starts automatically only after Stage A's independent audit passes. TRI-HAR remains paused; targets are closed; T08 stays open.")
    heartbeat_stop = threading.Event()
    def heartbeat():
        while not heartbeat_stop.wait(20):
            atomic_json(output / 'supervisor_heartbeat.json', {
                'pid': os.getpid(), 'state': state.get('state'), 'stage': state.get('stage'),
                'completed_stages': list(state.get('completed', [])), 'updated_at': time.time()})
    heartbeat_thread = threading.Thread(target=heartbeat, name='rms-personalized-heartbeat', daemon=True)
    heartbeat_thread.start()
    try:
        for name, module in STAGES:
            state.update(state='running', stage=name)
            state['stage_started_at'] = time.time()
            atomic_json(output / 'status.json', state)
            with (output / f'{name}.log').open('x', encoding='utf-8') as log:
                subprocess.run([sys.executable, '-u', '-m', module, '--output', str(output/name)],
                               cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                               check=True, timeout=max(0, deadline-time.time()-60))
            check_receipt(json.loads((output/name/'stage_audit.json').read_text(encoding='utf-8')))
            state.setdefault('stage_timings_seconds', {})[name] = time.time() - state['stage_started_at']
            state['completed'].append(name)
            state['last_stage_audit'] = name
            atomic_json(output / 'status.json', state)
        state.update(state='complete')
    except BaseException as exc:
        state.update(state='stopped', error=repr(exc), stopped_at=time.time())
        raise
    finally:
        heartbeat_stop.set(); heartbeat_thread.join(timeout=2)
        state['finished_at'] = time.time()
        atomic_json(output / 'status.json', state)
        result = (f"Both stage audits passed; elapsed {state['finished_at']-state['started_at']:.1f} seconds. "
                  f"Stage timings: {state.get('stage_timings_seconds', {})}. Output: `{output.relative_to(ROOT).as_posix()}`. "
                  "TRI-HAR remains paused; targets stay closed; T08 stays open." if state.get('state') == 'complete'
                  else f"Stopped in stage `{state.get('stage')}` after {state['finished_at']-state['started_at']:.1f} seconds: {state.get('error')}. Preserved output: `{output.relative_to(ROOT).as_posix()}`. No automatic retry. TRI-HAR remains paused; targets stay closed; T08 stays open.")
        _record_luna(f'RMS-to-FedHealth2 sequential queue - {state.get("state", "stopped").upper()} - {date}', result)


def _record_luna(title, body):
    entry = f'\n\n## {title}\n\n{body}\n'.encode('cp1252', errors='replace')
    with LUNA.open('ab') as stream:
        stream.write(entry)
    text = LUNA.read_bytes().decode('cp1252', errors='replace')
    if title not in text or body.splitlines()[0] not in text:
        raise RuntimeError(f'Luna_to_Astra readback failed for {title}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    run(parser.parse_args().output)
