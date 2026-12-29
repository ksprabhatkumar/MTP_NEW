"""Sequential workstation supervisor for the independent residual FedAvg jobs."""
import argparse
import math
import os
import shutil
import subprocess
import sys
import time
from statistics import mean

from .physical_fedavg_full import common, SEEDS, load_fold, read, references, run_cell, verify_source_isolation
from .residual_fedavg_smoke import ARMS, OUTPUT as SMOKE
from experiments.t11_core_confirmation.common import atomic_json, queue_lock

MODULE = 'experiments.o3_source_smoke.residual_fedavg_full'
OUTPUT = common.ROOT/'results/o3_residual_fedavg_full_ws_r1'


def gates():
    receipt = read(SMOKE/'smoke_audit.json')
    manifest = read(SMOKE/'manifest.json')
    if (receipt['passed'], receipt['target_evaluations'], receipt['full_jobs'], manifest['fold'],
        manifest['seed'], manifest['isolation']['passed']) != (True,0,0,2,13,True):
        raise ValueError('Shared smoke gate failed')
    digests = set()
    for arm in ARMS:
        r = receipt['arms'][arm]
        if (r['passed'], r['rounds'], r['recovered_exactly'], r['prediction_replay_exact'],
            len(r['counts']),r['target_evaluations'],r['edge']['initial_correction_zero'],
            r['edge']['masked_delta']) != (True,2,True,True,15,0,True,0):
            raise ValueError(f'Incomplete smoke: {arm}')
        if not 0 < r['projection_norm'] < math.inf or (r['edge']['message_delta'] > 0) != (arm=='graph_repair'):
            raise ValueError(f'Residual branch smoke failed: {arm}')
        digests.add(r['initial_digest'])
    if len(digests)!=1:
        raise ValueError('Unmatched smoke initializations')
    return references('fedavg')


def worker(arm, fold_id, seed, deadline):
    refs = gates()
    common.configure('cuda')
    fold = load_fold(fold_id,'mag_dot')
    if not verify_source_isolation(fold,fold_id)['passed']:
        raise ValueError('Source isolation failed')
    dest = OUTPUT/arm/f'fold_{fold_id:02d}_seed_{seed}'
    run_cell(fold,seed,refs[fold_id,seed],dest,deadline,repair_arm=arm)


def shared_failure(log):
    text = log.lower()
    return any(term in text for term in ('source isolation','manifest mismatch','initial state mismatch',
               'unmatched training order','normalization','checkpoint identity','replayed score differs',
               'aggregation check failed','assertionerror','filenotfounderror','permissionerror',
               'time reserve','no space','disk full','device-side assert','device lost','cuda unavailable'))


def supervise():
    gates()
    with queue_lock(common.ROOT/'results/.t11_device.lock'):
        OUTPUT.mkdir(exist_ok=False)
        common.configure('cuda')
        deadline = time.time()+20*3600
        state = dict(state='running', pid=os.getpid(), completed=[], failed=[], target_evaluations=0)
        try:
            for arm in ARMS:
                (OUTPUT/arm).mkdir()
                for f in common.FOLDS:
                    for s in SEEDS:
                        if time.time()+120 >= deadline or shutil.disk_usage(OUTPUT).free < 5*1024**3:
                            raise RuntimeError('Shared time or disk reserve reached')
                        name=f'{arm}/fold_{f:02d}_seed_{s}'
                        state['current_job']=name
                        atomic_json(OUTPUT/'status.json',state)
                        path=OUTPUT/(name+'.log')
                        with path.open('x', encoding='utf-8') as log:
                            task=subprocess.run([sys.executable,'-u','-m',MODULE,'--worker',arm,str(f),
                                str(s),str(deadline)],cwd=common.ROOT,stdout=log,stderr=subprocess.STDOUT,
                                timeout=max(1,deadline-time.time()))
                        if task.returncode:
                            state['failed'].append(name)
                            reason=path.read_text(errors='replace')
                            if shared_failure(reason) or any(x.startswith(arm+'/') for x in state['failed'][:-1]):
                                if shared_failure(reason):
                                    raise RuntimeError(f'Shared gate failed: {name}; see job log')
                                break
                        else:
                            audit=read(OUTPUT/name/'paired_audit.json')
                            if (audit['passed'],audit['arm'],audit['fold'],audit['seed'],audit['rounds'],
                                audit['target_evaluations'])!=(True,arm,f,s,31,0):
                                raise RuntimeError(f'Invalid job audit: {name}')
                            state['completed'].append(name)
                    if sum(x.startswith(arm+'/') for x in state['failed'])>=2:
                        break
            paired=[]
            for f in common.FOLDS:
                for s in SEEDS:
                    names=[f'{a}/fold_{f:02d}_seed_{s}' for a in ARMS]
                    if all(n in state['completed'] for n in names):
                        local,graph=[read(OUTPUT/n/'paired_audit.json')['repair_minus_none'] for n in names]
                        paired.append(dict(fold=f,seed=s,graph_minus_local={
                            k:{m:graph[k][m]-local[k][m] for m in ('macro_f1','accuracy')}
                            for k in ('latest','best')}))
            complete=len(state['completed'])==18 and len(paired)==9
            atomic_json(OUTPUT/'queue_audit.json',dict(passed=complete,pairs=paired,target_evaluations=0,
                equal_fold_final_f1_delta=mean(r['graph_minus_local']['latest']['macro_f1'] for r in paired)
                if complete else None))
            state.update(state='complete' if complete else 'partial',current_job=None)
        except BaseException as exc:
            state.update(state='stopped',error=repr(exc))
            raise
        finally:
            atomic_json(OUTPUT/'status.json',state)
        if state['state']!='complete':
            raise SystemExit(1)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker',nargs=4,help=argparse.SUPPRESS)
    args=parser.parse_args()
    if args.worker:
        arm,f,s,t=args.worker
        if arm not in ARMS or int(f) not in common.FOLDS or int(s) not in SEEDS:
            parser.error('Unexpected job identity')
        worker(arm,int(f),int(s),float(t))
    else:
        supervise()
