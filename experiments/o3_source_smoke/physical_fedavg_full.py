"""Nine matched fixed-physical FedAvg runs. Only source ideal validation is scored."""
import argparse
import shutil
import time
from statistics import mean

import numpy as np
import torch

from . import common
from .data import load_fold, _normalize
from .fedhealth2_personalized import _baseline_path
from .physical_fedavg_smoke import OUTPUT as SMOKE, physical_model
from .pilot import _first_round_observer
from .remaining_queue_utils import build_config, verify_source_isolation
from .training import run_federated
from .uniform_peer_full import read
from experiments.t11_core_confirmation.common import atomic_json, queue_lock

OUTPUT = common.ROOT / 'results/o3_physical_fedavg_full_ws_r2'
SEEDS = (13, 29, 47)


def references(method='fedavg'):
    if method not in ('fedavg','fedbn'):
        raise ValueError(method)
    smoke_dir = SMOKE if method == 'fedavg' else common.ROOT/'results/o3_physical_fedbn_smoke_ws_r1'
    smoke = read(smoke_dir/'smoke_audit.json')
    if (smoke['passed'], smoke['rounds'], smoke['recovered_exactly'], smoke['prediction_replay_exact'],
            smoke['full_jobs'], smoke['target_evaluations']) != (True,2,True,True,0,0):
        raise ValueError('Physical FedAvg smoke incomplete')
    if (len(smoke['counts']) != 15 or smoke['edge']['active_delta'] <= 0
            or smoke['edge']['masked_delta'] != 0):
        raise ValueError('Physical smoke client/edge check incomplete')
    if method == 'fedbn':
        manifest = read(smoke_dir/'manifest.json')
        keys = {f'encoder.gin_agg.nn.1.{k}' for k in ('bias','weight','running_mean','running_var','num_batches_tracked')}
        if (smoke['method'] != method or set(smoke['local_bn_keys']) != keys
                or smoke['counts'] != manifest['counts']['client_windows'] or not manifest['isolation']['passed']):
            raise ValueError('FedBN smoke state or source counts differ')
    refs = {}
    for f in common.FOLDS:
        for s in SEEDS:
            d = _baseline_path(f,s).with_name(method)
            parent = d.parents[1]
            a, m, cfg = read(parent/'pilot_audit.json'), read(d/'metrics.json'), read(parent/'config.json')
            spec = build_config(f,s)
            if any(cfg[k] != spec[k] for k in ('seed','folds','rounds','model','batch_size','precision',
                    'loss','optimizer','optimizer_groups','lr','betas','eps','clip_norm','weight_decay','scheduler',
                    'client_participation','checkpoint_selection')):
                raise ValueError(f'Unmatched recipe at {d}')
            audited = a['methods'][method]
            if (a['passed'], a['target_evaluations'], audited['rounds'], audited['source_validation_prediction_replay_exact'],
                    m['fold'],m['method'],m['client_count'],m['target_evaluations']) != (True,0,31,True,f,method,15,0):
                raise ValueError(f'Invalid no-graph audit at {d}')
            if [r['round'] for r in m['history']] != list(range(1,32)):
                raise ValueError(f'Incomplete no-graph history at {d}')
            refs[f,s] = d
    return refs


def check_orders(history, baseline):
    for a,b in zip(history,baseline,strict=True):
        if a['round'] != b['round'] or a['clients'].keys() != b['clients'].keys():
            raise ValueError('Round/client identities differ')
        for subject, c in a['clients'].items():
            other = b['clients'][subject]
            if (c['lr_used'],c['train']['windows'],c['train']['order_sha256']) != (
                    other['lr_used'],other['train']['windows'],other['train']['order_sha256']):
                raise ValueError(f'Unmatched training order, count or LR: round {a["round"]}, client {subject}')


def check_manifest(fold, manifest, ref):
    fields = dict(training_clients=list(fold['client_subjects']), counts=fold['counts'],
                  source_recording_window_access=fold['access_log'], normalization=fold['normalization'],
                  fold=fold['test_subject'], validation_subject=fold['validation_subject'],
                  target_evaluations=0, heldout_test_npz_opened=False)
    for key, expected in fields.items():
        if manifest[key] != expected:
            raise ValueError(f'Source manifest mismatch in {key}: {ref}')


def checkpoint_state(cp, method):
    if cp['method'] != method:
        raise ValueError('Checkpoint method mismatch')
    if method == 'fedbn':
        from summer_o3_federation import apply_local_state
        keys = set(next(iter(cp['client_bn'].values())))
        if not keys or any(set(state) != keys for state in cp['client_bn'].values()):
            raise ValueError('Checkpoint local BN keys differ across clients')
        return apply_local_state(cp['server'], cp['source_reference'], keys)
    return cp['server']


def run_cell(fold, seed, ref, job, deadline):
    f = fold['test_subject']
    cfg = build_config(f,seed)
    method = ref.name
    cfg.update(experiment=f'physical_graph_clean_{method}', methods=[method])
    cfg['model']['arm'] = 'physical_clean'
    manifest = read(ref.parents[1]/'source_manifest.json')
    check_manifest(fold, manifest, ref)
    initial = common.initial_state(seed)
    if 'initial_state_sha256' in manifest:
        expected_digest = manifest['initial_state_sha256']
    else:
        evidence = torch.load(ref/'round1_aggregation_evidence.pt',map_location='cpu',weights_only=False)
        expected_digest = common.state_digest(evidence['incoming_server'])
        del evidence
    if common.state_digest(initial) != expected_digest:
        raise ValueError('Initial state mismatch')
    # Use the persisted source-training moments for this exact control.
    for key in ('mean','std'):
        fold[key] = torch.tensor(manifest[key],dtype=torch.float32)
        if not torch.isfinite(fold[key]).all() or (key=='std' and not (fold[key]>0).all()):
            raise ValueError('Invalid archived normalization')
    for entry in fold['clients'].values():
        entry['train'] = _normalize(entry['train'],fold['mean'],fold['std'])
    fold['validation_ideal'] = _normalize(fold['validation_ideal'],fold['mean'],fold['std'])
    v = fold['validation_ideal']
    with np.load(ref/'predictions/source_validation_ideal.npz',allow_pickle=False) as archive:
        for key in ('subjects','recordings','window_starts','scenarios','labels'):
            np.testing.assert_array_equal(archive[key],v['y'].numpy() if key=='labels' else v[key])
    job.mkdir()
    atomic_json(job/'source_manifest.json',dict(manifest, initial_state_sha256=expected_digest,
                matched_control=ref.relative_to(common.ROOT).as_posix(), model=cfg['model']))
    observer = _first_round_observer(job,fold,method)
    def observe(**record):
        observer(**record)
        if time.time() >= deadline-120:
            raise TimeoutError('Workstation time reserve reached')
    m = run_federated(fold, initial,method,job,cfg,heartbeat=job/'heartbeat.json',
          aggregation_observer=observe, evaluate_known_self=False,allow_existing_output=True,model_factory=physical_model)
    base = read(ref/'metrics.json')
    check_orders(m['history'],base['history'])
    deltas = {}
    for name, epoch in [('best',m['best_round']),('latest',31)]:
        cp = torch.load(job/f'{name}.pt',map_location='cpu',weights_only=False)
        if cp['round'] != epoch or cp['config'] != cfg:
            raise ValueError('Checkpoint identity mismatch')
        model = physical_model(checkpoint_state(cp,method),'cuda')
        scores, logits = common.evaluate_part(model,v,'cuda',job/'predictions'/'round31.npz' if name=='latest' else None)
        if name=='best':
            if epoch != 1+int(np.argmax([r['source_validation_ideal']['macro_f1'] for r in m['history']])):
                raise ValueError('Checkpoint selection mismatch')
            with np.load(job/'predictions/source_validation_ideal.npz') as saved:
                np.testing.assert_array_equal(saved['logits'],logits)
        other = base['source_validation_ideal'] if name=='best' else base['history'][-1]['source_validation_ideal']
        logged = m['history'][epoch-1]['source_validation_ideal']
        deltas[name] = {}
        for metric in ('accuracy','macro_f1'):
            if scores[metric] != logged[metric]:
                raise ValueError('Replayed score differs')
            deltas[name][metric] = scores[metric]-other[metric]
    result = dict(passed=True,fold=f,seed=seed,rounds=31,physical_minus_none=deltas,target_evaluations=0)
    atomic_json(job/'paired_audit.json',result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', choices=['fedavg','fedbn'], default='fedavg')
    method = parser.parse_args(argv).method
    output = OUTPUT if method == 'fedavg' else common.ROOT/'results/o3_physical_fedbn_full_ws_r1'
    refs = references(method)
    with queue_lock(common.ROOT/'results/.t11_device.lock'):
        output.mkdir(exist_ok=False)
        status = dict(state='running',completed_jobs=0,target_evaluations=0)
        try:
            common.configure('cuda')
            if shutil.disk_usage(output).free < 5*1024**3:
                raise RuntimeError('Less than 5 GiB free')
            deadline = time.time()+20*3600
            rows = []
            for f in common.FOLDS:
                fold = load_fold(f,'mag_dot')
                if not verify_source_isolation(fold,f)['passed']:
                    raise ValueError('Source isolation failed')
                for seed in SEEDS:
                    name = f'fold_{f:02d}_seed_{seed}'
                    status.update(current_job=name)
                    atomic_json(output/'status.json',status)
                    rows.append(run_cell(fold,seed,refs[f,seed],output/name,deadline))
                    status['completed_jobs'] = len(rows)
                    atomic_json(output/'paired_results.json',rows)
                del fold
            means = {f:mean(r['physical_minus_none']['latest']['macro_f1'] for r in rows if r['fold']==f)
                     for f in common.FOLDS}
            if method == 'fedbn':
                prior = read(OUTPUT/'paired_results.json')
                avg = {(r['fold'],r['seed']):r for r in prior if r['passed'] and r['target_evaluations']==0}
                changes = [dict(fold=r['fold'],seed=r['seed'],delta=r['physical_minus_none']['latest']['macro_f1']
                           - avg[r['fold'],r['seed']]['physical_minus_none']['latest']['macro_f1']) for r in rows]
                atomic_json(output/'interaction.json',dict(contrast='FedBN graph effect minus FedAvg graph effect',
                            rows=changes,equal_fold_mean=mean(r['delta'] for r in changes)))
            atomic_json(output/'stage_audit.json',dict(passed=True,jobs=len(rows),rounds=31*len(rows),
                        final_f1_delta_by_fold=means,equal_fold_mean=mean(means.values()),target_evaluations=0))
            status.update(state='complete',current_job=None)
        except BaseException as exc:
            status.update(state='stopped',error=repr(exc))
            raise
        finally:
            atomic_json(output/'status.json',status)


if __name__=='__main__':
    main()
