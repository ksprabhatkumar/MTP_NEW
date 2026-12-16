"""Read-only scientific/source boundary checks for the Objective 3 smoke."""
import json
import sys
from pathlib import Path

from .common import (FOLDS, METHODS, smoke_config,
                     configure, initial_state, state_digest, optimizer_for,
                     scheduler_for, make_model, atomic_json)
from .data import load_fold, file_sha256, AUDIT_PATH, FOLD_PATH

ROOT = Path(__file__).resolve().parents[2]
CPU_RECEIPT = ROOT / 'results/o3_ssm_cpu_recovery_ws_r1/receipt.json'
CPU_DIR = CPU_RECEIPT.parent


def main(output):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    configure('cuda')
    cpu = json.loads(CPU_RECEIPT.read_text(encoding='utf-8'))
    if not cpu.get('passed') or cpu.get('device') != 'cpu' or cpu.get('target_evaluated'):
        raise RuntimeError('CPU recovery receipt failed source-only gate')
    for method in ('fedavg', 'fedbn'):
        entry = cpu['methods'][method]
        if not entry.get('resume_exact') or not (CPU_DIR / entry['checkpoint']).is_file():
            raise RuntimeError(f'CPU recovery checkpoint/replay gate failed: {method}')

    config = smoke_config()
    init = initial_state()
    digest = state_digest(init)
    folds = []
    for fold_id in FOLDS:
        fold = load_fold(fold_id)
        if len(fold['client_subjects']) != 15 or fold['test_subject'] in fold['client_subjects']:
            raise RuntimeError(f'Client/test isolation failed: fold {fold_id}')
        if any(item['subject'] == fold_id or item['scenario'] == 'induced'
               for item in fold['access_log']):
            raise RuntimeError(f'Target-access assertion failed: fold {fold_id}')
        if fold['counts']['train_windows'] != {2: 25038, 5: 24932, 15: 25221}[fold_id]:
            raise RuntimeError(f'Train window count changed: fold {fold_id}')
        client_only = sum(fold['counts']['client_windows'].values())
        if client_only != fold['counts']['train_windows']:
            raise RuntimeError(f'Client counts do not sum: fold {fold_id}')
        model_a = make_model(init, 'cpu')
        model_b = make_model(init, 'cpu')
        if state_digest(model_a.state_dict()) != state_digest(model_b.state_dict()):
            raise RuntimeError('Matched initialization failed')
        opt = optimizer_for(model_a)
        if len(opt.param_groups) != 2:
            raise RuntimeError('T11 optimizer groups changed')
        schedule = scheduler_for(opt, config['rounds'])
        if schedule.total_steps != 4:
            raise RuntimeError('OneCycle round schedule mismatch')
        folds.append({
            'test_subject': fold_id, 'validation_subject': fold['validation_subject'],
            'client_subjects': list(fold['client_subjects']),
            'counts': fold['counts'], 'normalization': fold['normalization'],
            'normalization_mean': fold['mean'].tolist(),
            'normalization_std': fold['std'].tolist(),
            'access_log': fold['access_log'], 'fingerprint': fold['fold_fingerprint'],
            'loaded_subjects': sorted({x['subject'] for x in fold['access_log']}),
            'target_evaluations': 0,
        })
    output.mkdir(parents=True)
    report = {
        'passed': True, 'config': config, 'initial_state_sha256': digest,
        'methods': list(METHODS), 'folds': folds,
        'source_audit_sha256': file_sha256(AUDIT_PATH),
        'fold_preflight_sha256': file_sha256(FOLD_PATH),
        'cpu_recovery_receipt': str(CPU_RECEIPT.relative_to(ROOT)),
        'cpu_recovery_passed': True, 'zero_target_access': True,
        'gpu_available': True,
    }
    atomic_json(output / 'preflight.json', report)
    print(json.dumps({'passed': True, 'folds': len(folds), 'clients_per_fold': 15,
                      'cpu_recovery': True, 'target_access': 0}, indent=2))


if __name__ == '__main__':
    main(sys.argv[1])

