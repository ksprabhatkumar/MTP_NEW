"""Map original O3 cells using source audit records and legacy config metadata only."""
import argparse
import csv
import itertools
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / 'results'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def inventory(output):
    plan = read(ROOT/'summer_o3_study.json')
    recovery = RESULTS/'o3_magnitude_raw_local_recovery_r1'
    parts = [read(recovery/f'matrix_summary_recovered_part{i}.json') for i in (1,2)]
    def metadata(part):
        return {k:v for k,v in part.items() if k not in ('_split','cells','local_only_known_client_self_scores')}
    if metadata(parts[0]) != metadata(parts[1]) or parts[0]['target_evaluations'] != 0:
        raise ValueError('Recovered source summaries disagree')
    methods, folds, seeds = (plan[k] for k in ('methods','subjects','seeds'))
    cells = {}
    for part in parts:
        for row in part['cells']:
            key = tuple(row[k] for k in ('representation','method','fold','seed'))
            audit = read(ROOT/row['audit_path'].replace(chr(92),'/'))
            if key in cells or audit['passed'] is not True or audit['target_evaluations'] != 0:
                raise ValueError(f'Duplicate or failed source cell {key}')
            cells[key] = row
    if set(cells) != set(itertools.product(('mag_dot','raw','magnitude'), methods, folds, seeds)):
        raise ValueError('Incomplete selective-SSM matrix')
    # Original full runner uses jobs/ARM/METHOD/subject_NN/seed_N/config.json.
    candidates = {}
    for path in RESULTS.glob('**/jobs/*/*/subject_*/seed_*/config.json'):
        c = read(path)
        if (c.get('epochs') != 31 or c.get('batch_size') != 64 or c.get('smoke_limit') is not None
                or 'kind' not in c or 'graph' not in c):
            continue
        key = (c['kind'], c['graph'], c['method'], c['subject'], c['seed'])
        candidates.setdefault(key, []).append(path.relative_to(ROOT).as_posix())
    records = []
    for arm, method, fold, seed in itertools.product(plan['model_arms'], methods, folds, seeds):
        rep, graph = arm.rsplit('_',1)
        rep = plan['selected_invariant'] if rep=='selected_invariant' else rep
        row = cells[(rep, method, fold, seed)]
        found = candidates.get((rep,graph,method,fold,seed), [])
        records.append(dict(legacy_arm=arm, method=method, fold=fold, seed=seed,
            original_full_config_candidates=' | '.join(found),
            current_evidence='no_graph_counterpart' if graph=='none' else 'no_graph_control_only',
            current_source_audit=row['audit_path'],
            endpoint='known source client self' if method=='local_only' else 'source ideal validation'))
    output.mkdir(parents=True,exist_ok=False)
    with (output/'coverage.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    result=dict(planned_cells=len(records),audited_current_ssm_cells=len(cells),
                no_graph_counterparts=sum(r['current_evidence']=='no_graph_counterpart' for r in records),
                graph_cells_with_control_only=sum(r['current_evidence']=='no_graph_control_only' for r in records),
                planned_cells_with_legacy_config_candidates=sum(bool(r['original_full_config_candidates']) for r in records),
                search_scope='standard legacy full-run layout under this checkout/results; config presence alone does not certify completion',
                target_files_opened=0,training_jobs_started=0)
    (output/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    inventory(parser.parse_args().output)
