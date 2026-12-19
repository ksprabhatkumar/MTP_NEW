"""Generate the read-only source review for the completed 44-job O3 matrix."""
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / 'results/o3_controls_raw_31r_ws_r1'
OUT = ROOT / 'results/o3_source_review_magnitude_raw_local_r1'
VAL = {2: 3, 5: 8, 15: 16}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def table(title, headers, rows):
    lines = [f'### {title}', '', '| ' + ' | '.join(headers) + ' |',
             '| ' + ' | '.join(['---'] * len(headers)) + ' |']
    lines.extend('| ' + ' | '.join(str(x) for x in row) + ' |' for row in rows)
    return '\n'.join(lines)


def f6(x):
    return f'{x:+.6f}'


def main():
    summary_path = RUN / 'matrix_summary.json'
    summary = read(summary_path)
    status = read(RUN / 'status.json')
    contract = read(RUN / 'source_contract.json')
    inventory = read(RUN / 'job_inventory.json')
    reused = inventory['reused_jobs']
    if not (status['state'] == 'complete' and status['completed_jobs'] == 44
            and status['completed_rounds'] == 1364 and summary['completed_new_jobs'] == 44
            and len(reused) == len(summary['reused_job_records']) == 19
            and summary['target_evaluations'] == 0
            and summary['heldout_test_files_opened'] is False
            and summary['t08_open'] is True and contract['passed'] is True):
        raise RuntimeError('Completed-matrix receipt reconciliation failed')
    audits = list((RUN / 'jobs').glob('*/independent_audit.json'))
    if len(audits) != 44:
        raise RuntimeError(f'Expected 44 independent job audits, found {len(audits)}')
    for path in audits:
        audit = read(path)
        if audit.get('passed') is not True or audit.get('target_evaluations') != 0:
            raise RuntimeError(f'New job audit failed: {path}')
    for row in reused:
        audit = read(ROOT / row['audit'])
        if audit.get('passed') is not True or audit.get('target_evaluations') != 0:
            raise RuntimeError(f'Reused job receipt failed: {row}')

    all_rows = summary['completed_jobs'] + summary['reused_source_ideal_scores']
    identities = {(x['representation'], int(x['fold']), int(x['seed']), x['method']) for x in all_rows}
    if len(identities) != 63:
        raise RuntimeError(f'Expected 63 unique completed cells, got {len(identities)}')
    scores = {}
    for x in all_rows:
        if x['method'] == 'local_only':
            continue
        if 'best_macro_f1' not in x or 'final_macro_f1' not in x:
            raise RuntimeError(f'Missing source-ideal endpoint scores: {x.get("job_id")}')
        scores[(x['representation'], int(x['fold']), int(x['seed']), x['method'])] = {
            'best': float(x['best_macro_f1']), 'final': float(x['final_macro_f1'])}
    expected_scores = 9 * 3 + 9 * 3  # magdot and raw each have central/FedAvg/FedBN
    if len(scores) != expected_scores:
        raise RuntimeError(f'Expected 54 source-ideal score cells, got {len(scores)}')

    md = ['# Objective 3 source-only matrix review', '', '## Receipt and alignment checks',
          '', '- The completed matrix has **44/44 new jobs**, **1,364/1,364 rounds**, and 44 passing independent audits.',
          '- It reuses **19/19** audited compatible records: 18 magnitude-plus-dot federated jobs and the matched centralized fold-2/seed-13 control. Together these give **63 unique completed cells**.',
          '- Reused receipts all passed with zero target evaluations. Aggregate target evaluations are 0, held-out files opened is false, and T08 remains open.',
          '- The source/representation contract passed for folds 2/5/15 (validation subjects 3/8/16). Train-window counts are 25,038 / 24,932 / 25,221; source-ideal validation counts are 1,607 / 1,674 / 1,759.',
          '- The gate verified matching source recording hashes, split membership, labels, and window IDs for mag+dot and raw; raw is the original six axes and moments are fit on ideal training clients only.',
          '', 'Differences are signed **left minus right** and use source-ideal best-checkpoint and fixed final-round macro-F1. Subject means average seeds 13/29/47; the equal-subject mean averages the three subject means. Each full comparison has 9 pairs, with 3 seeds per validation subject.']

    # Magnitude-plus-dot minus raw for each method, all nine paired cells.
    for method in ('centralized', 'fedavg', 'fedbn'):
        rows, subject_means = [], []
        for fold in (2, 5, 15):
            diffs = []
            for seed in (13, 29, 47):
                a = scores[('mag_dot', fold, seed, method)]
                b = scores[('raw', fold, seed, method)]
                diff = (a['best'] - b['best'], a['final'] - b['final'])
                diffs.append(diff)
                rows.append([VAL[fold], seed, f6(diff[0]), f6(diff[1])])
            subject_means.append((statistics.mean(x[0] for x in diffs), statistics.mean(x[1] for x in diffs)))
        md += ['', table(f'Mag+dot minus raw — {method}',
            ['Validation subject', 'Seed', 'Best Δ macro-F1', 'Final Δ macro-F1'], rows)]
        mean_rows = [[VAL[f], 3, f6(subject_means[i][0]), f6(subject_means[i][1])]
                     for i, f in enumerate((2, 5, 15))]
        mean_rows.append(['Equal-subject mean', 9,
            f6(statistics.mean(x[0] for x in subject_means)),
            f6(statistics.mean(x[1] for x in subject_means))])
        md += [table(f'Mag+dot minus raw means — {method}',
            ['Validation subject', 'Paired count', 'Best mean Δ', 'Final mean Δ'], mean_rows)]

    # Each federated method minus its matched centralized job, within each representation.
    for rep in ('mag_dot', 'raw'):
        for method in ('fedavg', 'fedbn'):
            rows, subject_means = [], []
            for fold in (2, 5, 15):
                diffs = []
                for seed in (13, 29, 47):
                    a = scores[(rep, fold, seed, method)]
                    b = scores[(rep, fold, seed, 'centralized')]
                    diff = (a['best'] - b['best'], a['final'] - b['final'])
                    diffs.append(diff)
                    rows.append([VAL[fold], seed, f6(diff[0]), f6(diff[1])])
                subject_means.append((statistics.mean(x[0] for x in diffs), statistics.mean(x[1] for x in diffs)))
            title = f'{method} minus centralized — {rep}'
            md += ['', table(title, ['Validation subject', 'Seed', 'Best Δ macro-F1', 'Final Δ macro-F1'], rows)]
            mean_rows = [[VAL[f], 3, f6(subject_means[i][0]), f6(subject_means[i][1])]
                         for i, f in enumerate((2, 5, 15))]
            mean_rows.append(['Equal-subject mean', 9,
                f6(statistics.mean(x[0] for x in subject_means)),
                f6(statistics.mean(x[1] for x in subject_means))])
            md += [table(title + ' means', ['Validation subject', 'Paired count', 'Best mean Δ', 'Final mean Δ'], mean_rows)]

    md += ['', 'Magnitude-only has no completed cells in the 63-cell evidence set; its 36 jobs are authorized in the next stage. No magnitude-only result is inferred here.',
           '', '## Local-only known-client self scores', '',
           'Local-only has no unseen-source validation endpoint. Scores below use known-client self recordings. Selected-self metrics are selection-set scores and are descriptive, with optimism from checkpoint selection. Fixed-final scores come from the last round and are reported separately. The equal-client mean gives each available client one vote; the window-weighted sensitivity weights each client macro-F1 by the count of known-self windows. Missing-self clients use the final-round checkpoint and are excluded from self-score means.',
           '', '| Representation | Validation subject | Seed | Training clients | Self present | Self missing | Selected self, equal-client | Selected self, window-weighted | Fixed-final self, equal-client | Fixed-final self, window-weighted |',
           '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    local = sorted(summary['local_only_known_client_self_scores'], key=lambda x: (x['representation'], x['fold'], x['seed']))
    if len(local) != 9:
        raise RuntimeError(f'Expected 9 completed mag+dot local-only cells, found {len(local)}')
    by_rep = {}
    for x in local:
        sel, final = x['selection_set_scores'], x['fixed_final_scores']
        if len(sel) != 15 or len(final) != 15:
            raise RuntimeError(f'Local-only client-count mismatch for {x["job_id"]}')
        present = [(str(s), m, final[str(s)]) for s, m in sel.items() if m is not None]
        missing = 15 - len(present)
        def avg(index, weighted):
            vals = [(float(row[index]['macro_f1']), int(row[index]['windows']))
                    for row in present if row[index] is not None]
            if not vals:
                return float('nan')
            return sum(v*w for v,w in vals)/sum(w for _,w in vals) if weighted else statistics.mean(v for v,_ in vals)
        values = (avg(1, False), avg(1, True), avg(2, False), avg(2, True))
        by_rep.setdefault(x['representation'], []).append(values)
        md.append('| ' + ' | '.join([x['representation'], str(VAL[int(x['fold'])]), str(x['seed']),
            '15', str(len(present)), str(missing), *(f'{v:.6f}' for v in values)]) + ' |')
    for rep, vals in by_rep.items():
        md.append('')
        md.append(f'- {rep}: 9 jobs, 135 client models, {sum(15-sum(1 for v in x["selection_set_scores"].values() if v is not None) for x in local if x["representation"]==rep)} clients missing known-self recordings.')

    md += ['', '## Reconciliation for the next matrix', '',
        'The preceding evidence covers 63 unique cells: 44 audited new jobs plus 19 compatible audited reuses. It contains 9 mag+dot local-only bundles (135 client models), which are tabulated above; no raw local-only cell is yet completed. The next handoff adds 36 magnitude-only jobs and 9 raw local-only bundles, for 45 new jobs and 108 total cells. Those new local-only bundles contain 270 client models. Targets remain closed and T08 stays open.']
    if OUT.exists():
        raise FileExistsError(f'Review output already exists: {OUT}')
    OUT.mkdir(parents=True)
    (OUT / 'source_review.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
    (OUT / 'matrix_summary.json').write_bytes(summary_path.read_bytes())
    # Read back both exports and the audit boundary before training may start.
    review = (OUT / 'source_review.md').read_text(encoding='utf-8')
    exported = read(OUT / 'matrix_summary.json')
    if 'Local-only known-client self scores' not in review or len(exported['completed_jobs']) != 44:
        raise RuntimeError('Review export/readback failed')
    print(json.dumps({'passed': True, 'review': str(OUT/'source_review.md'),
        'summary_export': str(OUT/'matrix_summary.json'), 'audited_new_jobs': len(audits),
        'reused_cells': len(reused), 'unique_completed_cells': len(identities),
        'local_only_jobs': len(local)}, indent=2))


if __name__ == '__main__':
    main()
