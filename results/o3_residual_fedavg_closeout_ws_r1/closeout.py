import csv, hashlib, json, math
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path.cwd()
RUN = ROOT / 'results/o3_residual_fedavg_full_ws_r1'
OUT = ROOT / 'results/o3_residual_fedavg_closeout_ws_r1'
if any(p.name not in {'closeout.py','checkpoint_inventory.json','paired_source_comparisons.csv','paired_source_comparisons.json','evaluation_manifest_proposed.json','closeout_audit.json'} for p in OUT.iterdir()):
    raise SystemExit(f'review output not fresh: {OUT}')
FOLDS=(2,5,15); SEEDS=(13,29,47); ARMS=('local_repair','graph_repair')
def read(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()
def eq(a,b): return math.isclose(float(a),float(b),rel_tol=0,abs_tol=1e-11)
def score_npz(path):
    with np.load(path,allow_pickle=False) as z:
        required={'logits','labels','predictions','subjects','recordings','scenarios','window_starts'}
        if set(z.files)!=required: raise ValueError(f'{path}: NPZ keys differ: {z.files}')
        logits=z['logits']; labels=z['labels']; pred=z['predictions']
        if logits.ndim!=2 or logits.shape[1]!=33 or labels.shape!=(len(logits),) or pred.shape!=labels.shape:
            raise ValueError(f'{path}: invalid prediction shapes')
        if not np.array_equal(pred,logits.argmax(axis=1)): raise ValueError(f'{path}: stored classes differ from logits')
        if not np.all(z['scenarios']=='ideal'): raise ValueError(f'{path}: not source ideal validation predictions')
        if not (np.isfinite(logits).all() and np.isin(labels,np.arange(33)).all()):
            raise ValueError(f'{path}: nonfinite logits or labels outside fixed-33 range')
        details={k:z[k].copy() for k in ('labels','predictions','subjects','recordings','scenarios','window_starts')}
        result={'windows':int(len(labels)), 'accuracy':float(accuracy_score(labels,pred)),
                'macro_f1':float(f1_score(labels,pred,labels=np.arange(33),average='macro',zero_division=0))}
    return result,details
status=read(RUN/'status.json'); qa=read(RUN/'queue_audit.json')
expected={f'{a}/fold_{f:02d}_seed_{s}' for a in ARMS for f in FOLDS for s in SEEDS}
if status.get('state')!='complete' or set(status.get('completed',[]))!=expected or status.get('failed') or status.get('target_evaluations')!=0:
    raise ValueError('queue status does not show exactly 18 completed jobs and zero target evaluations')
if not qa.get('passed') or qa.get('target_evaluations')!=0 or len(qa.get('pairs',[]))!=9:
    raise ValueError('queue audit gate failed')
items=[]; score_rows={}; missing=[]
for arm in ARMS:
  for fold in FOLDS:
    for seed in SEEDS:
      name=f'{arm}/fold_{fold:02d}_seed_{seed}'; d=RUN/name
      files={key:d/f'{key}.pt' for key in ('best','latest')}
      for key,p in files.items():
        if not p.is_file() or p.stat().st_size<=0: missing.append(str(p.relative_to(ROOT)))
      m=read(d/'metrics.json'); audit=read(d/'paired_audit.json'); sm=read(d/'source_manifest.json')
      rounds=[json.loads(line) for line in (d/'rounds.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
      if (audit.get('passed'),audit.get('arm'),audit.get('fold'),audit.get('seed'),audit.get('rounds'),audit.get('target_evaluations'))!=(True,arm,fold,seed,31,0):
        raise ValueError(f'paired replay audit gate failed: {name}')
      if (m.get('method'),m.get('fold'),m.get('rounds_executed'),m.get('selection_metric'),len(m.get('history',[]))) != ('fedavg',fold,31,'source_validation_ideal_macro_f1',31):
        raise ValueError(f'metrics identity/history mismatch: {name}')
      if [r.get('round') for r in rounds]!=list(range(1,32)): raise ValueError(f'round records incomplete: {name}')
      if (sm.get('fold'),sm.get('model',{}).get('arm'),sm.get('model',{}).get('representation'),sm.get('target_evaluations'),sm.get('heldout_test_npz_opened'))!=(fold,arm,'mag_dot',0,False):
        raise ValueError(f'source-only manifest mismatch: {name}')
      if m.get('best_round') not in range(1,32): raise ValueError(f'bad best round: {name}')
      pbest=d/'predictions'/'source_validation_ideal.npz'; platest=d/'predictions'/'round31.npz'
      if not pbest.is_file() or not platest.is_file(): raise ValueError(f'missing replay predictions: {name}')
      best,meta_b=score_npz(pbest); latest,meta_l=score_npz(platest)
      for k in ('labels','subjects','recordings','scenarios','window_starts'):
        if not np.array_equal(meta_b[k],meta_l[k]): raise ValueError(f'best/latest prediction window IDs or labels differ: {name}/{k}')
      if best['windows']!=m['source_validation_ideal']['windows'] or not all(eq(best[k],m['source_validation_ideal'][k]) for k in ('accuracy','macro_f1')):
        raise ValueError(f'best source prediction score mismatch: {name}')
      final=m['history'][-1]['source_validation_ideal']
      if latest['windows']!=final['windows'] or not all(eq(latest[k],final[k]) for k in ('accuracy','macro_f1')):
        raise ValueError(f'latest source prediction score mismatch: {name}')
      if not (audit.get('repair_minus_none') and audit['repair_minus_none'].keys()=={'best','latest'}): raise ValueError(f'missing paired contrasts: {name}')
      score_rows[(arm,fold,seed)]={'best':best,'latest':latest,'audit':audit,'manifest':sm,'dir':d,'best_round':m['best_round']}
      items.append({'arm':arm,'fold':fold,'seed':seed,'rounds':len(rounds),'best_round':m['best_round'],
        'best_checkpoint':str(files['best'].relative_to(ROOT)).replace('\\','/'),
        'latest_checkpoint':str(files['latest'].relative_to(ROOT)).replace('\\','/'),
        'best_sha256':sha(files['best']),'latest_sha256':sha(files['latest']),
        'paired_audit':str((d/'paired_audit.json').relative_to(ROOT)).replace('\\','/'),
        'replay_predictions':{'best':str(pbest.relative_to(ROOT)).replace('\\','/'),'latest':str(platest.relative_to(ROOT)).replace('\\','/')},
        'source_validation_windows':best['windows'],'best_source_validation':best,'latest_source_validation':latest,
        'target_evaluations':0,'heldout_test_npz_opened':False})
if missing: raise ValueError('missing checkpoints: '+', '.join(missing))
if len(items)!=18 or len({(x['arm'],x['fold'],x['seed']) for x in items})!=18: raise ValueError('checkpoint inventory not 18 unique jobs')
# Archived no-graph reference metrics are read from the path named by each saved source manifest.
refs={}
for fold in FOLDS:
  for seed in SEEDS:
    sm=score_rows[('local_repair',fold,seed)]['manifest']; ref=ROOT/sm['matched_control']
    bm=read(ref/'metrics.json')
    if (bm.get('fold'),bm.get('method'),bm.get('client_count'),bm.get('target_evaluations'),len(bm.get('history',[])))!=(fold,'fedavg',15,0,31):
      raise ValueError(f'archived no-graph control mismatch: {ref}')
    refs[(fold,seed)]={'best':bm['source_validation_ideal'],'latest':bm['history'][-1]['source_validation_ideal'],
      'path':str(ref.relative_to(ROOT)).replace('\\','/')}
rows=[]
for fold in FOLDS:
  for seed in SEEDS:
    for rule in ('best','latest'):
      local=score_rows[('local_repair',fold,seed)][rule]; graph=score_rows[('graph_repair',fold,seed)][rule]; base=refs[(fold,seed)][rule]
      row={'fold':fold,'seed':seed,'checkpoint_rule':rule,'no_graph_checkpoint_dir':refs[(fold,seed)]['path']}
      for model,sc in [('no_graph',base),('local_repair',local),('graph_repair',graph)]:
        for metric in ('accuracy','macro_f1'): row[f'{model}_{metric}']=float(sc[metric])
      for contrast,a,b in [('local_minus_no_graph',local,base),('graph_minus_no_graph',graph,base),('graph_minus_local',graph,local)]:
        for metric in ('accuracy','macro_f1'): row[f'{contrast}_{metric}']=float(a[metric]-b[metric])
      rows.append(row)
summary={}
for rule in ('best','latest'):
  summary[rule]={}
  for contrast in ('local_minus_no_graph','graph_minus_no_graph','graph_minus_local'):
    summary[rule][contrast]={}
    for metric in ('accuracy','macro_f1'):
      fold_means=[]
      for fold in FOLDS:
        fold_means.append(float(np.mean([r[f'{contrast}_{metric}'] for r in rows if r['checkpoint_rule']==rule and r['fold']==fold])))
      summary[rule][contrast][metric]={'fold_means':dict(zip(map(str,FOLDS),fold_means)), 'equal_fold_mean':float(np.mean(fold_means))}
# Proposed, not executable: target conditions remain closed pending separate approval.
manifest={'manifest_id':'o3_residual_repair_proposed_evaluation_r1','status':'proposed_pending_separate_evaluation_approval',
 'source_artifacts_only':True,'target_data_accessed':False,'target_evaluations_performed':0,
 'models':{'primary_candidate':'local_repair','matched_comparator':'graph_repair','contrast':'graph_repair minus local_repair'},
 'folds':[{'fold':f,'heldout_subject':f} for f in FOLDS],'seeds':list(SEEDS),
 'checkpoint_selection':{'primary':'best.pt','rule':'highest source_validation_ideal fixed-33 macro-F1; earliest round on ties',
   'selection_data':'source validation only','latest':'listed as a secondary endpoint; not selected using target data'},
 'planned_placement_conditions':[{'name':'ideal','planned':True},{'name':'self','planned':True},
   {'name':'induced','planned':True,'confirmatory_eligible':False,'prior_inspection_disclosed':True}],
 'previously_inspected_conditions':{'induced':{'status':'previously inspected; report descriptively only',
   'evidence':['docs/reviews/t13_complete_20261203/decision.txt','docs/reviews/t11_complete_20261122/analysis.json'],
   'scope_note':'The prior T13 review reports aggregate induced results and identifies subject/fold 15 as previously inspected; this proposed manifest does not open or recompute any target data.'}},
 'jobs':[{'arm':arm,'fold':f,'heldout_subject':f,'seed':s,
   'best_checkpoint':str((RUN/arm/f'fold_{f:02d}_seed_{s}'/'best.pt').relative_to(ROOT)).replace('\\','/'),
   'latest_checkpoint':str((RUN/arm/f'fold_{f:02d}_seed_{s}'/'latest.pt').relative_to(ROOT)).replace('\\','/'),
   'primary_checkpoint':'best.pt','source_best_round':score_rows[(arm,f,s)]['best_round']}
   for arm in ARMS for f in FOLDS for s in SEEDS],
 'gate':'This is a proposal only. Do not access target files until separately approved.'}
# Save durable closeout files.
(OUT/'checkpoint_inventory.json').write_text(json.dumps({'passed':True,'jobs':items,'checkpoint_file_count':36,'paired_replay_receipts':18,'round_records':558,'target_evaluations':0},indent=2)+'\n',encoding='utf-8')
with (OUT/'paired_source_comparisons.csv').open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
(OUT/'paired_source_comparisons.json').write_text(json.dumps({'rows':rows,'equal_fold_summary':summary,'rows_count':len(rows),'target_evaluations':0},indent=2)+'\n',encoding='utf-8')
(OUT/'evaluation_manifest_proposed.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
(OUT/'closeout_audit.json').write_text(json.dumps({'passed':True,'queue_status':'complete','queue_audit_passed':True,'jobs':18,'rounds':558,'checkpoint_pairs':18,'checkpoint_files':36,'replay_receipts':18,'paired_comparison_rows':18,'fold_seed_pairs':9,'target_evaluations':0,'targets_opened':False,'review_directory':str(OUT.relative_to(ROOT)).replace('\\','/')},indent=2)+'\n',encoding='utf-8')
print(json.dumps({'passed':True,'jobs':18,'checkpoint_files':36,'replay_receipts':18,'rounds':558,'comparison_rows':18,'summary':summary['latest'],'output':str(OUT)},indent=2))




