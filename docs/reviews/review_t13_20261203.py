"""Recompute saved metrics and paired comparisons; never modify results."""
import json,sys,statistics,collections
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from workstation_experiments import metric_values
from experiments.t13_comparators.protocol import jobs,config
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
B=ROOT/'results/t13_workstation_full_r31';OUT=ROOT/'docs/reviews/t13_complete_20261203';OUT.mkdir(parents=True,exist_ok=True)
read=lambda p:json.loads(p.read_text());mean=statistics.mean
r=read(B/'receipt.json');assert r['passed'] and r['jobs_passed']==54 and r['fingerprint']==read(B/'fingerprint.json')
assert read(B/'status.json')['state']=='complete'
assert read(B/'audit.json')['passed'] and read(B/'target_evaluation/audit.json')['passed']
target=read(B/'target_evaluation/metrics.json');contrasts=read(B/'target_evaluation/paired_contrasts.json')
assert len(target)==162 and len(contrasts)==324
checked=0;orders={};metadata={};details=[];stress=[];controls={}
def verify(p,m,key=None):
    global checked
    with np.load(p) as z:
        assert z['logits'].shape==(len(z['labels']),33) and np.isfinite(z['logits']).all()
        assert np.array_equal(z['predictions'],z['logits'].argmax(-1))
        calculated=metric_values(z['labels'],z['predictions'])
        for k in ('accuracy','macro_f1','weighted_f1'):assert abs(calculated[k]-m[k])<1e-10,(p,k)
        md={k:z[k].copy() for k in ('labels','corpus_indices','subjects','recordings','scenarios','window_starts')}
        if key is not None:
            if key in metadata:
                for k,v in md.items():assert np.array_equal(v,metadata[key][k]),(p,k)
            else:metadata[key]=md
    checked+=1;return calculated,md
assert {p.name for p in (B/'jobs').iterdir() if p.is_dir()}=={j['id'] for j in jobs('full')}
for j in jobs('full'):
    p=B/'jobs'/j['id'];res=read(p/'result.json');h=res['history']
    assert res['config']==config(j,'full') and len(h)==31
    assert [json.loads(x) for x in (p/'epochs.jsonl').read_text().splitlines()]==h
    assert read(p/'heartbeat.json')['epoch']==31
    assert res['best_epoch']==int(np.argmax([x['val_ideal']['macro_f1'] for x in h]))+1
    k=(j['subject'],j['seed']);o=[x['order_sha256'] for x in h]
    if k in orders:assert o==orders[k]
    else:orders[k]=o
    for split in ('val_ideal','val_self'):verify(p/f'predictions_{split}.npz',res['metrics'][split],(j['subject'],split))
    details.append(dict(**j,best_epoch=res['best_epoch'],epoch_seconds=sum(x['seconds'] for x in h),parameters=res['parameters'],peak_cuda_mb=max(x['peak_cuda_mb'] for x in h),source_f1=res['metrics']['val_ideal']['macro_f1']))
    dest=B/'target_evaluation'/j['id']
    for sc in ('ideal','self','induced'):
        row=next(x for x in target if x['id']==j['id'] and x['scenario']==sc)
        metrics,md=verify(dest/f'predictions_{sc}.npz',row,(j['subject'],sc))
        for temporal in ('old','ssm'):
            rep=j['representation'];parent=ROOT/('results/t11_workstation_r2/full' if rep=='mag_dot' else 'results/t12_representation_workstation_r2/raw/full')
            jid=('raw__' if rep=='raw' else '')+f'{temporal}__none_clean__subject_{j["subject"]}__seed_{j["seed"]}'
            with np.load(parent/'target_evaluation'/jid/f'predictions_{sc}.npz') as z:
                for k,v in md.items():assert np.array_equal(v,z[k])
                cm=metric_values(z['labels'],z['predictions'])
            contrast=next(x for x in contrasts if x['id']==j['id'] and x['scenario']==sc and x['control']==temporal+'_none_clean')
            for metric in ('accuracy','macro_f1'):assert abs(contrast[metric+'_pp']-100*(metrics[metric]-cm[metric]))<1e-10
            controls[rep,temporal,j['subject'],j['seed'],sc]=dict(representation=rep,model=temporal+'_none_clean',subject=j['subject'],seed=j['seed'],scenario=sc,**cm)
    for d in read(dest/'stress_diagnostics.json'):
        fname=f'rotation_{d["seed"]}.npz' if d['kind']=='rotation' else f'dropout_{d["sensor"]}.npz'
        verify(dest/fname,d['metrics'])
        stress.append(dict(representation=j['representation'],model=j['model'],kind=d['kind'],macro_f1=d['metrics']['macro_f1']))
assert checked==1026
allrows=target+list(controls.values());groups=collections.defaultdict(list)
for x in allrows:groups[x['representation'],x['model'],x['scenario']].append(x)
aggregate=[dict(representation=rep,model=m,scenario=sc,accuracy=100*mean(x['accuracy'] for x in v),macro_f1=100*mean(x['macro_f1'] for x in v),subject_f1={str(s):100*mean(x['macro_f1'] for x in v if x['subject']==s) for s in (2,5,15)}) for (rep,m,sc),v in sorted(groups.items())]
summary=dict(verified_prediction_files=checked,verified_contrasts=324,jobs=54,local_checkpoint_files=len(list((B/'jobs').glob('*/*.pt'))),aggregate=aggregate,job_details=details,stress=stress,receipt_hours=r['seconds']/3600,epoch_hours=sum(x['epoch_seconds'] for x in details)/3600,best_epoch31_count=sum(x['best_epoch']==31 for x in details),T08='OPEN',aggregation='Equal subjects after seed means; 3 subjects, not 9 independent observations')
(OUT/'analysis.json').write_text(json.dumps(summary,indent=2)+'\n')
fig,axes=plt.subplots(1,2,figsize=(13,4.8),layout='constrained')
models=['old_none_clean','ssm_none_clean','deepconvlstm','dynamicwhar','decomposewhar']
for ax,rep in zip(axes,['raw','mag_dot']):
    for i,sc in enumerate(['ideal','self','induced']):
        vals=[next(x['macro_f1'] for x in aggregate if x['representation']==rep and x['model']==m and x['scenario']==sc) for m in models]
        ax.bar(np.arange(5)+(i-1)*.25,vals,.25,label=sc)
    ax.set_xticks(range(5),['Old control','SSM control','DeepConvLSTM','DynamicWHAR','DecomposeWHAR'],rotation=25,ha='right');ax.set_ylim(0,100);ax.set_title(rep);ax.set_ylabel('Macro-F1 (%)');ax.legend()
fig.savefig(OUT/'matched_comparison.png',dpi=180);fig.savefig(OUT/'matched_comparison.pdf')
print(json.dumps({k:v for k,v in summary.items() if k not in ('aggregate','job_details','stress')},indent=2))
for x in aggregate:print(x)
