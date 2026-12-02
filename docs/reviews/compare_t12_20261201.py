"""Read-only cross-representation comparison of completed studies."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'docs/reviews/t12_complete_20261201'
paths={'raw':'results/t12_representation_workstation_r2/raw/full','magnitude':'results/t12_magnitude_full_r25/full','mag_dot':'results/t11_workstation_r2/full'}
analyses={r:json.loads((ROOT/('docs/reviews/t11_complete_20261122/analysis.json' if r=='mag_dot' else f'docs/reviews/t12_complete_20261201/{r}/analysis.json')).read_text()) for r in paths}
metadata={};checked=0
for rep,path in paths.items():
    for job in (ROOT/path/'target_evaluation').iterdir():
        if not job.is_dir():continue
        # T11 IDs have no representation prefix; T12 IDs do.
        identity=job.name.removeprefix(rep+'__')
        for scenario in ('ideal','self','induced'):
            with np.load(job/f'predictions_{scenario}.npz') as z:
                values={k:z[k].copy() for k in ('labels','corpus_indices','subjects','recordings','scenarios','window_starts')}
            key=(identity,scenario)
            if key in metadata:
                for k,v in values.items():assert np.array_equal(v,metadata[key][k]),(rep,key,k)
                checked+=1
            else:metadata[key]=values
assert len(metadata)==270 and checked==540,(len(metadata),checked)
rows=[dict(representation=r,**v) for r,a in analyses.items() for v in a['aggregate']]
output={'cross_representation_prediction_pairs_checked':checked,'rows':rows,'source_analysis_files':['raw/analysis.json','magnitude/analysis.json','../t11_complete_20261122/analysis.json'],'T08':'OPEN','selection_warning':'Induced outcomes previously inspected; descriptive comparisons, not untouched confirmatory evaluation.'}
(OUT/'combined.json').write_text(json.dumps(output,indent=2)+'\n')
fig,ax=plt.subplots(figsize=(9,4.5),layout='constrained')
arms=['none_clean','none_robust','local_repair','graph_repair']
for i,rep in enumerate(paths):
    vals=[next(v['macro_f1'] for v in rows if v['representation']==rep and v['temporal']=='ssm' and v['arm']==arm and v['scenario']=='induced') for arm in arms]
    bars=ax.bar(np.arange(4)+(i-1)*.25,vals,.25,label=rep)
    ax.bar_label(bars,fmt='%.2f',fontsize=8,padding=2)
ax.set_xticks(range(4),['Clean no graph','Robust no graph','Local repair','Graph repair'])
ax.set(ylabel='Induced macro-F1 (%)',ylim=(0,105),title='Selective SSM: matched subjects and seeds')
ax.legend(loc='upper left',ncols=3)
fig.savefig(OUT/'representations.png',dpi=180);fig.savefig(OUT/'representations.pdf')
print(json.dumps({'matched_pairs':checked,'induced_ssm':[r for r in rows if r['temporal']=='ssm' and r['scenario']=='induced']},indent=2))
