"""Target evaluation only after authorized full training; descriptive contrasts."""
import json
import numpy as np
import torch
from sklearn.metrics import confusion_matrix
from o2_features import features,random_rotations,rotate_raw
from workstation_experiments import metric_values
from .model import Comparator
from .data import evaluate
from .protocol import jobs,ROOT,atomic_json,sha

def evaluate_targets(out,corpus):
    target=out/'target_evaluation';target.mkdir();rows=[];contrasts=[]
    for job in jobs('full'):
        checkpoint=out/'jobs'/job['id']/'best.pt';ck=torch.load(checkpoint,map_location='cpu',weights_only=False)
        model=Comparator(job['model'],job['representation'],job['seed']).cuda();model.load_state_dict(ck['model']);dest=target/job['id'];dest.mkdir()
        for scenario in ('ideal','self','induced'):
            ix=np.flatnonzero(corpus.valid & (corpus.subjects==job['subject']) & (corpus.scenarios==scenario));assert len(ix)
            raw=corpus.x[ix];av=corpus.availability[ix]
            meta=dict(corpus_indices=ix,subjects=corpus.subjects[ix],recordings=corpus.sources[ix],scenarios=corpus.scenarios[ix],window_starts=corpus.starts[ix].numpy())
            def encode(x,a):return dict(x=((features(x,job['representation'])-ck['mean'])/ck['std'])*a[:,None,:,None],a=a,y=corpus.y[ix])
            def score(part,filename):
                m=evaluate(model,part,dest/filename,meta)
                with np.load(dest/filename) as d:
                    checked=metric_values(d['labels'],d['predictions'])
                    for k in ('accuracy','macro_f1','weighted_f1'):assert abs(m[k]-checked[k])<1e-10
                    assert np.array_equal(d['corpus_indices'],ix)
                    confusion=confusion_matrix(d['labels'],d['predictions'],labels=range(33)).tolist()
                return dict(metrics=m,confusion=confusion)
            scored=score(encode(raw,av),f'predictions_{scenario}.npz');atomic_json(dest/f'{scenario}_metrics.json',scored)
            rows.append(dict(**job,scenario=scenario,**scored['metrics']))
            # Reuse clean-CE controls only, matching subject/seed/representation.
            root=ROOT/('results/t11_workstation_r2/full' if job['representation']=='mag_dot' else 'results/t12_representation_workstation_r2/raw/full')
            for temporal in ('old','ssm'):
                jid=f'{temporal}__none_clean__subject_{job["subject"]}__seed_{job["seed"]}'
                if job['representation']=='raw':jid='raw__'+jid
                control=root/'target_evaluation'/jid
                with np.load(control/f'predictions_{scenario}.npz') as d:
                    for k,v in meta.items():assert np.array_equal(d[k],v),'Control metadata differs'
                    assert np.array_equal(d['labels'],corpus.y[ix].numpy())
                    m=metric_values(d['labels'],d['predictions'])
                contrasts.append(dict(**job,scenario=scenario,control=temporal+'_none_clean',accuracy_pp=100*(scored['metrics']['accuracy']-m['accuracy']),macro_f1_pp=100*(scored['metrics']['macro_f1']-m['macro_f1'])))
            if scenario=='ideal':
                diagnostics=[]
                for seed in range(9001,9006):
                    rot=rotate_raw(raw,random_rotations(len(raw),9,'cpu',torch.Generator().manual_seed(seed)))
                    diagnostics.append(dict(kind='rotation',seed=seed,**score(encode(rot,av),f'rotation_{seed}.npz')))
                for sensor in range(9):
                    missing=av.clone();missing[:,sensor]=False;assert missing.any(-1).all()
                    diagnostics.append(dict(kind='dropout',sensor=sensor,**score(encode(raw,missing),f'dropout_{sensor}.npz')))
                atomic_json(dest/'stress_diagnostics.json',diagnostics)
        del model;torch.cuda.empty_cache()
    assert len(rows)==162 and len(contrasts)==324
    atomic_json(target/'metrics.json',rows);atomic_json(target/'paired_contrasts.json',contrasts)
    atomic_json(target/'audit.json',dict(passed=True,jobs=54,metric_rows=162,paired_contrasts=324,induced_previously_inspected=True,test_used_for_selection=False,T08_complete=False))
