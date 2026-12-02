"""Read saved checkpoints on CPU without training or changing result files."""
import os,json,sys,hashlib,random
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.t10_temporal.model import TemporalFactorial as T11,optimizer_groups
from experiments.t12_representation.model import TemporalFactorial as T12
from summer_o1_experiments import scheduler_for
torch.set_num_threads(1)
PATHS={'mag_dot':'results/t11_workstation_r2/full','raw':'results/t12_representation_workstation_r2/raw/full','magnitude':'results/t12_magnitude_full_r25/full'}
rows=[]
for rep,relative in PATHS.items():
    base=ROOT/relative
    receipt=json.loads((base/'receipt.json').read_text())
    assert receipt['passed'] and len(receipt['job_ids'])==90
    for jid in receipt['job_ids']:
        path=base/'jobs'/jid;row={'representation':rep,'job':jid,'passed':False}
        try:
            latest=torch.load(path/'latest.pt',map_location='cpu',weights_only=False)
            best=torch.load(path/'best.pt',map_location='cpu',weights_only=False)
            result=json.loads((path/'result.json').read_text());cfg=latest['config']
            assert cfg==best['config']==result['config']
            assert latest['epoch']==cfg['epochs']==31 and len(latest['history'])==31
            assert best['epoch']==latest['best_epoch']==result['best_epoch']
            for key in ['teacher','optimizer','scheduler','raw_scale','streams','cpu_rng','cuda_rng','python_rng','numpy_rng']:assert key in latest,key
            for state in (best,latest):
                for key in ('mean','std'):assert torch.isfinite(state[key]).all()
                assert (state['std']>0).all()
                for value in state['model'].values():
                    if value.is_floating_point():assert torch.isfinite(value).all()
            assert torch.equal(best['mean'],latest['mean']) and torch.equal(best['std'],latest['std'])
            os.environ['MTP_T12_REPRESENTATION']=rep
            cls=T11 if rep=='mag_dot' else T12
            model=cls(cfg['arm'],cfg['temporal'])
            model.load_state_dict(best['model'],strict=True)
            model.load_state_dict(latest['model'],strict=True)
            teacher=cls(cfg['arm'],cfg['temporal']);teacher.load_state_dict(latest['teacher'],strict=True)
            opt=torch.optim.Adam(optimizer_groups(model),lr=1e-4,betas=(.9,.999),eps=1e-8,fused=False,foreach=False)
            sch=scheduler_for(opt,cfg['epochs'])
            opt.load_state_dict(latest['optimizer']);sch.load_state_dict(latest['scheduler'])
            for state in latest['streams'].values():torch.Generator().set_state(state)
            torch.Generator().set_state(latest['cpu_rng'])
            random.Random().setstate(latest['python_rng'])
            np.random.RandomState().set_state(latest['numpy_rng'])
            assert latest['cuda_rng'] and all(isinstance(v,torch.Tensor) and v.dtype==torch.uint8 for v in latest['cuda_rng'])
            row.update(passed=True,epoch=31,best_epoch=best['epoch'],files={n:{'path':str((path/n).relative_to(ROOT)),'bytes':(path/n).stat().st_size,'sha256':hashlib.sha256((path/n).read_bytes()).hexdigest()} for n in ('best.pt','latest.pt')})
        except Exception as exc:row['error']=repr(exc)
        rows.append(row)
    print(rep, sum(x['passed'] for x in rows if x['representation']==rep),'/90 passed',flush=True)
report={'scope':'Files available in this workspace; no remote workstation inspection','expected_pairs':270,'passed_pairs':sum(x['passed'] for x in rows),'rows':rows,'limits':'CPU strict model/teacher restoration and optimizer/scheduler state loading tested. CPU/Python/NumPy/stream RNG states loaded; CUDA RNG presence/type checked only. No GPU resume step or resumed optimizer step; no training and no result modifications.'}
out=ROOT/'docs/reviews/t12_complete_20261201/checkpoint_inventory_all270.json'
out.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:v for k,v in report.items() if k!='rows'},indent=2))
print('Failures:',[x for x in rows if not x['passed']])
sys.exit(0 if report['passed_pairs']==270 else 1)
