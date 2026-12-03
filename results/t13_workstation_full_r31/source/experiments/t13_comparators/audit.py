"""Independent saved-prediction and checkpoint audit, never training."""
import json
from pathlib import Path
import numpy as np
import torch
from workstation_experiments import metric_values
from .protocol import jobs,config
def audit(out,stage='smoke'):
    out=Path(out);rows=[];orders={};paired_metadata={}
    assert {p.name for p in (out/'jobs').iterdir() if p.is_dir()}=={j['id'] for j in jobs(stage)}
    for job in jobs(stage):
        p=out/'jobs'/job['id'];result=json.loads((p/'result.json').read_text());assert result['config']==config(job,stage)
        latest=torch.load(p/'latest.pt',map_location='cpu',weights_only=False);best=torch.load(p/'best.pt',map_location='cpu',weights_only=False)
        epochs=4 if stage=='smoke' else 31
        assert latest['epoch']==epochs and len(latest['history'])==epochs and best['epoch']==result['best_epoch']
        assert latest['config']==best['config']==result['config']
        for key in ('optimizer','scheduler','order_rng','cpu_rng','cuda_rng','python_rng','numpy_rng'):
            assert key in latest,f'Missing recovery state: {job["id"]}/{key}'
        for key in ('mean','std'):
            assert torch.equal(latest[key],best[key]),'Normalization mismatch'
            assert torch.isfinite(latest[key]).all(),'Nonfinite normalization'
        assert (latest['std']>0).all()
        assert json.loads((p/'heartbeat.json').read_text())['epoch']==epochs
        assert [json.loads(line) for line in (p/'epochs.jsonl').read_text().splitlines()]==latest['history']==result['history']
        scores=[x['val_ideal']['macro_f1'] for x in latest['history']];assert best['epoch']==int(np.argmax(scores))+1
        key=(job['subject'],job['seed']);values=[x['order_sha256'] for x in latest['history']]
        if key in orders:assert orders[key]==values,'Unmatched sample order'
        else:orders[key]=values
        for split in ('val_ideal','val_self'):
            with np.load(p/f'predictions_{split}.npz') as z:
                assert z['logits'].shape==(len(z['labels']),33)
                assert np.isfinite(z['logits']).all() and np.array_equal(z['predictions'],z['logits'].argmax(-1))
                assert np.all(z['subjects']==job['validation_subject'])
                assert np.all(z['scenarios']==('ideal' if split=='val_ideal' else 'self'))
                pair=(job['subject'],split)
                metadata={k:z[k].copy() for k in ('labels','corpus_indices','subjects','recordings','scenarios','window_starts')}
                if pair in paired_metadata:
                    for k,v in metadata.items():
                        assert np.array_equal(v,paired_metadata[pair][k]),f'Unmatched evaluation samples: {job["id"]}/{split}/{k}'
                else:paired_metadata[pair]=metadata
                m=metric_values(z['labels'],z['predictions'])
                for k in ('accuracy','macro_f1','weighted_f1'):assert abs(m[k]-result['metrics'][split][k])<1e-10
            rows.append(dict(job=job['id'],split=split,**m))
    return dict(passed=True,jobs=len(jobs(stage)),metric_rows=len(rows),rows=rows,test_evaluated=False)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--stage',choices=['smoke','full'],default='smoke');a=p.parse_args()
    report=audit(a.output,a.stage);print(json.dumps({k:v for k,v in report.items() if k!='rows'},indent=2))
