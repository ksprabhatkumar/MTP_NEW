"""Smoke first; full requires a separate fingerprint-bound authorization file."""
import argparse,json,os,time,traceback,sys,shutil
from pathlib import Path
import torch
from torch.nn import functional as F
from o2_features import O2Corpus
from workstation_experiments import seed_all
from run_o1_selection import rng_state
from .model import Comparator
from .data import build_fold,evaluate
from .protocol import *

def train_job(fold,job,cfg,path,device):
    path.mkdir();seed_all(job['seed']);model=Comparator(job['model'],job['representation'],job['seed']).to(device)
    opt,sch=optimizer(model,cfg['epochs'])
    order_gen=torch.Generator().manual_seed(cfg['order_seed'])
    torch.manual_seed(cfg['dropout_seed']);torch.cuda.manual_seed_all(cfg['dropout_seed'])
    data=fold['data']['train'];history=[];best=-1.;best_epoch=0
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(1,cfg['epochs']+1):
        started=time.perf_counter();model.train();order=torch.randperm(len(data['y']),generator=order_gen);loss_sum=0.;correct=0;grad_sum=0.
        for start in range(0,len(order),64):
            ix=order[start:start+64];x=data['x'][ix].to(device);a=data['a'][ix].to(device);y=data['y'][ix].to(device)
            opt.zero_grad(set_to_none=True);logits,_=model(x,a);loss=F.cross_entropy(logits,y)
            assert torch.isfinite(loss),'nonfinite loss'
            loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step();grad_sum+=float(norm)*len(ix)
            loss_sum+=float(loss.detach())*len(ix);correct+=int((logits.argmax(-1)==y).sum())
        ideal=evaluate(model,fold['data']['val_ideal']);selfm=evaluate(model,fold['data']['val_self'])
        if ideal['macro_f1']>best:
            best=ideal['macro_f1'];best_epoch=epoch
            atomic_torch(path/'best.pt',dict(model=model.state_dict(),epoch=epoch,config=cfg,mean=fold['mean'],std=fold['std']))
        sch.step()
        row=dict(epoch=epoch,train_loss=loss_sum/len(order),train_accuracy=correct/len(order),grad_norm=grad_sum/len(order),order_sha256=hashlib.sha256(order.numpy().tobytes()).hexdigest(),val_ideal=ideal,val_self=selfm,lr=opt.param_groups[0]['lr'],seconds=time.perf_counter()-started,peak_cuda_mb=torch.cuda.max_memory_allocated()/2**20)
        history.append(row)
        atomic_torch(path/'latest.pt',dict(model=model.state_dict(),optimizer=opt.state_dict(),scheduler=sch.state_dict(),config=cfg,epoch=epoch,best=best,best_epoch=best_epoch,history=history,mean=fold['mean'],std=fold['std'],order_rng=order_gen.get_state(),**rng_state()))
        with (path/'epochs.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        atomic_json(path/'heartbeat.json',dict(epoch=epoch,pid=os.getpid(),time=time.time()))
        print(job['id'],epoch,'idealF1',ideal['macro_f1'],flush=True)
    model.load_state_dict(torch.load(path/'best.pt',map_location=device,weights_only=False)['model'])
    metrics={s:evaluate(model,fold['data'][s],path/f'predictions_{s}.npz',fold['metadata'][s]) for s in ('val_ideal','val_self')}
    result=dict(config=cfg,best_epoch=best_epoch,history=history,metrics=metrics,split=fold['summary'],parameters=sum(p.numel() for p in model.parameters()))
    atomic_json(path/'result.json',result)
    del model;torch.cuda.empty_cache()

def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['smoke','full'],required=True);p.add_argument('--output',required=True);p.add_argument('--checks',required=True);p.add_argument('--smoke');p.add_argument('--authorization');a=p.parse_args()
    configure('cuda');out=Path(a.output).resolve();assert not out.exists(),'Fresh output required; never overwrite/retry automatically'
    check=json.loads(Path(a.checks).read_text());fp=fingerprint('cuda')
    assert check['passed'] and check['device']=='cuda' and check['sources']==fp['sources'],'GPU validation missing/stale'
    assert check['environment']==fp['environment'],'Validation environment changed'
    if a.stage=='full':
        assert a.smoke and a.authorization,'Separate smoke review and authorization required'
        smoke=Path(a.smoke);receipt=json.loads((smoke/'receipt.json').read_text());auth=json.loads(Path(a.authorization).read_text())
        assert receipt['passed'] and receipt['stage']=='smoke' and receipt['jobs_passed']==18 and receipt['fingerprint']==fp
        from .audit import audit
        assert audit(smoke,'smoke')['passed']
        assert auth['full_authorized'] is True and auth['fingerprint']==fp and auth['smoke_receipt_sha256']==sha(smoke/'receipt.json')
        assert auth['job_ids']==[j['id'] for j in jobs('full')],'Full matrix differs from approval'
    with queue_lock(ROOT/'results/.t11_device.lock'):
        out.mkdir(parents=True);atomic_json(out/'fingerprint.json',fp);atomic_json(out/'matrix.json',[config(j,a.stage) for j in jobs(a.stage)])
        atomic_json(out/'environment.json',fp['environment']);atomic_json(out/'command.json',dict(argv=sys.argv,executable=sys.executable))
        for relative in fp['sources']:
            dest=out/'source'/relative;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/relative,dest)
        for source in VENDOR.rglob('*'):
            if source.is_file() and ('license' in source.name.lower() or source.name.lower()=='readme.md'):
                dest=out/'source'/source.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,dest)
        started=time.perf_counter();done=[]
        try:
            atomic_json(out/'status.json',dict(state='running',pid=os.getpid(),full_authorized=a.stage=='full'))
            corpus=O2Corpus();fold=None;key=None;(out/'jobs').mkdir()
            for job in jobs(a.stage):
                current=job['representation'],job['subject']
                if current!=key:
                    fold=build_fold(corpus,job['subject'],job['representation']);key=current
                    atomic_json(out/f'fold_{key[0]}_{key[1]}.json',fold['summary'])
                    atomic_torch(out/f'normalization_{key[0]}_{key[1]}.pt',dict(mean=fold['mean'],std=fold['std']))
                train_job(fold,job,config(job,a.stage),out/'jobs'/job['id'],'cuda');done.append(job['id'])
                atomic_json(out/'progress.json',dict(completed=done,total=len(jobs(a.stage))))
            assert fingerprint('cuda')==fp,'Sources/data/environment changed'
            from .audit import audit
            report=audit(out,a.stage);assert report['passed'];atomic_json(out/'audit.json',report)
            if a.stage=='full':
                from .targets import evaluate_targets
                evaluate_targets(out,corpus)
            times=[dict(job=j['id'],epoch_seconds=sum(x['seconds'] for x in json.loads((out/'jobs'/j['id']/'result.json').read_text())['history'])) for j in jobs(a.stage)]
            atomic_json(out/'timing.json',dict(jobs=times,total_seconds=time.perf_counter()-started))
            atomic_json(out/'receipt.json',dict(passed=True,jobs_passed=len(done),stage=a.stage,seconds=time.perf_counter()-started,fingerprint=fp,full_authorized=a.stage=='full',test_evaluated=a.stage=='full'))
            atomic_json(out/'status.json',dict(state='complete',jobs=len(done),full_authorized=a.stage=='full'))
        except BaseException:
            (out/'error.txt').write_text(traceback.format_exc());atomic_json(out/'status.json',dict(state='failed',completed=done,full_authorized=False));raise
if __name__=='__main__':main()
