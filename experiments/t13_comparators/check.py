"""Bounded synthetic parity/recovery tests, no scientific training or targets."""
import argparse,copy,json,subprocess,sys,time,traceback
from pathlib import Path
import torch
from torch.nn import functional as F
from .model import Comparator
from .author import reference_mamba
from .protocol import *

def close(a,b):
    if torch.is_tensor(a):torch.testing.assert_close(a.cpu(),b.cpu(),atol=1e-6,rtol=0)
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:close(a[k],b[k])
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        for x,y in zip(a,b):close(x,y)
    else:assert a==b
def state_rng():return dict(cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])
def restore_rng(s):
    torch.set_rng_state(s['cpu'])
    if s['cuda']:torch.cuda.set_rng_state_all(s['cuda'])

def deterministic_backward_mode(model):
    """Disable stochastic layers but retain cuDNN RNN backward workspaces.

    Only used in deterministic validation probes, never scientific training.
    RNN internal dropout must be zero; otherwise train/eval math differs.
    """
    model.eval()
    for module in model.modules():
        if isinstance(module, torch.nn.RNNBase):
            assert module.dropout == 0, 'Deterministic RNN probe requires zero internal dropout'
            module.train()
    return model
def step(m,opt,sch,x,a,y):
    m.train();opt.zero_grad(set_to_none=True);out=m(x,a)[0];loss=F.cross_entropy(out,y);assert torch.isfinite(loss)
    loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
    opt.step();sch.step()
    return dict(logits=out.detach().cpu(),loss=loss.detach().cpu(),model=copy.deepcopy(m.state_dict()),optimizer=copy.deepcopy(opt.state_dict()),scheduler=sch.state_dict())
def worker(payload,device):
    configure(device);p=Path(payload);s=torch.load(p,map_location='cpu',weights_only=False)
    m=Comparator(s['name'],s['rep']).to(device);opt,sch=optimizer(m,31)
    m.load_state_dict(s['model']);opt.load_state_dict(s['optimizer']);sch.load_state_dict(s['scheduler']);restore_rng(s['rng'])
    result=step(m,opt,sch,s['x'].to(device),s['a'].to(device),s['y'].to(device))
    torch.save(result,p.with_suffix('.recovered.pt'))

def mamba_parity(device):
    from models.selective_mamba_temporal import SelectiveMambaTemporal
    torch.manual_seed(13)
    author=reference_mamba()(8,d_state=3,dt_rank=2,use_fast_path=False).to(device)
    local=SelectiveMambaTemporal(8,3,2,4,2,0.).to(device);local.norm=torch.nn.Identity()
    local.load_state_dict(author.state_dict(),strict=True)
    x=torch.randn(2,7,8,device=device,requires_grad=True);xx=x.detach().clone().requires_grad_()
    out=author(x);expected=local(xx)-xx;close(out,expected)
    out.sum().backward();expected.sum().backward();close(x.grad,xx.grad)
    for (n,p),(nn,q) in zip(author.named_parameters(),local.named_parameters()):assert n==nn;close(p.grad,q.grad)
    return float((out-expected).abs().max().detach())

def validate(out,device):
    report=dict(passed=False,device=device,environment=environment(device),sources=source_hashes(),cases=[],full_authorized=False)
    try:
        report['mamba_max_error']=mamba_parity(device)
        for rep in REPRESENTATIONS:
            for name in MODELS:
                torch.manual_seed(13);m=deterministic_backward_mode(Comparator(name,rep).to(device));ref=deterministic_backward_mode(copy.deepcopy(m))
                x=torch.randn(2,50,9,6 if rep=='raw' else 5,device=device,requires_grad=True);xx=x.detach().clone().requires_grad_();a=torch.ones(2,9,dtype=torch.bool,device=device);a[0,3]=False;y=torch.tensor([0,1],device=device)
                actual=m(x,a)[0]
                # Independent layout path to the unmodified author core.
                v=(xx*a[:,None,:,None]);v=v.permute(0,2,1,3).contiguous() if name!='deepconvlstm' else v.flatten(2).unsqueeze(1)
                if name=='dynamicwhar':expected=ref.core(v,ref.receivers,ref.senders)
                elif name=='decomposewhar':expected=ref.core(v)[1]
                else:expected=ref.core(v)
                close(actual,expected);actual.sum().backward();expected.sum().backward();close(x.grad,xx.grad)
                for (n,p),(nn,q) in zip(m.named_parameters(),ref.named_parameters()):
                    assert n==nn
                    if p.grad is not None:close(p.grad,q.grad)
                assert m(x[:1],a[:1])[0].shape==(1,33),'Last batch of one failed'
                # Absent sensors must not influence any comparator input.
                masked=x.detach().clone();masked[0,:,3]=10000
                close(m(x,a)[0],m(masked,a)[0])
                try:m(x,torch.zeros_like(a))
                except ValueError:pass
                else:raise AssertionError('All-missing input was not rejected')
                x=x.detach();opt,sch=optimizer(m,31);step(m,opt,sch,x,a,y)
                payload=out/f'{rep}_{name}.pt'
                torch.save(dict(name=name,rep=rep,model=m.state_dict(),optimizer=opt.state_dict(),scheduler=sch.state_dict(),rng=state_rng(),x=x,a=a,y=y),payload)
                expected=step(m,opt,sch,x,a,y)
                command=[sys.executable,'-m','experiments.t13_comparators.check','--worker',str(payload),'--device',device]
                with (out/f'{rep}_{name}_worker.log').open('w') as log:r=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,cwd=ROOT)
                assert r.returncode==0,f'Recovery child exit {r.returncode}: {name}/{rep}'
                close(expected,torch.load(payload.with_suffix('.recovered.pt'),map_location=device,weights_only=False))
                # Synthetic bounded fitting check with dropout disabled; not a scientific run.
                deterministic_backward_mode(m);fit=torch.optim.Adam(m.parameters(),lr=.001);initial=float(F.cross_entropy(m(x,a)[0],y).detach())
                for _ in range(20):
                    fit.zero_grad();loss=F.cross_entropy(m(x,a)[0],y);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);fit.step()
                final=float(F.cross_entropy(m(x,a)[0],y).detach());assert final<initial,'Synthetic loss did not decrease'
                report['cases'].append(dict(model=name,representation=rep,passed=True,parameters=sum(p.numel() for p in m.parameters()),initial_synthetic_loss=initial,final_synthetic_loss=final,parity_atol=1e-6,recovery_child_exit=0))
                atomic_json(out/'checks.json',report);print(name,rep,'passed',flush=True)
        report['passed']=True
    except BaseException:
        report['error']=traceback.format_exc();raise
    finally:atomic_json(out/'checks.json',report)
def main():
    p=argparse.ArgumentParser();p.add_argument('--output');p.add_argument('--device',choices=['cpu','cuda'],default='cpu');p.add_argument('--worker');a=p.parse_args();configure(a.device)
    # Repeated gradient comparisons must not use nondeterministic cuDNN
    # convolution reductions. This applies only to validation and its worker;
    # the scientific runner retains its existing execution configuration.
    torch.backends.cudnn.deterministic=True
    if a.worker:return worker(a.worker,a.device)
    assert a.output;out=Path(a.output).resolve();out.mkdir(parents=True,exist_ok=False);validate(out,a.device)
if __name__=='__main__':main()
