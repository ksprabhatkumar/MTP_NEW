"""Frozen common-budget scalar comparison; TRI-HAR is a separate pending track."""
import hashlib,json,platform,sys
from pathlib import Path
import torch
from .author import ROOT,VENDOR,verify_sources
from experiments.t11_core_confirmation.common import atomic_json,atomic_torch,queue_lock,data_hashes
from experiments.t10_temporal.model import optimizer_groups
from summer_o1_experiments import scheduler_for
MODELS=('deepconvlstm','dynamicwhar','decomposewhar')
REPRESENTATIONS=('raw','mag_dot')
VALIDATION={2:3,5:8,15:16}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def jobs(stage):
    return [dict(id=f'{rep}__{model}__subject_{subject}__seed_{seed}',model=model,representation=rep,subject=subject,validation_subject=validation,seed=seed)
            for rep in REPRESENTATIONS for subject,validation in VALIDATION.items() for model in MODELS for seed in ((13,) if stage=='smoke' else (13,29,47))]
def config(job,stage):
    return dict(**job,experiment='t13_common_protocol_r1',stage=stage,epochs=4 if stage=='smoke' else 31,batch_size=64,precision='fp32',loss='clean_CE',optimizer='Adam',lr=1e-4,betas=[.9,.999],eps=1e-8,weight_decay=5e-4,clip_norm=1.,scheduler=dict(name='OneCycleLR',steps_per_epoch=1,pct_start=.3,div_factor=1000.,final_div_factor=100.),selection='source ideal fixed33 macro-F1; strict improvement; earliest tie',order_seed=job['seed']+10000,dropout_seed=job['seed']+30000,normalization='train-only CPU channel mean/std correction1')
def optimizer(model,epochs):
    opt=torch.optim.Adam(optimizer_groups(model),lr=1e-4,betas=(.9,.999),eps=1e-8,fused=False,foreach=False)
    return opt,scheduler_for(opt,epochs)
def environment(device):
    import importlib.metadata
    return dict(python=sys.version,platform=platform.platform(),torch=torch.__version__,cuda=torch.version.cuda,device=str(device),gpu=torch.cuda.get_device_name() if str(device)=='cuda' else None,dependencies={n:importlib.metadata.version(n) for n in ('einops','e3nn','PyYAML')},threads=torch.get_num_threads())
def source_hashes():
    verify_sources()
    files=list((ROOT/'experiments/t13_comparators').rglob('*.py'))+[VENDOR/'manifest.json']
    for folder in ('experiments/t11_core_confirmation','experiments/t12_representation','experiments/t10_temporal'):
        files+=list((ROOT/folder).glob('*.py'))
    files+=list(ROOT.glob('*.py'))
    files+=list((ROOT/'models').rglob('*.py'))
    files+=[ROOT/'experiments/t13_comparators/requirements.txt']
    files+=list((ROOT/'experiments/t11_core_confirmation/reference').glob('*'))
    return {p.relative_to(ROOT).as_posix():sha(p) for p in files if p.is_file()}
def fingerprint(device):return dict(sources=source_hashes(),data=data_hashes(),environment=environment(device))
def configure(device):
    if device=='cuda':assert torch.cuda.is_available(),'CUDA required'
    assert torch.__version__.split('+')[0]=='2.5.1'
    torch.set_num_threads(4 if device=='cuda' else 1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
