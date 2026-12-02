"""Reuse original folds verbatim; no target data used in smoke or selection."""
import os,time
import numpy as np
import torch
from torch.nn import functional as F
from workstation_experiments import metric_values
def build_fold(corpus,subject,representation):
    if representation=='mag_dot':
        from experiments.t11_core_confirmation.data import build_fold as original
    elif representation=='raw':
        os.environ['MTP_T12_REPRESENTATION']='raw'
        from experiments.t12_representation.data import build_fold as original
    else:raise ValueError(representation)
    return original(corpus,subject)
@torch.inference_mode()
def evaluate(model,part,path=None,metadata=None):
    model.eval();device=next(model.parameters()).device;outputs=[];started=time.perf_counter()
    for start in range(0,len(part['y']),64):
        out,_=model(part['x'][start:start+64].to(device),part['a'][start:start+64].to(device))
        assert out.dtype==torch.float32 and torch.isfinite(out).all()
        outputs.append(out.cpu())
    logits=torch.cat(outputs);labels=part['y'].cpu();pred=logits.argmax(-1)
    metrics=metric_values(labels.numpy(),pred.numpy());metrics['loss']=float(F.cross_entropy(logits,labels))
    metrics['evaluation_seconds']=time.perf_counter()-started
    if path is not None:np.savez_compressed(path,logits=logits.numpy(),labels=labels.numpy(),predictions=pred.numpy(),**metadata)
    return metrics
