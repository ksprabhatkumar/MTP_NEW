"""Data-leakage and queue contracts; no scientific training."""
import ast,json,unittest
from types import SimpleNamespace
import numpy as np
import torch
from .protocol import jobs,config
from .author import VENDOR
from .model import Comparator
from .data import build_fold

class Contract(unittest.TestCase):
    def test_deterministic_rnn_backward(self):
        from .check import deterministic_backward_mode
        device='cuda' if torch.cuda.is_available() else 'cpu'
        model=Comparator('deepconvlstm','raw').to(device)
        x=torch.randn(2,50,9,6,device=device,requires_grad=True)
        a=torch.ones(2,9,dtype=torch.bool,device=device)
        model.eval()
        with torch.no_grad():expected=model(x,a)[0]
        deterministic_backward_mode(model)
        self.assertFalse(model.training)
        for layer in model.modules():
            if isinstance(layer,torch.nn.Dropout):self.assertFalse(layer.training)
            if isinstance(layer,torch.nn.RNNBase):self.assertTrue(layer.training)
        actual=model(x,a)[0]
        torch.testing.assert_close(actual,expected,atol=1e-6,rtol=0)
        actual.sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        # Ordinary training still restores its normal dropout behavior.
        model.train()
        self.assertTrue(all(m.training for m in model.modules()))
    def test_matrix(self):
        self.assertEqual(len(jobs('smoke')),18);self.assertEqual(len(jobs('full')),54)
        self.assertEqual(len({j['id'] for j in jobs('full')}),54)
        for j in jobs('smoke'):self.assertEqual(j['seed'],13);self.assertNotEqual(j['subject'],j['validation_subject'])
    def test_author_edges(self):
        tree=ast.parse((VENDOR/'DynamicWHAR/utils.py').read_text())
        funcs=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('edge_init','encode_onehot')]
        env=dict(np=np,torch=torch,Variable=torch.autograd.Variable)
        exec(compile(ast.Module(body=funcs,type_ignores=[]),'author_edges','exec'),env)
        rec,send=env['edge_init'](9,False);m=Comparator('dynamicwhar','raw')
        torch.testing.assert_close(rec,m.receivers,rtol=0,atol=0);torch.testing.assert_close(send,m.senders,rtol=0,atol=0)
    def test_heldout_cannot_change_normalization(self):
        torch.manual_seed(7);torch.set_num_threads(1)
        pairs=[(s,c,label) for s in (1,2,3,5,8,15,16) for c in ('ideal','self','induced') for label in range(33)]
        n=len(pairs);subjects=np.array([x[0] for x in pairs]);scenarios=np.array([x[1] for x in pairs])
        c=SimpleNamespace(x=torch.randn(n,50,9,6),y=torch.tensor([x[2] for x in pairs]),availability=torch.ones(n,9,dtype=torch.bool),valid=np.ones(n,dtype=bool),subjects=subjects,scenarios=scenarios,sources=np.array([f'{s}_{sc}' for s,sc,_ in pairs]),starts=torch.arange(n),eligible_validation=[3,8,16],valid_manifest={'excluded':[]})
        for rep in ('raw','mag_dot'):
            for subject in (2,5,15):
                before=build_fold(c,subject,rep);saved=c.x.clone()
                excluded=torch.tensor(np.isin(subjects,[subject,{2:3,5:8,15:16}[subject]]))
                c.x[excluded]+=1000;after=build_fold(c,subject,rep)
                torch.testing.assert_close(before['mean'],after['mean'],atol=0,rtol=0)
                torch.testing.assert_close(before['std'],after['std'],atol=0,rtol=0)
                self.assertTrue(np.all(scenarios[before['indices']['train']]=='ideal'))
                self.assertFalse(excluded[before['indices']['train']].any());c.x=saved
if __name__=='__main__':unittest.main()
