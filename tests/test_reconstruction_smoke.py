import tempfile
import unittest
from pathlib import Path

import torch
from experiments.o3_source_smoke.reconstruction_smoke import ReconstructionProbe, hide_one, run_arm


class MaskedSmokeTests(unittest.TestCase):
    def test_hidden_values_cannot_enter_the_model(self):
        model = ReconstructionProbe('cpu').eval()
        x = torch.randn(3, 5, 9, 5)
        a = torch.ones(3, 9, dtype=torch.bool)
        a[:, 0] = False
        v = hide_one(a, torch.Generator().manual_seed(13))
        self.assertTrue(torch.all((a & ~v).sum(1) == 1))
        with torch.no_grad():
            first = model(x, v)
            second = model(x.masked_fill(~v[:,None,:,None], 999.), v)
        for left, right in zip(first, second):
            self.assertTrue(torch.equal(left, right))

    def test_paired_cpu_update_and_recovery(self):
        x = torch.randn(4, 5, 9, 5)
        a = torch.ones(4, 9, dtype=torch.bool)
        y = torch.arange(4)
        fold = dict(validation_ideal=dict(x=x, a=a, y=y))
        with tempfile.TemporaryDirectory() as tmp:
            runs = [run_arm(fold, (x,a,y), w, Path(tmp)/str(w), 'cpu') for w in (0., .01)]
        self.assertEqual(runs[0][0]['ce'], runs[1][0]['ce'])
        self.assertEqual([r['hidden_ids'] for r in runs[0]], [r['hidden_ids'] for r in runs[1]])
