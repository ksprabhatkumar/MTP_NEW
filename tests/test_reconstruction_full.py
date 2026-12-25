import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from experiments.o3_source_smoke.reconstruction_full import validation_views, run_arm, preflight


class ReconstructionFullTests(unittest.TestCase):
    def test_saved_smoke_and_inventory(self):
        preflight()

    def test_two_epoch_pair_reloads_selected_predictions(self):
        x = torch.randn(6, 5, 9, 5)
        a = torch.ones(6, 9, dtype=torch.bool)
        a[0,1:] = False
        y = torch.arange(6)
        v = dict(x=x, a=a, y=y, subjects=np.full(6,3), recordings=np.full(6,'ideal'),
                 scenarios=np.full(6,'ideal'), window_starts=np.arange(6))
        views = validation_views(v, 2)
        self.assertEqual(len(views['masked']['y']), 5)
        self.assertTrue(torch.all(views['masked']['a'].sum(1)==8))
        with tempfile.TemporaryDirectory() as tmp:
            control = run_arm(Path(tmp)/'control', (x,a,y), views, 29, 0., device='cpu', epochs=2)
            result = run_arm(Path(tmp)/'aux', (x,a,y), views, 29, .01, control, device='cpu', epochs=2)
            self.assertTrue(result['passed'])
            for view in views:
                with np.load(Path(tmp)/'aux'/f'{view}.npz') as saved:
                    np.testing.assert_array_equal(saved['labels'], views[view]['y'].numpy())
