from functools import partial
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from experiments.o3_source_smoke import residual_fedavg_smoke as smoke


class ResidualSmokeTests(unittest.TestCase):
    def test_paired_training_and_recovery(self):
        def part(n, subject):
            return dict(x=torch.randn(n,5,9,5),a=torch.ones(n,9,dtype=torch.bool),y=torch.arange(n),
                        subjects=np.full(n,subject),recordings=np.full(n,'ideal'),
                        window_starts=np.arange(n),scenarios=np.full(n,'ideal'))
        fold=dict(client_subjects=[1,4],clients={s:{'train':part(4,s)} for s in [1,4]},
                  validation_ideal=part(3,3))
        with tempfile.TemporaryDirectory() as tmp:
            for arm in smoke.ARMS:
                out=Path(tmp)/arm
                out.mkdir()
                receipt=smoke.run(fold,out,'cpu',model_factory=partial(smoke.make,arm=arm),edge_probe=smoke.probe)
                self.assertTrue(receipt['prediction_replay_exact'])
                latest=torch.load(out/'latest.pt',map_location='cpu',weights_only=False)
                self.assertGreater(latest['server']['repair_output.weight'].norm().item(),0)
