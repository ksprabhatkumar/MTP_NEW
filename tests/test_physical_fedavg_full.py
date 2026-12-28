import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch

from experiments.o3_source_smoke import physical_fedavg_full as full


class FullPhysicalTests(unittest.TestCase):
    def test_archive_preflight(self):
        self.assertEqual(len(full.references()),9)

    def test_production_trainer_with_physical_factory(self):
        subjects = [s for s in range(1,18) if s not in (2,3)]
        def part(n,s):
            return dict(x=torch.randn(n,5,9,5), a=torch.ones(n,9,dtype=torch.bool), y=torch.arange(n),
                        subjects=np.full(n,s),recordings=np.full(n,'ideal'),scenarios=np.full(n,'ideal'),
                        window_starts=np.arange(n))
        fold=dict(test_subject=2,validation_subject=3,client_subjects=subjects,
                  clients={s:{'train':part(3,s)} for s in subjects},validation_ideal=part(4,3),
                  counts={'client_windows':{str(s):3 for s in subjects}},mean=torch.zeros(5),std=torch.ones(5))
        cfg=full.build_config(2,13)
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)/'job'
            result=full.run_federated(fold,full.common.initial_state(13),'fedavg',d,cfg,device='cpu',
                aggregation_observer=full._first_round_observer(d,fold,'fedavg'), round_limit=2,
                evaluate_known_self=False, model_factory=full.physical_model)
            full.check_orders(result['history'],result['history'])
            self.assertTrue(full.read(d/'round1_aggregation_check.json')['passed'])
            saved=torch.load(d/'best.pt',map_location='cpu',weights_only=False)
            model=full.physical_model(saved['server'],'cpu')
            _, replay=full.common.evaluate_part(model,fold['validation_ideal'],'cpu')
            with np.load(d/'predictions/source_validation_ideal.npz') as p:
                np.testing.assert_array_equal(p['logits'],replay)
