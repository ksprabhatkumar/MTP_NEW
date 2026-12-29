import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch

from experiments.o3_source_smoke import physical_fedavg_full as full


class FullPhysicalTests(unittest.TestCase):
    def test_half_strength_archived_controls(self):
        refs = full.references('fedavg')
        controls = full.half_controls(refs)
        self.assertEqual(set(controls), set(refs))
        self.assertEqual(len(controls), 9)

    def test_real_source_manifests_and_client_order(self):
        refs = full.references()
        for f in full.common.FOLDS:
            fold = full.load_fold(f,'mag_dot')
            for seed in full.SEEDS:
                ref = refs[f, seed]
                manifest = full.read(ref.parents[1]/'source_manifest.json')
                full.check_manifest(fold, manifest, ref)
                wrong = dict(manifest, training_clients=manifest['training_clients'][::-1])
                with self.assertRaisesRegex(ValueError,'training_clients'):
                    full.check_manifest(fold, wrong, ref)
            del fold

    def test_archive_preflight(self):
        self.assertEqual(len(full.references()),9)
        self.assertEqual(len(full.references('fedbn')),9)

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
            for method in ('fedavg','fedbn'):
                d=Path(tmp)/method
                result=full.run_federated(fold,full.common.initial_state(13),method,d,cfg,device='cpu',
                    aggregation_observer=full._first_round_observer(d,fold,method), round_limit=2,
                    evaluate_known_self=False, model_factory=full.physical_model)
                full.check_orders(result['history'],result['history'])
                self.assertTrue(full.read(d/'round1_aggregation_check.json')['passed'])
                saved=torch.load(d/'best.pt',map_location='cpu',weights_only=False)
                model=full.physical_model(full.checkpoint_state(saved,method),'cpu')
                latest=torch.load(d/'latest.pt',map_location='cpu',weights_only=False)
                full.checkpoint_state(latest,method)
                _, replay=full.common.evaluate_part(model,fold['validation_ideal'],'cpu')
                with np.load(d/'predictions/source_validation_ideal.npz') as p:
                    np.testing.assert_array_equal(p['logits'],replay)
