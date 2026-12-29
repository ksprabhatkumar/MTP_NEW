import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from experiments.o3_source_smoke import common
from experiments.o3_source_smoke.physical_fedavg_smoke import physical_model, run, verify_edges
from experiments.o3_source_smoke.half_physical_smoke import half_model, verify_scale


class PhysicalFedAvgSmokeTests(unittest.TestCase):
    def test_half_strength_before_encoder_and_masked_sender(self):
        x = torch.randn(3,5,9,5)
        a = torch.ones(3,9,dtype=torch.bool)
        a[0,3] = False
        verify_scale(x,a,'cpu')
        model = half_model(common.initial_state(13),'cpu')
        self.assertEqual(verify_edges(model,x)['masked_delta'],0.)

    def test_neighbor_path_and_common_initialization(self):
        initial = common.initial_state(13)
        model = physical_model(initial, 'cpu')
        self.assertEqual(common.state_digest(initial),common.state_digest(model.state_dict()))
        out = verify_edges(model, torch.randn(3,5,9,5))
        self.assertGreater(out['active_delta'],0.)
        self.assertEqual(out['masked_delta'],0.)

    def test_two_client_checkpoint_and_prediction_replay(self):
        def part(n,s):
            return dict(x=torch.randn(n,5,9,5), a=torch.ones(n,9,dtype=torch.bool), y=torch.arange(n),
                        subjects=np.full(n,s), recordings=np.full(n,'ideal'), scenarios=np.full(n,'ideal'),
                        window_starts=np.arange(n))
        fold = dict(client_subjects=[1,4],clients={s:{'train':part(n,s)} for s,n in [(1,3),(4,5)]},
                    validation_ideal=part(3,3))
        with tempfile.TemporaryDirectory() as folder:
            for local_bn,factory in ((False,physical_model),(True,physical_model),(False,half_model)):
                with self.subTest(local_bn=local_bn,factory=factory.__name__):
                    out = Path(folder)/(str(local_bn)+factory.__name__)
                    out.mkdir()
                    result = run(fold,out,'cpu',local_bn=local_bn,model_factory=factory)
                    self.assertTrue(result['prediction_replay_exact'])
                    self.assertEqual(result['counts'],{1:3,4:5})
                    self.assertEqual(bool(result['local_bn_keys']),local_bn)
                    if local_bn:
                        saved = torch.load(out/'latest.pt', map_location='cpu', weights_only=False)
                        key = next(k for k in result['local_bn_keys'] if k.endswith('running_mean'))
                        self.assertFalse(torch.equal(saved['bn']['1'][key],saved['bn']['4'][key]))
