import unittest

import torch

from o2_features import features
from experiments.o3_source_smoke.common import initial_state, make_model, state_digest
from experiments.o3_source_smoke.magnitude_raw_local_matrix import (
    _matrix_jobs, _reuse_inventory, _reuse_as_cells,
)


class MagnitudeRawLocalMatrixTests(unittest.TestCase):
    def test_matrix_is_36_magnitude_plus_9_raw_local(self):
        matrix, jobs = _matrix_jobs()
        self.assertEqual(len(jobs), 45)
        self.assertEqual(sum(x['representation']=='magnitude' for x in jobs), 36)
        self.assertEqual(sum(x['representation']=='raw' and x['method']=='local_only' for x in jobs), 9)
        self.assertEqual(len({(x['representation'],x['method'],x['fold'],x['seed']) for x in jobs}),45)
        self.assertGreater(matrix['estimated_hours'],0)

    def test_magnitude_features_are_exactly_first_two_magdot_channels(self):
        raw=torch.randn(4,50,9,6)
        self.assertTrue(torch.equal(features(raw,'magnitude'),features(raw,'mag_dot')[...,:2]))

    def test_reused_cell_tuple_order_keeps_fold_and_seed_routing(self):
        rows=[{'job_id':'raw__local_only__fold_02__seed_13','representation':'raw',
            'fold':2,'seed':13,'method':'local_only','source_path':'x',
            'audit_path':'x/audit.json','selection_set_scores':{},'fixed_final_scores':{}}]
        cell=_reuse_as_cells(rows)[0]
        self.assertEqual((cell['representation'],cell['fold'],cell['seed'],cell['method']),
                         ('raw',2,13,'local_only'))
        self.assertEqual(cell['validation_subject'],3)

    def test_representation_input_widths_and_shared_initial_weights(self):
        for seed in (13,29,47):
            magdot=initial_state(seed,'mag_dot')
            for rep,width in (('magnitude',2),('raw',6)):
                adapted=initial_state(seed,rep)
                for key,value in adapted.items():
                    if key in magdot and magdot[key].shape==value.shape:
                        self.assertTrue(torch.equal(value,magdot[key]),key)
                model=make_model(adapted,'cpu',rep)
                self.assertEqual([model.encoder.gin_agg.nn[0].in_features,
                    model.encoder.gin_att.nn[0].in_features,model.sender_encoder[0].in_features],
                    [width]*3)
                del model
            self.assertNotEqual(state_digest(magdot),state_digest(initial_state(seed,'magnitude')))

    def test_all_63_existing_cells_and_checkpoints_are_audited(self):
        rows,receipt=_reuse_inventory()
        self.assertTrue(receipt['passed'])
        self.assertEqual(len(rows),63)
        self.assertGreater(receipt['reused_client_checkpoint_pairs'],0)


if __name__=='__main__':
    unittest.main()
