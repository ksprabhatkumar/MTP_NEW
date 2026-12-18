import unittest

import numpy as np
import torch

from experiments.o3_source_smoke.controls_raw_matrix import (
    FOLDS, METHODS, SEEDS, _completed_reuse_inventory, _manifest_jobs,
    _source_identity, _verify_raw_route,
)
from experiments.o3_source_smoke.common import initial_state
from experiments.o3_source_smoke.data import load_fold


class ControlsRawMatrixContractTests(unittest.TestCase):
    def test_matrix_is_44_unique_and_stage_counts_match(self):
        _, jobs = _manifest_jobs()
        self.assertEqual(len(jobs), 44)
        self.assertEqual(sum(j['representation'] == 'mag_dot' for j in jobs), 17)
        self.assertEqual(sum(j['representation'] == 'raw' for j in jobs), 27)
        self.assertEqual(len({(j['representation'],j['fold'],j['seed'],j['method']) for j in jobs}), 44)
        self.assertEqual(len(_completed_reuse_inventory()), 19)

    def test_raw_initial_state_keeps_shared_ssm_weights_and_six_axis_width(self):
        for seed in SEEDS:
            result = _verify_raw_route(seed)
            self.assertTrue(result['passed'])
            self.assertEqual(set(result['input_widths'].values()), {6})

    def test_raw_and_magdot_have_identical_source_window_ids(self):
        for fold in FOLDS:
            mag = load_fold(fold, 'mag_dot')
            raw = load_fold(fold, 'raw')
            self.assertEqual(_source_identity(mag), _source_identity(raw))
            for subject in mag['client_subjects']:
                a, b = mag['clients'][subject]['train'], raw['clients'][subject]['train']
                np.testing.assert_array_equal(a['recordings'], b['recordings'])
                np.testing.assert_array_equal(a['window_starts'], b['window_starts'])
                torch.testing.assert_close(a['y'], b['y'], rtol=0, atol=0)
            np.testing.assert_array_equal(mag['validation_ideal']['recordings'], raw['validation_ideal']['recordings'])
            np.testing.assert_array_equal(mag['validation_ideal']['window_starts'], raw['validation_ideal']['window_starts'])


if __name__ == '__main__':
    unittest.main()
