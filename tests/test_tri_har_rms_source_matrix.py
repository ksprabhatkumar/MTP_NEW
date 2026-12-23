import unittest

import numpy as np
import torch

from experiments.t13_comparators import tri_har_rms as runner


class TriHarRmsSourceMatrixTests(unittest.TestCase):
    def test_frozen_matrix_has_exactly_eighteen_jobs_and_routes(self):
        matrix, jobs = runner.matrix_jobs('full')
        self.assertEqual(len(jobs), 18)
        self.assertEqual(matrix['representation'], 'raw_vector_rms')
        self.assertEqual({(x['fold'], x['seed'], x['model']) for x in jobs},
            {(f, s, m) for f in (2, 5, 15) for s in (13, 29, 47)
             for m in ('ssm_none_clean', 'trihar_locwise')})
        self.assertEqual({x['validation_subject'] for x in jobs if x['fold'] == 2}, {3})
        self.assertEqual({x['validation_subject'] for x in jobs if x['fold'] == 5}, {8})
        self.assertEqual({x['validation_subject'] for x in jobs if x['fold'] == 15}, {16})

    def test_rms_uses_available_training_instants_and_one_scale_per_triad(self):
        raw = torch.zeros((2, 50, 9, 6), dtype=torch.float32)
        # location 0 has two windows, location 1 has one; RMS must ignore
        # unavailable large values and divide by three axes per instant.
        raw[:, :, 0, :3] = 2.0
        raw[:, :, 0, 3:] = 4.0
        raw[:, :, 1, :3] = 1000.0
        raw[0, :, 1, :3] = 3.0
        raw[0, :, 1, 3:] = 5.0
        raw[:, :, 2:, :3] = 1.0
        raw[:, :, 2:, 3:] = 2.0
        available = torch.ones((2, 9), dtype=torch.bool)
        available[1, 1] = False
        scales, counts = runner.fit_rms(raw, available)
        self.assertEqual(int(counts[0]), 100)
        self.assertEqual(int(counts[1]), 50)
        self.assertTrue(torch.equal(scales[0, :3], torch.full((3,), 2., dtype=torch.float64)))
        self.assertTrue(torch.equal(scales[0, 3:], torch.full((3,), 4., dtype=torch.float64)))
        self.assertTrue(torch.equal(scales[1, :3], torch.full((3,), 3., dtype=torch.float64)))
        self.assertTrue(torch.equal(scales[1, 3:], torch.full((3,), 5., dtype=torch.float64)))

    def test_rotation_preserves_vector_norm_and_rms_scaling_commutes(self):
        q = runner.random_rotations(runner.ROTATION_SEED, 'cpu')
        eye = torch.eye(3, dtype=torch.float64).expand(9, 3, 3)
        torch.testing.assert_close(q @ q.transpose(-1, -2), eye, rtol=0, atol=1e-12)
        torch.testing.assert_close(torch.linalg.det(q), torch.ones(9, dtype=torch.float64), rtol=0, atol=1e-12)
        x = torch.randn((2, 7, 9, 6), dtype=torch.float64)
        scales = (torch.rand((9, 2), dtype=torch.float64) + .1).repeat_interleave(3, dim=-1)
        left = runner.rotate_locations(x / scales[None, None], q)
        right = runner.rotate_locations(x, q) / scales[None, None]
        torch.testing.assert_close(left, right, rtol=0, atol=runner.SCALE_COMMUTE_ATOL)
        for start in (0, 3):
            before = x[..., start:start+3].norm(dim=-1)
            after = runner.rotate_locations(x, q)[..., start:start+3].norm(dim=-1)
            torch.testing.assert_close(before, after, rtol=0, atol=1e-12)


if __name__ == '__main__':
    unittest.main()
