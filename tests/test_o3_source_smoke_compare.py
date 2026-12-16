import unittest
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.o3_source_smoke.compare import exact_equal


class ExactRecoveryComparisonTests(unittest.TestCase):
    def test_tensor_one_element_mismatch_fails(self):
        expected = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
        actual = expected.clone()
        actual[1] += 1
        self.assertFalse(exact_equal(expected, actual))

    def test_numpy_one_element_mismatch_fails(self):
        expected = np.array([1, 2, 3], dtype=np.int64)
        actual = expected.copy()
        actual[1] += 1
        self.assertFalse(exact_equal(expected, actual))

    def test_equal_values_require_matching_shape_and_dtype(self):
        self.assertFalse(exact_equal(torch.tensor([1], dtype=torch.int64),
                                     torch.tensor([[1]], dtype=torch.int64)))
        self.assertFalse(exact_equal(torch.tensor([1], dtype=torch.int64),
                                     torch.tensor([1], dtype=torch.int32)))
        self.assertFalse(exact_equal(np.array([1], dtype=np.int64),
                                     np.array([[1]], dtype=np.int64)))
        self.assertFalse(exact_equal(np.array([1], dtype=np.int64),
                                     np.array([1], dtype=np.int32)))

    def test_nested_checkpoint_compares_exactly(self):
        left = {'rng': (torch.tensor([1, 2]), np.array([3, 4], dtype=np.uint32))}
        right = {'rng': (torch.tensor([1, 2]), np.array([3, 4], dtype=np.uint32))}
        self.assertTrue(exact_equal(left, right))
        right['rng'][1][0] = 9
        self.assertFalse(exact_equal(left, right))


if __name__ == '__main__':
    unittest.main()
