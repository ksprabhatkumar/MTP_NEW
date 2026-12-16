import unittest

import torch
from torch import nn

from summer_o3_federation import apply_local_state, local_normalization_keys


class FedBNCompositionTests(unittest.TestCase):
    def setUp(self):
        self.model = nn.Sequential(nn.Linear(3, 3), nn.BatchNorm1d(3))
        self.server = self.model.state_dict()
        self.keys = local_normalization_keys(self.model)
        self.bn = {k: self.server[k] + 1 for k in self.keys}

    def test_compact_and_full_state_restore_the_same_model(self):
        full = {k: v + 1 for k, v in self.server.items()}
        for local in (self.bn, full):
            merged = apply_local_state(self.server, local, self.keys)
            self.assertEqual(list(merged), list(self.server))
            for key, tensor in merged.items():
                expected = self.bn[key] if key in self.keys else self.server[key]
                self.assertTrue(torch.equal(tensor, expected))
                self.assertNotEqual(tensor.data_ptr(), expected.data_ptr())
            nn.Sequential(nn.Linear(3, 3), nn.BatchNorm1d(3)).load_state_dict(merged, strict=True)

    def test_invalid_key_sets_are_rejected(self):
        for local in ({}, {**self.bn, '0.bias': self.server['0.bias']},
                      {**self.bn, 'unknown': torch.zeros(1)}):
            with self.assertRaises(ValueError):
                apply_local_state(self.server, local, self.keys)
        with self.assertRaises(ValueError):
            apply_local_state(self.server, self.server, self.keys | {'unknown'})

    def test_invalid_shape_and_dtype_are_rejected(self):
        for value in (torch.zeros(1), torch.zeros(3, dtype=torch.float64)):
            with self.assertRaises(ValueError):
                apply_local_state(self.server, {**self.bn, '1.bias': value}, self.keys)
