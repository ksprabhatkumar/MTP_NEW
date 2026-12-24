import unittest

import numpy as np
import torch

from experiments.o3_source_smoke.permuted_peer_smoke import reassign, audit_receivers
from experiments.o3_source_smoke.fedhealth2_personalized import personalize_snapshot


class PermutedPeerTests(unittest.TestCase):
    def test_preserves_row_distribution_and_reassigns_every_peer(self):
        n = 15
        subjects = list(range(1, n+1))
        weights = np.zeros((n, n))
        for i in range(n):
            v = np.arange(1., n)
            weights[i, np.arange(n) != i] = .5 * v / v.sum()
        np.fill_diagonal(weights, .5)
        result, mapping = reassign(weights, subjects)
        again, _ = reassign(weights, subjects)
        np.testing.assert_array_equal(result, again)
        np.testing.assert_array_equal(np.sort(result, axis=1), np.sort(weights, axis=1))
        np.testing.assert_array_equal(result.diagonal(), weights.diagonal())
        for i, receiver in enumerate(subjects):
            peers = set(subjects) - {receiver}
            self.assertEqual(set(mapping[receiver]), peers)
            self.assertEqual(set(mapping[receiver].values()), peers)
            for sender, source in mapping[receiver].items():
                self.assertNotEqual(sender, source)
                self.assertEqual(result[i, sender-1], weights[i, source-1])

    def test_receiver_audit_detects_bad_update(self):
        states = [dict(w=torch.tensor([float(i)]), bn=torch.tensor(i)) for i in range(3)]
        weights, _ = reassign(np.array([[.5,.2,.3],[.1,.5,.4],[.2,.3,.5]]), [0,1,2])
        mixed = personalize_snapshot(states, weights, ['w'])
        ctx = dict(client_states=mixed, weights=weights, subjects=[0,1,2], trainable_keys=['w'])
        audit_receivers(ctx, states)
        mixed[2]['w'] += 1
        with self.assertRaises(AssertionError):
            audit_receivers(ctx, states)
