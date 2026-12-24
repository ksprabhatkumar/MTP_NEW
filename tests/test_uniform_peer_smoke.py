import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from experiments.o3_source_smoke import uniform_peer_smoke as smoke
from experiments.o3_source_smoke.fedhealth2_personalized import personalize_snapshot


class UniformSmokeTests(unittest.TestCase):
    def test_peer_mean_rounding_boundary_and_one_ulp_corruption(self):
        gen = torch.Generator().manual_seed(13)
        states = [dict(w=2 + .01 * torch.randn(4608, generator=gen)) for _ in range(15)]
        out = personalize_snapshot(states, smoke.uniform_weights(15), ['w'])
        ctx = dict(subjects=list(range(15)), client_states=out, trainable_keys=['w'])
        peers = torch.stack([s['w'].double() for s in states[1:]])
        rounded_mean = (.5 * states[0]['w'].double() + .5 * peers.mean(0)).float()
        mismatches = ~torch.isclose(out[0]['w'], rounded_mean, rtol=1e-7, atol=1e-12)
        self.assertTrue(mismatches.any())
        smoke.audit_round_four(ctx, states)
        # Substituting the adjacent FP32 result must fail the stored-value audit.
        out[0]['w'][mismatches] = rounded_mean[mismatches]
        with self.assertRaises(AssertionError):
            smoke.audit_round_four(ctx, states)

    def test_uniform_mixing_and_all_receiver_audit(self):
        weights = smoke.uniform_weights(15)
        np.testing.assert_array_equal(np.diag(weights), np.full(15, .5))
        np.testing.assert_array_equal(weights[~np.eye(15, dtype=bool)], np.full(210, .5/14))
        np.testing.assert_allclose(weights.sum(1), 1, atol=1e-15, rtol=0)
        states = [dict(w=torch.tensor([float(i)]), bn=torch.tensor(i)) for i in range(15)]
        out = personalize_snapshot(states, weights, ['w'])
        ctx = dict(subjects=list(range(15)), client_states=out, trainable_keys=['w'])
        smoke.audit_round_four(ctx, states)
        out[-1]['w'] += 1
        with self.assertRaises(AssertionError):
            smoke.audit_round_four(ctx, states)
        out[-1]['w'] -= 1
        out[-1]['bn'] += 1
        with self.assertRaises(ValueError):
            smoke.audit_round_four(ctx, states)
        self.assertEqual(states[-1]['bn'].item(), 14)

    def test_rejects_full_or_alternate_scope_before_setup(self):
        with patch.object(smoke, 'queue_lock') as lock, contextlib.redirect_stderr(io.StringIO()):
            for args in (['--full'], ['--rounds', '31'], ['--fold', '5'], ['--seed', '29']):
                with self.assertRaises(SystemExit):
                    smoke.main(args)
            lock.assert_not_called()

    def test_smoke_returns_after_receipt_and_refuses_reuse(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'fresh'
            with patch.object(smoke, 'OUTPUT', output), patch.object(smoke, 'queue_lock'), \
                    patch.object(smoke.common, 'configure'), \
                    patch.object(smoke, '_smoke', return_value={'passed': True}) as bounded, \
                    patch('experiments.o3_source_smoke.fedhealth2_personalized.run') as queue, \
                    patch('experiments.o3_source_smoke.fedhealth2_personalized._run_job') as job:
                smoke.main([])
                self.assertTrue(json.loads((output/'smoke_audit.json').read_text())['passed'])
                with self.assertRaises(FileExistsError):
                    smoke.main([])
                bounded.assert_called_once_with(output)
                queue.assert_not_called()
                job.assert_not_called()
