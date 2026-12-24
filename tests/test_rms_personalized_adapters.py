import unittest
import json
import tempfile
from pathlib import Path

import numpy as np
import torch

from experiments.t13_comparators.ssm_rms_only import fit_scales, _save_predictions
from experiments.o3_source_smoke.common import evaluate_part
from experiments.o3_source_smoke.fedhealth2_personalized import (
    _baseline_path, _check_reference_record, derive_personal_weights, personalize_snapshot,
)


class RmsStageAdapterTests(unittest.TestCase):
    def test_first_and_subsequent_best_predictions(self):
        part = dict(subjects=[16], recordings=['ideal'], window_starts=[0], scenarios=['ideal'])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'predictions' / 'source_validation_ideal.npz'
            for logits in (np.array([[1., 0.]]), np.array([[0., 2.]])):
                _save_predictions(path, part, logits, np.array([1]))
                with np.load(path, allow_pickle=False) as saved:
                    for key, expected in dict(part, labels=[1], logits=logits,
                                              predictions=logits.argmax(-1)).items():
                        np.testing.assert_array_equal(saved[key], expected)

    def test_rms_is_uncentered_and_masked_per_location_and_modality(self):
        raw = torch.zeros((2, 2, 9, 6), dtype=torch.float32)
        raw[..., 0:3] = 3
        raw[..., 3:6] = 4
        availability = torch.ones((2, 9), dtype=torch.bool)
        availability[1, 0] = False
        scales, counts = fit_scales(raw, availability)
        self.assertTrue(torch.equal(scales[:, 0:3], torch.full((9, 3), 3., dtype=torch.float64)))
        self.assertTrue(torch.equal(scales[:, 3:6], torch.full((9, 3), 4., dtype=torch.float64)))
        self.assertEqual(int(counts[0, 0]), 2)
        self.assertEqual(int(counts[1, 0]), 4)


class PersonalizedStageAdapterTests(unittest.TestCase):
    def test_smoke_replay_writes_first_client_in_fresh_directory(self):
        class ReplayModel(torch.nn.Module):
            def forward(self, inputs, availability):
                return inputs, None

        logits = torch.eye(33)[:2]
        part = dict(x=logits, a=torch.ones(2, 9), y=torch.tensor([0, 1]),
                    subjects=[1, 1], recordings=['self', 'self'],
                    scenarios=['self', 'self'], window_starts=[0, 32])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'smoke' / 'fold_02_seed_13' / 'predictions' / 'client_01.npz'
            self.assertFalse(path.parent.exists())
            _, replay = evaluate_part(ReplayModel(), part, 'cpu', str(path))
            with np.load(path, allow_pickle=False) as saved:
                np.testing.assert_array_equal(saved['logits'], replay)
                np.testing.assert_array_equal(replay, logits.numpy())
                for key in ('subjects', 'recordings', 'scenarios', 'window_starts'):
                    np.testing.assert_array_equal(saved[key], part[key])
                for key in ('labels', 'predictions'):
                    np.testing.assert_array_equal(saved[key], part['y'].numpy())

    def test_archived_fedbn_round_records(self):
        for fold in (2, 5, 15):
            for seed in (13, 29, 47):
                with self.subTest(fold=fold, seed=seed):
                    path = _baseline_path(fold, seed)
                    metrics = json.loads((path / 'metrics.json').read_text())
                    audit = json.loads((path.parents[1] / 'pilot_audit.json').read_text())
                    _check_reference_record(metrics, audit, fold, seed, path)

    def test_invalid_fedbn_records_stop(self):
        path = _baseline_path(2, 13)
        metrics = json.loads((path / 'metrics.json').read_text())
        audit = json.loads((path.parents[1] / 'pilot_audit.json').read_text())
        for changes in (dict(rounds=30), dict(rounds_executed=30), dict(target_evaluations=1),
                        dict(method='fedavg'), dict(history=metrics['history'][:-1]),
                        dict(history=[metrics['history'][1]] + metrics['history'][1:])):
            with self.subTest(fields=list(changes)), self.assertRaises(RuntimeError):
                _check_reference_record(dict(metrics, **changes), audit, 2, 13, path)
        for changes in (dict(passed=False), dict(methods={}), dict(heldout_test_files_opened=True)):
            with self.subTest(fields=list(changes)), self.assertRaises(RuntimeError):
                _check_reference_record(metrics, dict(audit, **changes), 2, 13, path)

    def test_personal_weights_have_fixed_self_and_tie_semantics(self):
        subjects = [2, 5, 7]
        local = {'encoder.bn.running_mean', 'encoder.bn.running_var', 'encoder.bn.weight'}
        states = {
            2: {'encoder.bn.running_mean': torch.tensor([0., 0.]),
                'encoder.bn.running_var': torch.tensor([1., 1.])},
            5: {'encoder.bn.running_mean': torch.tensor([0., 0.]),
                'encoder.bn.running_var': torch.tensor([1., 1.])},
            7: {'encoder.bn.running_mean': torch.tensor([2., 0.]),
                'encoder.bn.running_var': torch.tensor([1., 1.])},
        }
        distances, weights = derive_personal_weights(states, subjects, local, .5)
        self.assertEqual(distances[0, 1], 0.)
        self.assertEqual(weights[0, 0], .5)
        self.assertAlmostEqual(weights[0, 1], .5)
        self.assertTrue(np.allclose(weights.sum(1), 1., atol=1e-12, rtol=0))

    def test_personalization_uses_one_snapshot_and_preserves_bn_and_buffers(self):
        states = [
            {'weight': torch.tensor([1., 2.]), 'bn.running_mean': torch.tensor([10.]),
             'fixed': torch.tensor([7], dtype=torch.int64)},
            {'weight': torch.tensor([3., 4.]), 'bn.running_mean': torch.tensor([20.]),
             'fixed': torch.tensor([7], dtype=torch.int64)},
        ]
        weights = np.array([[.5, .5], [.25, .75]], dtype=np.float64)
        output = personalize_snapshot(states, weights, ['weight'])
        self.assertTrue(torch.equal(output[0]['weight'], torch.tensor([2., 3.])))
        self.assertTrue(torch.equal(output[1]['weight'], torch.tensor([2.5, 3.5])))
        self.assertTrue(torch.equal(output[0]['bn.running_mean'], states[0]['bn.running_mean']))
        self.assertTrue(torch.equal(output[1]['bn.running_mean'], states[1]['bn.running_mean']))
        self.assertTrue(torch.equal(output[0]['fixed'], states[0]['fixed']))
        self.assertTrue(torch.equal(output[1]['fixed'], states[1]['fixed']))
        self.assertTrue(torch.equal(states[0]['weight'], torch.tensor([1., 2.])))
        self.assertTrue(torch.equal(states[1]['weight'], torch.tensor([3., 4.])))


if __name__ == '__main__':
    unittest.main()
