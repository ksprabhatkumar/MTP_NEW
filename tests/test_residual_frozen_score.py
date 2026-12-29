from pathlib import Path
import hashlib
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from experiments.o3_source_smoke import residual_frozen_score as scorer
from experiments.o3_source_smoke import residual_eval_loader as loader


class TinyModel(torch.nn.Module):
    def forward(self, x, available):
        logits = torch.zeros((len(x), 33), dtype=torch.float32, device=x.device)
        logits[:, 2] = 1
        return logits, None


class FrozenScoreTests(unittest.TestCase):
    def test_structure_digest_includes_dtype_shape_and_bytes(self):
        for value in (np.array([0, 2], dtype=np.int64), np.array([True, False]),
                      np.ones((1, 2), dtype=np.float32)):
            expected = hashlib.sha256(str(value.dtype).encode() + str(value.shape).encode()
                                      + value.tobytes()).hexdigest()
            self.assertEqual(scorer.array_sha(torch.from_numpy(value)), expected)

    def test_source_validation_is_already_normalized(self):
        part = {'x': torch.tensor([1.0])}
        fold = {'validation_ideal': part, 'mean': torch.tensor([2.0]), 'std': torch.tensor([3.0])}
        with patch.object(scorer, 'load_fold', return_value=fold):
            self.assertIs(scorer._source_validation(None, 2, 'local_repair', 13, fold), part)

    def test_synthetic_scoring_emits_fixed33_metrics_and_ordered_predictions(self):
        part = {'x': torch.zeros((3, 2, 1, 1)), 'a': torch.ones((3, 1), dtype=torch.bool),
                'y': torch.tensor([2, 4, 2]), 'subjects': np.array([2, 2, 2]),
                'recordings': np.array(['a.log', 'a.log', 'a.log']),
                'scenarios': np.array(['ideal'] * 3), 'window_starts': np.array([0, 25, 50])}
        logits, pred, metrics = scorer._score_one(TinyModel(), part, 'cpu')
        self.assertEqual(pred.tolist(), [2, 2, 2])
        self.assertEqual(metrics['support'][2], 2)
        self.assertEqual(metrics['support'][4], 1)
        self.assertEqual(len(metrics['confusion']), 33)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'predictions' / 'one.npz'
            scorer._save_prediction(path, part, logits, pred)
            with np.load(path, allow_pickle=False) as saved:
                np.testing.assert_array_equal(saved['window_starts'], [0, 25, 50])
                np.testing.assert_array_equal(saved['predictions'], [2, 2, 2])
                self.assertEqual(scorer._independent_metrics(saved['labels'], saved['predictions']), metrics)

    def test_synthetic_pairing_and_equal_subject_aggregation(self):
        left = {'x': torch.ones((2, 1)), 'a': torch.ones((2, 1), dtype=torch.bool),
                'y': torch.tensor([1, 2]), 'subjects': np.array([2, 2]),
                'recordings': np.array(['r', 'r']), 'scenarios': np.array(['ideal', 'ideal']),
                'window_starts': np.array([0, 25])}
        right = {k: (v.clone() if torch.is_tensor(v) else v.copy()) for k, v in left.items()}
        loader.assert_paired_inputs(left, right)
        right['window_starts'][0] = 25
        with self.assertRaisesRegex(ValueError, 'window_starts'):
            loader.assert_paired_inputs(left, right)
        rows = [{'subject': subject, 'seed': seed, 'value': float(subject + seed)}
                for subject in (2, 5, 15) for seed in (13, 29, 47)]
        result = loader.aggregate_equal_subject(rows, 'value')
        self.assertEqual(result['independent_subjects'], 3)
        self.assertAlmostEqual(result['equal_subject_mean'], np.mean([2, 5, 15]) + np.mean([13, 29, 47]))

    def test_wrong_checkpoint_identity_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / 'wrong.pt'
            torch.save({'method': 'fedavg', 'round': 31,
                        'config': {'model': {'arm': 'graph_repair'}, 'fold': 2, 'seed': 13},
                        'server': {'p': torch.ones(1)}}, path)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            job = {'arm': 'local_repair', 'fold': 2, 'seed': 13, 'best_round': 30,
                   'best_checkpoint': 'wrong.pt', 'best_sha256': digest}
            with patch.object(scorer, 'ROOT', root):
                with self.assertRaisesRegex(ValueError, 'metadata identity'):
                    scorer.verify_checkpoint_identity(job, 'wrong.pt', 'best')

    def test_checkpoint_hash_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / 'cp.pt'
            torch.save({'method': 'fedavg', 'round': 30,
                        'config': {'model': {'arm': 'local_repair'}, 'fold': 2, 'seed': 13},
                        'server': {'p': torch.ones(1)}}, path)
            job = {'arm': 'local_repair', 'fold': 2, 'seed': 13, 'best_round': 30,
                   'best_checkpoint': 'cp.pt', 'best_sha256': '0' * 64}
            with patch.object(scorer, 'ROOT', root):
                with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
                    scorer.verify_checkpoint_identity(job, 'cp.pt', 'best')


if __name__ == '__main__':
    unittest.main()
