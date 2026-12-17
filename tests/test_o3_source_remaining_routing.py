import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.o3_source_smoke.common import initial_state, state_digest
from experiments.o3_source_smoke.remaining_queue_utils import (
    AUTHORIZED_PAIRS, build_config, job_id, pair_id, verify_source_isolation,
)


class RemainingQueueRoutingTests(unittest.TestCase):
    def test_authorized_matrix_is_16_unique_jobs_and_excludes_pilot(self):
        jobs = [job_id(fold, seed, method) for fold, seed in AUTHORIZED_PAIRS
                for method in ('fedavg', 'fedbn')]
        self.assertEqual(len(jobs), 16)
        self.assertEqual(len(set(jobs)), 16)
        self.assertNotIn((2, 13), AUTHORIZED_PAIRS)

    def test_nondefault_fold_seed_routes_through_config_and_paths(self):
        config = build_config(5, 29)
        self.assertEqual(config['fold'], 5)
        self.assertEqual(config['folds'], [5])
        self.assertEqual(config['validation_subject'], 8)
        self.assertEqual(config['seed'], 29)
        self.assertEqual(config['rounds'], 31)
        self.assertEqual(config['batch_size'], 64)
        self.assertEqual(pair_id(5, 29), 'fold_05_seed_29')

    def test_same_seed_reconstructs_identical_pair_initialization_and_other_seed_changes(self):
        left, right = initial_state(29), initial_state(29)
        other = initial_state(47)
        self.assertEqual(state_digest(left), state_digest(right))
        self.assertNotEqual(state_digest(left), state_digest(other))

    def test_source_isolation_rejects_heldout_subject_or_target_scenario(self):
        ok_fold = {'test_subject': 5, 'validation_subject': 8,
                   'client_subjects': tuple(s for s in range(1, 18) if s not in (5, 8)),
                   'counts': {'train_windows': 30, 'client_windows': {str(s): 2 for s in range(1, 16)}},
                   'access_log': [{'subject': 1, 'scenario': 'ideal'}]}
        self.assertTrue(verify_source_isolation(ok_fold, 5)['passed'])
        bad_fold = dict(ok_fold, access_log=[{'subject': 5, 'scenario': 'induced'}])
        self.assertFalse(verify_source_isolation(bad_fold, 5)['passed'])


if __name__ == '__main__':
    unittest.main()
