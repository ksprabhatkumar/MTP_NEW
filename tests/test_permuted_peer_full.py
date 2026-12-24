import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from experiments.o3_source_smoke import permuted_peer_full as full


class PermutedQueueTests(unittest.TestCase):
    def test_four_distinct_archived_weight_assignments_per_cell(self):
        refs = full.references()
        for directory, _, _ in refs.values():
            ref = full.read(directory / 'client_weights.json')
            w = np.array(ref['weights'])
            controls = [full.reassign(w, ref['subjects'], a)[0] for a in full.ASSIGNMENTS]
            self.assertEqual(len({v.tobytes() for v in controls}), 4)
            for v in controls:
                np.testing.assert_array_equal(np.sort(v, axis=1), np.sort(w, axis=1))

    def test_missing_smoke_blocks_before_gpu_or_output(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(full, 'SMOKE', Path(tmp)), patch.object(full, 'queue_lock') as lock:
            with self.assertRaises(FileNotFoundError):
                full.main([])
            lock.assert_not_called()
