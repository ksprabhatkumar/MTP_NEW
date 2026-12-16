import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.o3_source_smoke.pilot_checks import independently_aggregate, compare_state


class PilotAggregationTests(unittest.TestCase):
    def test_correct_sample_weighted_aggregate_passes(self):
        states = [{'w': torch.tensor([0.0]), 'n': torch.tensor(1)},
                  {'w': torch.tensor([10.0]), 'n': torch.tensor(3)}]
        counts = [3, 1]
        actual = independently_aggregate(states, counts)
        self.assertTrue(compare_state(actual, actual)['passed'])

    def test_deliberately_incorrect_weight_is_detected(self):
        states = [{'w': torch.tensor([0.0])}, {'w': torch.tensor([10.0])}]
        production = independently_aggregate(states, [3, 1])
        incorrectly_weighted = independently_aggregate(states, [1, 3])
        self.assertFalse(compare_state(production, incorrectly_weighted)['passed'])

    def test_fedbn_local_server_state_is_preserved_exactly(self):
        incoming = {'shared': torch.tensor([2.0]), 'bn.running': torch.tensor([7.0])}
        clients = [{'shared': torch.tensor([1.0]), 'bn.running': torch.tensor([3.0])},
                   {'shared': torch.tensor([5.0]), 'bn.running': torch.tensor([9.0])}]
        expected = independently_aggregate(clients, [1, 1], {'bn.running'}, incoming)
        self.assertTrue(torch.equal(expected['shared'], torch.tensor([3.0])))
        self.assertTrue(torch.equal(expected['bn.running'], incoming['bn.running']))


if __name__ == '__main__':
    unittest.main()
