import unittest
from experiments.o3_source_smoke import uniform_peer_full as full


class FullQueueTests(unittest.TestCase):
    def test_smoke_receipt_requires_every_recovery_check(self):
        receipt = full.read(full.SMOKE / 'smoke_audit.json')
        full.check_smoke(receipt)
        receipt['recovery'].pop('client_bn')
        with self.assertRaises(ValueError):
            full.check_smoke(receipt)

    def test_nine_saved_pairs_and_endpoint_direction(self):
        refs = full.references()
        self.assertEqual(len(refs), 9)
        _, sim, base = refs[2, 13]
        uniform = {k: dict(v) if v else None for k, v in sim.items()}
        uniform['1']['macro_f1'] -= .01
        result = full.pair_scores(sim, uniform, base['scores'])
        self.assertAlmostEqual(result['1']['macro_f1']['similarity_minus_uniform'], .01)
        uniform['1']['window_ids_sha256'] = 'different'
        with self.assertRaises(ValueError):
            full.pair_scores(sim, uniform, base['scores'])
