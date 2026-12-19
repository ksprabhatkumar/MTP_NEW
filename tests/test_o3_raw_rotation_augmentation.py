import copy
import unittest

import torch
from torch import nn

from experiments.o3_source_smoke.common import rng_state, restore_rng, scheduler_for
from experiments.o3_source_smoke.controls_raw_matrix import _equal
from experiments.o3_source_smoke.raw_rotation_augmentation import (
    augmented_train_pass, random_rotate_normalized_raw, rotate_normalized_raw,
)


class TinySensorClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(6, 4)

    def forward(self, x, availability):
        pooled = (x * availability[:, None, :, None]).mean(dim=(1, 2))
        return self.projection(pooled), pooled


class RawRotationAugmentationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_rotation_transforms_both_raw_triples_and_preserves_vector_norms(self):
        raw = torch.arange(2 * 4 * 9 * 6, dtype=torch.float32).reshape(2, 4, 9, 6) / 19
        mean = torch.zeros(1, 1, 9, 6)
        std = torch.ones_like(mean)
        x = raw.clone()
        rot = torch.eye(3).repeat(2, 9, 1, 1)
        rot[:, :, 0, 0] = 0
        rot[:, :, 0, 1] = -1
        rot[:, :, 1, 0] = 1
        rot[:, :, 1, 1] = 0
        availability = torch.ones(2, 9, dtype=torch.bool)

        transformed = rotate_normalized_raw(x, availability, mean, std, rot)
        expected_acc = torch.einsum('bnij,btnj->btni', rot, raw[..., :3])
        expected_gyro = torch.einsum('bnij,btnj->btni', rot, raw[..., 3:])
        expected = torch.cat((expected_acc, expected_gyro), dim=-1)
        self.assertTrue(torch.equal(transformed, expected))
        self.assertTrue(torch.equal(torch.linalg.vector_norm(transformed[..., :3], dim=-1),
                                    torch.linalg.vector_norm(raw[..., :3], dim=-1)))
        self.assertTrue(torch.equal(torch.linalg.vector_norm(transformed[..., 3:], dim=-1),
                                    torch.linalg.vector_norm(raw[..., 3:], dim=-1)))

    def test_random_rotation_has_proper_so3_matrices_and_respects_unavailable_masks(self):
        torch.manual_seed(918)
        x = torch.randn(3, 5, 9, 6)
        mean = torch.randn(1, 1, 9, 6)
        std = torch.rand(1, 1, 9, 6) + 0.5
        available = torch.ones(3, 9, dtype=torch.bool)
        available[1, 3] = False
        aug, rotations = random_rotate_normalized_raw(x, available, mean, std)
        eye = torch.eye(3).expand(3, 9, 3, 3)
        self.assertTrue(torch.allclose(rotations.transpose(-1, -2) @ rotations,
                                        eye, atol=2e-6, rtol=2e-6))
        self.assertTrue(torch.allclose(torch.linalg.det(rotations), torch.ones(3, 9),
                                        atol=2e-6, rtol=2e-6))
        self.assertTrue(torch.equal(aug[1, :, 3], torch.zeros_like(aug[1, :, 3])))

    def test_checkpoint_resume_replays_rotation_rng_optimizer_scheduler_and_order_exactly(self):
        torch.manual_seed(90210)
        mean = torch.randn(1, 1, 9, 6)
        std = torch.rand(1, 1, 9, 6) + 0.25
        availability = torch.ones(8, 9, dtype=torch.bool)
        availability[2, 4] = False
        physical = torch.randn(8, 5, 9, 6)
        normalized = (physical - mean) / std * availability[:, None, :, None]
        part = {'x': normalized, 'a': availability,
                'y': torch.tensor([0, 1, 2, 3, 0, 1, 2, 3])}

        model = TinySensorClassifier()
        initial = copy.deepcopy(model.state_dict())
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, foreach=False, fused=False)
        scheduler = scheduler_for(optimizer, rounds=4)
        order = torch.Generator(device='cpu').manual_seed(771)
        augmented_train_pass(model, optimizer, part, order, mean, std, device='cpu')
        scheduler.step()
        saved = {'model': copy.deepcopy(model.state_dict()),
                 'optimizer': copy.deepcopy(optimizer.state_dict()),
                 'scheduler': copy.deepcopy(scheduler.state_dict()),
                 'order': order.get_state().clone(), 'rng': rng_state()}

        uninterrupted_stats = augmented_train_pass(model, optimizer, part, order,
                                                    mean, std, device='cpu')
        scheduler.step()
        expected_model = copy.deepcopy(model.state_dict())
        expected_optimizer = copy.deepcopy(optimizer.state_dict())
        expected_scheduler = copy.deepcopy(scheduler.state_dict())
        expected_order = order.get_state().clone()
        expected_rng = rng_state()

        resumed = TinySensorClassifier()
        resumed.load_state_dict(initial)
        resumed.load_state_dict(saved['model'])
        optimizer2 = torch.optim.Adam(resumed.parameters(), lr=1e-4, foreach=False, fused=False)
        scheduler2 = scheduler_for(optimizer2, rounds=4)
        optimizer2.load_state_dict(saved['optimizer'])
        scheduler2.load_state_dict(saved['scheduler'])
        order2 = torch.Generator(device='cpu')
        order2.set_state(saved['order'])
        restore_rng(saved['rng'])
        replay_stats = augmented_train_pass(resumed, optimizer2, part, order2,
                                             mean, std, device='cpu')
        scheduler2.step()

        self.assertEqual(uninterrupted_stats['order_sha256'], replay_stats['order_sha256'])
        self.assertTrue(torch.equal(expected_order, order2.get_state()))
        self.assertTrue(_equal(expected_rng, rng_state()))
        for key, value in expected_model.items():
            self.assertTrue(torch.equal(value, resumed.state_dict()[key]), key)
        self.assertEqual(expected_optimizer['param_groups'], optimizer2.state_dict()['param_groups'])
        self.assertEqual(expected_scheduler, scheduler2.state_dict())
        for param_id, state in expected_optimizer['state'].items():
            for key, value in state.items():
                actual = optimizer2.state_dict()['state'][param_id][key]
                if torch.is_tensor(value):
                    self.assertTrue(torch.equal(value, actual), f'optimizer {param_id}/{key}')
                else:
                    self.assertEqual(value, actual)

    def test_readiness_matrix_is_27_raw_jobs_with_training_pending(self):
        from experiments.o3_source_smoke.raw_rotation_matrix import matrix_jobs
        matrix, jobs = matrix_jobs()
        self.assertEqual(len(jobs), 27)
        self.assertEqual({x['method'] for x in jobs}, {'centralized', 'fedavg', 'fedbn'})
        self.assertEqual({x['fold'] for x in jobs}, {2, 5, 15})
        self.assertEqual({x['seed'] for x in jobs}, {13, 29, 47})
        self.assertTrue(all(x['representation'] == 'raw' for x in jobs))
        self.assertEqual(matrix['status'], 'readiness only; training launch pending')


if __name__ == '__main__':
    unittest.main()
