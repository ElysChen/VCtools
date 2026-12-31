"""Offline sampler checks and numerical comparisons to dense causal CE."""

import unittest
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from sft.loss import scaled_loss, token_sums
from sft.sampler import UpdateSampler


class SamplingTests(unittest.TestCase):
    def test_agent_only_pads_one_epoch_and_groups_lengths(self):
        sampler = UpdateSampler(list(range(101, 182)), [], 2, 2, 2, 0, 42)
        updates = list(sampler.epoch(0))
        self.assertEqual(len(updates), len(sampler))
        self.assertEqual(len(updates), 11)
        self.assertEqual({key for u in updates for key in u},
                         {("agent", i) for i in range(81)})
        self.assertTrue(all(len(u) == 8 for u in updates))
        self.assertEqual(len(set(updates[-1])), 8)
        ordered = sorted(key for update in updates[:-1] for key in update)
        expected = {tuple(ordered[i:i + 2]) for i in range(0, 80, 2)}
        actual = {tuple(u[i:i + 2]) for u in updates[:-1] for i in range(0, 8, 2)}
        self.assertEqual(actual, expected)

    def test_joint_replay_and_general_permutation(self):
        sampler = UpdateSampler([2] * 120, [3] * 80, 2, 1, 4, .25, 777)
        first = list(sampler.epoch(0))
        second = list(sampler.epoch(1))
        self.assertNotEqual(first, second)
        self.assertEqual(second, list(sampler.epoch(1)))
        for update in first + second:
            self.assertEqual(len(update), 8)
            self.assertEqual(sum(s == "general" for s, _ in update), 2)
        drawn = [i for update in first + second for s, i in update if s == "general"]
        self.assertEqual(sorted(drawn), list(range(80)))

    def test_large_epoch_and_small_general_pool(self):
        sampler = UpdateSampler([7] * 85, [3, 9], 2, 1, 2, .5, 0)
        epoch = list(sampler.epoch(2))
        self.assertEqual(len(epoch), 43)
        self.assertEqual({i for u in epoch for s, i in u if s == "agent"}, set(range(85)))
        for update in epoch:
            self.assertEqual(sorted(i for s, i in update if s == "general"), [0, 1])

    def test_new_cycle_does_not_jump_ahead(self):
        sampler = UpdateSampler([1] * 28, [2, 4, 6, 8, 10, 12], 1, 2, 2, .5, 42)
        updates = [*sampler.epoch(0), *sampler.epoch(1)]
        for start in range(0, len(updates) - 2, 3):
            rows = [i for u in updates[start:start + 3] for s, i in u if s == "general"]
            self.assertEqual(sorted(rows), list(range(6)))

    def test_invalid_quota_or_empty_pool(self):
        for args in (([2], [], .5), ([], [3], .5), ([2], [3], 1), ([2], [3], .25)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                a, g, fraction = args
                UpdateSampler(a, g, 1, 1, 2, fraction, 0)


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(4, 13)

    def forward(self, features, use_cache, logits_to_keep):
        self.positions = logits_to_keep
        return SimpleNamespace(logits=self.projection(features[:, logits_to_keep]))


class LossTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(3)
        self.model = TinyModel()
        self.inputs = torch.randn(4, 280, 4)
        self.labels = torch.full((4, 280), -100)
        for i, (start, end) in enumerate(((3, 8), (7, 9), (230, 260), (15, 280))):
            self.labels[i, start:end] = torch.randint(0, 13, (end - start,))

    def batch(self, rows):
        return {"features": self.inputs[rows], "labels": self.labels[rows]}

    def reference(self, sources, weight):
        logits = self.model.projection(self.inputs[:, :-1])
        target = self.labels[:, 1:]
        loss = F.cross_entropy(logits.transpose(1, 2), target, reduction="none")
        result = 0
        counts = {}
        for name in set(sources):
            rows = [i for i, s in enumerate(sources) if s == name]
            counts[name] = (target[rows] != -100).sum().item()
            factor = weight if name == "general" else 1 - weight
            result = result + loss[rows].sum() * factor / counts[name]
        result.backward()
        return result.detach(), counts, [p.grad.clone() for p in self.model.parameters()]

    def check_microbatches(self, sources, weight):
        ref, counts, gradients = self.reference(sources, weight)
        for world, mb in ((1, 4), (1, 2), (2, 1), (2, 2)):
            with self.subTest(world=world, mb=mb):
                self.model.zero_grad(set_to_none=True)
                total = 0
                for start in range(0, 4, mb):
                    rows = slice(start, start + mb)
                    sums = token_sums(self.model, self.batch(rows), sources[rows])
                    loss = scaled_loss(sums, counts, weight, world)
                    loss.backward()
                    total += loss.detach()
                # Emulate SUM of microsteps and DP averaging across ranks.
                torch.testing.assert_close(total / world, ref)
                for p, expected in zip(self.model.parameters(), gradients):
                    torch.testing.assert_close(p.grad / world, expected)

    def test_joint_gradients(self):
        self.check_microbatches(["agent", "general", "agent", "general"], .35)

    def test_agent_only_gradients(self):
        self.check_microbatches(["agent"] * 4, 0)

    def test_eval_selects_only_supervised_prediction_positions(self):
        with torch.no_grad():
            sums = token_sums(self.model, self.batch([0, 1]), ["agent"] * 2)
        self.assertEqual(self.model.positions.tolist(), list(range(2, 8)))
        self.assertFalse(sums["agent"].requires_grad)

    def test_missing_supervision(self):
        with self.assertRaises(ValueError):
            scaled_loss({"agent": torch.ones(())}, {"agent": 2}, .5, 1)
        self.labels[1].fill_(-100)
        with self.assertRaises(ValueError):
            token_sums(self.model, self.batch([0, 1]), ["agent", "agent"])


if __name__ == "__main__":
    unittest.main()
