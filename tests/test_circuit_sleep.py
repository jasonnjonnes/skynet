"""Cross-check batched sleep against independent, single-omission replays."""
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import load_file

from serna import circuit_sleep
from serna.circuit_experience import ResponseMonitor, attenuate
from serna.learning_curve import save_new
from serna.subconscious import Subconscious
from serna.verification_cases import observed_score, practice, propose


class CircuitSleepTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(32)
            self.writer = Subconscious()
        self.blocks = tuple(practice(8531049, 4, 7, "cpu", 2))

    @torch.no_grad()
    def reference(self):
        # Independent slow path. Take the actual online proposal, recompute
        # the entire history from scratch with one omission at a time.
        monitor, rates, estimates = ResponseMonitor(), [], []
        def score(skip):
            x, y = self.blocks[0][:2]
            state = self.writer.empty(len(x), y.size(-1), x.size(-1))
            for j, (a, b, _, _) in enumerate(self.blocks):
                if j == skip:
                    continue
                candidate, _, decisions = propose(self.writer, state, a, b)
                if skip is None:
                    rates.append(monitor.rate(state, a, b))
                    estimates.append(torch.stack([d.expected_gain for d in decisions]).mean((0, 2)))
                state = attenuate(state, candidate, rates[j])
            q, target = self.blocks[-1][2:]
            return (.6 * observed_score(state.fast, q, target) +
                    .4 * observed_score(state.slow, q, target)).mean(1)
        final = score(None)
        return final, torch.stack([final - score(i) for i in range(4)]), torch.stack(estimates)

    def test_only_final_probes_grade_every_omission_with_rates_fixed(self):
        final, expected, estimates = self.reference()
        # Earlier keys in this drift case reflect a different rule.
        self.assertFalse(torch.equal(self.blocks[0][-1], self.blocks[-1][-1]))
        masked = [(a, b, None, None) for a, b, _, _ in self.blocks[:-1]] + [self.blocks[-1]]
        for mode in ("delayed", "shuffled"):
            loss, credit, actual, critic = circuit_sleep.trial(self.writer, masked, mode)
            torch.testing.assert_close(actual, final)
            torch.testing.assert_close(credit, expected)
            self.assertFalse(credit.requires_grad)
            assigned = expected.roll(1, 1) if mode == "shuffled" else expected
            target_loss = (estimates - (6 * assigned).tanh()).square().mean()
            torch.testing.assert_close(critic, target_loss)
            torch.testing.assert_close(loss, -final.mean() + .1 * target_loss)
            self.writer.zero_grad(set_to_none=True)
            loss.backward()
            # The final consolidation head receives a gradient from task loss.
            for head in (self.writer.commit, self.writer.critic, self.writer.plasticity):
                self.assertTrue(all(p.grad is not None and p.grad.isfinite().all()
                                    for p in head.parameters()))
                self.assertGreater(sum(p.grad.abs().sum() for p in head.parameters()), 0)

    def test_paired_cli_training_uses_one_batch_and_saves_independent_copies(self):
        with TemporaryDirectory() as folder, patch.object(circuit_sleep, "SEEDS", (7,)):
            root = Path(folder)
            save_new(root, "writer-7-1000", self.writer.state_dict())
            args = Namespace(store=root, source=root, device="cpu", steps=2)
            with patch.object(circuit_sleep, "practice", wraps=practice) as data:
                report = circuit_sleep.run(args)
                self.assertEqual(data.call_count, args.steps)
                self.assertEqual(len({c.args[0] for c in data.call_args_list}), args.steps)
            source = load_file(root / "writer-7-1000.safetensors")
            torch.testing.assert_close(source, self.writer.state_dict(), atol=0, rtol=0)
            copies = []
            for mode in ("delayed", "shuffled"):
                updated = load_file(root / f"{mode}-7.safetensors")
                self.assertTrue(any(not torch.equal(source[k], v) for k, v in updated.items()))
                self.assertEqual(report["results"][7][mode]["transactions"],
                                 args.steps * 4 * circuit_sleep.BATCH)
                copies.append(updated)
            self.assertTrue(any(not torch.equal(copies[0][k], copies[1][k]) for k in source))
            with self.assertRaises(FileExistsError):
                circuit_sleep.run(args)
