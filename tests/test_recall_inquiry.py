"""Check which sensory information can influence a recall decision."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
from torch.nn import functional as F
from safetensors.torch import save_file

from serna.learner_generations import branch, Config
from serna.recall_inquiry import RecallPolicy, alternatives, reinstate, remember_detail
from tests.test_base import tiny_base


class RecallInquiryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.random.default_generator.manual_seed(233)
            base = tiny_base(Path("."))
            base.upgrade_writer()
            base.upgrade_plasticity()
            branch(base, 32, Config(), 0)
            cls.net, cls.table = base.net, base.table
            initial = base.net.empty(2, infer_context=True, associate=True)
            x = torch.randint(2, (2, 12, 7)).float() * 2 - 1
            cls.state, _ = base.net.observe(initial, x, -x, base.table)
            cls.full, cls.probes = x[:, 0], x[:, 1:5]
            cls.cue = cls.full.clone()
            cls.cue[:, [1, 3, 5]] = 0

    def forbid(self, *args):
        self.fail("An unrequested sensor was read")

    def test_untrained_tie_and_expensive_read_are_stops(self):
        for cost in (0., .001):
            current, search = self.net.recollect(
                self.state, self.cue, self.table, self.forbid,
                policy=RecallPolicy(), budget=3, cost=cost)
            self.assertTrue((search.actions == self.net.bits).all())
            self.assertTrue(torch.equal(search.cue, self.cue))
            self.assertIsNotNone(current.working.recalled)
            self.assertFalse(search.values[:, 1:].any())
        for cue, budget in ((self.full, 2), (self.cue, 0)):
            _, search = self.net.recollect(self.state, cue, self.table, self.forbid,
                                            policy=self.forbid, budget=budget)
            self.assertEqual(search.actions.shape, (2, budget))
            self.assertTrue((search.actions == self.net.bits).all())

    def test_only_chosen_sensors_can_change_the_next_hop(self):
        # Lane 1 stops immediately. Its next offer would be positive, but
        # stopping must remain final until a new call. Visible sensors win
        # the raw bid and must also be excluded from inspection.
        bids, inspections = [], []
        def policy(features):
            bids.append(features)
            values = torch.arange(7).expand(2, 7).clone().float()
            if len(bids) == 1:
                values[1] = 0
            return values

        def inspect(rows, cols):
            inspections.append((rows.tolist(), cols.tolist()))
            return self.full[rows, cols]

        before = self.cue.clone()
        current, search = self.net.recollect(self.state, self.cue, self.table, inspect,
                                             policy=policy, budget=4)
        self.assertEqual(inspections, [([0], [5]), ([0], [3]), ([0], [1])])
        self.assertEqual(search.actions.tolist(), [[5, 3, 1, 7], [7] * 4])
        self.assertTrue(torch.equal(self.cue, before))
        self.assertTrue(torch.equal(search.cue[0], self.full[0]))
        self.assertTrue(torch.equal(search.cue[1], self.cue[1]))
        self.assertFalse(search.values[1, 1:].any())
        self.assertEqual(len(bids), 3)
        first = self.cue.clone()
        first[0, 5] = self.full[0, 5]
        expected = alternatives(self.net, reinstate(self.state, first), first)
        torch.testing.assert_close(bids[1], expected)
        torch.testing.assert_close(self.net.matrix(current),
                                   self.net.matrix(reinstate(self.state, search.cue)))

    def test_detail_strengthens_only_the_observed_sensory_link(self):
        links = self.state.working.associations
        version = links.links._version
        def inspect(rows, cols):
            self.assertEqual(rows.tolist(), [0])
            self.assertEqual(cols.tolist(), [1])
            return self.full[rows, cols]

        current, search = self.net.recollect(
            self.state, self.cue, self.table, inspect,
            policy=lambda x: torch.tensor([[1.], [-1.]]).expand(*x.shape[:2]))
        updated = current.working.associations
        self.assertEqual(links.links._version, version)
        self.assertNotEqual(links.links.data_ptr(), updated.links.data_ptr())
        self.assertTrue(torch.equal(updated.links[1], links.links[1]))
        key = links.code(self.cue[:, None])
        target = links.code(search.cue[:, None])
        n = key.size(-1)
        self.assertTrue(torch.equal(updated.links[..., n:], links.links[..., n:]))
        old = key @ links.links[..., :n]
        new = key @ updated.links[..., :n]
        torch.testing.assert_close(new[0], .5 * (old[0] + target[0]))
        self.assertFalse(torch.equal(new[0], old[0]))
        # Re-presenting only the initial sensory cue reaches the amended echo.
        old_hit = reinstate(self.state, self.cue).working.recalled
        new_hit = reinstate(current, self.cue).working.recalled
        self.assertFalse(torch.equal(old_hit.weights[0], new_hit.weights[0]))
        self.assertTrue(torch.equal(old_hit.weights[1], new_hit.weights[1]))
        with self.assertRaises(ValueError):
            remember_detail(self.state, self.cue, -self.full)

    def test_unrequested_values_and_old_transcripts_are_invisible(self):
        stripped = replace(self.state, experience=None, working=replace(self.state.working, cues=None))
        other = self.full.clone()
        other[:, [3, 5]] *= -1
        def trial(state, hidden):
            calls = []
            def inspect(rows, cols):
                calls.append((rows.tolist(), cols.tolist()))
                return hidden[rows, cols]

            result, search = self.net.recollect(
                state, self.cue, self.table, inspect,
                policy=lambda x: 1. + x[..., 0] * 0, budget=1)
            self.assertEqual(calls, [([0, 1], [1, 1])])
            return search, alternatives(self.net, result, search.cue), self.net.matrix(result)

        a, b = trial(self.state, self.full), trial(stripped, other)
        torch.testing.assert_close(vars(a[0]), vars(b[0]))
        torch.testing.assert_close(a[1:], b[1:])

    def test_echo_and_recalled_state_feed_predictions_until_an_observation(self):
        links = self.state.working.associations
        version = links.links._version
        current, _ = self.net.recollect(self.state, self.cue, self.table, self.forbid,
                                        policy=self.forbid, budget=0)
        code = links.code(self.cue[:, None])
        n = code.size(-1)
        echo = code @ links.links[..., :n]
        weights = F.normalize(code + echo, dim=-1) @ links.links[..., n:]
        hit = current.working.recalled
        torch.testing.assert_close(hit.weights.flatten(1), weights[:, 0])
        direct = links.evoke(self.cue[:, None])
        self.assertFalse(torch.allclose(hit.weights, direct.weights))
        torch.testing.assert_close(hit.strength, direct.strength)
        self.assertIs(self.state.memory, current.memory)
        self.assertIsNone(self.state.working.recalled)
        self.assertEqual(self.state.events, current.events)
        before = self.net.predict(self.state, self.probes, self.table)
        after = self.net.predict(current, self.probes, self.table)
        self.assertFalse(torch.equal(before, after))
        _, gains = self.net.options(current, self.probes, self.table)
        self.assertTrue(gains.isfinite().all())
        next_state, _ = self.net.observe(current, self.probes, self.probes, self.table)
        self.assertIsNone(next_state.working.recalled)
        self.assertEqual(next_state.events, current.events + 1)
        self.assertEqual(version, links.links._version)

    def test_real_sleep_fit_detaches_evidence_and_policy_can_be_reused(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(100)
            policy = RecallPolicy()
        current = reinstate(self.state, self.cue)
        examples = alternatives(self.net, current, self.cue)[:, [1, 3, 5]].requires_grad_()
        gains = torch.tensor([[-.1, .1, -.1], [.1, -.1, -.1]], requires_grad=True)
        with torch.no_grad():
            loss = policy.sleep(examples, gains, steps=100)
        self.assertLess(loss, .1)
        self.assertIsNone(examples.grad)
        self.assertIsNone(gains.grad)
        self.assertFalse(any(p.requires_grad or p.grad is not None for p in policy.parameters()))
        self.assertEqual(int(policy.visits), 2)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "policy.safetensors"
            save_file(policy.state_dict(), path)
            restored = RecallPolicy.load(path, device="cpu")
        for model in (policy, restored):
            _, search = self.net.recollect(self.state, self.cue, self.table,
                                            lambda r, c: self.full[r, c], policy=model)
            self.assertEqual(search.actions.tolist(), [[3], [1]])
            self.net.recollect(self.state, self.cue, self.table, self.forbid,
                               policy=model, cost=1.)
        center = restored.center.clone()
        restored.sleep(examples + .05, gains, steps=2)
        self.assertEqual(int(restored.visits), 4)
        self.assertTrue(torch.equal(center, restored.center))

    def test_fresh_stream_forecast_uses_recalled_links_before_any_new_practice(self):
        from serna.lesson_study import fresh
        empty = fresh(self.net, self.state.working.associations)
        self.assertEqual(empty.events, 0)
        self.assertEqual(empty.experience.x.numel(), 0)
        current = reinstate(empty, self.full)
        prior = self.net.predict(empty, self.probes, self.table)
        forecast = self.net.predict(current, self.probes, self.table)
        self.assertFalse(torch.equal(prior, forecast))
        self.assertFalse(torch.equal(self.net.options(empty, self.probes, self.table)[1],
                                     self.net.options(current, self.probes, self.table)[1]))
        # A cue containing only missing information must leave the prior intact.
        blank = reinstate(empty, torch.zeros_like(self.cue))
        torch.testing.assert_close(self.net.predict(blank, self.probes, self.table), prior)

    def test_invalid_observation_and_budget_are_rejected(self):
        for invalid in (torch.zeros(2), torch.ones(2, 2), None):
            with self.assertRaises(ValueError):
                self.net.recollect(self.state, self.cue, self.table, lambda r, c: invalid,
                                   policy=lambda x: torch.ones_like(x[..., 0]))
        for options in (dict(budget=-1), dict(budget=True), dict(cost=float("nan")), dict(cost=-1)):
            with self.assertRaises(ValueError):
                self.net.recollect(self.state, self.cue, self.table, self.forbid,
                                   policy=self.forbid, **options)
