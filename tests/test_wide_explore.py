import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from serna.circuit_panels import pack, unpack
from serna.subconscious import Subconscious, forecast
from serna.wide_explore import ARMS, POLICIES, _critic_scores, choose, predict, run
from serna.wide_world_exam import predict as replay


class ExplorationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(836)
            self.writer = Subconscious().eval().requires_grad_(False)
            self.table = torch.randn(4096, 9)
            self.x = unpack(torch.arange(60).view(3, 20))
            self.y = unpack(torch.randint(4096, (3, 20)))
            self.q = unpack(torch.arange(200, 224).view(3, 8))
            self.random = torch.randint(4, (3, 4))

    def test_marginal_critic_matches_alternating_output_experiments(self):
        writer = self.writer
        a = self.table[pack(self.x)]
        state = writer.empty(3, 12, 9)
        for cue in a[:, :4].unbind(1):
            state, _ = writer.observe(state, cue, self.y[:, 0])
        options = a[:, 4:].unflatten(1, (4, 4))
        logits = forecast(state.fast, a[:, 4:]).unflatten(1, (4, 4))
        gains = _critic_scores(writer, state, options, logits)
        mask = self.y[:, 2]
        original = [v.clone() for v in state.tensors()]
        for j, x in enumerate(a[:, 4:].unbind(1)):
            positive = writer.observe(state, x, mask)[1].expected_gain
            negative = writer.observe(state, x, -mask)[1].expected_gain
            p = (mask * forecast(state.fast, x)).sigmoid()
            expected = (positive*p + negative*(1-p)).mean(-1)
            torch.testing.assert_close(gains[:, j//4, j%4], expected)
        choices = choose(writer, state, options, self.random)
        self.assertTrue(torch.equal(choices["random"], self.random))
        self.assertTrue(torch.equal(choices["critic"], gains.argmax(2)))
        self.assertTrue(torch.equal(choices["uncertainty"], logits.abs().mean(-1).argmin(2)))
        torch.testing.assert_close(state.tensors(), tuple(original), rtol=0, atol=0)

    def test_only_selected_outcomes_affect_predictions(self):
        def trial(y, q):
            return predict(self.writer, self.table, self.x, y, q, self.random)
        locked = trial(self.y, self.q)
        changed = trial(torch.cat((self.y[:, :4], -self.y[:, 4:]), 1), -self.q)
        rows = torch.arange(3)[:, None]
        for name in POLICIES:
            col = name+"/choices"
            self.assertTrue(torch.equal(locked[col], changed[col]))
            selected = 4 + 4*torch.arange(4) + locked[col].long()
            alternate = self.y.clone()
            alternate[:, 4:] *= -1
            alternate[rows, selected] = self.y[rows, selected]
            control = trial(alternate, self.q)
            self.assertTrue(torch.equal(locked[name+"/answers"], control[name+"/answers"]))
            indices = torch.cat((torch.arange(4).expand(3, 4), selected), dim=1)
            scores, _, _ = replay(self.writer, self.table, self.x[rows, indices],
                                  self.y[rows, indices], self.q, [8])
            self.assertTrue(torch.equal(locked[name+"/answers"], scores["8"]))

    def test_score_only_after_lock(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = dict(worlds=1, seeds=[7], cycles=10, offset=15000)
            (root/"plan.json").write_text(json.dumps(plan))
            (root/"complete.json").write_text("{}")
            def panel(*args, **kwargs):
                if (root/"explore-decisions.safetensors").exists():
                    return SimpleNamespace(truth=self.q[:, None])
                return SimpleNamespace(x=self.x[:, None], y=self.y[:, None], q=self.q[:, None])
            with patch("serna.wide_explore.panels", side_effect=panel), patch(
                    "serna.wide_world_exam.learner", return_value=(self.writer, self.table)):
                result = run(root, "cpu")
                with self.assertRaises(FileExistsError):
                    run(root, "cpu")
            self.assertEqual(result, json.loads((root/"explore.json").read_text()))
            self.assertEqual(set(result["arms"]), set(ARMS))
            self.assertEqual(result["arms"]["initial"], result["arms"]["wide"])
            for policy in POLICIES:
                self.assertEqual(result["wide_minus_restricted"][policy]["difference"], 0.)
                self.assertEqual(result["wide_restricted_agreement"][policy], 1.)
