import json
import unittest
from unittest.mock import patch

import torch

from serna.circuit_panels import make, pack
from serna.circuit_world import ACTIONS
from serna.custom import Action, CustomSerena, Event, SerenaConfig
from serna.wide_curiosity import _pair, native_probe


class CuriosityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(591)
            self.model = CustomSerena(SerenaConfig.tiny()).eval().requires_grad_(False)
            self.model.enable_batched()
            self.inputs = torch.randn(4096, 1, self.model.config.width)

    def test_outcomes_come_from_support(self):
        for i in range(18000, 18072):
            panel, _ = make(i, variable=True)
            expected = pack(panel[1][i % ACTIONS, :16]).tolist()
            self.assertEqual(_pair(i), tuple(dict.fromkeys(expected))[:2])

    def test_actual_actions_balanced_histories_and_unchanged_model(self):
        original = {k: v.clone() for k, v in self.model.state_dict().items()}
        before = self.inputs.clone()
        rng = torch.get_rng_state()
        with patch.object(self.model, "observe_inputs", wraps=self.model.observe_inputs) as observe:
            result = native_probe(self.model, self.inputs)
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["worlds"], 72)
        self.assertEqual(sum(len(call.args[0]) for call in observe.call_args_list), 1008)
        for i in range(0, len(observe.call_args_list), 5):
            a, b, c, test, idle = observe.call_args_list[i:i+5]
            for call in (a, b, c, test):
                self.assertTrue(call.args[1].eq(Event.OUTCOME).all())
                self.assertIsNone(call.kwargs.get("action_override"))
            self.assertTrue(idle.args[1].eq(Event.TICK).all())
            self.assertIsNone(idle.kwargs.get("action_override"))
            self.assertTrue(torch.equal(a.args[0], b.args[0]))
            self.assertTrue(torch.equal(a.args[0], c.args[0]))
            self.assertTrue(torch.equal(test.args[0][0::2], a.args[0]))
            swapped = a.args[0].unflatten(0, (-1, 2)).flip(1).flatten(0, 1)
            self.assertTrue(torch.equal(test.args[0][1::2], swapped))
            for field, value in vars(test.args[2]).items():
                if value is not None:
                    rows = value.transpose(0, 1) if field == "recurrence" else value
                    self.assertTrue(torch.equal(rows[::2], rows[1::2]))
        for key in ("repeat", "changed", "idle_repeat", "idle_changed"):
            stats = result[key]
            self.assertEqual(stats["n"], 144)
            self.assertEqual(sum(stats["counts"].values()), 144)
            self.assertEqual(set(stats["counts"]), {a.name for a in Action})
            self.assertAlmostEqual(sum(stats["probability"].values()), 1., places=6)
            self.assertEqual(stats["inquiry_rate"], (stats["counts"]["INVESTIGATE"]+stats["counts"]["ASK"])/144)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertTrue(torch.equal(before, self.inputs))
        torch.testing.assert_close(self.model.state_dict(), original, atol=0, rtol=0)

    def test_identical_content_has_no_inquiry_effect(self):
        result = native_probe(self.model, self.inputs[0:1].expand_as(self.inputs))
        self.assertEqual(result["repeat"], result["changed"])
        self.assertEqual(result["idle_repeat"], result["idle_changed"])
        for field in ("paired", "idle_paired"):
            self.assertEqual(result[field]["switched"], 0)
            self.assertEqual(result[field]["inquiry_probability"]["difference"], 0.)
        with self.assertRaises(ValueError):
            native_probe(self.model, self.inputs[:32])
