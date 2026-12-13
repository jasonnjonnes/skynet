"""Small native core tests. No scripted world grades enter the learner."""
from copy import deepcopy
import unittest

import torch

from serna.circuit_panels import pack, panels, unpack
from serna.custom import CustomSerena, Event, SerenaConfig
from serna.wide_world_core import CircuitEncoder, sleep_step
from serna.wide_world_exam import histories, predict
from serna.wide_ledger import PatchLedger


class WideWorldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(937)
            model = CustomSerena(SerenaConfig.tiny()).attach_verifier()
        self.model = model.eval().requires_grad_(False)
        model.verifier.ready.fill_(True)
        model.enable_batched()
        self.system = self.model.verified_learner(64)

    def test_embedded_events_keep_the_existing_path_identical(self):
        ids = torch.tensor([[12, 1], [3, 6]])
        event = torch.tensor([Event.OUTCOME, Event.SPEECH])
        state = self.model.initial_state(2)
        a = self.model.observe(ids, event, state)
        b = self.model.observe_inputs(self.model.sensory_input(ids, event), event, state)
        for key in ("hidden","action_logits","next_latents"):
            self.assertTrue(torch.equal(getattr(a, key), getattr(b, key)))
        with self.assertRaises(ValueError):
            self.model.observe_inputs(ids, event, state)

    def test_actual_sleep_update_and_reset_with_no_test_examples(self):
        encoder = CircuitEncoder(self.system, bits=7, batch=32)
        before = {k:t.clone() for k,t in self.model.state_dict().items()}
        net = deepcopy(self.model.native_writer).requires_grad_(True)
        credit, loss, _ = sleep_step(net, torch.optim.AdamW(net.parameters()), encoder.base.cues,
                                     72321, 1, batch=3, bits=7)
        self.assertTrue(credit.count_nonzero())
        self.assertTrue(torch.isfinite(torch.tensor(loss)))
        self.assertTrue(all(p.grad is None for p in self.model.parameters()))
        self.assertTrue(all(torch.equal(before[k], t) for k,t in self.model.state_dict().items()))
        patch = encoder.propose(net, encoder.base, credit, paths=2)
        self.assertEqual(len(patch.layers), len(self.model.blocks))
        ledger = PatchLedger()
        patch.apply(self.model)
        ledger.add(patch)
        self.assertTrue(ledger.verify(self.model))
        changed = encoder.refresh()
        self.assertFalse(torch.equal(changed.cues, encoder.base.cues))
        self.assertEqual(ledger.report()["net_weights"], patch.size)
        ledger.restore(self.model)
        self.assertTrue(torch.equal(encoder.refresh().cues, encoder.base.cues))
        self.assertTrue(all(torch.equal(before[k], t) for k,t in self.model.state_dict().items()))

    def test_queries_cannot_change_writer_memory_and_do_use_current_core(self):
        panel = panels("cpu", worlds=1, variable=True)
        x, q = panel.x[0,:2], panel.q[0,:2]
        noise = histories(panel, 22)
        self.assertTrue(torch.equal(noise["drift"][:,16:], noise["clean"][:,16:]))
        self.assertTrue(torch.equal(noise["burst"][:,:8], noise["clean"][:,:8]))
        states = unpack(torch.arange(4096))
        table = torch.cat([torch.ones(4096,1),states], 1)
        net = self.model.native_writer
        y = noise["clean"][:2]
        args = (4, 8, 16, 32)
        result, weights, _ = predict(net, table, x, y, q, args)
        empty = table.clone()
        empty[pack(q)] = 0
        other, after, _ = predict(net, empty, x, y, q, args)
        self.assertTrue(torch.equal(weights, after))
        self.assertTrue(torch.equal(other["32"], pack(q)))
        self.assertFalse(torch.equal(result["32"], other["32"]))
        _, prior, restored = predict(net, empty, x, y, q, args, initial=weights,
                                     original_table=table)
        self.assertTrue(torch.equal(prior, other["slow"]))
        self.assertTrue(torch.equal(restored, result["32"]))
