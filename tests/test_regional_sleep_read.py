"""Exercise delayed writer gradients through an actual frozen regional core."""
from copy import deepcopy
import unittest

import torch
from tokenizers import Tokenizer, models, pre_tokenizers

from serna.custom import CustomSerena, Event, REGIONS, SerenaConfig
from serna.subconscious_regional import apply_rates, make_reader, propose


class RegionalSleepReadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(212)
            core = CustomSerena(SerenaConfig.tiny()).attach_verifier()
        core.eval().requires_grad_(False)
        core.enable_batched()
        core.verifier.ready.fill_(True)
        self.system = core.verified_learner(64)
        words = "<pad> <bos> <unk> one two three four".split()
        self.tok = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>"))
        self.tok.pre_tokenizer = pre_tokenizers.Whitespace()
        self.prompts = ["one two", "three"]
        self.read = make_reader(self.system, self.tok, self.prompts)
        self.sleep = make_reader(self.system, self.tok, self.prompts, differentiable=True)

    def test_reads_require_both_opt_in_and_grad_context(self):
        memory = self.system.empty(2)
        memory.fast.requires_grad_()
        ordinary = self.read(memory)
        self.assertFalse(ordinary.logits.requires_grad)
        with torch.no_grad():
            self.assertFalse(self.sleep(memory).logits.requires_grad)
        sleeping = self.sleep(memory)
        self.assertTrue(torch.equal(ordinary.logits, sleeping.logits))
        sleeping.logits[0, 5].backward()
        self.assertTrue(memory.fast.grad.isfinite().all())
        self.assertGreater(memory.fast.grad[:len(REGIONS)].count_nonzero(), 0)
        self.assertEqual(memory.fast.grad[len(REGIONS):].count_nonzero(), 0)

    def test_staged_prefix_matches_full_live_predictions_and_edited_groups(self):
        from serna.staged_reader import StagedReader
        with torch.device("meta"):
            model = CustomSerena(SerenaConfig.tiny()).attach_verifier()
        model.load_state_dict(self.system.model.state_dict(), assign=True)
        model.eval().requires_grad_(False)
        staged = StagedReader(model, self.tok, self.prompts, torch.device("cpu"), batch=1)
        second = model.verified_learner(64)
        old = make_reader(self.system, self.tok, self.prompts, capture_draft=True)
        new = staged(second, self.tok, self.prompts, capture_draft=True)
        memory = self.system.empty(2)
        memory.fast.uniform_(-.4, .4)
        for state in (None, memory):
            a, b = old(state), new(state)
            for key in ("logits", "draft_logits", "hidden", "input_activity"):
                torch.testing.assert_close(getattr(a, key), getattr(b, key), atol=1e-5, rtol=1e-5)

    def test_draft_uses_last_valid_hidden_and_preserves_live_logits_and_gradients(self):
        memory = self.system.empty(2)
        memory.fast.requires_grad_()
        core = self.system.model
        core.reasoner.continue_head.weight.zero_()
        core.reasoner.continue_head.bias.fill_(1)
        ids = torch.tensor([[1, 3, 4], [1, 5, 0]])
        _, draft_only = self.system.read(
            ids, torch.full((2,), Event.SPEECH), core.initial_state(2), memory,
            valid=ids.ne(0), handoff="direct", update_memory=False, max_revisions=0)
        ordinary = self.sleep(memory)
        self.assertIsNone(ordinary.draft_logits)
        capture = make_reader(self.system, self.tok, self.prompts,
                              differentiable=True, capture_draft=True)
        both = capture(memory)
        self.assertTrue(torch.equal(both.draft_logits, draft_only.logits))
        self.assertTrue(torch.equal(both.logits, ordinary.logits))
        self.assertFalse(torch.equal(both.logits, both.draft_logits))
        def gradient(reading):
            return torch.autograd.grad(reading.logits.square().mean(), memory.fast)[0]
        self.assertTrue(torch.equal(gradient(ordinary), gradient(both)))
        with torch.no_grad():
            self.assertFalse(capture(memory).draft_logits.requires_grad)

    def test_replay_matches_live_proposal_and_updates_only_writer_copy(self):
        prior = self.system.empty(2)
        rates = torch.ones_like(prior.fast[:, :1])
        rates[:, :, 0] = 0
        rates[::len(REGIONS)] = 0
        observations = [(self.read, torch.tensor([3+i, 6-i])) for i in range(4)]
        trace = []
        live, _ = propose(self.system, observations, prior, rates=rates, trace=trace)
        self.assertEqual(len(trace), 4)
        writer = deepcopy(self.system.optimizer).requires_grad_(True)
        replay = prior
        for cue, outcome in trace:
            self.assertFalse(cue.requires_grad or outcome.requires_grad)
            replay, decision = writer(replay, cue, outcome)
        replay = apply_rates(prior, writer.consolidate(replay, decision), rates)
        torch.testing.assert_close(live.tensors(), replay.tensors(), rtol=0, atol=0)
        for v in live.tensors():
            self.assertFalse(v[::len(REGIONS)].count_nonzero())
        for v in (live.fast, live.slow):
            self.assertFalse(v[:, :, 0].count_nonzero())
            self.assertGreater(v[:, :, 1:].count_nonzero(), 0)
        self.assertEqual(live.count[1].item(), 4)
        loss = self.sleep(replay.reset_to_slow()).logits[:, 5].mean()
        loss.backward()
        for layer in (writer.local, writer.commit[-1]):
            self.assertTrue(layer.weight.grad.isfinite().all())
            self.assertGreater(layer.weight.grad.count_nonzero(), 0)
        self.assertTrue(all(p.grad is None for p in self.system.model.parameters()))

    def test_invalid_rates(self):
        prior = self.system.empty(1)
        rates = torch.ones_like(prior.fast[:, :1])
        for invalid in (rates[:, 0], rates * 2, -rates, rates * float("nan")):
            with self.assertRaises(ValueError):
                apply_rates(prior, prior, invalid)
