import unittest

import torch

from serna.custom import CustomSerena, Event, SerenaConfig


class PreReasoningTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(77)
        self.model = CustomSerena(SerenaConfig.tiny()).eval().requires_grad_(False)
        self.ids = torch.tensor([[1, 7, 19, 33], [1, 21, 0, 0]])
        self.valid = self.ids.ne(0)

    def observe(self, **kwargs):
        event = torch.full((len(self.ids),), Event.SPEECH)
        return self.model.observe(self.ids, event, self.model.initial_state(len(self.ids)), **kwargs)

    def test_disabled_and_identity_preserve_output(self):
        params = tuple(self.model.state_dict())
        base = self.observe()

        def identity(initial, valid):
            self.assertTrue(valid.all())
            self.assertEqual(valid.shape, self.ids.shape)
            return initial

        for callback in (None, identity):
            step = self.observe(before_reasoning=callback)
            self.assertTrue(torch.equal(step.hidden, base.hidden))
            self.assertTrue(torch.equal(step.action_logits, base.action_logits))
            self.assertTrue(torch.equal(step.reasoning.depth, base.reasoning.depth))
            for name, value in vars(base.state).items():
                self.assertTrue(torch.equal(value, getattr(step.state, name)), name)
        self.assertEqual(params, tuple(self.model.state_dict()))

    def test_last_valid_intervention_precedes_first_draft_and_forced_review(self):
        original = self.observe(valid=self.valid, max_revisions=0)
        expected = original.hidden.clone()
        expected[0, 3, 0] += 1
        expected[1, 1, 0] += 1
        calls = []

        def add_at_last(initial, valid):
            calls.append(1)
            self.assertTrue(torch.equal(initial, original.hidden))
            self.assertTrue(torch.equal(valid, self.valid))
            result = initial.clone()
            result[torch.arange(len(valid)), valid.sum(1) - 1, 0] += 1
            return result

        first = self.observe(valid=self.valid, before_reasoning=add_at_last, max_revisions=0)
        self.assertTrue(torch.equal(first.hidden, expected))
        self.assertEqual(len(first.reasoning.drafts), 1)
        self.assertEqual(first.reasoning.depth.count_nonzero(), 0)
        revised = self.observe(valid=self.valid, before_reasoning=add_at_last,
                               max_revisions=2, force_revisions=True)
        self.assertEqual(calls, [1, 1])
        self.assertTrue(torch.equal(revised.reasoning.drafts[0], expected))
        self.assertTrue(torch.equal(revised.reasoning.depth, 2 * self.valid.long()))
        direct, _ = self.model.reasoner(expected, self.valid, max_revisions=2, force=True)
        self.assertTrue(torch.equal(revised.hidden, direct))
        self.assertTrue(torch.equal(revised.state.recurrence, original.state.recurrence))

    def test_gradient_reaches_external_callback_through_review_and_speech(self):
        shift = torch.nn.Parameter(torch.zeros(self.model.config.width))
        step = self.observe(before_reasoning=lambda initial, valid: initial + shift,
                            valid=self.valid, max_revisions=1, force_revisions=True)
        self.model.speech_logits(step.hidden[0, -1], 64)[2].backward()
        self.assertTrue(torch.isfinite(shift.grad).all())
        self.assertGreater(shift.grad.abs().sum().item(), 0.)
        self.assertTrue(all(p.grad is None for p in self.model.parameters()))

    def test_after_revision_sees_revised_draft_before_selection(self):
        baseline = self.observe(valid=self.valid, max_revisions=1, force_revisions=True)
        shift = torch.nn.Parameter(torch.ones(self.model.config.width))
        calls = []

        def adjust(draft, valid, iteration):
            calls.append(iteration)
            self.assertTrue(torch.equal(valid, self.valid))
            self.assertTrue(torch.equal(draft, baseline.reasoning.drafts[1]))
            return draft + shift

        step = self.observe(valid=self.valid, max_revisions=1, force_revisions=True, after_revision=adjust)
        self.assertEqual(calls, [0])
        self.assertTrue(torch.equal(step.reasoning.drafts[0], baseline.reasoning.drafts[0]))
        self.assertTrue(torch.equal(step.hidden, baseline.hidden + self.valid[..., None]))
        step.hidden.sum().backward()
        self.assertTrue(torch.all(shift.grad == self.valid.sum()))
        with self.assertRaisesRegex(ValueError, "after_revision"):
            self.observe(force_revisions=True, after_revision=lambda draft, valid, i: draft[:, :-1])

    def test_after_revision_respects_limits_and_stopped_positions(self):
        calls = []

        def adjust(draft, valid, iteration):
            calls.append(iteration)
            return draft + 1

        head = self.model.reasoner.continue_head
        head.weight.zero_()
        head.bias.fill_(-1)
        base = self.observe(valid=self.valid, after_revision=None)
        stopped = self.observe(valid=self.valid, after_revision=adjust)
        disabled = self.observe(valid=self.valid, max_revisions=0, force_revisions=True, after_revision=adjust)
        self.assertEqual(calls, [])
        for step in (stopped, disabled):
            self.assertTrue(torch.equal(step.hidden, base.hidden))

        choices = iter([[1, -1, 1, -1], [-1, 1, 1, 1], [-1, 1, -1, 1]])

        def decisions(module, inputs, result):
            return result.new_tensor(next(choices))[None, :, None].expand_as(result)

        handle = head.register_forward_hook(decisions)
        try:
            step = self.observe(valid=self.valid, after_revision=adjust)
        finally:
            handle.remove()
        self.assertEqual(calls, [0, 1])
        self.assertEqual(step.reasoning.depth.tolist(), [[1, 0, 2, 0], [1, 0, 0, 0]])
        for depth, draft in enumerate(step.reasoning.drafts):
            mask = step.reasoning.depth == depth
            self.assertTrue(torch.equal(step.hidden[mask], draft[mask]))

    def test_reject_invalid_callback_results(self):
        for name, callback in (("noncallable", False), ("nontensor", lambda x, mask: None),
                               ("shape", lambda x, mask: x[:, :-1]), ("dtype", lambda x, mask: x.double()),
                               ("device", lambda x, mask: x.to("meta"))):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "before_reasoning"):
                self.observe(before_reasoning=callback)

    def test_amended_logits_control_depth_and_receive_gradients(self):
        head = self.model.reasoner.continue_head
        head.weight.zero_()
        head.bias.fill_(-1)
        default = self.observe(valid=self.valid)
        self.assertEqual(default.reasoning.depth.count_nonzero(), 0)
        calls = []
        offset = torch.nn.Parameter(torch.tensor([2., 0.]))

        def amend(decision, draft, valid, iteration):
            self.assertTrue(torch.equal(valid, self.valid))
            self.assertTrue(torch.all(decision == -1))
            calls.append((iteration, draft))
            return decision + offset[iteration]

        step = self.observe(valid=self.valid, amend_decision=amend, after_revision=lambda x, valid, i: x + 1)
        self.assertEqual([i for i, _ in calls], [0, 1])
        self.assertTrue(torch.equal(step.reasoning.depth, self.valid.long()))
        for i, draft in calls:
            self.assertTrue(torch.equal(draft, step.reasoning.drafts[i]))
            self.assertTrue(torch.all(step.reasoning.continue_logits[i] == (1 if i == 0 else -1)))
        sum(v[self.valid].sum() for v in step.reasoning.continue_logits).backward()
        self.assertTrue(torch.all(offset.grad == self.valid.sum()))

    def test_amended_logits_respect_force_limits_and_tensor_contract(self):
        def stop(logits, draft, valid, iteration):
            return -torch.ones_like(logits)

        forced = self.observe(valid=self.valid, amend_decision=stop, force_revisions=True, max_revisions=2)
        self.assertTrue(torch.equal(forced.reasoning.depth, self.valid.long() * 2))
        self.assertTrue(all(torch.all(v == -1) for v in forced.reasoning.continue_logits))
        zero = self.observe(max_revisions=0, amend_decision=lambda *args: self.fail("unexpected decision"))
        self.assertEqual(zero.reasoning.continue_logits, ())
        for callback in (lambda v, *_: v.double(), lambda v, *_: v[:, :1], lambda v, *_: v.to("meta")):
            with self.assertRaisesRegex(ValueError, "amend_decision"):
                self.observe(amend_decision=callback)
