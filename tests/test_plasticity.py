import copy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from serna.custom import CustomSerena, Event, SerenaConfig
from serna.learning import LanguageUpdate
from serna.plasticity import GroupBudget, Replay, save_groups, load_groups
from serna.writer_training import _useful


class RegionalLearningTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        torch.set_num_threads(2)
        self.model = CustomSerena(SerenaConfig.tiny())

    def test_grouped_values_and_selected_gradients(self):
        self.model.requires_grad_(False)
        block = self.model.blocks[0]
        block.skills[0].requires_grad_(True)
        fast = copy.deepcopy(self.model)
        fast.enable_batched()
        x = torch.randn(2, 5, 6, 8, requires_grad=True)
        y = x.detach().clone().requires_grad_()
        activity = torch.rand(2, 5, 6, 3)
        activity[activity < 0.5] = 0
        activity[:, :, 0, 0] = 1
        left = block.recruit(x, None, activity)[0]
        right = fast.blocks[0].recruit(y, None, activity)[0]
        torch.testing.assert_close(left, right)
        left.square().sum().backward()
        right.square().sum().backward()
        torch.testing.assert_close(x.grad, y.grad)
        for i in (0, 2):
            a = block.skills[0][i].weight.grad
            b = fast.blocks[0].skills[0][i].weight.grad
            torch.testing.assert_close(a, b)
            self.assertIsNone(fast.blocks[0].skills[1][i].weight.grad)

    def test_sparse_grouped_projection_preserves_activity_and_weight_gradients(self):
        from serna import grouped
        self.model.requires_grad_(False)
        block = self.model.blocks[0]
        for i in (0, 4, 17):
            block.skills[i].requires_grad_(True)
        fast = copy.deepcopy(self.model)
        fast.enable_batched()
        x = torch.randn(2, 65, 6, 8, requires_grad=True)
        y = x.detach().clone().requires_grad_()
        # Uneven group lengths, including a completely silent trainable group.
        excitation = torch.full((2, 65, 6, 3), -1.)
        excitation[:, :, 0, 0] = 0.75
        excitation[0, 5:18, 1, 1] = 0.8
        excitation[1, 7, 5, 0] = 0.5
        excitation.requires_grad_()
        other = excitation.detach().clone().requires_grad_()
        left = block.recruit(x, None, excitation.relu())[0]
        with patch.object(grouped, "_project", wraps=grouped._project) as project:
            right = fast.blocks[0].recruit(y, None, other.relu())[0]
            self.assertEqual(project.call_args.args[0].size(0), 130 + 13 + 1)
        torch.testing.assert_close(left, right)
        gradient = torch.randn_like(left)
        left.backward(gradient)
        right.backward(gradient)
        torch.testing.assert_close(x.grad, y.grad)
        torch.testing.assert_close(excitation.grad, other.grad)
        for i in (0, 4):
            for j in (0, 2):
                torch.testing.assert_close(block.skills[i][j].weight.grad,
                                           fast.blocks[0].skills[i][j].weight.grad)
        for j in (0, 2):
            self.assertEqual(fast.blocks[0].skills[17][j].weight.grad.count_nonzero(), 0)
        self.assertIsNone(fast.blocks[0].skills[15][0].weight.grad)
        silent = grouped.grouped_signal(fast.blocks[0], y, torch.zeros_like(other))
        self.assertEqual(silent.count_nonzero(), 0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_parallel_cuda_matches_batched_bf16(self):
        from serna import grouped
        from serna.custom import RegionalBlock
        if torch.cuda.get_device_capability() != (8, 6):
            self.skipTest("Optimized path targets compute capability 8.6")
        with torch.device("meta"):
            block = RegionalBlock(SerenaConfig())
        block = block.bfloat16().to_empty(device="cuda").requires_grad_(False)
        for i, unit in enumerate(block.skills):
            unit[0].weight.normal_(std=0.04)
            unit[2].weight.normal_(std=0.04)
            if i in (0, 1, 47):
                unit.requires_grad_()
        grouped.pack(block)
        kernel = block.parallel_glu
        if kernel is None:
            self.skipTest("Triton unavailable")
        block.plastic_indices = (0, 1, 47)
        x = torch.randn(2, 65, 6, 256, device="cuda", requires_grad=True)
        scores = torch.randn(2, 65, 6, 8, device="cuda")
        scores[..., 0, 0] = 1.
        scores[..., 0, 1] = -1.
        scores.requires_grad_()
        dy = torch.randn_like(x)

        def run(implementation):
            block.parallel_glu = implementation
            block.zero_grad(set_to_none=True)
            x.grad = scores.grad = None
            y = grouped.grouped_signal(block, x, scores.relu())
            y.backward(dy)
            return [y.detach(), x.grad, scores.grad] + [
                p.grad for p in block.skills.parameters() if p.requires_grad]

        with patch.object(grouped, "use_compact", return_value=False):
            reference = run(None)
        actual = run(kernel)
        for lhs, rhs in zip(actual, reference):
            error = (lhs.float()-rhs.float()).norm()
            self.assertLessEqual(float(error), 0.005 * float(rhs.float().norm()))
        with torch.no_grad():
            silent = grouped.grouped_signal(block, x, torch.zeros_like(scores))
            self.assertEqual(int(silent.count_nonzero()), 0)

    def test_active_vocabulary_preserves_tying_and_full_checkpoint(self):
        reference = copy.deepcopy(self.model)
        original = self.model.tokens
        saved = original.weight.detach().clone()
        full = LanguageUpdate(reference, 0.002, groups=0)
        reduced = LanguageUpdate(self.model, 0.002, vocabulary=64, groups=0)
        self.assertEqual(reduced.active_tokens.weight.data_ptr(), original.weight.data_ptr())
        for _ in range(2):
            x = torch.randint(1, 64, (3, 10))
            y = x.roll(-1, 1)
            self.assertAlmostEqual(full.update(x, y, 64, 0), reduced.update(x, y, 64, 0), places=5)
            self.assertIs(self.model.tokens, original)
            torch.testing.assert_close(original.weight[:64], reference.tokens.weight[:64])
            torch.testing.assert_close(original.weight[64:], saved[64:], rtol=0, atol=0)
        self.assertFalse(torch.equal(saved[:64], original.weight[:64]))
        self.assertIsNone(original.weight.grad)
        opt = reduced.optimizer.state[reduced.active_tokens.weight]
        self.assertEqual(opt["exp_avg"].shape, (64, self.model.config.width))
        self.assertEqual(self.model.state_dict()["tokens.weight"].shape, saved.shape)
        reduced.trainable(False)
        self.assertFalse(reduced.active_tokens.weight.requires_grad)
        reduced.trainable(True)
        with self.assertRaisesRegex(ValueError, "Vocabulary changed"):
            reduced.update(x, y, 63, 0)
        with self.assertRaisesRegex(ValueError, "No supervised"):
            reduced.update(x, torch.zeros_like(y), 64, 0)
        self.assertIs(self.model.tokens, original)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_channel_scan_with_strided_input_and_gradients(self):
        if torch.cuda.get_device_capability() != (8, 6):
            self.skipTest("Optimized path targets compute capability 8.6")
        try:
            import triton
        except ImportError:
            self.skipTest("Triton unavailable")
        if int(triton.__version__.split(".")[0]) < 3:
            self.skipTest("Triton 3 required")
        from serna.custom import recurrent_scan
        for b, t, dtype in ((2, 1, torch.float32), (4, 64, torch.bfloat16), (1, 192, torch.bfloat16)):
            x = torch.randn(b, t, 256, device="cuda", dtype=dtype)[:, :, :128].requires_grad_()
            p = torch.randn(b, 128, device="cuda", requires_grad=True)
            d = torch.linspace(0.1, 0.999, 128, device="cuda", requires_grad=True)
            y = recurrent_scan(x, d, p)
            z = recurrent_scan(x, d, p, fused=True)
            torch.testing.assert_close(z, y, atol=2e-6, rtol=2e-5)
            g = torch.randn(b, t, 256, device="cuda")[:, :, 1::2]
            for ref, new in zip(torch.autograd.grad(y, (x, d, p), g),
                                torch.autograd.grad(z, (x, d, p), g)):
                self.assertLess(float((new.float()-ref.float()).norm()),
                                5e-4 * float(ref.float().norm()) + 1e-5)

    def test_question_swaps_change_only_the_question_and_target(self):
        from serna.reading import paired_curriculum
        from serna.region_audit import question_swaps
        _, held = paired_curriculum(73, training_pairs=0)
        questions = list(question_swaps(held))
        self.assertEqual(len(questions), 64)
        for a, b in zip(questions[::2], questions[1::2]):
            self.assertEqual(a.passage, b.passage)
            self.assertNotEqual(a.answers, b.answers)
            self.assertEqual(sum(x != y for x, y in zip(a.question.split(), b.question.split())), 1)

    @torch.no_grad()
    def test_speech_feedback_is_local_and_keeps_writer_state(self):
        from dataclasses import replace
        from serna.custom import SPEECH_FEEDBACK_GAIN
        model = self.model.eval()
        events = torch.tensor([Event.SPEECH, Event.MESSAGE, Event.TICK, Event.OUTCOME])
        x = torch.randint(1, 64, (4, 12))
        initial = model.initial_state(4)
        prefix = model.observe(x, events, initial)
        old = model.observe(x, events, initial, handoff="legacy")
        torch.testing.assert_close(prefix.hidden, old.hidden)
        state = prefix.state
        saved = copy.deepcopy(state)
        normal = model.observe(x, events, state)
        legacy = model.observe(x, events, state, handoff="legacy")
        reduced = replace(state, expected=state.expected * SPEECH_FEEDBACK_GAIN,
                          subconscious=state.subconscious * SPEECH_FEEDBACK_GAIN)
        control = model.observe(x, events, reduced, handoff="direct")
        torch.testing.assert_close(normal.hidden[0], control.hidden[0])
        self.assertFalse(torch.allclose(normal.hidden[0], legacy.hidden[0]))
        torch.testing.assert_close(normal.editor_context, legacy.editor_context)
        torch.testing.assert_close(normal.hidden[1:], legacy.hidden[1:])
        for name, value in vars(state).items():
            torch.testing.assert_close(value, getattr(saved, name))
        with self.assertRaisesRegex(ValueError, "Unknown regional"):
            model.observe(x, events, state, handoff="invalid")

    def test_prediction_input_only_learns_with_a_previous_event(self):
        from serna.language import _logits
        model = self.model.train()
        x = torch.randint(1, 64, (2, 12))
        with torch.no_grad():
            state = model.observe(x, torch.full((2,), Event.SPEECH), model.initial_state(2)).state
        weights = model.prediction_input.weight
        for previous in (None, state):
            logits = _logits(model, x, 64, state=previous)
            gradient, = torch.autograd.grad(logits.square().mean(), weights)
            self.assertEqual(bool(gradient.any()), previous is not None)

    def test_handoff_does_not_change_model_or_suffix_targets(self):
        from serna.region_audit import handoff
        tokenizer = unittest.mock.Mock()
        tokenizer.get_vocab_size.return_value = 64
        tokenizer.token_to_id.return_value = 0
        x = torch.randint(1, 64, (5, 17))
        x[0, 10:] = 0
        x[-1, 6:] = 0
        self.model.eval()
        weights = copy.deepcopy(self.model.state_dict())
        report = handoff(self.model, tokenizer, x)
        self.assertEqual(set(report), {"unbroken", "reset", "recurrence", "carry_no_memory", "carry",
                                       "legacy_carry", "recurrence_and_broadcast", "broadcast_only",
                                       "local_and_memory", "local_and_prediction", "local_and_subconscious",
                                       "soft_context", "speech_default"})
        for entry in report.values():
            self.assertEqual(entry["n"], int(x[:, 9:].ne(0).sum()))
        for name, param in self.model.state_dict().items():
            torch.testing.assert_close(param, weights[name], rtol=0, atol=0)

    def test_rotating_plasticity_and_overlay(self):
        pristine = copy.deepcopy(self.model)
        self.model.requires_grad_(False)
        self.model.enable_batched()
        learn = LanguageUpdate(self.model, 0.002, interval=1, sleep_every=0)
        initial = set(learn.budget.selected)
        x = torch.randint(1, 128, (2, 22))
        learn.update(x, x.roll(-1, 1), 272, 0)
        learn.update(x, x.roll(-1, 1), 272, 0)
        self.assertTrue(set(learn.budget.selected) - initial)
        self.assertGreater(learn.budget.stats()['modified'], 0)
        with TemporaryDirectory() as directory:
            save_groups(self.model, Path(directory))
            load_groups(pristine, Path(directory))
        for a, b in zip(self.model.blocks, pristine.blocks):
            for p, q in zip(a.skills.parameters(), b.skills.parameters()):
                torch.testing.assert_close(p, q, atol=0, rtol=0)

    def test_memory_is_content_sensitive_bounded_and_causal(self):
        m = self.model.eval()
        events = torch.full((2,), Event.SPEECH)
        state = m.initial_state(2)
        x = torch.tensor([[1, 4, 5, 6], [1, 4, 6, 5]])
        with torch.no_grad():
            cue = m.observe(x, events, state)
            self.assertFalse(torch.allclose(*cue.memory_address))
            self.assertFalse(torch.allclose(*cue.state.fast_weights))
            state.fast_weights[:] = cue.state.fast_weights[:1]
            out = m.observe(x, events, state)
            torch.testing.assert_close(*out.hidden[:, :2])
            state.fast_weights.normal_()
            tick = m.observe(x, events.fill_(Event.TICK), state)
            torch.testing.assert_close(tick.state.fast_weights, state.fast_weights)
            after = m.observe(x, events.fill_(Event.SPEECH), state)
            slot = after.state.fast_weights[torch.arange(2), after.skill]
            self.assertTrue((slot.norm(dim=(-1, -2)) < 1.00001).all())

    def test_writer_rejects_nonspecific_or_blank_improvement(self):
        off = torch.ones(2, 2)
        blank = torch.tensor([True, False])
        self.assertFalse(_useful(off, off - 0.1, ~blank).any())
        scores = torch.tensor([[0.7, 1.0], [0.8, 1.0]])
        self.assertEqual(_useful(off, scores, blank).tolist(), [False, True])

    def test_sleep_accepts_positive_net_transfer_despite_anchor_decline(self):
        budget = GroupBudget(self.model, 4, .002)
        replay = Replay(8)
        for i in range(3):
            replay.add(torch.tensor([1, i+2]), torch.tensor([3, 5]), 3., "story")
        # The separate transfer and anchor probes gain 0.6 and lose 0.2.
        # Keep a nonzero target gradient to exercise real weight writes.
        before = [m.detach().clone() for _, m in budget.master]
        values = iter((1., 1., 1., .9, .4, 1.2))
        def scripted_loss(logits, *args, **kwargs):
            return logits.sum() - logits.sum().detach() + next(values)
        with patch("serna.plasticity.F.cross_entropy", side_effect=scripted_loss):
            replay.consolidate(budget, 64, 272, 0)
        event = replay.events[-1]
        self.assertTrue(event["accepted"])
        self.assertAlmostEqual(event["held_out_gain"], .4, places=5)
        self.assertEqual(self.model.changed_groups, set(budget.selected))
        self.assertTrue(all(torch.equal(p, m) for p, m in budget.master))
        self.assertTrue(any(not torch.equal(m, old) for (_, m), old in zip(budget.master, before)))

    def test_sleep_rejects_net_regression_and_restores_weights(self):
        budget = GroupBudget(self.model, 4, 0.002)
        replay = Replay(7, capacity=3, interval=4)
        for i in range(4):
            replay.add(torch.tensor([1, i + 2]), torch.tensor([3, 5]), 3.0, 'story')
        self.assertEqual(len(replay.items), 3)
        self.assertTrue(replay.due(4, 1.0))
        saved = [p.detach().clone() for p, _ in budget.master]
        import serna.language as language
        actual = language._logits
        calls = []

        def destabilize(*args, **kwargs):
            logits = actual(*args, **kwargs)
            calls.append(1)
            if len(calls) == 6:
                logits[:, :, 3] -= 100
            return logits

        with patch('serna.language._logits', side_effect=destabilize):
            replay.consolidate(budget, 4, 272, 0)
        self.assertFalse(replay.events[-1]['accepted'])
        self.assertGreater(replay.events[-1]['after'][2], replay.events[-1]['before'][2])
        for expected, (p, master) in zip(saved, budget.master):
            self.assertTrue(torch.equal(expected, p) and torch.equal(expected, master))
        self.assertTrue(self.model.training)


    def test_timed_checkpoint_preserves_scores(self):
        import json
        from serna.custom_io import initialize
        from serna.language import train_language
        with TemporaryDirectory() as folder:
            root = Path(folder)
            initialize(root / "base", size="tiny", seed=7)
            train, valid = root / "train", root / "valid"
            train.write_text("The boy played at the park.\n")
            valid.write_text("A rabbit hopped into the garden.\n")
            report = train_language(root / "base", train, valid, root / "run", steps=None,
                                    hours=1e-8, length=16, batch_size=1, vocab_size=272, seed=7,
                                    learning_rate=0.001, device="cpu", evaluation_windows=4, quick_eval=True)
            checkpoint = next((root / "run-checkpoints").glob("step-*"))
            saved = json.loads((checkpoint / "report.json").read_text())
            self.assertEqual(saved["held_out"], report["after"])
            self.assertEqual(saved["regional_groups"], 4)
            self.assertTrue((checkpoint / "groups/index.json").exists())
