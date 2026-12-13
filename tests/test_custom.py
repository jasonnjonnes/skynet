"""Exercise the custom architecture on a small instance of the same model."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

try:
    import torch
    import safetensors
except ImportError:
    torch = None

try:
    import tokenizers
except ImportError:
    tokenizers = None


@unittest.skipIf(torch is None, "PyTorch and Safetensors are optional")
class CustomTests(unittest.TestCase):
    def test_full_configuration_has_27b_parameters_and_sparse_routing(self):
        from serna.custom_io import inspect

        report = inspect("full")
        self.assertGreaterEqual(report["parameters"], 2_700_000_000)
        self.assertLess(report["parameters"], 2_800_000_000)
        self.assertEqual(len(report["regions"]), 6)
        self.assertEqual(report["groups_per_region"], 8)

    def test_recurrence_and_routing_are_causal(self):
        from serna.custom import CustomSerena, Event, SerenaConfig

        torch.manual_seed(3)
        model = CustomSerena(SerenaConfig.tiny())
        initial = model.initial_state(1)
        kind = torch.tensor([Event.MESSAGE])
        left = model.observe(torch.tensor([[1, 7, 9]]), kind, initial)
        right = model.observe(torch.tensor([[1, 7, 10]]), kind, initial)
        # Sparse batches can change GEMM rounding when later tokens fire different groups.
        torch.testing.assert_close(left.hidden[:, :2], right.hidden[:, :2], rtol=1e-5, atol=2e-6)
        left.hidden[:, :2, 0].sum().backward()
        self.assertEqual(model.tokens.weight.grad[9].count_nonzero().item(), 0)
        self.assertGreater(model.tokens.weight.grad[7].count_nonzero().item(), 0)
        torch.testing.assert_close(left.activity[:, :2], right.activity[:, :2])
        self.assertFalse(torch.equal(left.activity[:, 2] > 0, right.activity[:, 2] > 0))
        self.assertFalse(hasattr(model, "skill_router"))

    def test_local_firing_controls_execution_and_feedback(self):
        from serna.custom import CustomSerena, Event, SerenaConfig

        torch.manual_seed(7)
        model = CustomSerena(SerenaConfig.tiny())
        tokens = torch.tensor([[1, 2, 3], [4, 5, 6]])
        events = torch.full((2,), Event.MESSAGE)
        initial = model.initial_state(2)
        normal = model.observe(tokens, events, initial)
        isolated = model.observe(tokens, events, initial, communicate=False)
        torch.testing.assert_close(normal.activity[:, :, 0, 0], isolated.activity[:, :, 0, 0])
        self.assertFalse(torch.equal(normal.activity[:, :, 0, 1], isolated.activity[:, :, 0, 1]))
        seen = []
        hooks = [unit.register_forward_hook(lambda _, inputs, out: seen.append(len(out)))
                 for block in model.blocks for unit in block.skills]
        try:
            replay = model.observe(tokens, events, initial, replay=normal.activity.detach())
            torch.testing.assert_close(normal.hidden, replay.hidden)
            self.assertEqual(sum(seen), normal.activity.count_nonzero().item())
            seen.clear()
            silent = model.observe(tokens, events, initial, silenced=torch.ones((6, 3), dtype=torch.bool))
            self.assertEqual(seen, [])
            self.assertEqual(silent.activity.count_nonzero().item(), 0)
        finally:
            for hook in hooks:
                hook.remove()

    def test_signed_feedback_is_bounded_session_local_and_reversible(self):
        from serna.custom import CustomSerena, Event, SerenaConfig

        torch.manual_seed(19)
        model = CustomSerena(SerenaConfig.tiny())
        tokens = torch.tensor([[1, 2, 3]]).expand(3, -1)
        original = model.observe(tokens, torch.full((3,), Event.MESSAGE), model.initial_state(3)).state
        snapshot = original.snapshot()
        changed = model.apply_feedback(original, [1.0, -1.0, 0.0])
        self.assertGreater(changed.plasticity[0].abs().sum().item(), 0)
        torch.testing.assert_close(changed.plasticity[0], -changed.plasticity[1])
        self.assertEqual(changed.plasticity[2].count_nonzero().item(), 0)
        self.assertEqual(original.plasticity.count_nonzero().item(), 0)
        torch.testing.assert_close(model.apply_feedback(changed, [1, 1, 1]).plasticity, changed.plasticity)
        with self.assertRaises(ValueError):
            model.apply_feedback(changed, [1, float("nan"), 0])
        continued = model.idle(changed)
        self.assertFalse(torch.equal(continued.hidden, model.idle(original).hidden))
        self.assertTrue(torch.equal(continued.state.fast_weights, changed.fast_weights))
        self.assertTrue(torch.equal(model.idle(model.restore(snapshot)).hidden, model.idle(original).hidden))
        self.assertTrue(torch.equal(model.idle(model.restore(changed.snapshot())).hidden, continued.hidden))

    def test_legacy_checkpoint_loads_original_graph_and_state(self):
        import json
        from dataclasses import asdict
        from safetensors.torch import save_file
        from serna.custom import LegacySerena, SerenaConfig
        from serna.custom_io import load_checkpoint

        model = LegacySerena(SerenaConfig.tiny())
        with TemporaryDirectory() as directory:
            root = Path(directory)
            weights = model.state_dict()
            save_file(weights, root / "model-001.safetensors")
            (root / "config.json").write_text(json.dumps({"format": "serena-recurrent-v1",
                                                         "config": asdict(model.config)}))
            (root / "model.safetensors.index.json").write_text(json.dumps({
                "weight_map": dict.fromkeys(weights, "model-001.safetensors")}))
            restored, _ = load_checkpoint(root, "cpu")
            tokens = torch.tensor([[1, 3, 5]])
            event = torch.tensor([0])
            state = model.initial_state(1)
            expected = model.observe(tokens, event, state)
            actual = restored.observe(tokens, event, restored.restore(state.snapshot()))
            torch.testing.assert_close(expected.hidden, actual.hidden)

    def test_probe_keeps_unseen_words_and_scores_at_the_answer_boundary(self):
        from serna.reading import Question
        from serna.regional_probe import encode, words

        examples = [Question("Ben went home.", "Where?", ("Home",)),
                    Question("Ben left.", "Where was Ben?", ("Home",))]
        vocab = {w: i + 2 for i, w in enumerate(sorted(set(words(examples[0].prompt))))}
        inputs, answers = encode(examples, vocab)
        self.assertIn(len(vocab) + 2, inputs[1].tolist())
        for row, example in zip(inputs, examples):
            length = int((row != 0).sum())
            self.assertEqual(length, 1 + len(words(example.prompt)))
            self.assertEqual(row[length - 1].item(), vocab[":"])
        self.assertEqual(answers.tolist(), [vocab["home"]] * 2)

    def test_architecture_probe_replays_original_training_batches(self):
        from unittest.mock import patch
        from serna.custom import CustomSerena, SerenaConfig
        from serna.regional_probe import run

        # Recreate the draw order of the original 1,500-step experiment.
        torch.manual_seed(7)
        CustomSerena(SerenaConfig.tiny())
        expected = [torch.randint(2400, (24,)) for _ in range(2)]
        sample = torch.randint
        draws = []

        def record(*args, **kwargs):
            batch = sample(*args, **kwargs)
            draws.append(batch)
            return batch

        with patch("serna.regional_probe.torch.randint", side_effect=record):
            for legacy in (False, True):
                draws.clear()
                report = run(steps=2, legacy=legacy)
                self.assertEqual(report["questions"], 96)
                self.assertEqual(report["vocabulary"], 71)
                self.assertEqual(len(draws), len(expected))
                for seen, reference in zip(draws, expected):
                    torch.testing.assert_close(seen, reference)

    def test_homeostasis_can_revive_inactive_groups_and_excludes_padding(self):
        from serna.custom import CustomSerena, Event, SerenaConfig

        torch.manual_seed(9)
        model = CustomSerena(SerenaConfig.tiny())
        with torch.no_grad():
            model.blocks[0].dendrites.zero_()
        events = torch.tensor([Event.SPEECH])
        initial = model.initial_state(1)
        tokens = torch.tensor([[1, 3, 2, 0, 0]])
        padded = model.observe(tokens, events, initial, valid=tokens != 0)
        compact = model.observe(tokens[:, :3], events, initial)
        torch.testing.assert_close(padded.routing_loss, compact.routing_loss)
        self.assertEqual(padded.activity[:, :, 0].count_nonzero().item(), 0)
        padded.routing_loss.backward()
        # Positive gradient makes gradient descent lower the inactive thresholds.
        self.assertTrue((model.blocks[0].threshold.grad > 0).all())

    def test_parallel_recurrence_matches_serial_with_carried_state(self):
        from serna.custom import recurrent_scan

        generator = torch.Generator().manual_seed(7)
        source = torch.randn(3, 37, 8, generator=generator)
        previous = torch.randn(3, 8, generator=generator)
        decay = torch.linspace(0.1, 0.999, 8)
        expected = []
        state = previous
        for value in source.unbind(dim=1):
            state = state * decay + value * (1 - decay)
            expected.append(state)
        torch.testing.assert_close(recurrent_scan(source, decay, previous), torch.stack(expected, dim=1))

    def test_later_outcomes_train_the_online_writer(self):
        from serna.custom import Action, CustomSerena, Event, SerenaConfig

        torch.manual_seed(4)
        model = CustomSerena(SerenaConfig.tiny())
        batch = torch.tensor([[1, 7], [1, 12]])
        action = torch.tensor([Action.INVESTIGATE, Action.REFLECT])
        start = model.observe(batch, torch.full((2,), Event.MESSAGE), model.initial_state(2), action_override=action)
        following = model.observe(batch + 2, torch.full((2,), Event.OUTCOME), start.state)
        losses = model.training_losses(start, following, chosen_action=action,
                                       verified_progress=torch.tensor([0, 1]), next_tokens=batch + 1)
        later_language = model.speech_logits(following.hidden).square().mean()
        (sum(losses.values()) + later_language).backward()
        for parameter in (model.write_gate.weight, model.memory_value.weight, model.blocks[0].dendrites, model.blocks[0].threshold):
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(parameter.grad.abs().sum().item(), 0)

    def test_initialized_checkpoint_runs_and_restores_state(self):
        from serna.custom_io import initialize, smoke

        with TemporaryDirectory() as directory:
            path = Path(directory) / "tiny"
            initialize(path, size="tiny", seed=7)
            report = smoke(path, device="cpu")
        self.assertTrue(report["passed"], report)
        self.assertEqual(report["training_steps"], 0)

    @unittest.skipIf(tokenizers is None, "Tokenizers is optional")
    def test_language_weights_reload_with_the_same_continuations(self):
        from serna.custom_io import initialize
        from serna.language import PROMPTS, sample_language, train_language

        with TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint, run = root / "tiny", root / "language"
            training, validation = root / "train.txt", root / "validation.txt"
            training.write_text("Once upon a time, a cat ran home.\nOne day, a little girl saw a cat.\n", encoding="utf-8")
            validation.write_text("One day, a cat went to sleep.\n", encoding="utf-8")
            initialize(checkpoint, size="tiny", seed=7)
            report = train_language(checkpoint, training, validation, run, steps=2, length=16,
                                    batch_size=2, vocab_size=272, learning_rate=0.002,
                                    device="cpu", seed=7, evaluation_windows=8)
            reloaded = sample_language(checkpoint, run, PROMPTS, new_tokens=24, device="cpu")
        self.assertGreater(report["training_tokens"], 0)
        rates = report["activation_by_task"]["story"]["region_rates"]
        self.assertEqual(len(rates), 6)
        self.assertTrue(all(0 <= rate <= 1 for rate in rates.values()))
        self.assertEqual(report["after_samples"], reloaded["samples"])

    @unittest.skipIf(tokenizers is None, "Tokenizers is optional")
    def test_batched_writer_probe_matches_single_example_control(self):
        from types import SimpleNamespace
        from serna.compare_tasks import assess
        from serna.custom import CustomSerena, LegacySerena, SerenaConfig
        from serna.custom_io import fit_tokenizer
        from serna.reading import paired_curriculum
        from serna.writer_probe import compare_writer

        _, held = paired_curriculum(7, pairs=5, training_pairs=0)
        with TemporaryDirectory() as directory:
            corpus = Path(directory) / "examples.txt"
            corpus.write_text("\n".join(q.prompt for q in held), encoding="utf-8")
            path = Path(directory) / "tokenizer.json"
            fit_tokenizer([corpus], path, vocab_size=272)
            tokenizer = tokenizers.Tokenizer.from_file(str(path))
        for cls in (CustomSerena, LegacySerena):
            torch.manual_seed(7)
            model = cls(SerenaConfig.tiny()).eval()
            trainer = SimpleNamespace(model=model, held_out=held, tokenizer=tokenizer,
                                      vocabulary=tokenizer.get_vocab_size(), pad=tokenizer.token_to_id("<pad>"))
            batched = assess(trainer)
            single = compare_writer(model, tokenizer, held, min_gain=0.001)
            self.assertEqual(batched["exact_score_rollbacks"], len(held))
            for key, previous in (("off", "off"), ("live", "on"), ("proposal", "proposed"),
                                  ("learned_gate", "learned")):
                torch.testing.assert_close(torch.tensor(batched["losses"][key]),
                                           torch.tensor([row[previous] for row in single["trials"]]))
            # A paired swap reverses the two scored targets in the memory-only branch.
            torch.testing.assert_close(torch.tensor(batched["losses"]["swapped"]),
                                       torch.tensor(batched["losses"]["memory_only"]).view(-1, 2, 2)
                                       .flip((1, 2)).view(-1, 2))

    @unittest.skipIf(tokenizers is None, "Tokenizers is optional")
    def test_live_writer_rollback_reproduces_control_logits(self):
        from serna.custom import CustomSerena, SerenaConfig
        from serna.custom_io import fit_tokenizer
        from serna.reading import paired_curriculum
        from serna.writer_probe import compare_writer

        _, held_out = paired_curriculum(7, pairs=2, training_pairs=0)
        with TemporaryDirectory() as directory:
            corpus = Path(directory) / "corpus.txt"
            corpus.write_text("\n".join(item.prompt for item in held_out), encoding="utf-8")
            tokenizer_path = Path(directory) / "tokenizer.json"
            fit_tokenizer([corpus], tokenizer_path, vocab_size=272)
            tokenizer = tokenizers.Tokenizer.from_file(str(tokenizer_path))

        torch.manual_seed(7)
        model = CustomSerena(SerenaConfig.tiny()).eval()
        result = compare_writer(model, tokenizer, held_out, min_gain=100.0)
        self.assertTrue(result["passed"], result)
        self.assertEqual(result["successful_writes"], 4)
        self.assertEqual(result["exact_rollbacks"], 4)
        self.assertEqual(result["kept"], 0)
        self.assertEqual(result["scores"]["off"], result["scores"]["verified"])

    def test_reading_targets_supervise_only_the_answer(self):
        from serna.reading import Question, question_batch

        questions = [(Question("A", "B", ("C",)), [1, 6, 7], [9, 2]),
                     (Question("D", "E", ("F",)), [1, 3], [4, 2])]
        inputs, targets = question_batch(questions, pad=0, device="cpu")
        self.assertEqual(inputs.tolist(), [[1, 6, 7, 9], [1, 3, 4, 0]])
        self.assertEqual(targets.tolist(), [[0, 0, 9, 2], [0, 4, 2, 0]])

    @unittest.skipIf(tokenizers is None, "Tokenizers is optional")
    def test_language_training_can_interleave_and_reload_writer_updates(self):
        from unittest.mock import patch

        from serna.custom_io import initialize, load_checkpoint
        from serna.language import _apply_language_weights, train_language
        from serna.reading import paired_curriculum
        from serna.writer_training import _episodes

        def short_evaluation(tokenizer, seed, batch_size):
            batches, _ = _episodes(tokenizer, seed, batch_size)
            _, held_out = paired_curriculum(seed, pairs=2, training_pairs=0)
            return batches, held_out

        with TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint, output = root / "tiny", root / "combined"
            training, validation = root / "train.txt", root / "validation.txt"
            training.write_text("Once upon a time, a cat ran home.\nA girl saw a cat.\n", encoding="utf-8")
            validation.write_text("One day, a cat went to sleep.\n", encoding="utf-8")
            initialize(checkpoint, size="tiny", seed=7)
            starting, _ = load_checkpoint(checkpoint, "cpu")
            with patch("serna.writer_training._episodes", side_effect=short_evaluation):
                report = train_language(checkpoint, training, validation, output, steps=2, length=16, batch_size=2,
                                        vocab_size=272, learning_rate=0.002, device="cpu", seed=7,
                                        evaluation_windows=8, writer_every=1)
            trained, _ = load_checkpoint(checkpoint, "cpu")
            _apply_language_weights(trained, output)
            self.assertEqual(report["writer_training"]["steps"], 2)
            self.assertEqual(report["writer_training"]["after"]["exact_rollbacks"], 4)
            self.assertFalse(torch.equal(starting.write_gate.bias.float(), trained.write_gate.bias))
            self.assertFalse(torch.equal(starting.tokens.weight.float(), trained.tokens.weight))

    @unittest.skipIf(tokenizers is None, "Tokenizers is optional")
    def test_fresh_experience_restores_only_memory_and_swaps_it_as_a_control(self):
        from unittest.mock import patch

        from safetensors.torch import load_file
        from serna import experience
        from serna.custom import CustomSerena, SerenaConfig
        from serna.custom_io import fit_tokenizer

        cases = experience.EXPERIENCES[:2]
        identity = {"base_id": "tiny", "overlay_id": "fixture", "fixture_id": "pairs"}
        with TemporaryDirectory() as directory:
            root = Path(directory)
            corpus, tokenizer_path, artifact = root / "corpus.txt", root / "tokenizer.json", root / "run"
            corpus.write_text("\n".join(case.fact for case in cases), encoding="utf-8")
            fit_tokenizer([corpus], tokenizer_path, vocab_size=272)
            tokenizer = tokenizers.Tokenizer.from_file(str(tokenizer_path))
            model = CustomSerena(SerenaConfig.tiny()).eval()
            with patch.object(experience, "EXPERIENCES", cases), patch.object(
                experience, "_load", return_value=(model, tokenizer, identity)
            ):
                experience.record_experience(root, root, artifact, device="cpu")
                bank = load_file(artifact / "memory.safetensors")
                self.assertEqual(set(bank), {"fast_weights"})
                captured = []

                def generate(model, tokenizer, prompts, *, states=None):
                    captured.append((prompts, states))
                    return [""] * len(prompts)

                with patch.object(experience, "_decode", side_effect=generate):
                    result = experience.test_experience(root, root, artifact, device="cpu")
            self.assertEqual(result["cases"], 2)
            question_only = [experience._prompt(case.question) for case in cases]
            self.assertEqual([prompts for prompts, _ in captured[:3]], [question_only] * 3)
            self.assertIsNone(captured[0][1])
            for index, state in enumerate(captured[1][1]):
                torch.testing.assert_close(state.fast_weights[0], bank["fast_weights"][index])
                for field in (state.recurrence, state.subconscious, state.expected):
                    self.assertEqual(torch.count_nonzero(field).item(), 0)
                torch.testing.assert_close(captured[2][1][index].fast_weights[0], bank["fast_weights"][index ^ 1])
            self.assertIn(cases[0].fact, captured[3][0][0])

    @unittest.skipIf(tokenizers is None, "Tokenizers is optional")
    def test_editor_branch_matches_a_direct_low_rank_projection_edit(self):
        from dataclasses import replace

        from serna.custom import CustomSerena, Event, SerenaConfig
        from serna.edit_training import CoreEditor

        torch.manual_seed(7)
        model = CustomSerena(replace(SerenaConfig.tiny(), layers=4)).eval()
        editor = CoreEditor(model, rank=3).eval()
        tokens = torch.tensor([[1, 7, 9]])
        events = torch.tensor([Event.SPEECH])
        state = model.initial_state(1)
        bank = editor.banks[0]
        with torch.no_grad():
            bank[1].weight.normal_(std=0.01)
            untouched = model.observe(tokens, events, state, update_memory=False).hidden
            control = model.observe(tokens, events, state, update_memory=False,
                                    core_edits=editor.edits(torch.tensor([-1]))).hidden
            candidate = model.observe(tokens, events, state, update_memory=False,
                                      core_edits=editor.edits(torch.tensor([0]))).hidden
            projection = model.blocks[editor.layers[0]].output
            projection.weight.add_(bank[1].weight @ bank[0].weight)
            direct = model.observe(tokens, events, state, update_memory=False).hidden
        torch.testing.assert_close(untouched, control, rtol=0, atol=0)
        torch.testing.assert_close(candidate, direct)
        self.assertGreater((candidate - untouched).abs().max().item(), 0)

    @unittest.skipIf(tokenizers is None, "Tokenizers is optional")
    def test_editor_selection_features_are_causal(self):
        from dataclasses import replace

        from serna.custom import CustomSerena, SerenaConfig
        from serna.edit_training import CoreEditor, compare_candidates

        torch.manual_seed(7)
        model = CustomSerena(replace(SerenaConfig.tiny(), layers=4)).eval()
        editor = CoreEditor(model, rank=3).eval()
        inputs = torch.tensor([[1, 8, 9], [1, 8, 10]])
        targets = torch.tensor([[0, 9, 2], [0, 10, 2]])
        _, _, features, addresses = compare_candidates(model, editor, inputs, targets, pad=0,
                                                        vocabulary=model.config.vocab_size)
        torch.testing.assert_close(features[0], features[1])
        torch.testing.assert_close(addresses[0], addresses[1])

    @unittest.skipIf(tokenizers is None, "Tokenizers is optional")
    def test_controller_update_trains_the_selector_without_stepping_the_core_or_banks(self):
        from dataclasses import replace

        from serna.custom import CustomSerena, SerenaConfig
        from serna.edit_training import CoreEditor, Trainer
        from serna.skill_tasks import Example

        tokenizer = tokenizers.Tokenizer(tokenizers.models.BPE(
            vocab={"<pad>": 0, "<bos>": 1, "<eos>": 2, "<unk>": 3}, merges=[], unk_token="<unk>",
        ))
        torch.manual_seed(7)
        model = CustomSerena(replace(SerenaConfig.tiny(), layers=4)).eval()
        editor = CoreEditor(model, rank=3)
        streams = {"math": [(Example("question", "answer"), [1, 8], [2])]}
        trainer = Trainer(model, editor, streams, tokenizer, batch_size=1, seed=7)
        core_before = model.blocks[-1].output.weight.detach().clone()
        bank_before = editor.banks[0][1].weight.detach().clone()
        selector_before = editor.utility.bias.detach().clone()
        trainer.advance("controller", "math")
        torch.testing.assert_close(model.blocks[-1].output.weight, core_before, rtol=0, atol=0)
        torch.testing.assert_close(editor.banks[0][1].weight, bank_before, rtol=0, atol=0)
        self.assertFalse(torch.equal(editor.utility.bias, selector_before))
        self.assertEqual(trainer.outcomes["math"], 1)
