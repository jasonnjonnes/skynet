"""Tiny CPU integration tests for the regional chat, writer, and database."""
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from serna.__main__ import main
from serna.custom import Action, CustomSerena, Event, SerenaConfig
from serna.runtime import connect
from serna.speech_skills import SpeechSkills
from serna.studio import Studio, StudioError
from serna.studio_regional import RegionalChat


class Letters:
    def __init__(self):
        self.messages = []

    def token_to_id(self, token):
        return ["<pad>", "<bos>", "<eos>", "<unk>"].index(token)

    def encode(self, text, **kwargs):
        self.messages.append(text)
        return SimpleNamespace(ids=list(text.encode("ascii")))

    def decode(self, tokens, **kwargs):
        return "".join(chr(65 + t % 26) for t in tokens)


class RegionalStudioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.db = Path(temp.name) / "studio.sqlite3"
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(41)
            model = CustomSerena(SerenaConfig.tiny()).attach_verifier().eval().requires_grad_(False)
            model.verifier.ready.fill_(True)
            model.enable_batched()
            net = model.world_learner(128, bits=7).eval().requires_grad_(False)
            system = net.encoder.system
            net.writer = model.native_writer
            net.verifier.edit = model.verifier
            speech = SpeechSkills(system, "tiny", verifier=net.verifier)
            base = SimpleNamespace(core=model, system=system, net=net, speech=speech,
                                   tokenizer=Letters(), identity="test")
            self.chat = RegionalChat(base)
        self.choose(Action.WAIT)
        patcher = patch("serna.studio._regional_chat", return_value=self.chat)
        self.loader = patcher.start()
        self.addCleanup(patcher.stop)
        self.studio = Studio(None, self.db, 4)
        self.first = self.studio.create_session("Session")["id"]

    def choose(self, action):
        # Pin the action head alone. Speech, plasticity and verification stay live.
        head = self.chat.model.action_policy
        head.weight.zero_()
        head.bias.zero_()
        head.bias[action] = 100

    def learning(self):
        with closing(connect(self.db)) as db:
            return db.execute("SELECT * FROM learning").fetchone()

    def test_silent_turn_is_still_verified_learned_and_resumable(self):
        chat = self.chat
        self.assertTrue(self.studio.list_sessions()["needs_introduction"])
        writer = chat.system.optimizer
        with (patch.object(writer, "observe", wraps=writer.observe) as observe,
              patch.object(chat.verifier, "assess", wraps=chat.verifier.assess) as assess,
              patch.object(chat.skills, "recall", wraps=chat.skills.recall) as recall):
            turn = self.studio.send(self.first, "Your name is Serena.", 0)
        self.loader.assert_called_once_with(None)
        self.assertEqual(turn["reply"], "")
        self.assertEqual(observe.call_count, len(turn["message"]))
        self.assertEqual(assess.call_count, observe.call_count)
        self.assertTrue(recall.called)
        row = self.learning()
        self.assertEqual(row["introduction"], row["slow"])
        fresh = chat.resume(None, row["slow"])
        self.assertGreater(fresh.memory.slow.abs().sum().item(), 0)
        self.assertTrue(torch.equal(fresh.memory.fast, fresh.memory.slow))
        for name, value in fresh.tensors().items():
            if name not in ("writer.fast", "writer.slow"):
                self.assertFalse(value.any(), name)
        resumed = Studio(None, self.db, 4)
        self.assertFalse(resumed.list_sessions()["needs_introduction"])
        with patch.object(chat, "complete", wraps=chat.complete) as complete:
            resumed.send(self.first, "Hi", 1)
        previous = complete.call_args.args[1]
        self.assertGreater(previous.native.fast_weights.abs().sum().item(), 0)
        self.assertTrue(previous.monitor.any())
        second = resumed.create_session("Fresh")["id"]
        with patch.object(chat, "resume", wraps=chat.resume) as resume:
            resumed.send(second, "Bye", 0)
            self.assertIsNone(resume.call_args.args[0])
        self.assertEqual(chat.tokenizer.messages, ["Your name is Serena.", "Hi", "Bye"])
        self.assertEqual(self.learning()["introduction"], row["introduction"])
        self.assertNotEqual(self.learning()["slow"], row["slow"])
        self.assertEqual(self.learning()["revision"], 3)

    def test_gpu_gru_snapshot_widens_losslessly_and_other_fields_stay_strict(self):
        _, state = self.chat.complete("Hi", None, max_tokens=0)
        state.native.subconscious = state.native.subconscious.bfloat16()
        snapshot = self.chat.snapshot(state)
        restored = self.chat.restore(snapshot)
        torch.testing.assert_close(restored.native.subconscious,
                                   state.native.subconscious.float(),rtol=0,atol=0)
        self.chat.complete("Hello", restored, max_tokens=0)
        state.native.recurrence = state.native.recurrence.bfloat16()
        with self.assertRaisesRegex(ValueError,"native.recurrence"):
            self.chat.restore(self.chat.snapshot(state))

    def test_reply_is_not_treated_as_teacher_feedback(self):
        self.choose(Action.SPEAK)
        self.chat.eos = -1
        reply, state = self.chat.complete("Hi", None, max_tokens=3)
        self.assertEqual(len(reply), 3)
        self.assertEqual(int(state.counts.sum()), 2)
        self.assertTrue(state.memory.count.eq(2).all())
        restored = self.chat.restore(self.chat.snapshot(state))
        for key, value in state.tensors().items():
            self.assertTrue(torch.equal(value, restored.tensors()[key]), key)
        self.choose(Action.REFLECT)
        model = self.chat.model
        with patch.object(model, "observe", wraps=model.observe) as observe:
            reply, _ = self.chat.complete("A", restored, max_tokens=3)
        self.assertEqual(reply, "")
        self.assertEqual(int(observe.call_args.args[1]), Event.TICK)

    def test_failed_turn_and_foreign_weights_cannot_replace_memory(self):
        with patch.object(self.chat, "snapshot", side_effect=RuntimeError("failed inference")):
            with self.assertRaisesRegex(RuntimeError, "failed inference"):
                self.studio.send(self.first, "Hi", 0)
        self.assertIsNone(self.learning())
        self.studio.send(self.first, "Hi", 0)
        self.chat.identity = "different"
        with self.assertRaisesRegex(StudioError, "different model weights"):
            Studio(None, self.db, 4).send(self.first, "Next", 1)
        self.assertEqual(self.learning()["revision"], 1)

    def test_studio_cli_uses_custom_by_default_and_keeps_explicit_legacy(self):
        for args, expected in (([], (None, None)), (["--base", "regional"], (None, Path("regional"))),
                               (["--checkpoint", "legacy"], (Path("legacy"), None))):
            with patch("sys.argv", ["serna", "studio", *args]), patch("serna.studio.serve") as serve:
                self.assertEqual(main(), 0)
                self.assertEqual((serve.call_args.args[0], serve.call_args.kwargs["base_path"]), expected)
