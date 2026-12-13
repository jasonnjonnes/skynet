"""Verify that Serena starts empty and continues from the last saved turn."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from serna.studio import Studio, StudioError


class StudioTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.db = Path(temporary.name) / "studio.sqlite3"
        self.checkpoint = Mock()
        self.checkpoint.fingerprint.return_value = "checkpoint-1"
        self.core = Mock()
        self.core.complete.return_value = ("A reply.", "new cache")
        self.core.snapshot.return_value = b"saved cache"
        self.core.restore.return_value = "restored cache"
        patcher = patch("serna.studio.MatMulFreeCore", return_value=self.core)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.studio = Studio(self.checkpoint, self.db, max_tokens=24)
        self.session_id = self.studio.create_session("First session")["id"]

    def test_fresh_studio_restores_state_and_sends_only_the_new_turn(self):
        self.studio.send(self.session_id, "Your name is Serena.", 0)
        self.core.complete.assert_called_once_with("\nUser: Your name is Serena.\nAssistant:", None, max_tokens=24)
        resumed = Studio(self.checkpoint, self.db, max_tokens=24)
        resumed.send(self.session_id, "New input", 1)

        self.core.advance.assert_not_called()
        self.core.restore.assert_called_once_with(b"saved cache")
        self.core.complete.assert_called_with("\nUser: New input\nAssistant:", "restored cache", max_tokens=24)
        session = resumed.get_session(self.session_id)
        self.assertEqual(session["turn_count"], 2)
        self.assertEqual([turn["message"] for turn in session["turns"]], ["Your name is Serena.", "New input"])

    def test_failed_or_stale_turn_preserves_saved_session(self):
        self.studio.send(self.session_id, "First input", 0)
        with self.assertRaisesRegex(StudioError, "session has advanced"):
            self.studio.send(self.session_id, "Duplicate input", 0)
        self.core.complete.assert_called_once()

        self.core.complete.side_effect = RuntimeError("inference failed")
        with self.assertRaisesRegex(RuntimeError, "inference failed"):
            self.studio.send(self.session_id, "Second input", 1)

        session = self.studio.get_session(self.session_id)
        self.assertEqual(session["turn_count"], 1)
        self.assertEqual(session["turns"], [{"message": "First input", "reply": "A reply."}])
