import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from serna.experiment import ToyBackend
from serna.gpu_probe import probe_checkpoint
from serna.runtime import read_status, run_demo


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "runs.sqlite3"

    def cli(self, *args):
        completed = subprocess.run(
            [sys.executable, "-m", "serna", *args, "--db", str(self.path)],
            capture_output=True, text=True, check=True,
        )
        return json.loads(completed.stdout)

    def test_separate_processes_resume_and_score_without_duplicate_steps(self):
        initial = self.cli("run", "--steps", "1", "--episodes", "2", "--seed", "42")
        self.assertEqual((initial["steps_completed"], initial["evaluated"]), (1, 0))

        resumed = self.cli("run", "--steps", "2")
        self.assertEqual((resumed["steps_completed"], resumed["correct"]), (3, 1))

        self.assertTrue(self.cli("run")["complete"])
        before_retry = self.cli("status", "--events")
        self.cli("run")
        after_retry = self.cli("status", "--events")
        self.assertEqual(before_retry, after_retry)
        self.assertEqual(after_retry["correct"], 2)
        self.assertEqual([event["step"] for event in after_retry["events"]], list(range(6)))

    def test_reset_removes_the_cue_without_changing_the_task(self):
        self.cli("run", "--run-id", "carry", "--episodes", "1", "--seed", "89")
        reset = self.cli("run", "--run-id", "reset", "--episodes", "1", "--condition", "reset", "--seed", "89")
        self.assertEqual((reset["evaluated"], reset["correct"]), (1, 0))
        carry_events = self.cli("status", "--run-id", "carry", "--events")["events"]
        reset_events = self.cli("status", "--run-id", "reset", "--events")["events"]
        self.assertEqual(carry_events[-1]["expected"], reset_events[-1]["expected"])
        self.assertEqual(carry_events[-1]["observation"], reset_events[-1]["observation"])
        self.assertIsNone(reset_events[-1]["answer"])
        comparison = self.cli("compare", "carry", "reset")
        self.assertEqual(comparison["accuracy_gain_percentage_points"], 100)
        self.assertEqual((comparison["carry_only"], comparison["reset_only"]), (1, 0))

    def test_failed_step_leaves_previous_checkpoint_retryable(self):
        class FailedBackend(ToyBackend):
            def step(self, observation, state):
                raise RuntimeError("test interruption")

        run_demo(self.path, "retry", ToyBackend(), steps=1)
        with self.assertRaisesRegex(RuntimeError, "test interruption"):
            run_demo(self.path, "retry", FailedBackend(), steps=1)
        status = read_status(self.path, "retry", include_events=True)
        self.assertEqual([event["phase"] for event in status["events"]], ["observe"])
        self.assertEqual(run_demo(self.path, "retry", ToyBackend(), steps=2)["correct"], 1)

    def test_existing_run_rejects_different_configuration(self):
        run_demo(self.path, "fixed", ToyBackend(), steps=1, seed=42)
        with self.assertRaisesRegex(ValueError, "already has seed=42"):
            run_demo(self.path, "fixed", ToyBackend(), steps=1, seed=89)
        self.assertEqual(read_status(self.path, "fixed")["steps_completed"], 1)

    def test_probe_requires_local_weights(self):
        checkpoint = self.path.parent
        with self.assertRaisesRegex(ValueError, "local checkpoint directory"):
            probe_checkpoint(checkpoint)
        (checkpoint / "config.json").write_text(json.dumps({
            "model_type": "hgrn_bit", "num_hidden_layers": 32, "hidden_size": 2560,
            "num_heads": 1, "expand_ratio": 1, "use_short_conv": False,
        }), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "local Safetensors model weights"):
            probe_checkpoint(checkpoint)
