from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from safetensors.torch import load_file
from tokenizers import Tokenizer, models, pre_tokenizers
import torch

from serna.circuit_library import (ARMS, MathLibrary, StudyWorld, OFFSET, PAGES, TOPICS, checker, grade,
                                   practice_cases, prompt, study, study_cases)
from serna.circuit_panels import SEED, make, pack
from serna.circuit_world import CircuitWorld
from serna.custom import CustomSerena, REGIONS, SerenaConfig


class CircuitLibraryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.exam = study_cases()

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_optional_desk_cannot_change_button_transition(self):
        area = MathLibrary(OFFSET)
        world = CircuitWorld("switch", SEED+OFFSET)
        state = world.reset(123)
        expected = world.rollout(state, (7,))
        self.assertEqual(area.topics(state), TOPICS)
        for topic in TOPICS:
            self.assertEqual(area.read(state, topic), PAGES[topic])
            self.assertEqual(area.question(state, topic).topic, topic)
        self.assertEqual(world.step(7), expected)
        self.assertFalse(area.topics(256))
        with self.assertRaises(ValueError):
            area.read(256, "product")
        with self.assertRaises(ValueError):
            area.question(0, "unlisted")
        for invalid in (-1, 4096, True):
            with self.assertRaises(ValueError):
                area.topics(invalid)

    def test_teacher_binds_feedback_to_the_original_exercise_after_travel(self):
        world = StudyWorld(OFFSET)
        world.reset(255)
        self.assertEqual(world.read("product"), PAGES["product"])
        exercise = world.exercise("product")
        with self.assertRaises(ValueError):
            world.exercise("switch")
        world.step(1)
        world.reset(256)
        self.assertEqual(world.topics(), ())
        with self.assertRaises(ValueError):
            world.read("parity")
        result = world.submit(0)
        self.assertEqual(result["key"], exercise.key)
        self.assertFalse(result["correct"])
        self.assertEqual(result["answer"], 1)
        with self.assertRaises(ValueError):
            world.submit(1)

    def test_support_only_complete_matched_world_panel(self):
        self.assertEqual(len(self.exam), 216)
        self.assertEqual(len({q.key for q in self.exam}), 216)
        self.assertFalse({q.world for q in self.exam} & {q.world for q in practice_cases()})
        self.assertFalse({q.prompt for q in self.exam} & {q.prompt for q in practice_cases()})
        for i in range(72):
            rows = self.exam[i*3:i*3+3]
            self.assertEqual(tuple(q.topic for q in rows), TOPICS)
            self.assertEqual({q.world for q in rows}, {OFFSET+i})
            self.assertEqual(len({q.state for q in rows}), 1)
            data, _ = make(OFFSET+i, variable=True)
            self.assertTrue(pack(data[0][:, :16]).eq(rows[0].state).any())
            self.assertFalse(pack(data[4]).eq(rows[0].state).any())
        self.assertEqual(Counter(q.bits for q in self.exam if q.topic == "parity"),
                         {(a,b): 18 for a in range(2) for b in range(2)})

    def test_pages_and_grading_do_not_supply_an_exam_key_to_the_writer(self):
        verify = checker(practice_cases())
        for q in self.exam + practice_cases():
            self.assertEqual(prompt(q, "bare"), q.prompt)
            self.assertEqual(prompt(q, "matched"), PAGES[q.topic]+"\n"+q.prompt)
            self.assertNotIn(PAGES[q.topic], prompt(q, "swapped"))
            a = SimpleNamespace(key=q.key)
            self.assertIsNone(verify(a, 1-grade(q)))
            if q.world >= OFFSET:
                self.assertIsNone(verify(a, grade(q)))
            else:
                self.assertEqual(verify(a, grade(q))[0], grade(q))

    def test_tiny_regional_study_including_serialized_restart(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(291)
            model = CustomSerena(SerenaConfig.tiny()).attach_verifier()
        model.eval().requires_grad_(False)
        model.enable_batched()
        model.verifier.ready.fill_(True)
        words = "<pad> <bos> <unk> 0 1 switch product parity sensor on is the a in".split()
        tok = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>"))
        tok.pre_tokenizer = pre_tokenizers.Whitespace()
        with TemporaryDirectory() as path:
            store = Path(path)
            report = study(model, tok, "tiny", store, self.exam[:12])
            self.assertEqual(len(report["cases"]), 12)
            self.assertEqual(set(report["summary"]["all"]), set(ARMS))
            for q in report["cases"]:
                self.assertEqual(set(q["answers"]), set(ARMS))
                for answer in q["answers"].values():
                    self.assertEqual(answer["correct"], answer["answer"] == q["target"])
            for name in ("teacher", "teacher_matched"):
                log = json.loads((store / (name+".json")).read_text())
                self.assertEqual(len(log), 12)
                for row in log:
                    self.assertAlmostEqual(row["signal"], (row["answer"] == row["target"])-row["confidence"])
                saved = load_file(store / (name+".safetensors"))
                self.assertEqual(set(saved), {"slow"})
                self.assertTrue(saved["slow"].count_nonzero())
                for region in ("subconscious", "monitor"):
                    self.assertFalse(saved["slow"][REGIONS.index(region)].count_nonzero())
            self.assertTrue((store/"results.json").is_file())
