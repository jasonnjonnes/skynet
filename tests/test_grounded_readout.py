"""Bilinear decoding must agree with exhaustive search of legal responses."""
from itertools import permutations, product
import unittest

import torch

from serna.grounded_codes import Codes
from serna.grounded_readout import say, understand
from serna.grounded_world import course


class GroundedReadoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        g = torch.Generator().manual_seed(2801)
        def sample(*shape):
            return torch.randn(*shape, generator=g, dtype=torch.float64)
        cls.codes = Codes(sample(200, 13), sample(100, 9))
        cls.w = sample(4 * 9, 4 * 13)
        c = course(7623, 1)
        cls.text, cls.scene, cls.event = [
            torch.cat([getattr(c.words, name), getattr(c.commands, name)[:24]])
            for name in ("text", "scene", "event")]

    def test_brute_force_all_concepts_and_600_actions(self):
        codes = self.codes
        answers = understand(codes, self.w, self.text, self.scene)
        projection = codes.text(self.text) @ self.w.T
        concepts = torch.tensor([(obj, -1, -1) for obj in range(80)]
                                + [(-1, verb, -1) for verb in range(20)])
        best = (projection[:100] @ codes.event(concepts).T).argmax(-1)
        torch.testing.assert_close(answers[:100], concepts[best])
        for row in range(100, len(answers)):
            choices = torch.tensor([(a, v, b) for a,b in permutations(self.scene[row].tolist(), 2)
                                    for v in range(20)])
            self.assertEqual(len(choices), 600)
            winner = (codes.event(choices) @ projection[row]).argmax()
            torch.testing.assert_close(answers[row], choices[winner])

    def test_production_all_words_and_brute_force_small_inventory(self):
        output = say(self.codes, self.w, self.event[:100])
        labels = torch.full((200, 3), -1)
        labels[:, 0] = torch.arange(200)
        projected = self.codes.event(self.event) @ self.w
        expected = labels[(projected[:100] @ self.codes.text(labels).T).argmax(-1)]
        torch.testing.assert_close(output, expected)
        # Enumerate complete strings including repetitions on a reduced
        # inventory so exact search needs only 729 candidate utterances.
        codes = Codes(self.codes.words[:9], self.codes.entities)
        phrases = torch.tensor(list(product(range(9), repeat=3)))
        best = (projected[100:] @ codes.text(phrases).T).argmax(-1)
        torch.testing.assert_close(say(codes, self.w, self.event[100:]), phrases[best])

    def test_no_word_type_or_language_mask(self):
        codes = Codes(torch.eye(200), torch.eye(100))
        weight = torch.zeros(400, 800)
        for block in range(4):
            weight[:100, 200 * block + 199] = 1.
        production = say(codes, weight, self.event)
        self.assertTrue((production[:100, 0] == 199).all())
        self.assertTrue((production[100:] == 199).all())
        # Every isolated form may return any event concept, including
        # actions even when the visible scene contains six objects.
        weight.zero_()
        weight[99, :200] = 1.
        names = understand(codes, weight, self.text[:100], self.scene[:100])
        torch.testing.assert_close(names, torch.tensor([[-1, 19, -1]]).expand_as(names))

    def test_actor_and_patient_must_be_optimized_together(self):
        codes = Codes(torch.eye(200), torch.eye(100))
        w = torch.zeros(400, 800)
        # Both favor object 0. The better joint plan sacrifices one
        # actor point rather than taking a nine-point hit on the patient.
        w[100:102, 200] = torch.tensor([10., 9.])
        w[300:302, 200] = torch.tensor([10., 1.])
        w[299, 200] = 10.
        w[113, 200] = 60.  # Outside the visible scene.
        event = understand(codes, w, torch.tensor([[0, 1, 2]]), torch.arange(6)[None])
        torch.testing.assert_close(event, torch.tensor([[1, 19, 0]]))

    def test_rows_cannot_influence_one_another(self):
        actions = understand(self.codes, self.w, self.text, self.scene)
        speech = say(self.codes, self.w, self.event)
        rows = torch.randperm(len(actions), generator=torch.Generator().manual_seed(37))
        for ids in (rows, rows[:15], rows[:1], rows[:0]):
            reordered = self.scene[ids].flip(1)
            torch.testing.assert_close(
                understand(self.codes, self.w, self.text[ids], reordered), actions[ids])
            torch.testing.assert_close(say(self.codes, self.w, self.event[ids]), speech[ids])

    def test_ties_select_a_fixed_valid_candidate(self):
        w = torch.zeros_like(self.w)
        actions = understand(self.codes, w, self.text, self.scene)
        torch.testing.assert_close(actions[100:, 0], self.scene[100:, 0])
        torch.testing.assert_close(actions[100:, 2], self.scene[100:, 1])
        self.assertTrue((actions[100:, 1] == 0).all())
        self.assertFalse(say(self.codes, w, self.event[100:]).any())
