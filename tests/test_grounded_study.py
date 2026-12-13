"""Test the separation of study, selection and assessment in the language trial."""
from dataclasses import replace
from itertools import permutations
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from serna.grounded_codes import Codes
from serna.grounded_audit import unrestricted
from serna.grounded_order import ConsistentOrders
from serna.grounded_demonstrations import demonstrations
from serna.grounded_inquiry import explore, select
from serna.grounded_study import responses, teach
from serna.grounded_learning import Learner
from serna.grounded_world import course
from serna.metaplastic import MetaWriter
from serna.neural_verifier import NeuralVerifier
from serna.verification import EditVerifier


class StudyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(209)
            cls.codes = Codes(*[(2*torch.randint(2,(n,16))-1).float() for n in (200,100)])
            cls.exam = course(391,0)
            cls.parts = (cls.codes, MetaWriter().eval().requires_grad_(False),
                         NeuralVerifier(EditVerifier(), width=16).eval().requires_grad_(False))

    def test_teaching_does_not_use_exam_answers(self):
        a,b = [Learner(*self.parts,"association") for _ in range(2)]
        altered = replace(self.exam, commands=replace(self.exam.commands,
                          event=self.exam.commands.event.roll(1,0)))
        seq = teach(a, self.codes, self.exam, [0,100,200])
        changed = teach(b, self.codes, altered, [200])
        torch.testing.assert_close(a.fast,b.fast,atol=0,rtol=0)
        self.assertTrue(torch.equal(seq["commands_understand"][-1], changed["commands_understand"][0]))
        self.assertTrue(torch.equal(seq["commands_say"][-1].roll(1,0), changed["commands_say"][0]))
        self.assertEqual(a.updates,b.updates)

    def test_no_definitions(self):
        d = demonstrations(self.exam)
        self.assertIs(d.commands, self.exam.commands)
        self.assertIs(d.words, self.exam.words)
        self.assertEqual(len(d.study.text),400)
        self.assertTrue((d.study.text >= 0).all())
        self.assertTrue(torch.equal(d.study.event, self.exam.study.event.view(4,200,3)[:,100:].reshape(-1,3)))

    def test_consistency_table_infers_every_order_without_singletons(self):
        for order in permutations(range(3)):
            d = ConsistentOrders()
            def shuffle(t):
                return tuple(t[j] for j in order)
            with self.assertRaises(ValueError):
                d.observe((1,-1,-1), (4,-1,-1))
            d.observe(shuffle((8,9,10)), (3,2,7))
            self.assertIsNone(d.predict(shuffle((10,9,8))))
            d.observe(shuffle((10,11,12)), (7,0,5))
            d.observe(shuffle((12,9,13)), (5,2,8))
            self.assertEqual(d.predict(shuffle((10,9,8))), (7,2,3))
            self.assertEqual(d.predict((9,-1,-1)), (-1,2,-1))
            self.assertIsNone(d.predict((15,-1,-1)))

    def test_open_scene_includes_all_participants(self):
        codes = Codes(torch.eye(200),torch.eye(100))
        head = torch.zeros(400,800)
        head[179,201] = head[299,402] = head[378,603] = 3.
        result = unrestricted(codes,head,torch.tensor([[1,2,3]]))
        self.assertEqual(result.tolist(),[[79,19,78]])

    def test_batched_confidence_and_random_baseline(self):
        m = Learner(*self.parts,"natural")
        ex = self.exam.study
        x,y = self.codes.text(ex.text[100:110]),self.codes.event(ex.event[100:110])
        for i in range(6):
            m.observe(x[i],y[i])
        scores = [float(m.confidence(m.memory,a[None])[1].mean()) for a in x[6:]]
        self.assertEqual(select(m,x[6:]),scores.index(min(scores)))
        lottery = torch.Generator().manual_seed(55)
        with patch.object(m,"confidence",side_effect=AssertionError("Selection leakage")):
            self.assertIn(select(m,x[6:],lottery),range(4))

    def test_unselected_experiences_do_not_affect_learning(self):
        study = self.exam.study
        chosen = []
        class Teacher:
            def __getitem__(self, index):
                chosen.append(index.start)
                return study.event[index]
        # Deliberately expose only the selected outcomes.
        limited = SimpleNamespace(text=study.text, event=Teacher())
        first, choices = explore(self.parts,limited,7,"uncertainty")
        self.assertEqual(chosen, list(range(120))+choices)
        self.assertEqual(len(set(chosen)),200)
        self.assertTrue((study.text[choices,2] >= 0).all())
        self.assertTrue(torch.isfinite(first).all())
        self.assertEqual(len(responses(self.codes,first,self.exam)),4)
