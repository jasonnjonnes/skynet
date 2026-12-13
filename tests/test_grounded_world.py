"""Public observations, private test events and cross-language isolation."""
from collections import Counter
import random
import unittest

import torch

from serna.grounded_world import course


def singles(batch):
    return [(text[0], tuple(event)) for text, event in zip(
        batch.text.tolist(), batch.event.tolist(), strict=True) if text[1] == -1]


def grammar(lesson):
    """Infer the order only from the teacher's experiences."""
    word = {event: token for token, event in singles(lesson.study)}
    orders = set()
    for text, (a, v, b) in zip(lesson.study.text.tolist(), lesson.study.event.tolist(), strict=True):
        if b >= 0:
            surface = [word[(a,-1,-1)], word[(-1,v,-1)], word[(b,-1,-1)]]
            if text not in (surface, surface[::-1]):
                raise AssertionError("Unknown ordering")
            orders.add(int(text == surface))
    if len(orders) != 1:
        raise AssertionError("Order changed within the stream")
    return orders.pop()


class GroundedWorldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.examples = [course(47, language) for language in (0,1)]

    def test_deterministic_and_independent_of_global_rng(self):
        state = random.getstate()
        torch_state = torch.get_rng_state()
        for i in (1,0):
            repeat = course(47,i)
            for name, group in vars(self.examples[i]).items():
                torch.testing.assert_close(vars(group), vars(getattr(repeat,name)))
        self.assertEqual(state, random.getstate())
        self.assertTrue(torch.equal(torch_state, torch.get_rng_state()))
        with self.assertRaises(ValueError):
            course(2,2)

    def test_shape_padding_and_visible_objects(self):
        for language, c in enumerate(self.examples):
            seen = set()
            for batch,n in ((c.study,800), (c.words,100), (c.commands,128)):
                for field,width in (("text",3),("event",3),("scene",6)):
                    t = getattr(batch,field)
                    self.assertEqual(t.dtype,torch.long)
                    self.assertEqual(t.shape,(n,width))
                self.assertTrue(((batch.scene >= 0) & (batch.scene < 80)).all())
                present = batch.text[batch.text != -1]
                self.assertEqual(set(present.tolist()), set(range(100*language,100*language+100)))
                for i, (text,(a,v,b),visible) in enumerate(zip(
                        batch.text.tolist(),batch.event.tolist(),batch.scene.tolist(),strict=True)):
                    self.assertEqual(len(set(visible)),6)
                    if batch is not c.commands or i % 2 == 0:
                        self.assertNotIn(frozenset(visible),seen)
                        seen.add(frozenset(visible))
                    if b < 0:
                        self.assertEqual(text[1:],[-1,-1])
                        self.assertTrue((a in visible and v == -1) or (a == -1 and 0 <= v < 20))
                    else:
                        self.assertTrue(a in visible and b in visible and a != b and 0 <= v < 20)
                        self.assertNotIn(-1,text)

    def test_each_round_remaps_consistently(self):
        expected = {(i,-1,-1) for i in range(80)} | {(-1,v,-1) for v in range(20)}
        for c in self.examples:
            labels = dict(singles(c.words))
            self.assertEqual(set(labels.values()),expected)
            self.assertEqual(len(labels),100)
            self.assertEqual(Counter(singles(c.study)), Counter(dict.fromkeys(labels.items(),4)))
            for j in range(0,800,200):
                words = c.study.text[j:j+100]
                self.assertTrue((words[:,1:] == -1).all())
                self.assertEqual(set(words[:,0].tolist()),set(labels))
                self.assertTrue((c.study.text[j+100:j+200] >= 0).all())
                self.assertEqual(Counter(c.study.event[j+100:j+200,1].tolist()),
                                 Counter(dict.fromkeys(range(20),5)))

    def test_unseen_actor_patient_pairs_and_paired_scene_reversals(self):
        for seed in (7,19,41,46,113):
            used = set()
            for language in (0,1):
                c = course(seed,language)
                pairs = [(a,b) for a,_,b in c.study.event.tolist() if b != -1]
                self.assertEqual(Counter(obj for pair in pairs for obj in pair),
                                 Counter(dict.fromkeys(range(80),10)))
                pairs.extend((a,b) for a,_,b in c.commands.event[::2].tolist())
                unordered = {tuple(sorted(row)) for row in pairs}
                self.assertEqual(len(unordered),464)
                self.assertTrue(unordered.isdisjoint(used))
                used.update(unordered)
                for t in (c.commands.text,c.commands.event):
                    torch.testing.assert_close(t[::2], t[1::2].flip(1))
                torch.testing.assert_close(c.commands.scene[::2], c.commands.scene[1::2])

    def test_shared_order_new_lexicon_and_no_semantic_ranges(self):
        orders = set()
        for seed in range(8):
            a,b = [course(seed,i) for i in range(2)]
            self.assertEqual(grammar(a),grammar(b))
            orders.add(grammar(a))
            first = dict(singles(a.study))
            second = {word-100: event for word,event in singles(b.study)}
            self.assertLess(sum(first[i] == second[i] for i in first),10)
            for c in (a,b):
                actor_first = grammar(c)
                word = {event: token for token,event in singles(c.study)}
                verbs = {token % 100 for (_,v,_),token in word.items() if v >= 0}
                self.assertNotEqual(verbs, set(range(80,100)))
                for (subject,verb,obj), text in zip(c.commands.event.tolist(),
                                                   c.commands.text.tolist(),strict=True):
                    expected = [word[(subject,-1,-1)],word[(-1,verb,-1)],word[(obj,-1,-1)]]
                    self.assertEqual(text,expected if actor_first else expected[::-1])
        self.assertEqual(orders,{0,1})
