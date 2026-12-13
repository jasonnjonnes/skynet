"""Check the live optional readout, privacy boundaries and the four-way metric."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from safetensors.torch import save_file
import torch

from serna.custom import Action
from serna.lexical_recall import LexicalRecall
from serna.recall_trial import panel, summary
from serna.receptive_exam import score
from serna.studio import Studio, StudioError
from serna.studio_regional import RegionalChat
from tests.test_base import tiny_base


class RecallTrialTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads,torch.get_num_threads())
        torch.set_num_threads(1)
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(211)
            cls.base = tiny_base(cls.root)
            head = LexicalRecall(cls.base.core.tokens.weight.shape[1])
        cls.path = cls.root/"readout.safetensors"
        save_file(head.state_dict(),cls.path,metadata={"format":"lexical-recall-1","parent":cls.base.identity})

    def test_parent_and_session_boundary(self):
        with self.assertRaises(ValueError):
            from types import SimpleNamespace
            RegionalChat(SimpleNamespace(**{**vars(self.base),"identity":"different"}),recall=self.path)
        chat = RegionalChat(self.base,recall=self.path)
        _,state = chat.listen("sky is blue",None)
        self.assertTrue(state.words.any())
        reopened = chat.restore(chat.snapshot(state))
        torch.testing.assert_close(reopened.words,state.words)
        fresh = chat.resume(None,chat.consolidated(state))
        self.assertFalse(fresh.words.any())
        with self.assertRaises(ValueError):
            chat.restore(chat.snapshot(replace(state,words=state.words+125)))
        bare = RegionalChat(self.base)
        self.assertIsNone(bare.empty().words)
        self.assertNotIn("words",bare.empty().tensors())

    def test_same_distribution_for_ranking_and_speaking_and_can_stay_silent(self):
        chat = RegionalChat(self.base,recall=self.path)
        _,state = chat.listen("sky is blue",None)
        step,state,edits = chat._listen("sky",state)
        before = chat.snapshot(state)
        # A deterministic readout isolates plumbing, never used for measurement.
        def known(table,memory):
            logits = table.new_full((1,memory.size(1)+1),-50.)
            logits[0,2]=50.
            return logits
        with patch.object(chat.recall,"forward",side_effect=known):
            correct,foil=score(chat,step,state,"sky","blue","green")
            self.assertGreater(correct,foil)
            self.assertEqual(before,chat.snapshot(state))
            for action,want in ((Action.WAIT,""),(Action.SPEAK,"blue")):
                current = replace(step,action=step.action.new_tensor([action]))
                guess,_=chat.respond(current,replace(state),edits,max_tokens=4)
                self.assertEqual(guess,want)

    def test_position_rule_fails_joint_metric(self):
        rows=[]
        for ep in panel("independent",41703):
            first=min((ep.answer,ep.foil),key=ep.facts[0].index)
            correct=first==ep.answer
            v=dict(ranked=correct,exact=correct,voluntary=correct,reply=first)
            rows.append(dict(action="SPEAK",regional=v,recall=v))
        counts=summary(rows,True)["recall"]
        self.assertEqual(counts["exact"],32)
        self.assertEqual(counts["exact_pairs"],16)
        self.assertEqual(counts["exact_sets"],0)

    def test_studio_reopens_same_readout_and_keeps_other_sessions_separate(self):
        db=self.root/"chat.db"
        with patch("serna.base.load_base",return_value=self.base),patch(
                "serna.base.default_path",return_value=self.root):
            studio=Studio(None,db,3,recall=self.path)
            session=studio.create_session("Recall")["id"]
            studio.send(session,"sky is blue",0)
            self.assertIn(":recall:",studio.model_id)
            other=Studio(None,db,3)
            with self.assertRaisesRegex(StudioError,"different model weights"):
                other.send(session,"sky",1)
            again=Studio(None,db,3,recall=self.path)
            again.send(session,"sky",1)
            self.assertEqual(again.model_id,studio.model_id)
            self.assertEqual(again.get_session(session)["turn_count"],2)
