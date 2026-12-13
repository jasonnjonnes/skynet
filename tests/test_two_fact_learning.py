import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from tokenizers import Tokenizer, models, pre_tokenizers

from serna.adaptive_facts import AdaptiveRecall, HaltAdapter, mixed
from serna.custom import REGIONS
from serna.memory_bridge import RecallBridge
from serna.reasoning import ReasoningLoop
from serna.span_memory import LIMIT
from serna.try_two_facts import store, recall
from serna.two_fact import FactNetwork, KEY, encode, fit, targets
from serna.two_fact_loop import LinkedRecall, final_logits


class TwoFactLearningTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(911)
        torch.set_num_threads(1)
        vocab = {s:i for i,s in enumerate(("<pad>","<eos>","<unk>","<bos>","Where","red","blue",
                                          "Helen","car","owns","the","at","parked",".","?","station"))}
        self.tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
        self.tok.pre_tokenizer = pre_tokenizers.Whitespace()
        cache = {"embedding":torch.randn(16,48),"observe_projection.weight":torch.randn(80,48)}
        self.net = FactNetwork(cache,self.tok).eval()
        self.x = torch.randint(1,16,(2,6,11))
        self.q = torch.randint(1,16,(8,7))

    def test_facts_written_separately_and_reordered_are_equivalent(self):
        bank = self.net.write(self.x)
        left = self.net.write(self.x[:,:3])
        right = self.net.write(self.x[:,3:])
        torch.testing.assert_close(bank,torch.cat((left,right),1))
        a,b = self.net.read(bank,self.q)
        c,d = self.net.read(bank.flip(1),self.q)
        torch.testing.assert_close(a,c,atol=2e-5,rtol=1e-5)
        torch.testing.assert_close(b,d,atol=2e-5,rtol=1e-5)
        torch.testing.assert_close(self.net.query(self.q),self.net.query(torch.nn.functional.pad(self.q,(0,5))))

    def test_single_file_has_no_query_or_label_and_validates_identity(self):
        with TemporaryDirectory() as folder:
            p = Path(folder)
            store(self.net,self.tok,p/"first","Helen owns the red car.","1")
            store(self.net,self.tok,p/"second","Helen parked at the station.","1")
            with self.assertRaises(ValueError):
                recall([p/"first"],"2")
            fact = recall([p/"first",p/"second"],"1")
            self.assertEqual(fact.shape[1],2)
            self.assertTrue(torch.isfinite(fact).all())

    def test_final_only_does_not_require_intermediate_labels(self):
        data = (self.x,self.q.reshape(2,4,-1),None,torch.randint(1,16,(2,4,LIMIT)))
        first = self.net.encoder[0].weight.detach().clone()
        fit(self.net,data,7,2,False)
        self.assertFalse(torch.equal(first,self.net.encoder[0].weight))

    def test_controlled_depth_without_second_value_lookahead(self):
        d = 6*160
        table = torch.randn(16,d)
        loop = ReasoningLoop(d,REGIONS).eval()
        with torch.no_grad():
            loop.continue_head.weight.zero_()
            loop.continue_head.bias.fill_(-5)
        # All output lanes share a causal prefix, including the final answer cue.
        bank = self.net.write(self.x[:1])
        hook = AdaptiveRecall(self.net,bank,self.q[:1],RecallBridge(),table,adapter=HaltAdapter())
        valid = torch.tensor([[True,True,False]]).repeat(LIMIT,1)
        base = torch.randn(LIMIT,3,d)
        with torch.no_grad():
            start = hook.before(base,valid)
            torch.testing.assert_close(start[:,0],base[:,0])
            torch.testing.assert_close(start[:,2],base[:,2])
            selected,trace = loop(start,valid,after_revision=hook.revise,max_revisions=1)
            torch.testing.assert_close(selected,start)
            self.assertEqual(hook.reads,1)
            logits = hook.amend(trace.continue_logits[0],start,valid,0)
            hook.bank = bank.clone()
            hook.bank[:,:,KEY:] = torch.randn_like(hook.bank[:,:,KEY:])
            changed = hook.amend(trace.continue_logits[0],start,valid,0)
            torch.testing.assert_close(logits,changed)
            selected,trace = loop(start,valid,after_revision=hook.revise,max_revisions=1,force=True)
            self.assertEqual(hook.reads,2)
            self.assertEqual(final_logits(selected,valid,table).shape,(1,LIMIT,16))
            self.assertTrue(trace.depth[:,1].eq(1).all())

    def test_incomplete_mixed_keeps_only_supported_answers(self):
        from serna.two_fact_address import incomplete, AddressGate
        group = mixed(32,114)
        for base,r in zip(group,incomplete(group)):
            self.assertEqual(len(r.facts),3)
            for a,b,k in zip(r.answers,base.answers,base.kinds):
                self.assertEqual(a,b if k=="direct" else "unknown")
        self.assertEqual(AddressGate()(torch.rand(6,2+KEY)).shape,(6,))

    def test_extra_pairs_never_change_the_queried_colors(self):
        from serna.two_fact_stress import stress_cases
        held,records = stress_cases(n=32)
        for i,g in enumerate(held):
            question_colors={s.split()[-2] for s in g.questions}
            self.assertEqual(len(records["extra_6"][i]),18)
            for text in set(records["extra_6"][i])-set(records["original"][i]):
                if "owns" in text:
                    self.assertNotIn(text.split()[-2],question_colors)

    def test_fixed_query_depth_interventions(self):
        for a,b in zip(mixed(40,109,split="standard"),mixed(40,109,split="standard",invert=True)):
            self.assertEqual(a.questions,b.questions)
            self.assertEqual(a.answers,b.answers)
            for x,y in zip(a.kinds,b.kinds):
                if x=="absent":
                    self.assertEqual(y,"absent")
                else:
                    self.assertEqual({x,y},{"direct","linked"})
