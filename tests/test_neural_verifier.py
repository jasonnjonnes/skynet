from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from serna.circuit_experience import ResponseMonitor
from serna.custom import CustomSerena, SerenaConfig
from serna.verification import EditVerifier
from serna.verifier_targets import targets
from serna.verifier_trial import fit
from serna.verifier_speech import teach
from serna.world_development import examples, practice


class NeuralAdviceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    @staticmethod
    def start():
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(71123)
            core = CustomSerena(SerenaConfig.tiny()).attach_verifier().eval().requires_grad_(False)
            core.verifier.ready.fill_(True)
            core.enable_batched()
            net = core.world_learner(64, bits=7)
        x,y,*_ = examples(102,4,7,"cpu","stable")
        return net, net.encoder.base.cues, x, y

    def test_prediction_is_sealed_before_feedback_and_new_tasks_clear_history(self):
        net,table,x,y = self.start()
        state = net.empty(4)
        a = x[:,:4]
        _, sealed = net.predict_with_confidence(state,a,table)
        with patch.object(EditVerifier,"review",side_effect=AssertionError("legacy veto")), \
             patch.object(ResponseMonitor,"rate",side_effect=AssertionError("statistical monitor")):
            yes,_ = net.observe(state,a,y[:,:4],table)
            no,_ = net.observe(state,a,-y[:,:4],table)
        for after in (yes,no):
            report = after.monitor.last
            torch.testing.assert_close(report.prediction.confidence,sealed.confidence)
            torch.testing.assert_close(report.prediction.prospects,sealed.prospects)
            torch.testing.assert_close(report.error,report.correct-sealed.confidence)
            self.assertTrue(after.memory.fast.count_nonzero())
        self.assertFalse(torch.equal(yes.monitor.hidden,no.monitor.hidden))
        self.assertFalse(state.monitor.hidden.count_nonzero())
        self.assertFalse(net.empty(4).monitor.hidden.count_nonzero())

    def test_even_worst_assessment_cannot_cancel_a_write(self):
        net,table,x,y = self.start()
        with torch.no_grad():
            layer = net.verifier.outcome[-1]
            layer.weight.zero_()
            layer.bias.copy_(torch.tensor([-100.,100.,-100.]))
            state,_ = net.observe(net.empty(4),x[:,:4],y[:,:4],table)
            self.assertTrue((state.monitor.last.rates >= .71).all())
            self.assertTrue(state.memory.fast.count_nonzero())
            self.assertTrue(state.memory.slow.count_nonzero())
            layer.bias.neg_()
            other,_ = net.observe(net.empty(4),x[:,:4],y[:,:4],table)
            self.assertTrue((other.monitor.last.rates > state.monitor.last.rates).all())
            self.assertFalse(torch.equal(other.memory.fast,state.memory.fast))

    def test_verifier_loss_and_learner_loss_do_not_control_each_other(self):
        net,table,x,y = self.start()
        prior = net.empty(4)
        for i in range(2):
            prior,_ = net.observe(prior,x[:,i:i+1],y[:,i:i+1],table)
        report = prior.monitor.last
        grades = (torch.zeros(4,1,3),torch.ones(4,3))
        report.sleep_loss(*grades).backward()
        for part in (net.verifier.edit,net.verifier.recurrent,net.verifier.answer,
                     net.verifier.prospects,net.verifier.outcome):
            self.assertTrue(any(p.grad is not None and p.grad.count_nonzero() for p in part.parameters()))
        self.assertTrue(all(p.grad is None for p in net.writer.parameters()))
        self.assertTrue(all(p.grad is None for p in net.encoder.system.model.parameters()))
        net.zero_grad(set_to_none=True)
        net.predict(prior,x[:,2:4],table).square().mean().backward()
        self.assertTrue(all(p.grad is None for p in net.verifier.parameters()))
        self.assertTrue(any(p.grad is not None for p in net.writer.parameters()))

    def test_sleep_only_teaches_advisor_from_advisory_labels(self):
        runs = []
        for invert in (False, True):
            net,table,_,_ = self.start()
            opt = torch.optim.AdamW(net.parameters(),lr=.001)
            def supervision(*args):
                output = targets(*args)
                return tuple(1-x for x in output) if invert else output
            with patch("serna.world_development.targets",side_effect=supervision):
                signal,_,choices,_ = practice(net,opt,table,9192,4)
            self.assertEqual(int(net.verifier.trained_steps),1)
            runs.append((net, signal, choices))
        (left,g,a),(right,h,b) = runs
        torch.testing.assert_close(a,b,rtol=0,atol=0)
        torch.testing.assert_close(g,h,rtol=0,atol=0)
        torch.testing.assert_close(left.writer.state_dict(),right.writer.state_dict(),rtol=0,atol=0)
        self.assertFalse(torch.equal(left.verifier.outcome[-1].bias,right.verifier.outcome[-1].bias))

    def test_verifier_only_fit_keeps_archived_writer_intact(self):
        net,table,_,_ = self.start()
        net.eval().requires_grad_(False)
        original = {k:v.clone() for k,v in net.writer.state_dict().items()}
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fit(net,table,root,width=32,answer=net.verifier.answer.state_dict(),updates=2,
                batch=4,batches=1)
            self.assertTrue((root/"verifier-32.safetensors").is_file())
            self.assertEqual(int(net.verifier.trained_steps),2)
        torch.testing.assert_close(original,net.writer.state_dict(),rtol=0,atol=0)

    def test_token_confidence_learns_separately_from_binary_confidence(self):
        net,*_ = self.start()
        verifier = net.verifier.eval().requires_grad_(False)
        x = torch.zeros(64,1,1,9)
        x[...,8] = .20
        h = verifier.initial(len(x))
        regions = torch.zeros(64,24)
        binary = verifier.predict(h,x,regions)
        before = verifier.predict(h,x,regions,speech=True)
        torch.testing.assert_close(before.confidence,x[...,8])
        original = {k:v.clone() for k,v in verifier.state_dict().items()}
        teach(verifier, [(before.token_features.flatten(0,2),torch.ones(64))])
        after = verifier.predict(h,x,regions,speech=True)
        self.assertTrue((after.confidence > before.confidence).all())
        self.assertEqual(int(verifier.token_steps),6)
        self.assertTrue(all(not p.requires_grad and p.grad is None for p in verifier.parameters()))
        for k,v in verifier.state_dict().items():
            if not k.startswith("token"):
                self.assertTrue(torch.equal(v,original[k]), k)
        torch.testing.assert_close(verifier.predict(h,x,regions).confidence,binary.confidence)

    def test_signal_meaning_depends_on_observed_correctness(self):
        net,*_ = self.start()
        verifier = net.verifier
        h = verifier.initial(2)
        regions = torch.zeros(2,24)
        signals = torch.zeros(2,1,1,9)
        signals[:,0,0,8] = torch.tensor([.95,.30])
        sealed = verifier.predict(h,signals,regions,speech=True)
        report = verifier.assess(h,sealed,torch.tensor([0.,1.])[:,None,None],regions,torch.zeros(2,64))
        torch.testing.assert_close(report.error.flatten(), torch.tensor([-.95,.7]))
