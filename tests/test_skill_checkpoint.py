"""CPU replay of both patch chains and the advisory learner."""
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from safetensors.torch import save_file
from tokenizers import Tokenizer, models
import torch

from serna.custom import CustomSerena, SerenaConfig
from serna.custom_io import save_verified_checkpoint
from serna.skill_checkpoint import open_learner, world_space
from serna.wide_plasticity import WidePatch, _layout, _rows
from serna.wide_world_train import save_writer
from serna.world_value import ReadingValue


class SkillCheckpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.joint, self.loop, self.archive = (self.root/name for name in ("joint","loop","advisory"))
        for path in (self.joint, self.loop, self.archive):
            path.mkdir()
        self.checkpoint = self.root/"verified"
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(741)
            core = CustomSerena(replace(SerenaConfig.tiny(), width=96))
            core.attach_verifier().eval().requires_grad_(False)
            core.verifier.ready.fill_(True)
            core.enable_batched()
            self.net = core.world_learner(64).eval().requires_grad_(False)
            self.net.inquiry_value = ReadingValue().eval().requires_grad_(False)
        self.core = core
        self.table = self.net.encoder.base.cues

    def _patch(self):
        layout = _layout(self.core)
        path = torch.tensor([[0, 0, 0]])
        rows = tuple(_rows(self.core, path, layout[1], layout[3]))
        before = torch.stack(rows).unsqueeze(0)
        after = before.clone()
        after[:, :, 0] += .001
        return WidePatch(layout, path, before, after, .002)

    def _archive(self, token_steps=6):
        def write(folder, name, **values):
            (folder/name).write_text(json.dumps(values))
        write(self.archive, "plan.json", seed=7, source=str(self.loop))
        write(self.archive, "complete.json", restored=True)
        write(self.loop, "plan.json", seeds=[7], cycles=6, source=str(self.joint), policies=str(self.root))
        write(self.loop, "locked.json")
        write(self.joint, "plan.json", seeds=[7], cycles=6, source=str(self.root),
              checkpoint=str(self.checkpoint))
        write(self.joint, "complete.json")
        save_verified_checkpoint(self.core, self.checkpoint, dict(active_tokens=64))
        tok = Tokenizer(models.WordLevel({str(i):i for i in range(64)}))
        raw = tok.to_str().encode()
        (self.checkpoint/"tokenizer.json").write_bytes(raw)
        (self.checkpoint/"tokenizer.sha256").write_text(sha256(raw).hexdigest())
        save_file({"cues":self.table}, self.joint/"baseline.safetensors")
        save_writer(self.root, "writer-7-1000", self.net.writer)
        save_writer(self.root, "ranked-7", self.net.inquiry_value)
        for folder, tag in ((self.joint,"patch-7-joint"), (self.loop,"edit-7-loop")):
            for i in range(1,7):
                patch = self._patch()
                patch.save(folder/f"{tag}-{i}.safetensors")
                patch.apply(self.core)
        policy = self.net.inquiry_value
        del self.net.inquiry_value
        save_writer(self.joint,"net-7-joint-6",self.net)
        self.net.inquiry_value = policy
        policy.center.fill_(.25)
        self.net.verifier.trained_steps.fill_(4)
        self.net.verifier.token_steps.fill_(token_steps)
        save_writer(self.archive,"learner-7",self.net)

    def test_hash_covers_encoding_learner_and_packed_core(self):
        original = world_space(self.net, self.table)
        self.assertEqual(world_space(self.net, self.table.T.contiguous().T), original)
        self.assertNotEqual(world_space(self.net, self.table+.01), original)
        with self._patch().preview(self.core):
            self.assertNotEqual(world_space(self.net, self.table), original)
        self.assertEqual(world_space(self.net, self.table), original)
        self.net.verifier.token[-1].bias.add_(.01)
        self.assertNotEqual(world_space(self.net, self.table), original)

    def test_exact_reconstruction_and_cleanup_on_interruption(self):
        original = {k:v.clone() for k,v in self.core.state_dict().items()}
        self._archive()
        expected = self.net.encoder.refresh().cues
        with self.assertRaisesRegex(RuntimeError,"interrupted"):
            with open_learner(self.archive, device="cpu") as (net, table, space):
                loaded = net.encoder.system.model
                self.assertFalse(any(p.requires_grad for m in (net,loaded) for p in m.parameters()))
                self.assertFalse(net.training or loaded.training or net.inquiry_value.training)
                self.assertTrue(torch.equal(table, expected))
                self.assertEqual(space, world_space(self.net, expected))
                raise RuntimeError("interrupted")
        torch.testing.assert_close(loaded.state_dict(), original, atol=0, rtol=0)

    def test_untrained_token_head_is_rejected(self):
        self._archive(token_steps=0)
        with self.assertRaisesRegex(ValueError,"both trained"):
            with open_learner(self.archive,device="cpu"):
                self.fail("Uncalibrated verifier released")

    def test_end_to_end_paired_study_reopens_a_fresh_stream(self):
        from serna.skill_study import study, continue_sleep
        self._archive()
        root = self.root/"paired"
        with open_learner(self.archive,device="cpu") as (net,table,space):
            previous = net.skills
            report = study(net,table,space,root,seed=1536,worlds=1,batch=12)
            self.assertIs(net.skills,previous)
            self.assertEqual(len(previous.library),0)
        with open_learner(self.archive,device="cpu",library=root/"library.safetensors") as (net,_,_):
            self.assertEqual(len(net.skills.library),report["promotion"]["slots"])
            self.assertEqual(net.empty(1).experience.x.shape[1],0)
        for panel in ("repeat","remix","novel"):
            self.assertEqual(set(report[panel]["scores"]),
                {"memory","skill","both","empty","history","lookup","nearest","local"})
        sleep = self.root/"continued"
        stats = continue_sleep(self.archive,root/"library.safetensors",sleep,seed=37,
                               batch=4,device="cpu")
        self.assertEqual(stats["library"]["episodes"],8)
        self.assertEqual(stats["before"],report["promotion"]["slots"])
        with open_learner(self.archive,device="cpu",continuation=sleep) as (net,_,space):
            self.assertEqual(space,stats["space"])
            self.assertEqual(len(net.skills.library),stats["after"])

    def test_paired_cycles_restore_the_parent_and_resume_the_saved_branch(self):
        from serna.skill_cycles import compare, _branch
        self._archive()
        root = self.root/"paired-cycles"
        root.mkdir()
        with open_learner(self.archive,device="cpu") as (net,table,space):
            original = net.skills
            result = compare(net,table,space,root,seed=91,cycles=4,batch=2,n=1)
            self.assertIs(net.skills,original)
            self.assertEqual(world_space(net,net.encoder.refresh().cues),space)
            self.assertEqual(set(result),{"selective","uniform"})
        prior = root/"selective"
        stats = json.loads((prior/"results.json").read_text())
        self.assertEqual(stats["before_conflict"]["familiar"]["retention"]["random"]["reference"],2)
        self.assertEqual(stats["single_match"]["seed"],91)
        with open_learner(self.archive,device="cpu",continuation=prior) as (net,table,space):
            self.assertEqual(space,stats["space"])
            extended = _branch(net,table,space,self.root/"more",seed=91,cycles=5,
                               batch=2,n=1,mode="selective",resume=prior)
            self.assertEqual(extended["records"][:-1],stats["records"])
            self.assertEqual(extended["edits_from_cycle"],5)
            self.assertIsNotNone(extended["training"][-1]["credit_used"])
            self.assertEqual(extended["training"][-1]["replay"]["selected"],2)
        with open_learner(self.archive,device="cpu",continuation=self.root/"more") as (_,_,space):
            self.assertEqual(space,extended["space"])

    def test_core_consolidation_reopens_without_history_and_continues_in_new_branch(self):
        from serna.concept_trial import trial,open_consolidated,save_consolidated,use_branch
        from serna.core_transfer import study,evaluate
        self._archive()
        root = self.root/"core"
        with open_learner(self.archive,device="cpu") as (net,table,space):
            result = trial(net,table,space,root,seed=198,cycles=1,batch=2,n=1)
            self.assertIsNone(net.foundation)
            self.assertEqual(space,world_space(net,table))
            with self.assertRaisesRegex(ValueError,"Wrong core parent"):
                with use_branch(net,"bad",root/"guided"):
                    self.fail("Released the wrong learner")
        new = self.root/"further"
        with open_consolidated(self.archive,root/"guided",device="cpu",resume=True) as (net,table):
            self.assertEqual(len(net.foundation.replay),1)
            self.assertEqual(result["guided"]["exam"],evaluate(net,table,seed=198,n=1))
            net.learn_experience(table,*study(seed=198,cycle=2,batch=2))
            save_consolidated(net,new)
            expected = net.foundation.weights()
            more = evaluate(net,table,seed=198,n=1)
        self.assertTrue(torch.equal(net.encoder.system.model.predictor[-1].weight,
                                    self.core.predictor[-1].weight))
        # The private training files are unnecessary for cold inference.
        for filename in ("practice.safetensors","skills.safetensors"):
            (new/filename).rename(self.root/filename)
        with open_consolidated(self.archive,new,device="cpu") as (net,table):
            self.assertIsNone(net.skills)
            self.assertFalse(net.foundation.replay)
            self.assertTrue(torch.equal(net.foundation.weights(),expected))
            self.assertEqual(more,evaluate(net,table,seed=198,n=1))

    def test_inconsistent_cues_rejected_before_replay(self):
        self._archive()
        save_file({"cues":-self.table}, self.joint/"baseline.safetensors")
        with self.assertRaisesRegex(RuntimeError,"Core encoding"):
            with open_learner(self.archive,device="cpu"):
                self.fail("Loaded a different encoder")

    def test_reopen_a_checked_sleep_with_its_own_patch_and_bank(self):
        self._archive()
        folder = self.root/"sleep"
        folder.mkdir()
        table = self.net.encoder.refresh().cues
        parent = world_space(self.net,table)
        self.net.bind_library(table)
        weights = self.net.empty(1).memory.slow + .01
        self.net.skills.library.store("memory","test",weights.flatten(),weights)
        patch = self._patch()
        patch.save(folder/"edit.safetensors")
        with patch.preview(self.core):
            self.net.verifier.trained_steps.add_(1)
            save_writer(folder,"learner",self.net)
            space = self.net.save_library(self.net.encoder.refresh().cues,folder/"skills.safetensors")
        (folder/"complete.json").write_text(json.dumps(dict(restored=True)))
        (folder/"results.json").write_text(json.dumps(dict(from_space=parent,space=space)))
        with open_learner(self.archive,device="cpu",continuation=folder) as (net,_,key):
            self.assertEqual(key,space)
            self.assertEqual(len(net.skills.library),1)
            self.assertEqual(net.verifier.trained_steps.item(),5)
        (folder/"results.json").write_text(json.dumps(dict(from_space=space,space=space)))
        with self.assertRaisesRegex(ValueError,"mismatched parent"):
            with open_learner(self.archive,device="cpu",continuation=folder):
                self.fail("Different parent allowed")
