from dataclasses import replace
import json
import unittest
from unittest.mock import patch

import torch

from serna.circuit_panels import unpack
from serna.compound_probe import _coverage, diagnose
from serna.custom import CustomSerena, SerenaConfig
from serna.skill_library import SkillLibrary
from serna.skill_panels import BUTTONS, FAMILIES, panels
from serna.subconscious import features
from serna.world_learner import WorldLearner


class CompoundProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_exhaustive_signed_predicates_and_whole_laws(self):
        cues = features(unpack(torch.arange(4096)))
        bank = SkillLibrary("test")
        slow = torch.zeros(4, 12, cues.size(-1))
        laws = []
        for i in range(4):
            # Sensors zero and one, destination two. A portable row ignores
            # the destination. Each sign must still match exactly.
            laws.append(((4, 3, i, i),))
            slow[i, 2, :3] = torch.tensor([-1, 1 if i & 1 else -1, 1 if i & 2 else -1])
        skill = slow[1:2].roll(-2, dims=1)
        bank.store("skill", "one", skill.flatten(), skill)
        bank.store("memory", "whole", slow[2].flatten(), slow[2:3])
        slow[0] = slow[3]   # Correct sensor pair, wrong signs
        slow[1, 9, 0] = 1   # Right active function, spurious extra toggle
        report = _coverage("conjunction", laws, slow, bank, cues)
        self.assertEqual(report["slow_laws_exact"], 2)
        self.assertEqual(report["slow_active_laws_exact"], 3)
        self.assertEqual(report["slow_inactive_exact"], 43)
        self.assertEqual(report["memory_laws_exact"], 1)
        self.assertEqual(report["slow_wrong_polarity"], 1)
        self.assertEqual(report["skill_wrong_polarity_only"], 3)
        self.assertEqual(report["polarity"]["+-"]["skill_exact"], 1)
        self.assertEqual(report["polarity"]["-+"]["skill_exact"], 0)
        self.assertEqual(report["polarity"]["--"]["slow_wrong_polarity"], 1)

    def test_paired_observations_and_exam_isolation_on_real_learner(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(4312)
            core = CustomSerena(replace(SerenaConfig.tiny(), width=96))
            core.attach_verifier().eval().requires_grad_(False)
            core.verifier.ready.fill_(True)
            core.enable_batched()
            net = core.world_learner(64).eval().requires_grad_(False)
            table = net.encoder.base.cues
            bank = net.bind_library(table, space="existing")
            w = torch.randn(1, 12, 79)
            bank.library.store("memory", "fixture", w.flatten(), w)
            original = {k: t.clone() for k, t in net.state_dict().items()}
            original_table = table.clone()
            seed = 4132
            data = panels(seed, 1, table.device)
            study, exam = data["train"], data["repeat"]
            observe, promote = WorldLearner.observe, WorldLearner.promote
            seen = {False: [], True: []}
            probes = {False: [], True: []}

            def watch(branch, state, x, y, table):
                self.assertFalse(torch.is_grad_enabled())
                self.assertEqual(len(branch.skills.library), 0)
                seen[branch.skills.compose].append((x.clone(), y.clone()))
                return observe(branch, state, x, y, table)

            def review(branch, state, table, q, truth):
                self.assertEqual(len(branch.skills.library), 0)
                probes[branch.skills.compose].append((q.clone(), truth.clone()))
                return promote(branch, state, table, q, truth)

            with patch.object(WorldLearner, "observe", watch), patch.object(WorldLearner, "promote", review):
                report = diagnose(net, table, seed=seed, worlds=1)
            json.dumps(report, allow_nan=False)
            for enabled in (False, True):
                self.assertEqual(len(seen[enabled]), 8)
                for i, (x, y) in enumerate(seen[enabled]):
                    self.assertTrue(torch.equal(x, study.x[:, i*4:i*4+4]))
                    self.assertTrue(torch.equal(y, study.y[:, i*4:i*4+4]))
                self.assertEqual(len(probes[enabled]), len(FAMILIES))
                for i, (q, truth) in enumerate(probes[enabled]):
                    self.assertTrue(torch.equal(q, study.q[study.family == i]))
                    self.assertTrue(torch.equal(truth, study.truth[study.family == i]))
            # Inverting the order and destroying repeat support must be harmless.
            swapped = replace(exam, **{k: t.flip(0) for k, t in vars(exam).items()})
            data["repeat"] = replace(swapped, x=None, y=None)
            with patch("serna.compound_probe.panels", return_value=data):
                self.assertEqual(diagnose(net, table, seed=seed, worlds=1), report)
                data["repeat"] = replace(swapped, truth=-swapped.truth)
                changed = diagnose(net, table, seed=seed, worlds=1)
            for arm in ("on", "off"):
                for family in FAMILIES:
                    row = report[arm][family]
                    self.assertEqual(set(row["exact"]), {"8", "16", "32", "slow"})
                    self.assertEqual(row["promotion"]["episodes"], BUTTONS)
                    self.assertEqual(row["coverage"]["targets"], BUTTONS * 3)
                    for key in ("coverage", "promotion"):
                        self.assertEqual(row[key], changed[arm][family][key])
            self.assertNotEqual(report, changed)
            self.assertIs(net.skills, bank)
            self.assertEqual(len(bank.library), 1)
            self.assertTrue(torch.equal(bank.library.lookup("memory", "fixture").weights, w))
            self.assertTrue(torch.equal(table, original_table))
            for k, t in net.state_dict().items():
                self.assertTrue(torch.equal(t, original[k]), k)
