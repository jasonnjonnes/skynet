import re
import unittest

import torch

from serna.association_transfer import challenges
from serna.learned_scope import AssociationReader
from serna.online_association import OnlineAssociation


class OnlineAssociationTests(unittest.TestCase):
    def test_same_reports_require_opposite_answers(self):
        for name,(rows,keys) in challenges().items():
            if name.startswith("support"):
                continue
            self.assertEqual(len(rows),32)
            for i in range(0,len(rows),2):
                self.assertEqual(rows[i][1:],rows[i+1][1:])
                self.assertNotEqual(rows[i][0],rows[i+1][0])
                self.assertEqual(keys[i]+keys[i+1],1)

    def test_live_keys_follow_actual_state(self):
        for name,(rows,keys) in challenges().items():
            for (query,a,b),key in zip(rows,keys,strict=True):
                for i,report in enumerate((a,b)):
                    sentences = report.strip(".").split(". ")
                    subject = query
                    if name=="linked":
                        subject = next(s.split()[-1] for s in sentences if query in s)
                    statement = next(s for s in sentences if subject in s
                                     and re.search(r" (on|off|open|closed)$",s))
                    positive = statement.split()[-1] in ("on","open")
                    self.assertEqual(positive != (" not " in statement), i==key)

    def test_feedback_survives_reload_without_changing_reader(self):
        reader = OnlineAssociation(torch.zeros(10),AssociationReader(10,8))
        before = {k:v.clone() for k,v in reader.reader.state_dict().items()}
        reader.feedback(.3,0,0.)
        self.assertLess(reader.evidence.item(),0.)
        fresh = OnlineAssociation(torch.zeros(10),AssociationReader(10,8))
        fresh.load_state_dict(reader.state_dict())
        self.assertEqual(fresh.evidence.item(),reader.evidence.item())
        self.assertEqual(fresh.precision.item(),reader.precision.item())
        for name,w in fresh.reader.state_dict().items():
            self.assertTrue(torch.equal(w,before[name]))

    def test_invalid_feedback_does_not_write(self):
        reader = OnlineAssociation(torch.zeros(10),AssociationReader(10,8))
        for args in ((float("nan"),0,1.),(1.,-1,0.),(1.,0,2.)):
            with self.assertRaises(ValueError):
                reader.feedback(*args)
        self.assertEqual(float(reader.evidence),0.)
