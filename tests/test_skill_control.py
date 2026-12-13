import unittest

import torch

from serna.circuit_baselines import predict
from serna.circuit_exam import local_table
from serna.circuit_panels import unpack
from serna.skill_control import fit_history
from serna.skill_panels import panels


def apply_rule(x, sensor, output):
    y = x.clone()
    y[..., output] *= -x[..., sensor]
    return y


class HistoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        # The study covers all combinations of the first five sensors.
        # At test time sensors 0 and 1 agree for all eight observations and
        # disagree for every question, defeating the local table's tiebreak.
        self.study = unpack(torch.arange(32)[None])
        self.x = unpack(torch.tensor([[0,3,4,7,8,11,12,15]]) + 64)
        self.q = unpack(torch.tensor([[1,2,5,6,9,10,13,14]]) + 128)

    def test_full_law_has_priority_and_row_can_move_to_new_output(self):
        a, b = apply_rule(self.study,1,7), apply_rule(self.study,0,6)
        bank = fit_history(self.study.repeat(2,1,1), torch.cat([a,b]))
        y = apply_rule(self.x,1,7)
        expected = apply_rule(self.q,1,7)
        local = predict(local_table(self.x,y), self.q)
        self.assertFalse(torch.equal(local, expected))
        self.assertTrue(torch.equal(bank(self.x, y, self.q), expected))
        portable = fit_history(self.study, a)
        result = portable(self.x, apply_rule(self.x,1,9), self.q)
        self.assertTrue(torch.equal(result, apply_rule(self.q,1,9)))

    def test_conflicting_supported_laws_fall_back_to_current_table(self):
        a, b = apply_rule(self.study,1,7), apply_rule(self.study,0,7)
        bank = fit_history(self.study.repeat(3,1,1), torch.cat([a,b,a]))
        self.assertEqual(len(bank.laws), 2)
        for output in (7, 9):
            y = apply_rule(self.x,1,output)
            local = predict(local_table(self.x,y), self.q)
            self.assertTrue(torch.equal(bank(self.x,y,self.q), local))
        # Neither previously learned function can explain sensor 2.
        y = apply_rule(self.x,2,7)
        self.assertTrue(torch.equal(bank(self.x,y,self.q), predict(local_table(self.x,y),self.q)))

    def test_full_size_history_is_reusable_and_row_order_independent(self):
        p = panels(327, 12, "cpu")
        train, test = p["train"], p["repeat"]
        bank = fit_history(train.x, train.y)
        self.assertEqual(bank.effects.shape[0], 4096)
        self.assertEqual(bank.effects.dtype, torch.bool)
        self.assertEqual(len(test.x), 288)
        x, y, q = test.x[:, :8], test.y[:, :8], test.q
        result = bank(x,y,q)
        self.assertEqual(result.shape, (288,96,12))
        self.assertTrue((result.abs() == 1).all())
        self.assertTrue(torch.equal(result.flip((0,1)), bank(x.flip(0),y.flip(0),q.flip((0,1)))))
        self.assertGreater(float((result == test.truth).all(-1).float().mean()), .85)

    def test_invalid_shapes_and_values(self):
        with self.assertRaises(ValueError):
            fit_history(self.study, self.study[:, :-1])
        bank = fit_history(self.study, self.study)
        with self.assertRaises(ValueError):
            bank(self.x, self.x*0, self.q)
        with self.assertRaises(ValueError):
            bank(self.x, self.x, self.q.repeat(2,1,1))
        self.assertTrue(torch.equal(bank(self.x, self.x, self.q), self.q))


if __name__ == "__main__":
    unittest.main()
