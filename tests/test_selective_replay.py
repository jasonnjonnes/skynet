from copy import deepcopy
import unittest
from unittest.mock import patch

import torch

from serna import selective_replay as replay
from serna.association_trial import Association, Bundle
from serna.reading import Question


class SelectiveReplayTest(unittest.TestCase):
    def test_splits_reserve_sentinel_and_held_out_passages(self):
        current, pool, sentinel, tests = replay.splits(31337)
        parts = [current, pool, sentinel, *tests.values()]
        seen = set()
        for rows in parts:
            passages = {q.passage for q in rows}
            self.assertTrue(seen.isdisjoint(passages))
            seen.update(passages)
            self.assertEqual(len(rows) % 4, 0)
        for q in current + tests["fresh"] + tests["blind"]:
            name = q.question.split()[2]
            answer = q.answers[0]
            if q.family == "revised":
                self.assertIn(f"{name} switched to the {answer}.", q.passage)
            elif q.family == "stable":
                self.assertIn(f"{name} carried the {answer}.", q.passage)
            else:
                self.assertEqual(answer, "unknown")
                self.assertNotIn(name, q.passage.replace(",", "").split())

    def test_schedule_shared_pool_and_priority(self):
        a, b = replay.schedule(19, 3, 80, 128, 64, 16)
        torch.testing.assert_close((a, b), replay.schedule(19, 3, 80, 128, 64, 16))
        self.assertEqual(a.shape, (3, 12))
        self.assertTrue(torch.all(a < 20))
        self.assertTrue(torch.all((20 <= b) & (b < 52)))
        self.assertEqual(len(set(b[0].tolist())), 16)
        priority = torch.arange(64, dtype=torch.float)
        torch.testing.assert_close(replay.select(b[0], priority, "weak"), b[0].flip(0)[:4])
        torch.testing.assert_close(replay.select(b[0], priority, "uniform"), b[0][:4])
        self.assertEqual(replay.indices(a[0]).numel(), 48)
        with self.assertRaises(ValueError):
            replay.schedule(7, 1, 80, 128, 64, 6)

    def test_forgetting_is_paired_per_item_and_complete_group(self):
        items = [Question("", "", ("a",))] * 8
        result = replay.compare(items, [True] * 4 + [False] * 4, [False] * 4 + [True] * 4)
        self.assertEqual(result["questions"], dict(correct=4, total=8, lost=4, gained=4))
        self.assertEqual(result["all_four"], dict(correct=1, total=2, lost=1, gained=1))

    def tiny(self):
        rng = torch.Generator().manual_seed(721)
        cache = {"embedding": torch.randn(17, 12, generator=rng),
                 "observe_projection.weight": torch.randn(8, 12, generator=rng)}

        def make(rows):
            def ids(length):
                return torch.randint(1, 17, (rows, length), generator=rng)
            return Bundle(ids(6), ids(4), ids(2), [None] * rows)

        return Association(cache, 0, d=8, delta=True), make(48), make(8), replay.schedule(9, 3, 16, 32, 8, 4)

    def test_same_current_exposure_and_matched_replay_budget(self):
        model, train, sentinel, plan = self.tiny()
        for mode in replay.MODES:
            stats = replay.fit(deepcopy(model), train, sentinel, plan, 1, mode, .001)
            self.assertEqual(stats["accepted"], 3)
            self.assertEqual(stats["current_rows"], 12)
            self.assertEqual(stats["replay_rows"], 0 if mode == "none" else 12)
            self.assertTrue(torch.isfinite(torch.tensor(stats["sentinel_after"])))

    def test_rejected_middle_update_restores_adam_and_weights(self):
        model, train, sentinel, plan = self.tiny()
        reference = deepcopy(model)
        real_loss = replay.losses
        readings = iter([.5, .4, .9, .3, .3])

        def controlled(m, data, take, bos):
            if data is sentinel:
                return torch.tensor([next(readings)])
            return real_loss(m, data, take, bos)

        with patch.object(replay, "losses", controlled):
            stats = replay.fit(model, train, sentinel, plan, 1, "weak", .001, max_drift=.1, window=1)
        self.assertEqual(stats["rejected_blocks"], [[1, 2]])
        self.assertEqual(stats["accepted"], 2)
        replay.fit(reference, train, sentinel, tuple(x[[0, 2]] for x in plan), 1, "weak", .001)
        torch.testing.assert_close(model.state_dict(), reference.state_dict(), atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
