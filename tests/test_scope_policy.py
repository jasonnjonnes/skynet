from collections import Counter
import unittest

import torch

from serna.scope_phrases import PHRASES
from serna.scope_policy import focus, recursive_fit, windows
from serna.scope_replication import PHRASES as REPLICATION
from serna.scope_trial import NOVEL, first_is_on, grid, label_grid, summarize
from serna.transfer_memory import words


class ScopePolicyTests(unittest.TestCase):
    def test_challenges_have_no_count_or_subject_shortcut(self):
        self.assertEqual(len({name for name,_,_ in PHRASES}), 6)
        fixed = 0
        for _, a, b in PHRASES:
            rows = grid((a,b), NOVEL)
            fixed += all(words(x).index("not") == words(y).index("not") for _,x,y in rows)
            for query,x,y in rows:
                self.assertEqual(Counter(words(x)), Counter(words(y)))
                self.assertEqual(words(x).count("not"),1)
                self.assertEqual(words(x).count(query),1)
            for i in range(0,8,2):
                self.assertEqual(rows[i][1:], rows[i+1][1:])
        self.assertGreaterEqual(fixed,2)

    def test_label_panel_moves_the_word_into_a_quote(self):
        for (q,x,y), is_on in zip(label_grid(), first_is_on().tolist(), strict=True):
            self.assertCountEqual(words(x), words(y))
            for text,truth in [(x,is_on),(y,not is_on)]:
                target = focus(q,text)
                self.assertNotIn("label",target)
                self.assertEqual(("on" in words(target)) != ("not" in words(target)), truth)

    def test_scalar_update_matches_regularized_linear_solution(self):
        g = torch.Generator().manual_seed(351)
        z = torch.randn(2,6,3,generator=g,dtype=torch.float64)
        a = torch.randn(2,6,2,generator=g,dtype=torch.float64)
        rewards = torch.rand(2,6,2,generator=g,dtype=torch.float64)
        design = (a.unsqueeze(-1)*z.unsqueeze(-2)).flatten(2)
        labels = []
        def fitted(n):
            features = design[:,:n]
            truth = torch.stack(labels,dim=1).unsqueeze(-1)
            return torch.linalg.solve(features.mT @ features + torch.eye(6,dtype=a.dtype)*0.1,
                                      features.mT @ truth)
        def feedback(t, action):
            self.assertEqual(len(labels),t)
            if t:
                expected = ((design[:,t:t+1] @ fitted(t)).flatten()<0).long()
                self.assertTrue(torch.equal(action,expected))
            else:
                self.assertFalse(action.any())
            reward = rewards[torch.arange(2),t,action]
            labels.append((2*reward-1)*(1-2*action))
            return reward
        w = recursive_fit(z,a,feedback,ridge=.1)
        torch.testing.assert_close(w.flatten(1), fitted(6).squeeze(-1))

    def test_reassignment_preserves_downstream_key_and_catches_ties(self):
        # A is the reliable report exactly when its queried lamp is on.
        # The old order alternates and the old answer key never changes.
        red = torch.tensor([[True,False]])
        winner = (~red).long()
        scores = torch.nn.functional.one_hot(winner,2).float().unsqueeze(0)
        logits = (first_is_on().float()*2-1).expand(1,1,2,8)
        for scale, accuracy in [(1,1.),(-1,0.),(0,.5)]:
            report,_ = summarize(scale*logits,scores,red,winner)
            self.assertEqual(report["answers"], accuracy)
            self.assertEqual(report["selection"], accuracy)
            for key in ("both_orders","query_flip","query_stay","all_eight","distractor"):
                # A fixed first choice gets both right half the time if
                # the correct choice is identical for both members.
                expected = accuracy if key in ("query_stay","distractor") else float(scale > 0)
                self.assertEqual(report[key], expected, key)

    def test_replication_holds_query_counts_and_distances(self):
        forms = {name for name,_,_ in PHRASES}
        self.assertEqual(len({name for name,_,_ in REPLICATION} - forms),8)
        self.assertEqual(sum(x.count(".") == 1 for _,x,_ in REPLICATION),4)
        for _, a, b in REPLICATION:
            for q,x,y in grid((a,b), ("orange","silver")):
                self.assertCountEqual(words(x),words(y))
                for text in (x,y):
                    self.assertEqual(words(text).count(q),1)
                    self.assertEqual(words(text).count("not"),1)
                    self.assertEqual(len(list(windows(q,text))),6)

    def test_windows_cannot_see_beyond_eight_words_or_across_periods(self):
        prefix = "Two extra words. The green "
        sentence = prefix + "one two three four five six seven eight nine"
        left, right, _, _, wide, _ = windows("green",sentence)
        self.assertEqual(left, ["the"])
        self.assertEqual(right, ["one","two","three","four"])
        self.assertEqual(len(wide),8)
        self.assertNotIn("nine",wide)

    def test_no_reward_vector(self):
        with self.assertRaises(ValueError):
            recursive_fit(torch.ones(2,1,3), torch.ones(2,1,4), lambda t,x: torch.zeros(2,2))
