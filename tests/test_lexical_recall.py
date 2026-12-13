"""CPU tests for session-local lexical memory and the live probability mixture."""
import math
import unittest

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from serna.lexical_recall import (
    AGE, CAPACITY, PIECES, LexicalRecall, Lexicon, Readout, marginal_loss,
)


EOS = 2
VOCAB = 11


def row(age, *ids):
    return [age, *ids, *([0] * (PIECES - len(ids)))]


def fixture():
    # 4 and 4,5 are both complete lexical units. Two occurrences of 4,5
    # contribute to exactly the same continuation, from different turns.
    memory = torch.tensor([row(3, 4), row(2, 4, 5), row(1, 4, 5),
                           row(1, 4, 6), row(1, 7), row(0)])
    mass = torch.tensor([.1, .2, .1, .15, .25, 0., .2])
    return memory, mass


class ReadoutTests(unittest.TestCase):
    def test_marginalize_overlapping_prefixes_and_emit_eos(self):
        memory, mass = fixture()
        reader = Readout(memory, mass.log(), EOS)
        lm = torch.arange(1, VOCAB + 1, dtype=torch.float)
        lm /= lm.sum()
        logits = lm.log()[None]
        first = reader.log_probs(logits).exp()[0]
        wanted = .2 * lm
        wanted[4] += .55
        wanted[7] += .25
        torch.testing.assert_close(first, wanted)
        # Prefix probabilities include the regional model at every step,
        # including when a complete shorter word competes with longer ones.
        reader.advance(torch.tensor([4]))
        second = reader.log_probs(logits).exp()[0]
        wanted = .2 * lm[4] * lm
        wanted[EOS] += .1
        wanted[5] += .3
        wanted[6] += .15
        torch.testing.assert_close(second, wanted / first[4])
        reader.advance(torch.tensor([5]))
        third = reader.log_probs(logits).exp()[0]
        wanted = .2 * lm[4] * lm[5] * lm
        wanted[EOS] += .3
        torch.testing.assert_close(third, wanted / (first[4] * second[5]))
        joint = first[4] * second[5] * third[EOS]
        torch.testing.assert_close(joint, .3 + .2 * lm[4] * lm[5] * lm[EOS])

    def test_parallel_prefixes_match_independent_autoregressive_reads(self):
        memory, mass = fixture()
        original = memory.clone()
        batch = Readout(memory, mass.log(), EOS)
        singles = [Readout(memory, mass.log(), EOS) for _ in range(3)]
        # Every branch sees the identical first prediction. Later branches
        # diverge on observed pieces, without sharing the resulting posterior.
        logits = torch.linspace(-1., 1., VOCAB)[None]
        first = batch.log_probs(logits)
        for single in singles:
            torch.testing.assert_close(single.log_probs(logits), first)
        for ids in ([4, 4, 9], [5, 6, 4]):
            batch.advance(torch.tensor(ids))
            logits = torch.stack([logits[0].roll(i + 1) for i in range(3)])
            actual = batch.log_probs(logits)
            for i, (single, piece) in enumerate(zip(singles, ids)):
                single.advance(torch.tensor([piece]))
                expected = single.log_probs(logits[i:i+1])
                torch.testing.assert_close(actual[i:i+1], expected)
            torch.testing.assert_close(actual.exp().sum(-1), torch.ones(3))
            # Once a prefix has no lexical match it stays on the LM, even
            # when the next token could have started a new lexical match.
            torch.testing.assert_close(actual[2], logits[2].log_softmax(-1))
        torch.testing.assert_close(memory, original)

    def test_full_length_unit_still_has_an_end_symbol(self):
        pieces = [4 + i % 4 for i in range(PIECES)]
        memory = torch.tensor([row(1, *pieces)])
        reader = Readout(memory, torch.tensor([0., -torch.inf]), EOS)
        for piece in [*pieces, EOS]:
            probs = reader.log_probs(torch.zeros(1, VOCAB)).exp()[0]
            self.assertEqual(float(probs.sum()), 1.)
            self.assertEqual(float(probs[piece]), 1.)
            reader.advance(torch.tensor([piece]))


class LexiconTests(unittest.TestCase):
    def test_incremental_and_batched_frames_match_across_both_eviction_limits(self):
        words = ['<pad>', '<bos>', '<eos>', '<unk>', 'alpha', 'beta', 'gamma', '.']
        tokenizer = Tokenizer(WordLevel(dict(zip(words, range(len(words)))), unk_token='<unk>'))
        tokenizer.pre_tokenizer = Whitespace()
        lexicon = Lexicon(tokenizer, len(words))
        history = []
        state = torch.tensor(lexicon.frame(history))
        messages = ['alpha beta.', 'gamma', '', 'unknown', *(['beta'] * AGE),
                    'alpha ' * (CAPACITY + 3) + 'beta', 'gamma.']
        for message in messages:
            history.append(message)
            previous = state.clone()
            updated = lexicon.advance(state, message)
            torch.testing.assert_close(state, previous)
            state = updated
            torch.testing.assert_close(state, torch.tensor(lexicon.frame(history)))
            self.assertEqual(tuple(state.shape), (CAPACITY, PIECES + 1))
        self.assertEqual(state[-3:, :2].tolist(), [[2, 5], [1, 6], [1, 7]])
        for _ in range(AGE):
            state = lexicon.advance(state, '')
        self.assertFalse(state.any())

    def test_marginal_loss_and_gradient_include_every_matching_occurrence(self):
        memory, mass = fixture()
        logits = mass.log().repeat(2, 1).requires_grad_()
        targets = torch.tensor([row(1, 4, 5)[1:], row(0)[1:]])
        loss = marginal_loss(logits, memory.expand(2, -1, -1), targets)
        self.assertAlmostEqual(float(loss), -(math.log(.3) + math.log(.2)) / 2, places=6)
        loss.backward()
        # Gradient of negative log mass is p minus the posterior over the
        # acceptable positions. Prefix-only matches receive no credit.
        expected = mass.repeat(2, 1)
        expected[0, 1] -= 2/3
        expected[0, 2] -= 1/3
        expected[1, -1] -= 1
        torch.testing.assert_close(logits.grad, expected / 2)

    def test_learned_scores_mask_padding_and_backpropagate(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(719)
            head = LexicalRecall(width=16, hidden=8)
            table = torch.randn(VOCAB, 16)
        memory, _ = fixture()
        frames = torch.stack([memory, torch.zeros_like(memory)])
        scores = head(table, frames)
        self.assertTrue(torch.isneginf(scores[0, -2]))
        self.assertTrue(torch.isneginf(scores[1, :-1]).all())
        self.assertTrue(torch.isfinite(scores[:, -1]).all())
        logits = torch.linspace(-2., 2., VOCAB)[None]
        empty = Readout(frames[1], scores[1], EOS)
        torch.testing.assert_close(empty.log_probs(logits), logits.log_softmax(-1))
        loss = marginal_loss(scores, frames, torch.stack([memory[1, 1:], memory[-1, 1:]]))
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for module in (head.project, head.encoder, head.query, head.fallback):
            gradients = [p.grad for p in module.parameters()]
            self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in gradients))
            self.assertGreater(sum(float(g.abs().sum()) for g in gradients), 0.)


if __name__ == "__main__":
    unittest.main()
