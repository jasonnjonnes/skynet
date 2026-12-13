from copy import deepcopy
import unittest

import torch
from torch.nn import functional as F

from serna.latent_world import ACTIONS, SIZE, World
from serna.world_experience import EDGES, Stream, collect
from serna.world_memory import Memory, PlasticWriter, bind, learn
from serna.world_sleep import LearnedGain, replay_loss, restore_if_worse, snapshot


def sensors():
    rng = torch.Generator().manual_seed(321)
    result = {}
    for split in ("train", "guard", "test"):
        for kind, count in (("state", SIZE + 4), ("action", ACTIONS + 3)):
            vectors = F.normalize(torch.randn(count, 9, generator=rng), dim=-1)
            result[f"native_{split}_{kind}"] = vectors
            result[f"embedding_{split}_{kind}"] = vectors.flip(-1)
    return result


class WorldExperienceTests(unittest.TestCase):
    def test_collect_only_needs_reset_and_step(self):
        class InteractiveWorld:
            def __init__(self):
                self.calls = []

            def reset(self, state):
                self.calls.append(("reset", state))
                self.current = state

            def step(self, action):
                self.calls.append(("step", action))
                return (self.current + action) % SIZE

        world = InteractiveWorld()
        edges = [EDGES - 1, 0, ACTIONS + 1, EDGES - 1]
        self.assertEqual(collect(world, edges), [1, 0, 2, 1])
        self.assertEqual(world.calls, [
            ("reset", 5), ("step", 2), ("reset", 0), ("step", 0),
            ("reset", 1), ("step", 1), ("reset", 5), ("step", 2)])

    def test_feature_sources_share_interventions_and_recorded_worlds(self):
        data = sensors()
        native = Stream(data, "test", 91)
        embedding = Stream(data, "test", 91, source="embedding")
        families = ("mirror", "funnel", "grid")
        a, b = native.sample(6, families), embedding.sample(6, families)
        self.assertEqual(native.history, embedding.history)
        self.assertTrue(torch.equal(a.order, b.order))
        self.assertTrue(torch.equal(a.observed, b.observed))
        self.assertTrue(torch.equal(a.states.flip(-1), b.states))
        self.assertTrue(torch.equal(a.actions.flip(-1), b.actions))
        self.assertTrue(torch.equal(a.order.sort(1).values, torch.arange(EDGES).expand(6, -1)))
        expected = torch.tensor([World(*spec).signature() for spec in native.history])
        self.assertTrue(torch.equal(a.recorded(), expected))
        rows = torch.arange(6)
        for t, ((key, value), (other, shuffled)) in enumerate(zip(a.stream(), a.stream(shuffle=True))):
            edge = a.order[:, t]
            correct = bind(a.states[rows, edge // ACTIONS], a.actions[rows, edge % ACTIONS])
            torch.testing.assert_close(key, correct)
            torch.testing.assert_close(value, a.states[rows, expected[rows, edge]])
            torch.testing.assert_close(other, key)
            torch.testing.assert_close(shuffled, value.roll(1, 0))

    def test_forbidden_worlds_excluded_across_samples_and_splits(self):
        data = sensors()
        guard = Stream(data, "guard", 17)
        guard.sample(5)
        original = guard.forbidden.copy()
        # Same seed guarantees at least one attempted duplicate.
        stream = Stream(data, "train", 17, exclude=guard.forbidden)
        stream.sample(4)
        stream.sample(3)
        generated = {World(*spec).signature() for spec in stream.history}
        self.assertEqual(len(generated), 7)
        self.assertTrue(generated.isdisjoint(original))
        self.assertEqual(stream.forbidden, original | generated)
        self.assertEqual(guard.forbidden, original)
        for split in ("train", "guard"):
            with self.assertRaises(ValueError):
                Stream(data, split, 19).sample(1, ("shuffle", "mirror"))

    def test_replay_writes_detached_observations_and_has_finite_gradients(self):
        episode = Stream(sensors(), "train", 123).sample(3)
        episode.states.requires_grad_(True)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(23)
            writer = PlasticWriter(hidden=8)
        observed = []

        def capture(module, inputs):
            observed.append(inputs[2])

        handle = writer.register_forward_pre_hook(capture)
        try:
            cost = replay_loss(writer, episode)
        finally:
            handle.remove()
        self.assertTrue(torch.isfinite(cost))
        self.assertEqual(len(observed), EDGES)
        self.assertFalse(any(v.requires_grad for v in observed))
        rows = torch.arange(len(episode.states))[:, None]
        torch.testing.assert_close(torch.stack(observed, dim=1), episode.states[rows, episode.observed])
        gradients = torch.autograd.grad(cost, tuple(writer.parameters()))
        self.assertTrue(all(torch.isfinite(g).all() for g in gradients))
        self.assertGreater(sum(float(g.abs().sum()) for g in gradients), 0.)

    def test_replay_loss_uses_observed_destinations_for_both_horizons(self):
        episode = Stream(sensors(), "test", 17).sample(1, "funnel")
        # No writes predict the zero vector. Unequal norms make the expected
        # loss sensitive to which states appeared and when they were reached.
        episode.states = torch.diag(torch.arange(1., SIZE + 1)).unsqueeze(0)
        episode.actions = episode.actions[..., :SIZE]
        sequence = episode.observed[0].tolist()
        table = dict(zip(episode.order[0].tolist(), sequence))
        immediate = [sum((s + 1)**2 for s in sequence[:n]) / n for n in (3, 6, 12, 18)]
        future = [table[table[edge] * ACTIONS + action] for edge in range(EDGES) for action in range(ACTIONS)]
        expected = .75 * sum(immediate) / len(immediate) + .25 * sum((s + 1)**2 for s in future) / len(future)
        self.assertAlmostEqual(replay_loss("none", episode).item(), expected, places=5)

    def test_failed_promotion_restores_model_and_optimizer(self):
        for candidate in (1., 1.5, -1., float("nan"), float("inf")):
            with self.subTest(candidate=candidate):
                model = LearnedGain()
                optimizer = torch.optim.AdamW(model.parameters(), lr=.025)
                # Populate momentum and step counters without a training step.
                optimizer.state[model.rate] = dict(step=torch.tensor(7.), exp_avg=torch.tensor(.1),
                                                   exp_avg_sq=torch.tensor(.03))
                before = snapshot(model), deepcopy(optimizer.state_dict())
                with torch.no_grad():
                    model.rate.add_(2.)
                optimizer.param_groups[0]["lr"] = .99
                for tensor in optimizer.state[model.rate].values():
                    tensor.add_(3.)
                self.assertFalse(restore_if_worse(model, optimizer, before, 1., candidate))
                torch.testing.assert_close(model.state_dict(), before[0])
                self.assertEqual(optimizer.state_dict(), before[1])

    def test_ridge_matches_regularized_least_squares_at_each_budget(self):
        episode = Stream(sensors(), "train", 931).sample(2)
        memory = Memory.empty(episode.states.double())
        keys, values = [], []
        for t, (key, value) in enumerate(episode.stream(), 1):
            keys.append(key.double())
            values.append(value.double())
            memory = learn("ridge", memory, keys[-1], values[-1])
            if t in (1, 3, 6, 12, EDGES):
                x, y = torch.stack(keys, 1), torch.stack(values, 1)
                gram = x.mT @ x + .1 * torch.eye(x.size(-1), dtype=x.dtype)
                expected = torch.linalg.solve(gram, x.mT @ y)
                torch.testing.assert_close(memory.weights, expected, atol=1e-10, rtol=1e-10)
