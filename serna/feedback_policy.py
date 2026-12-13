"""Small online critics for the experimental writer. No task labels or stream IDs."""
import torch
from torch.nn import functional as F


class Critic:
    """Predict reward for each candidate. Only the selected write earns feedback."""
    def __init__(self, streams, native_dim, activity_dim, channel="joint"):
        if channel not in ("native", "activity", "joint"):
            raise ValueError("Unknown critic type")
        self.channel = channel
        self.center = torch.zeros(streams, native_dim)
        size = {"native":native_dim, "activity":activity_dim, "joint":native_dim+activity_dim}[channel]
        self.weight = torch.zeros(streams, size)
        self.seen = 0

    def features(self, state, activity):
        if self.channel == "activity":
            return activity
        # The common component of the frozen state can be large. Estimate it
        # causally, within each independent stream. Test time never moves it.
        native = F.normalize(state - self.center[:, None], dim=-1)
        if self.channel == "native":
            return native
        return F.normalize(torch.cat((native, activity), dim=-1), dim=-1)

    def choose(self, state, activity):
        x = self.features(state, activity)
        expected = (x * self.weight[:, None]).sum(-1)
        # Candidates are presented in a uniformly random order.
        return expected.argmax(-1)

    def update(self, state, activity, choice, reward):
        if reward.ndim != 1 or reward.shape != choice.shape or choice.shape != state.shape[:1]:
            raise ValueError("Expected one chosen action and one scalar reward per stream")
        if not torch.isfinite(reward).all() or (reward < 0).any() or (reward > 1).any():
            raise ValueError("Expected bounded reward")
        if not self.seen:
            self.center.copy_(state.mean(1))
        x = self.features(state, activity)[torch.arange(len(choice)), choice]
        # Local normalized delta rule with decay. No backpropagation.
        predicted = (x*self.weight).sum(1)
        residual = (2*reward-1)-predicted
        self.weight.mul_(.95).add_(.65*residual[:, None]*x)
        self.seen += 1
        self.center.lerp_(state.mean(1), 1./self.seen)

    def save(self):
        return {"center": self.center.clone(), "weight": self.weight.clone(),
                "seen": torch.tensor([self.seen])}

    def restore(self, values):
        self.center.copy_(values["center"])
        self.weight.copy_(values["weight"])
        self.seen = int(values["seen"].item())


class ActivityAverage:
    """Cheap rewarded control. Track a moving average for each observed activity."""
    def __init__(self, streams, activity_dim, capacity):
        self.keys = torch.zeros(streams, capacity, activity_dim)
        self.values = torch.zeros(streams, capacity)
        self.seen = 0

    def choose(self, state, activity):
        if not self.seen:
            return torch.zeros(len(activity), dtype=torch.long)
        match = (activity @ self.keys[:, :self.seen].transpose(1, 2)) > .9
        value = torch.zeros(activity.shape[:2])
        for i in range(self.seen):
            value = torch.where(match[:, :, i], .5*(value + self.values[:, i:i+1]), value)
        return value.argmax(-1)

    def update(self, state, activity, choice, reward):
        self.keys[:, self.seen] = activity[torch.arange(len(choice)), choice]
        self.values[:, self.seen] = 2*reward-1
        self.seen += 1

    def save(self):
        return {"keys":self.keys.clone(), "values":self.values.clone(), "seen":torch.tensor([self.seen])}

    def restore(self, values):
        self.keys.copy_(values["keys"])
        self.values.copy_(values["values"])
        self.seen = int(values["seen"].item())
