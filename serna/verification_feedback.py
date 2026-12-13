"""Matched sleep replays to isolate the effect of verifier feedback on a writer."""
from time import monotonic

import torch

from .learning_curve import save_new
from .retention_probe import dump
from .subconscious_sleep import SEEDS, writer
from .verification_cases import arguments, load_verifier, observed_score, practice, propose


ARMS = ("uniform", "feedback", "shuffled")


def credit(review, arm):
    """Equal total weight. A veto increases the scrutiny given to the example.

    Only the sign of the *observed* counterfactual reward teaches good/bad.
    Even a confidently mistaken veto cannot label a helpful edit as harmful.
    """
    priority = 1. + 2.*review.reject.float() + review.defer.float()
    if arm == "shuffled":
        priority = priority.roll(1)
    elif arm == "uniform":
        priority = torch.ones_like(priority)
    elif arm != "feedback":
        raise ValueError("Unknown credit policy")
    return priority / priority.mean()


def trial(model, judge, blocks, arm):
    costs, rewards, reviews = [], [], []
    prior = None
    for a, b, q, y in blocks:
        if prior is None:
            prior = model.empty(len(a), b.size(-1), a.size(-1))
        candidate, x, decisions = propose(model, prior, a, b)
        review = judge.review(x)
        current = -observed_score(candidate.fast, q, y).mean(1)
        durable = -observed_score(candidate.slow, q, y).mean(1)
        with torch.no_grad():
            original = -observed_score(prior.fast, q, y).mean(1)
            original_slow = -observed_score(prior.slow, q, y).mean(1)
            reward = .6*(original-current) + .4*(original_slow-durable)
        # Every observation shares the measured credit of its whole transaction.
        estimated = torch.stack([d.expected_gain.mean(1) for d in decisions]).mean(0)
        calibration = (estimated - (reward*6).tanh()).square()
        damage = (current-original).relu() + (durable-original_slow).relu()
        error = .6*current + .4*durable + .1*calibration + .2*damage
        costs.append((error * credit(review, arm)).mean())
        rewards.append(reward)
        reviews.append(torch.stack((review.accept, review.reject, review.defer), 1))
        # Shadow replay: keep the same intervention budget on all arms.
        prior = candidate
    return torch.stack(costs).mean(), torch.cat(rewards), torch.cat(reviews)


def run(args):
    start = monotonic()
    judge = load_verifier(args.store, args.device)
    locked = {k:v.clone() for k,v in judge.state_dict().items()}
    report = {}
    for seed in SEEDS:
        report[seed] = {}
        for arm in ARMS:
            model = writer(args.source, seed, 1000, args.device).train().requires_grad_(True)
            opt = torch.optim.AdamW(model.parameters(), lr=.0007, weight_decay=.001)
            rewards, flags = [], []
            for i in range(96):
                blocks = practice(79000000+seed*1000+i, 16, (7,8,10,12)[(i//4)%4], args.device, i%4)
                opt.zero_grad(set_to_none=True)
                loss, delta, decisions = trial(model, judge, blocks, arm)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
                opt.step()
                rewards.append(delta)
                flags.append(decisions)
            if any(not torch.equal(v, locked[k]) for k,v in judge.state_dict().items()):
                raise RuntimeError("Verifier changed during writer replay")
            save_new(args.store, f"{arm}-{seed}", {k:v.detach().cpu() for k,v in model.state_dict().items()})
            stats = dict(beneficial=int((torch.cat(rewards)>0).sum()), votes=torch.cat(flags).sum(0).tolist())
            report[seed][arm] = stats
            print(seed, arm, stats, round(monotonic()-start,1), "seconds", flush=True)
    dump(args.store/"feedback.json", report)


if __name__ == "__main__":
    run(arguments())
