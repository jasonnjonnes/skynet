"""Paired empty-bank diagnostic of online composition and promotion.

Only the repeat-panel scores test unseen inputs. Exhaustive functional
coverage includes the support states and describes *what* was learned.
"""
from collections import Counter
from copy import copy
from dataclasses import replace

import numpy as np
import torch

from .circuit_panels import unpack
from .circuit_world import BITS
from .skill_panels import BUTTONS, FAMILIES, _laws, panels
from .world_skills import WorldSkills
from .world_value import fork


def _order(ep, worlds):
    key = (ep.world * len(FAMILIES) + ep.family) * BUTTONS + ep.button
    values, order = key.sort()
    if not torch.equal(values, torch.arange(worlds * len(FAMILIES) * BUTTONS, device=key.device)):
        raise ValueError("Missing or duplicate world/family/button")
    return order


def _signatures(rows, cues):
    """One exact truth table per weight row at the reset sensory gate."""
    packed = []
    for batch in rows.flatten(0, -2).split(128):
        decisions = batch.to(cues) @ cues.T > 0
        packed.extend(row.tobytes() for row in np.packbits(decisions.cpu().numpy(), axis=-1))
    return packed


def _variants(family, mask):
    low = mask & -mask
    if family == "parity":
        return {"same": (0, mask), "opposite": (low, mask ^ low)}
    # Lower-index sensor first.
    signs = {"-": 0, "+": mask} if family == "switch" else {
        "--": 0, "+-": low, "-+": mask ^ low, "++": mask}
    return {name: (sign, sign) for name, sign in signs.items()}


def _coverage(family, laws, slow, library, cues):
    """Score exact destinations for memories, portable predicates for skills."""
    local = _signatures(slow, cues)
    memories = library.entries("memory")
    skills = library.entries("skill")
    stored = _signatures(torch.cat([r.weights for r in memories]), cues) if memories else []
    whole = {tuple(stored[i:i+BITS]) for i in range(0, len(stored), BITS)}
    bank = set(_signatures(torch.stack([r.weights[0, 0] for r in skills]), cues)) if skills else set()
    alphabet = np.arange(1 << BITS)
    zero = bytes(len(alphabet) // 8)
    targets = set()
    polarities = {}
    slow_laws = memory_laws = active_laws = inactive_rows = inactive_exact = 0
    for i, law in enumerate(laws):
        expected = [zero] * BITS
        learned = local[i*BITS:(i+1)*BITS]
        for output, mask, a, b in law:
            patterns = _variants(family, mask)
            values = alphabet & mask
            variants = {sign: np.packbits((values == p) | (values == q)).tobytes()
                        for sign, (p, q) in patterns.items()}
            sign = next(s for s, pair in patterns.items() if pair == (a, b))
            target = variants.pop(sign)
            row = output.bit_length() - 1
            expected[row] = target
            targets.add(target)
            counts = polarities.setdefault(sign, Counter())
            counts.update(targets=1, slow_exact=int(learned[row] == target),
                          slow_wrong_polarity=int(learned[row] in variants.values()),
                          skill_exact=int(target in bank),
                          skill_wrong_polarity_only=int(target not in bank and
                                                      not bank.isdisjoint(variants.values())))
        active_laws += all(a == b for a, b in zip(learned, expected, strict=True) if b != zero)
        inactive_rows += expected.count(zero)
        inactive_exact += sum(a == b == zero for a, b in zip(learned, expected, strict=True))
        slow_laws += learned == expected
        memory_laws += tuple(expected) in whole
    totals = Counter()
    for counts in polarities.values():
        totals.update(counts)
    return dict(laws=len(laws), slow_laws_exact=slow_laws, memory_laws_exact=memory_laws,
                slow_active_laws_exact=active_laws, inactive_rows=inactive_rows,
                slow_inactive_exact=inactive_exact,
                distinct_targets=len(targets), distinct_skills=len(bank),
                distinct_targets_stored=len(bank & targets), **totals,
                polarity={s: dict(c) for s, c in polarities.items()})


@torch.no_grad()
def diagnose(net, table, *, seed, worlds=2):
    """Keep the input model, attached library and table unchanged."""
    data = panels(seed, worlds, table.device)
    study, exam = data["train"], data["repeat"]
    practice, questions = _order(study, worlds), _order(exam, worlds)
    x, y = study.x[practice], study.y[practice]
    q, truth = exam.q[questions], exam.truth[questions]
    report = dict(seed=seed, worlds=worlds, alphabet=1 << BITS,
                  queries_per_family=worlds * BUTTONS * q.size(1))
    alphabet = unpack(torch.arange(1 << BITS, device=table.device))
    cues = net.cues(alphabet[None], table, x.new_zeros(1, 8))[0]
    laws = _laws(seed, worlds)["train"]
    for enabled, name in ((False, "off"), (True, "on")):
        # Skills is a plain attribute. Share only the read-only neural modules.
        branch = copy(net)
        branch.skills = WorldSkills("probe", compose=enabled)
        state = branch.empty(len(x))
        scores = {}

        def grade(current):
            toggles = branch.predict(current, q, table) > 0
            correct = (toggles == (q != truth)).all(-1)
            return correct.reshape(worlds, len(FAMILIES), BUTTONS, -1).double().mean((0, 2, 3))

        for end in range(4, 33, 4):
            state, _ = branch.observe(state, x[:, end-4:end], y[:, end-4:end], table)
            if end in (8, 16, 32):
                scores[str(end)] = grade(state)
        blank = branch.empty(len(x))
        slow = state.memory.slow
        scores["slow"] = grade(replace(blank, memory=replace(blank.memory, fast=slow, slow=slow)))
        exact = torch.stack(list(scores.values())).T.tolist()
        report[name] = {}
        for index, family in enumerate(FAMILIES):
            ids = [i for i in range(len(x)) if i // BUTTONS % len(FAMILIES) == index]
            rows = torch.tensor(ids, device=x.device)
            # Separate banks for attribution. The only extra feedback is from
            # the disjoint promotion split of the training panel.
            branch.skills = WorldSkills("probe", compose=enabled)
            promotion = branch.promote(fork(state, rows), table, study.q[practice[rows]],
                                       study.truth[practice[rows]])
            for key in ("memory", "skill", "memory_held", "skill_held", "compound_gain"):
                promotion.setdefault(key, 0)
            coverage = _coverage(family, [laws[i] for i in ids], slow[rows],
                                 branch.skills.library, cues)
            report[name][family] = dict(exact=dict(zip(scores, exact[index], strict=True)),
                                        promotion=promotion, coverage=coverage)
    return report
