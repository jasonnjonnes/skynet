"""Exact discrete decoding of the text–event bilinear compatibility score."""
import torch


def _scores(projection, bank):
    # In Codes._pattern a singleton uses the shared block exclusively.
    # For triples the shared block is the mean of three signatures, so its
    # contribution separates into one third per slot.
    blocks = projection.unflatten(-1, (4, bank.size(1)))
    shared = blocks[:, :1]
    return (shared[:, 0] @ bank.T, (blocks[:, 1:] + shared / 3) @ bank.T)


@torch.no_grad()
def understand(codes, weight, text, scene):
    """Decode one meaning or a complete scene action, independently per row."""
    meanings, roles = _scores(codes.text(text) @ weight.T, codes.entities)
    label = meanings.argmax(-1)
    blank = torch.full_like(label, -1)
    single = torch.stack((torch.where(label < 80, label, blank),
                          torch.where(label >= 80, label - 80, blank), blank), -1)

    # Jointly optimize the participants under the scene's sole constraint.
    # The verb is independent of the pair for this bilinear readout.
    actor = roles[:, 0].gather(1, scene)
    patient = roles[:, 2].gather(1, scene)
    pairs = actor[:, :, None] + patient[:, None, :]
    pairs.masked_fill_(scene[:, :, None] == scene[:, None, :], -torch.inf)
    best = pairs.flatten(1).argmax(-1, keepdim=True)
    left = scene.gather(1, best // scene.size(1))
    right = scene.gather(1, best % scene.size(1))
    verb = roles[:, 1, 80:].argmax(-1, keepdim=True)
    command = torch.cat((left, verb, right), -1)
    return torch.where(text[:, 2:3] < 0, single, command)


@torch.no_grad()
def say(codes, weight, event):
    """Each output position may freely select any form in either language."""
    labels, slots = _scores(codes.event(event) @ weight, codes.words)
    single = torch.full_like(event, -1)
    single[:, 0] = labels.argmax(-1)
    return torch.where(event[:, 2:3] < 0, single, slots.argmax(-1))
