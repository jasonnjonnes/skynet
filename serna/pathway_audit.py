"""Sealed follow-up audit. Never use these subjects for practice or selection.

Grade each prefix in a fresh session. Keep the sibling, lesson, subject, and
answer key out of the model input. Within each pair only word order changes.
"""
from .pathway_lessons import Example, Lesson, Pair


def _pair(pattern, first, second, answers):
    """Swap the same two words. Preserve punctuation and the sentence ending."""
    return Pair(Example(pattern.format(first, second), answers[0]),
                Example(pattern.format(second, first), answers[1]))


_POWER = (" on", " off")
_CHANGE = (" up", " down")

_AUDIT = (
    Lesson("plumbing sprinklers",
           "A sprinkler needs water from its own well. A rain sensor can stop "
           "the spray. With manual controls the last command takes effect.", (
        _pair("The sprinkler runs if the east well has water. The east well is {0} "
              "and the west well is {1}. The sprinkler is", "full", "dry", _POWER),
        _pair("Rain stops the spray but wind does not. The sensor detects {0}, "
              "not {1}. The spray is", "rain", "wind", _POWER[::-1]),
        _pair("I {0} the sprinkler valve at noon and {1} it at one. At two "
              "the spray is", "open", "close", _POWER[::-1]),
    )),
    Lesson("plumbing pumps",
           "A float calls for a pump when the pit fills. A jammed outlet can "
           "prevent the pump from starting even with a high float.", (
        _pair("Each pump runs only while its float is high. The front float is {0} "
              "and the rear float is {1}. The rear pump is", "low", "high", _POWER),
        _pair("A full pit starts the pump unless the drain is blocked. The pit "
              "is full. The {0} is clear but the {1} is blocked. The pump is",
              "drain", "vent", _POWER),
        _pair("The pump runs when the water rises above a mark. The depth is "
              "{0} feet and the mark is at {1} feet. The pump is", "two", "four", _POWER[::-1]),
    )),
    Lesson("plumbing cisterns",
           "Moving water between two cisterns changes their levels in opposite "
           "directions. When a cistern gains water it has less room to spare.", (
        _pair("Water moves from the {0} barrel to the {1} barrel. The level in "
              "the red barrel goes", "red", "blue", _CHANGE[::-1]),
        _pair("Two cisterns each lose four buckets. The left gets {0} buckets "
              "back and the right gets {1}. The level at the left goes",
              "six", "two", _CHANGE),
        _pair("A half full vat takes in {0} litres and spills {1} litres through "
              "a hole. The room left in the vat goes", "two", "five", _CHANGE),
    )),
    Lesson("plumbing mixtures",
           "Warm and cold water mix in a basin. The temperature of the mixture "
           "depends on both the temperatures and the amounts poured in.", (
        _pair("A shower mixes two streams. I open the {0} tap wider and narrow "
              "the {1} one. The shower temperature goes", "cold", "hot", _CHANGE[::-1]),
        _pair("I pour a jug of water into a bath. The water in the {0} is warmer "
              "than the water in the {1}. The bath temperature goes", "bath", "jug", _CHANGE[::-1]),
        _pair("A sink mixes equal streams. One gets {0} degrees warmer. The "
              "other gets {1} degrees cooler. The temperature of the mix goes",
              "five", "two", _CHANGE),
    )),
    Lesson("cold storage",
           "Cooling can depend on a temperature limit. Some fans also stop "
           "when a door opens, even if the air inside is warm.", (
        _pair("The cooler runs above its limit. The limit is {0} degrees and "
              "the room is at {1} degrees. The cooler is", "eight", "six", _POWER[::-1]),
        _pair("A fridge cools whenever its top shelf is warm. The {0} shelf is "
              "warm and the {1} shelf is cold. The cooler is", "top", "bottom", _POWER),
        _pair("The fan runs while the freezer door is closed. The door was {0} "
              "and is now {1}. The fan is", "open", "closed", _POWER),
    )),
    Lesson("wildlife telemetry",
           "Tracking tags send signals for part of the day to save power. "
           "Other tags use motion or distance to decide when to transmit.", (
        _pair("The tag sends a signal from dusk until dawn. It is just past "
              "{0} and well before {1}. The signal is", "dawn", "dusk", _POWER[::-1]),
        _pair("A collar beeps outside the fence and falls silent inside. The "
              "fox is {0} and the deer is {1}. The beeper worn by the fox is",
              "inside", "outside", _POWER[::-1]),
        _pair("A bird tag lights when the bird moves. The {0} is flying while "
              "the {1} rests. The light carried by the owl is", "owl", "crow", _POWER),
    )),
    Lesson("elevator journeys",
           "A lift changes floors as it travels. A trip with several stops "
           "can end higher or lower than the floor where it began.", (
        _pair("A lift travels from floor {0} to floor {1}. The car moves",
              "three", "eight", _CHANGE),
        _pair("A lift climbs {0} floors then drops {1} floors. Compared with "
              "the start, its height goes", "two", "five", _CHANGE[::-1]),
        _pair("The {0} lift descends as the {1} lift climbs. I ride in the "
              "gold lift. I go", "gold", "silver", _CHANGE[::-1]),
    )),
    Lesson("voting margins",
           "Votes can shift between two candidates. A lead grows when a "
           "candidate gains more votes than a rival and shrinks in reverse.", (
        _pair("Some voters switch from the {0} party to the {1} party. The "
              "vote for the green party goes", "yellow", "green", _CHANGE),
        _pair("Lee leads by ten votes. Lee gains {0} votes and Sam gains {1}. "
              "The size of the lead goes", "five", "three", _CHANGE),
        _pair("A recount removes {0} votes from Kim and adds {1} votes to Kim. "
              "The total for Kim goes", "six", "two", _CHANGE[::-1]),
    )),
)


def lessons() -> tuple[Lesson, ...]:
    """Return the fixed audit panel, with both answer orders in each subject."""
    return _AUDIT
