"""Short text lessons for the regional pathway experiment.

Only training prose and completed training examples may be studied. At test
time present one prefix in a fresh session. Keep its sibling, the two gold
tokens, domain names, and held-out lesson text on the evaluator side.
"""
from random import Random
from typing import NamedTuple


class Example(NamedTuple):
    prefix: str
    answer: str


class Pair(NamedTuple):
    first: Example
    second: Example


class Lesson(NamedTuple):
    domain: str
    text: str
    pairs: tuple[Pair, ...]


def _switch(on, off):
    return Pair(Example(on, " on"), Example(off, " off"))


def _motion(up, down):
    return Pair(Example(up, " up"), Example(down, " down"))


_TRAIN = (
    Lesson("electric circuits",
           "A lamp needs a complete circuit. In series, both switches must close. "
           "In parallel, either switch can light the lamp.", (
        _switch("Two switches in parallel feed a lamp. Just one closes. The lamp is",
                "Two switches in series feed a lamp. Just one closes. The lamp is"),
        _switch("The lamp has one path through two switches. Both are shut. The light is",
                "The lamp has one path through two switches. Only one is shut. The light is"),
        _switch("A bulb has two power paths. One works and one fails. The bulb is",
                "A bulb has two power paths. Both fail. The bulb is"),
    )),
    Lesson("logic gates",
           "A high signal lights a panel. An AND gate needs two high signals. "
           "An OR gate needs at least one.", (
        _switch("An OR gate gets a high and a low signal. Its light is",
                "An AND gate gets a high and a low signal. Its light is"),
        _switch("The board needs two high signals. Both are high. The board is",
                "The board needs two high signals. One is low. The board is"),
        _switch("Either input can start the fan. Only the left input is high. The fan is",
                "Either input can start the fan. Neither input is high. The fan is"),
    )),
    Lesson("show bookings",
           "A duet needs both singers. For a solo, either singer can perform. "
           "A show goes ahead only if it has enough singers.", (
        _switch("A solo is booked. Of the two singers, just Mia arrives. The show is",
                "A duet is booked. Of the two singers, just Mia arrives. The show is"),
        _switch("The act needs Tom and Ben. Ben arrives and Tom joins him. The act is",
                "The act needs Tom and Ben. Ben arrives but Tom stays home. The act is"),
        _switch("Either band can play the show. One cancels. The show is",
                "Either band can play the show. Both cancel. The show is"),
    )),
    Lesson("robot controls",
           "The motor has a start button and a safety catch. The button must be down "
           "and the catch must be free for the motor to run.", (
        _switch("The catch is free. Tom presses the start button. The motor is",
                "The catch is stuck. Tom presses the start button. The motor is"),
        _switch("Both controls must be held. Two hands hold them. The robot is",
                "Both controls must be held. One hand lets go. The robot is"),
        _switch("The red key starts the robot and the blue key stops it. Mia turns red. It is",
                "The red key starts the robot and the blue key stops it. Mia turns blue. It is"),
    )),
    Lesson("backup power",
           "A radio can use the mains or its battery. It keeps playing if one source "
           "fails, but stops when it loses both.", (
        _switch("The power fails. The radio has a fresh battery. The radio is",
                "The power fails. The radio has a dead battery. The radio is"),
        _switch("A radio has no battery. Its power cord is plugged in. The radio is",
                "A radio has no battery. Its power cord is unplugged. The radio is"),
        _switch("A working battery alone can run this set. The mains fail. The set is",
                "A working battery alone cannot run this set. The mains fail. The set is"),
    )),
    Lesson("packing line",
           "Boxes wait between a maker and a packer. The pile grows if the maker is "
           "faster. It shrinks if the packer is faster.", (
        _motion("A maker sends five boxes a day. A packer takes two. The pile goes",
                "A maker sends two boxes a day. A packer takes five. The pile goes"),
        _motion("The maker and packer work at the same rate. The maker stops. The free space goes",
                "The maker and packer work at the same rate. The packer stops. The free space goes"),
        _motion("The line is steady. The maker works faster now. The number waiting goes",
                "The line is steady. The packer works faster now. The number waiting goes"),
    )),
    Lesson("library stock",
           "Returning books adds to the shelf. Borrowing books takes them away. "
           "Compare books returned with books borrowed to find the change.", (
        _motion("Four books come back and one goes out. The number on the shelf goes",
                "One book comes back and four go out. The number on the shelf goes"),
        _motion("Many books are borrowed. Few come back. The number of empty spots goes",
                "Few books are borrowed. Many come back. The number of empty spots goes"),
        _motion("More books are returned than borrowed. The stock goes",
                "More books are borrowed than returned. The stock goes"),
    )),
    Lesson("travel time",
           "For the same trip, faster travel cuts the time needed. For the same time "
           "on the road, faster travel covers more ground.", (
        _motion("A car goes faster for the same hour. The distance goes",
                "A car goes slower for the same hour. The distance goes"),
        _motion("A bus slows down on the same route. The trip time goes",
                "A bus speeds up on the same route. The trip time goes"),
        _motion("The road is twice as long at the same speed. The travel time goes",
                "The speed is twice as high on the same road. The travel time goes"),
    )),
    Lesson("sharing prizes",
           "A club splits a prize equally. More winners share the same prize and "
           "get less each. A bigger prize gives the same team more.", (
        _motion("Two winners share the same prize instead of four. Each share goes",
                "Four winners share the same prize instead of two. Each share goes"),
        _motion("The prize stays fixed. The number of winners falls. Each share goes",
                "The prize stays fixed. The number of winners rises. Each share goes"),
        _motion("The prize doubles for the same team. Each share goes",
                "The team doubles for the same prize. Each share goes"),
    )),
    Lesson("printing speed",
           "A printer makes a set number of pages per minute. Working longer makes "
           "more pages. A faster printer finishes a fixed job sooner.", (
        _motion("A printer runs twice as long at the same speed. The page count goes",
                "A printer runs half as long at the same speed. The page count goes"),
        _motion("The printer slows down for the same book. The time to finish goes",
                "The printer speeds up for the same book. The time to finish goes"),
        _motion("At the same speed, the job grows. The time needed goes",
                "For the same job, the speed grows. The time needed goes"),
    )),
)


_VALIDATION = (
    Lesson("alarm sensors",
           "One alarm needs heat and smoke together. A second alarm sounds when "
           "either sensor trips.", (
        _switch("Either sensor can sound the alarm. Only heat is detected. The alarm is",
                "Both sensors must trip together. Only heat is detected. The alarm is"),
        _switch("The alarm needs smoke and heat. There is smoke and heat. The alarm is",
                "The alarm needs smoke and heat. There is smoke but no heat. The alarm is"),
        _switch("A sound or a flash will set it off. A flash is seen. The alarm is",
                "A sound or a flash will set it off. All is quiet and dark. The alarm is"),
    )),
    Lesson("theatre seats",
           "Seats are empty when people leave and taken when people sit. If more "
           "people arrive than leave, fewer seats are free.", (
        _motion("Two people sit and six leave. The number of empty seats goes",
                "Six people sit and two leave. The number of empty seats goes"),
        _motion("Five people arrive and two leave. The crowd size goes",
                "Five people arrive and two leave. The number of free seats goes"),
        _motion("More people leave than sit. The number of seats left goes",
                "More people sit than leave. The number of seats left goes"),
    )),
    Lesson("garden planting",
           "A team plants trees. More hands finish the same job sooner if everyone "
           "works at the same pace.", (
        _motion("More trees are needed for the same team. The work time goes",
                "More workers join for the same trees. The work time goes"),
        _motion("The same job is split among fewer people. The trees per person go",
                "The same job is split among more people. The trees per person go"),
        _motion("Each person plants faster for one day. The number planted goes",
                "Each person plants slower for one day. The number planted goes"),
    )),
)


_EXAM = (
    Lesson("plumbing supply",
           "A tap needs a clear path from the water main. A blockage in the only "
           "pipe cuts the supply. A second clear pipe can keep it running.", (
        _switch("Two separate pipes supply a sink. One is blocked. The water is",
                "Two pipes in a row supply a sink. One is blocked. The water is"),
        _switch("A tap has a single supply pipe. The pipe is clear. The water is",
                "A tap has a single supply pipe. The pipe is blocked. The water is"),
        _switch("A pipe splits in two and joins again. One branch is blocked. The supply is",
                "A pipe splits in two and joins again. Both branches are blocked. The supply is"),
    )),
    Lesson("plumbing valves",
           "A main valve controls the supply to both rooms. Each room also has a "
           "valve of its own. The water must pass through both.", (
        _switch("The main valve is open. The bath valve is open. The bath water is",
                "The main valve is shut. The bath valve is open. The bath water is"),
        _switch("Red and blue valves feed different taps. Red is shut. Blue is open. The blue supply is",
                "Red and blue valves feed different taps. Red is shut. Blue is open. The red supply is"),
        _switch("A valve lies on each of two paths to a hose. One shuts. The supply is",
                "Two valves lie on the only path to a hose. One shuts. The supply is"),
    )),
    Lesson("plumbing tank",
           "A half-full tank gains water through an inlet and loses it through a "
           "drain. The level rises when more enters than leaves.", (
        _motion("A tank gets six cups a minute and loses two. The water level goes",
                "A tank gets two cups a minute and loses six. The water level goes"),
        _motion("A half-full tank gains and loses water equally. The drain shuts. The level goes",
                "A half-full tank gains and loses water equally. The inlet shuts. The level goes"),
        _motion("A tank leaks faster than it fills. The space above the water goes",
                "A tank leaks faster than it fills. The depth of the water goes"),
    )),
    Lesson("plumbing rates",
           "For a fixed amount of water, a faster tap takes less time. If the tap "
           "runs for a fixed time, it delivers more water at a higher rate.", (
        _motion("The same bath fills at half the old rate. The time to fill it goes",
                "The same bath fills at twice the old rate. The time to fill it goes"),
        _motion("A hose runs faster for the same minute. The amount delivered goes",
                "A hose runs slower for the same minute. The amount delivered goes"),
        _motion("The tap runs faster. In a fixed time the amount of water goes",
                "The tap runs faster. For a fixed amount of water the time goes"),
    )),
    Lesson("internet service",
           "A site can reach the internet through either of two links. A break "
           "in one link still leaves a path through the other.", (
        _switch("A site has two independent links. One breaks. Internet service is",
                "A site has two links in a chain. One breaks. Internet service is"),
        _switch("The main link fails. A backup link works. The network is",
                "The main link fails. The backup link fails too. The network is"),
        _switch("Either link can run the site. One is working. The site is",
                "Both links are needed to run the site. One is working. The site is"),
    )),
    Lesson("sports fixtures",
           "A match needs two teams and one referee. A reserve referee can replace "
           "a missing official.", (
        _switch("Both teams are here. Only the reserve referee comes. The match is",
                "Both teams are here. Neither referee comes. The match is"),
        _switch("The referee is ready. Two teams arrive for the match. The game is",
                "The referee is ready. One team stays home from the match. The game is"),
        _switch("Either field can host the game. One is closed. The game is",
                "Only the east field can host the game. It is closed. The game is"),
    )),
    Lesson("savings",
           "A child puts coins in a tin and spends some. Savings increase if more "
           "coins go in than come out.", (
        _motion("Sam saves seven coins and spends three. The number in the tin goes",
                "Sam saves three coins and spends seven. The number in the tin goes"),
        _motion("Pay equals costs. Next week only pay doubles. Savings go",
                "Pay equals costs. Next week only costs double. Savings go"),
        _motion("Mia spends less than she earns. Her balance goes",
                "Mia earns less than she spends. Her balance goes"),
    )),
    Lesson("music tempo",
           "A tune has a fixed number of beats. At a quicker tempo, it takes "
           "less time to play the same tune.", (
        _motion("A band plays the same tune more slowly. Playing time goes",
                "A band plays the same tune more quickly. Playing time goes"),
        _motion("A drum beats faster. The beats in one minute go",
                "A drum beats faster. The time between beats goes"),
        _motion("A song has twice as many beats at the same pace. Its length in time goes",
                "A song has the same beats at twice the pace. Its length in time goes"),
    )),
)


def lessons(split):
    """Return whole subjects. Within-pair order is fixed independently of training."""
    sections = {"train": _TRAIN, "validation": _VALIDATION, "exam": _EXAM}
    if split not in sections:
        raise ValueError("Choose train, validation or exam")
    # No learner should see a paired batch in order. Shuffle the gold side
    # deterministically as a further safeguard against scoring by position.
    rng = Random("serena.pathway_lessons." + split)
    data = sections[split]
    order = [i % 2 for i in range(sum(len(item.pairs) for item in data))]
    rng.shuffle(order)
    return tuple(item._replace(pairs=tuple(Pair(*reversed(pair)) if order.pop() else pair
                                           for pair in item.pairs)) for item in data)
