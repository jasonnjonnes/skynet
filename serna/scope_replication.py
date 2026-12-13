"""Independent matched descriptions of two binary lamps."""

PHRASES = (
    ("instant",
     "At this instant the {color} lamp is not {state} and the {other} lamp is {other_state}.",
     "At this instant the {color} lamp is {state} and the {other} lamp is not {other_state}."),
    ("two",
     "Of the two lamps, the {other} one is {other_state} and the {color} one is not {state}.",
     "Of the two lamps, the {color} one is {state} and the {other} one is not {other_state}."),
    ("hallway",
     "While the {other} lamp near the entrance is {other_state}, "
     "the {color} lamp at the far end of the hallway is not {state}.",
     "While the {other} lamp near the entrance is not {other_state}, "
     "the {color} lamp at the far end of the hallway is {state}."),
    ("meter",
     "The {color} lamp is not {state}, as its meter shows, and the {other} lamp is {other_state}.",
     "The {other} lamp is not {other_state}, as its meter shows, and the {color} lamp is {state}."),
    ("switched",
     "The {color} lamp is not switched {state}. The {other} lamp is switched {other_state}.",
     "The {color} lamp is switched {state}. The {other} lamp is not switched {other_state}."),
    ("status",
     "The {other} light is {other_state} right now. The {color} light is not {state} right now.",
     "The {color} light is {state} right now. The {other} light is not {other_state} right now."),
    ("setting",
     "For the {color} lamp, the current setting is not {state}. "
     "For the {other} lamp, the current setting is {other_state}.",
     "For the {other} lamp, the current setting is not {other_state}. "
     "For the {color} lamp, the current setting is {state}."),
    ("rooms",
     "The {other} lamp, the only light in the pantry, is {other_state}. "
     "The {color} lamp, the only light in the kitchen, is not {state}.",
     "The {other} lamp, the only light in the pantry, is not {other_state}. "
     "The {color} lamp, the only light in the kitchen, is {state}."),
)
