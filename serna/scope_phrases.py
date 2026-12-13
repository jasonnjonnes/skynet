"""Matched two-lamp statements with a single change in negation scope."""

PHRASES = (
    ("conjunction",
     "The {color} lamp is not {state}, and the {other} lamp is {other_state}.",
     "The {color} lamp is {state}, and the {other} lamp is not {other_state}."),
    ("topic",
     "As for the {other} lamp, it is {other_state}. As for the {color} lamp, it is not {state}.",
     "As for the {other} lamp, it is not {other_state}. As for the {color} lamp, it is {state}."),
    ("relative",
     "The {color} lamp that hangs above the desk near the window is not {state}. "
     "The {other} lamp that stands beside the door is {other_state}.",
     "The {color} lamp that hangs above the desk near the window is {state}. "
     "The {other} lamp that stands beside the door is not {other_state}."),
    ("truth",
     "It is not true that the {color} lamp is {state}. It is true that the {other} lamp is {other_state}.",
     "It is true that the {color} lamp is {state}. It is not true that the {other} lamp is {other_state}."),
    ("panel",
     "According to the control panel, the {color} lamp is not {state} and the {other} lamp is {other_state}.",
     "According to the control panel, the {other} lamp is not {other_state} and the {color} lamp is {state}."),
    ("confirm",
     "I can confirm that the {other} lamp is {other_state} and that the {color} lamp is not {state}.",
     "I can confirm that the {color} lamp is {state} and that the {other} lamp is not {other_state}."),
)
