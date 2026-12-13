"""Blind reports with color queries and with independent lamp references."""

PHRASES = (
    ("neighbors",
     "The {color} lamp stands beside the {other} lamp. The former is not {state} and the latter is {other_state}.",
     "The {color} lamp stands beside the {other} lamp. The former is {state} and the latter is not {other_state}."),
    ("inspection",
     "I checked the {other} lamp first and the {color} lamp second. "
     "The second lamp is not {state}. The first is {other_state}.",
     "I checked the {other} lamp first and the {color} lamp second. "
     "The second lamp is {state}. The first is not {other_state}."),
    ("nested",
     "The {color} lamp, just above the {other} lamp that is {other_state}, is not {state}.",
     "The {color} lamp, just above the {other} lamp that is not {other_state}, is {state}."),
    ("display",
     "The display by the door shows that the {other} lamp is {other_state}. "
     "A separate check from the far side of the room confirms that the {color} lamp is not {state}.",
     "The display by the door shows that the {other} lamp is not {other_state}. "
     "A separate check from the far side of the room confirms that the {color} lamp is {state}."),
    ("vertical",
     "The {color} lamp hangs higher than the {other} lamp. The lower one is {other_state} and the higher one is not {state}.",
     "The {color} lamp hangs higher than the {other} lamp. The lower one is not {other_state} and the higher one is {state}."),
    ("between",
     "The {other} lamp, which is {other_state}, stands between the window and the {color} lamp, which is not {state}.",
     "The {other} lamp, which is not {other_state}, stands between the window and the {color} lamp, which is {state}."),
)

REFERENCE = (
    ("sides",
     "The left lamp is {color} and the right lamp is {other}. The right one is {other_state}. The left one is not {state}.",
     "The left lamp is {color} and the right lamp is {other}. The right one is not {other_state}. The left one is {state}.",
     "left lamp", "right lamp"),
    ("locations",
     "In the kitchen the {other} lamp is {other_state}. In the hallway the {color} lamp is not {state}.",
     "In the kitchen the {other} lamp is not {other_state}. In the hallway the {color} lamp is {state}.",
     "lamp in the hallway", "lamp in the kitchen"),
    ("owners",
     "Maya's lamp, the {color} one, is not {state}. Leo's lamp, the {other} one, is {other_state}.",
     "Maya's lamp, the {color} one, is {state}. Leo's lamp, the {other} one, is not {other_state}.",
     "Maya's lamp", "Leo's lamp"),
    ("sequence",
     "The first lamp is {other} and the second lamp is {color}. The former is {other_state} and the latter is not {state}.",
     "The first lamp is {other} and the second lamp is {color}. The former is not {other_state} and the latter is {state}.",
     "second lamp", "first lamp"),
    ("furniture",
     "The {color} lamp stands by the piano and the {other} lamp stands by the sofa. "
     "The first of these two lamps is not {state}, while the second is {other_state}.",
     "The {color} lamp stands by the piano and the {other} lamp stands by the sofa. "
     "The first of these two lamps is {state}, while the second is not {other_state}.",
     "lamp by the piano", "lamp by the sofa"),
    ("purpose",
     "The {other} lamp serves as a reading lamp. The {color} lamp serves as a night lamp. "
     "The night lamp is not {state} and the reading lamp is {other_state}.",
     "The {other} lamp serves as a reading lamp. The {color} lamp serves as a night lamp. "
     "The night lamp is {state} and the reading lamp is not {other_state}.",
     "night lamp", "reading lamp"),
)
