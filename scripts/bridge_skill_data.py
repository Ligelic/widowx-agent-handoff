"""Derive task and coarse skill annotations from Bridge instructions and gripper transitions."""
import re

SPOON_GOAL = re.compile(
    r'\b(?:put|place|placed|move|play|palce)\b.*\bspoon\b.*\b(?:on|onto|on top of)\b'
    r'(?:(?!\b(?:in|into|from|near|beside)\b).)*\b(?:cloth|towel)\b'
)
EGGPLANT_GOAL = re.compile(
    r'\b(?:put|place|move|drop)\s+(?:the\s+)?eggplant\s+(?:in|into|inside)\s+'
    r'(?:\w+\s+){0,3}?(?P<target>basket|bowl|pot|container|pan)\b'
)
BASKET_GOAL = re.compile(r'\b(?:put|place|move|drop)\b.*\b(?:in|into|inside)\b.*\bbasket\b')


def instruction_group(text):
    words = text.lower()
    if SPOON_GOAL.search(words):
        return "spoon_to_cloth"
    destination = EGGPLANT_GOAL.search(words)
    if destination:
        return "eggplant_to_basket" if destination["target"] == "basket" else "eggplant_to_container"
    if BASKET_GOAL.search(words):
        return "other_to_basket"
    return "other_keyword"


def grasp_window(actions):
    """First open-to-closed transition sustained for five steps, followed by opening.

    Bridge actions use 0 for closed and 1 for open. These command intervals
    provide weak stage labels and do not establish whether the object was held.
    """
    for i in range(1, len(actions) - 5):
        if float(actions[i - 1][6]) >= .5 and all(float(a[6]) < .5 for a in actions[i:i + 5]):
            close_end = i + 4
            for j in range(close_end + 1, len(actions)):
                if float(actions[j][6]) >= .5:
                    return close_end, j
    return None

