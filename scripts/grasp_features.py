"""Shared camera and command features for grasp training and inference."""
import numpy as np
from PIL import Image


TASKS = ("widowx_spoon_on_towel", "widowx_put_eggplant_in_basket")
WIDTH, HEIGHT = 128, 96
FRAME_INTERVAL = 2


def camera_frame(rgb):
    return np.asarray(Image.fromarray(rgb).resize((WIDTH, HEIGHT), Image.Resampling.BILINEAR))


def grasp_features(frames, gripper, index, task):
    """Frame index i is after i actions; gripper[i-1] produced frames[i]."""
    offsets = (0, FRAME_INTERVAL, 2 * FRAME_INTERVAL)
    rgb = np.stack([frames[max(0, index - offset)] for offset in offsets])
    commands = np.zeros(4 + len(TASKS), dtype=np.float32)
    history = gripper[max(0, index - 4):index]
    commands[4 - len(history):4] = history
    commands[4 + TASKS.index(task)] = 1
    return rgb, commands
