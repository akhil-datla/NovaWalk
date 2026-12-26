"""What the webcam tells the robot: how near things are, in every part of the picture.

The policy gets a tiny picture of 16 x 12 numbers. 1 means "touching the lens", 0 means "farther than 3 m".
In training these numbers come from the height maps. In the test and on the robot, they come from a photo:
a small neural network (`Eyes`) looks at the webcam picture and estimates them.
"""
import numpy as np

from .robot import CAMERA_FOV, ROOT

COLS, ROWS = 16, 12
VIEW_SIZE = COLS * ROWS
FAR = 3.0                                   # m
HALF = 0.3                                  # m, the distance that reads as about one half
PHOTO = (96, 128)                           # height and width of the picture that the eyes get
EYES_FILE = ROOT / "policies" / "eyes.npz"


def ray_directions(fov=CAMERA_FOV, xp=np):
    """(ROWS, COLS, 3) directions in the trunk frame. Row 0 is the top, column 0 the left."""
    w = xp.tan(fov / 2)
    left = -(xp.arange(COLS) + .5) / COLS * 2 + 1
    up = -(xp.arange(ROWS) + .5) / ROWS * 2 + 1
    y, z = xp.meshgrid(left * w, up * w * .75)
    d = xp.stack([xp.ones_like(y), y, z], -1)
    return d / xp.sqrt((d ** 2).sum(-1, keepdims=True))


def nearness(distance, xp=np):
    """From meters to the numbers the policy gets. Close things matter most, so they get most of the range."""
    end = 1 / (1 + FAR / HALF)
    return xp.clip((1 / (1 + distance / HALF) - end) / (1 - end), 0, 1)


def distance(near):
    """The other way around, for example to print it."""
    end = 1 / (1 + FAR / HALF)
    return HALF * (1 / (np.asarray(near) * (1 - end) + end) - 1)


# ---- the eyes: a small convolutional network that runs on NumPy alone ---------------------------
#        name  filters  size  step
LAYERS = [("a", 16, 5, 2), ("b", 32, 3, 2), ("c", 64, 3, 2), ("d", 64, 3, 1), ("e", 64, 3, 1), ("f", 64, 3, 1), ("g", 64, 3, 1)]


def conv(x, w, b, step):
    """Slide the filters `w` (size, size, in, out) over a picture (height, width, in)."""
    size, pad = w.shape[0], w.shape[0] // 2
    x = np.pad(x, ((pad, pad), (pad, pad), (0, 0)))
    patches = np.lib.stride_tricks.sliding_window_view(x, (size, size), (0, 1))[::step, ::step]      # (rows, cols, in, size, size)
    rows, cols = patches.shape[:2]
    return patches.transpose(0, 1, 3, 4, 2).reshape(rows * cols, -1) @ w.reshape(-1, w.shape[-1]) + b, rows, cols


class Eyes:
    """Looks at a webcam picture and says how near everything is. Needs NumPy and nothing else."""

    def __init__(self, path=EYES_FILE):
        self.p = dict(np.load(path))

    def __call__(self, photo):
        """`photo` is a (96, 128, 3) RGB picture with values from 0 to 255."""
        p, x = self.p, np.asarray(photo, np.float32) / 255 - .5
        for name, _, _, step in LAYERS:
            y, rows, cols = conv(x, p[name + "_w"], p[name + "_b"], step)
            y = np.maximum(y, 0).reshape(rows, cols, -1)
            x = x + y if x.shape == y.shape else y                                       # deeper layers only add to what is already known
        x = x + np.maximum(x.mean((0, 1)) @ p["all_w"] + p["all_b"], 0)                  # every spot also knows what the whole picture is like
        x = np.maximum(x @ p["mix_w"] + p["mix_b"], 0)
        return 1 / (1 + np.exp(-np.clip((x @ p["out_w"])[..., 0] + p["place"], -30, 30)))                # `place`: the floor is always near at the bottom


def shrink(photo):
    """Make a webcam picture (any size, 4:3) as small as the eyes need it, by averaging."""
    photo = np.asarray(photo, np.float32)
    h, w = photo.shape[0] // PHOTO[0], photo.shape[1] // PHOTO[1]
    return photo[:h * PHOTO[0], :w * PHOTO[1]].reshape(PHOTO[0], h, PHOTO[1], w, 3).mean((1, 3))
