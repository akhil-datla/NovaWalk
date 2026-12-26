"""A tuned classical gait: the fair opponent for the learned policy.

This is what a careful engineer would build next after the stock gait: a smooth trot, plus
hand-written rules that use the same IMU and the same distance picture as the policy. It walks
straight with the gyro, ducks when something hangs in front of it, steers towards the
opening between obstacles, and leans into a ramp. `tools/tune_trot.py` searches for the best numbers
on the same kind of course.
"""
import json

import numpy as np

from .robot import CONTROL_DT, KNEE_RANGE, ROOT

#          name          low    high
SEARCH = [("frequency", 0.80, 3.00),     # steps per second
          ("stride",    0.10, 0.60),     # hip swing (rad)
          ("duty",      0.50, 0.80),     # share of the time a foot is on the floor
          ("lift",      0.30, 1.50),     # knee swing (rad)
          ("knee",     -0.10, 0.90),     # normal knee angle: how tall it walks
          ("hip_front", 0.45, 1.10),
          ("hip_back",  0.45, 1.10),
          ("turn_gain", 0.20, 1.60),
          ("hold",      0.50, 3.50),     # how hard it turns back to the straight line
          ("duck_knee", 0.50, 1.40),     # knee angle while ducking
          ("duck_lift", 0.20, 1.20),
          ("duck_near", 0.05, 0.95),     # how near something overhead must be
          ("wall_gain", 0.00, 3.00),     # turn towards the opening between obstacles
          ("wall_near", 0.05, 0.90),     # how near an obstacle must be
          ("wall_slow", 0.20, 1.00),     # speed while turning in front of an obstacle
          ("edge_gain", 0.00, 1.00),     # turn away from the nearer edge of the lane
          ("lean",     -1.50, 1.50)]     # bend front and back knees differently on a slope
PARAMS = [n for n, _, _ in SEARCH]
LOW, HIGH = np.array([a for _, a, _ in SEARCH]), np.array([b for _, _, b in SEARCH])
FILE = ROOT / "policies" / "tuned_trot.json"
FORWARD = np.array([1, 1, -1, -1])         # which way a hip turns to swing the foot forward
SIDE = np.array([1, -1, 1, -1])            # left, right, left, right
TOP_SPEED = 0.31       # m/s at full stride on a flat floor, measured in simulation
OFFSET = np.array([0.0, 0.5, 0.5, 0.0])    # FL+BR, then FR+BL
COLUMN = np.linspace(-1, 1, 16)             # left to right in the picture
STAY_LOW = 1.2                             # seconds to keep ducking after it left the picture


class TunedTrot:
    def __init__(self, params=None):
        self.p = json.loads(FILE.read_text()) if params is None else dict(zip(PARAMS, params))
        self.hip = np.array([self.p["hip_front"]] * 2 + [self.p["hip_back"]] * 2)
        self.reset()

    def reset(self):
        self.t, self.low, self.duck, self.tilt = 0.0, 0.0, 0.0, 0.0

    def look(self, view):
        """Webcam rules. Returns (turn rate, speed factor), and starts the ducking timer when something hangs in the way."""
        p = self.p
        if view[1:4, 5:11].mean() > p["duck_near"]:                          # something near, above the horizon
            self.low = STAY_LOW
        # Around the horizon, a near thing is an obstacle and not the floor. Look for the clearest part of the picture.
        wall = view[4:7].mean(0)
        close = wall[4:12].max() > p["wall_near"]
        clear = np.convolve(np.pad(1 - wall, 2, mode="edge"), np.ones(5), "valid") / 5
        weight = np.exp(12 * (clear - clear.max()) - 0.3 * abs(COLUMN))
        opening = float((weight * COLUMN).sum() / weight.sum())               # -1 = far left, +1 = far right
        edges = view[7:10, 8:].mean() - view[7:10, :8].mean()                 # + = the right edge of the lane is nearer
        return p["edge_gain"] * 5 * edges - close * p["wall_gain"] * opening, p["wall_slow"] if close and abs(opening) > .3 else 1.0

    def __call__(self, gravity, gyro, command, view=None):
        p = self.p
        turn, slow = (0.0, 1.0) if view is None else self.look(view)
        turn += p["hold"] * command[1]
        self.low = max(0.0, self.low - CONTROL_DT)
        self.duck += np.clip((self.low > 0) - self.duck, -0.06, 0.06)              # go down and up smoothly
        self.tilt += 0.05 * (gravity[0] - self.tilt)                               # + = nose down
        phase = (self.t * p["frequency"] + OFFSET) % 1.0
        self.t += CONTROL_DT
        stance = phase < p["duty"]
        s = np.where(stance, phase / p["duty"], (phase - p["duty"]) / (1 - p["duty"]))
        sweep = np.where(stance, 1 - 2 * s, -np.cos(np.pi * s))         # +1 = foot forward, -1 = back
        # Slower = shorter strides. Turn left by taking longer strides on the right.
        scale = np.clip(slow * command[0] / TOP_SPEED, -1, 1) - p["turn_gain"] * SIDE * turn
        ramp = min(1.0, self.t / 0.5)
        moving = float(np.linalg.norm(command) > 0.03)
        knee = p["knee"] + self.duck * max(0.0, p["duck_knee"] - p["knee"]) + p["lean"] * self.tilt * FORWARD
        lift = p["lift"] + self.duck * (p["duck_lift"] - p["lift"])
        out = np.empty(8)
        out[0::2] = self.hip + ramp * p["stride"] * np.clip(scale, -1.5, 1.5) * sweep * FORWARD
        out[1::2] = np.clip(knee + moving * ramp * lift * np.where(stance, 0, np.sin(np.pi * s)), KNEE_RANGE[0], np.radians(100))
        return out
