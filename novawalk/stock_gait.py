"""NovaQ's own hand-coded gait, replayed tick for tick.

The numbers and the order of moves are copied from `moveForwardStep` in NovaQ's
firmware (Dev/nova-q-connect/sketch/sketch.ino, GPL-3.0). The firmware nudges each
servo by 5 PCA9685 ticks, waits 5 ms, and repeats until every servo in the move has
arrived; it then pauses 20 ms before the next move.
"""
import numpy as np

from .robot import CONTROL_DT, JOINTS, ticks_to_angle

STEP_TICKS = 5
STEP_DELAY = 0.005
FRAME_PAUSE = 0.020
I2C_WRITE = 0.00045        # one setPWM call: 5 bytes at the default 100 kHz bus speed

STAND = dict(FL_hip=278, FR_hip=328, BL_hip=295, BR_hip=283, FL_knee=110, FR_knee=500, BL_knee=495, BR_knee=110)

FORWARD = [
    dict(FL_knee=110, FR_knee=500, BL_knee=495, BR_knee=110),  # prepare
    dict(FL_knee=200, BR_knee=200),   # lift A
    dict(FL_hip=226, BR_hip=336),     # place A
    dict(FL_knee=110, BR_knee=110),   # plant A
    dict(FL_hip=329, BR_hip=229),     # push A
    dict(FR_knee=410, BL_knee=410),   # lift B
    dict(FR_hip=384, BL_hip=240),     # place B
    dict(FR_knee=500, BL_knee=495),   # plant B
    dict(FR_hip=271, BL_hip=350),     # push B
]


def stand_pose():
    return np.array([ticks_to_angle(j, STAND[j]) for j in JOINTS])


class StockGait:
    """Joint targets over time, sampled at the 50 Hz PWM frame rate."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.ticks = dict(STAND)
        self.move, self.clock, self.next_event = 0, 0.0, 0.0

    def _advance(self):
        moving = 0
        for j, goal in FORWARD[self.move].items():
            now = self.ticks[j]
            if now != goal:
                self.ticks[j] = min(now + STEP_TICKS, goal) if now < goal else max(now - STEP_TICKS, goal)
                moving += 1
        if moving:
            self.next_event += STEP_DELAY + moving * I2C_WRITE
        else:
            self.move = (self.move + 1) % len(FORWARD)
            self.next_event += FRAME_PAUSE

    def __call__(self, _obs=None):
        while self.next_event <= self.clock:
            self._advance()
        self.clock += CONTROL_DT
        return np.array([ticks_to_angle(j, self.ticks[j]) for j in JOINTS])


def cycle_time():
    g = StockGait()
    g._advance()
    while g.move == 0:
        g._advance()
    start = g.next_event
    while g.move != 0:
        g._advance()
    while g.move == 0:
        g._advance()
    return g.next_event - start
