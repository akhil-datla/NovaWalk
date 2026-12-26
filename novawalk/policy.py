"""What the policy sees and does, plus a NumPy-only network with a memory that can run on the UNO Q.

NovaQ's servos do not report their position, so joint angles are NOT an input. The policy
only gets what the real robot has: the IMU, the webcam, a clock, the command and its own last action.
"""
import numpy as np

from .robot import CONTROL_DT, HIP_RANGE, KNEE_RANGE
from .vision import COLS, ROWS, VIEW_SIZE

BODY_SIZE = 2 + 2 + 3 + 3 + 8     # command, clock, gravity direction, gyro, last action
OBS_SIZE = BODY_SIZE + VIEW_SIZE  # ... and how near things are, in 16 x 12 parts of the webcam picture
EYE, MEMORY, HEAD = 64, 128, 128  # layer sizes
GAIT_HZ = 2.2
GYRO_SCALE = 0.3
CMD_SCALE = np.array([3.0, 1.0])  # forward speed (m/s), turn rate (rad/s)

DEFAULT_POSE = np.radians([45, 12] * 4)      # hip, knee for FL, FR, BL, BR
ACTION_SCALE = np.array([0.6, 0.8] * 4)      # radians
JOINT_LOW = np.array([HIP_RANGE[0], KNEE_RANGE[0]] * 4)
JOINT_HIGH = np.array([HIP_RANGE[1], np.radians(100)] * 4)
assert KNEE_RANGE[1] >= JOINT_HIGH[1]

# The robot is the same on the left and on the right, so the policy should be too. These two
# arrays turn an input into the input its mirror image would see: legs trade places, sideways
# numbers flip sign, and the clock moves by half a cycle because the diagonal pairs trade places.
SWAP_LEGS = np.array([2, 3, 0, 1, 6, 7, 4, 5])
_view = np.arange(VIEW_SIZE).reshape(ROWS, COLS)[:, ::-1].ravel()       # left and right side of the picture
MIRROR_FROM = np.concatenate([np.arange(10), 10 + SWAP_LEGS, BODY_SIZE + _view])
MIRROR_SIGN = np.array([1, -1, -1, -1, 1, -1, 1, -1, 1, -1] + [1] * (8 + VIEW_SIZE), dtype=float)


def elu(x, xp):
    return xp.where(x > 0, x, xp.expm1(xp.minimum(x, 0)))


def look(p, x, xp):
    """Webcam layer. Returns the body numbers followed by a short summary of the picture."""
    return xp.concatenate([x[..., :BODY_SIZE], elu(x[..., BODY_SIZE:] @ p["eye_w"] + p["eye_b"], xp)], -1)


def remember(p, x, memory, xp):
    """The memory (a GRU). It decides what to keep and what to replace at every step.

    This is what lets the robot stay low under a panel that it can no longer see.
    """
    gates = 1 / (1 + xp.exp(-(xp.concatenate([x, memory], -1) @ p["gate_w"] + p["gate_b"])))
    update, forget = gates[..., :MEMORY], gates[..., MEMORY:]
    new = xp.tanh(xp.concatenate([x, forget * memory], -1) @ p["new_w"] + p["new_b"])
    return (1 - update) * memory + update * new


def decide(p, x, memory, xp):
    h = elu(xp.concatenate([x[..., :BODY_SIZE], memory], -1) @ p["head_w"] + p["head_b"], xp)
    return h @ p["out_w"] + p["out_b"]


# The robot is the same on both sides, so the network answers twice: for what it sees, and for the
# mirror image. The average of the two answers is the action. Index 0 is the robot, index 1 its mirror image.
def both_sides(x, mean, std, xp=np):
    return xp.clip((xp.stack([x, x[..., MIRROR_FROM] * MIRROR_SIGN]) - mean) / std, -5, 5)


def average(a):
    return 0.5 * (a[0] + a[1][..., SWAP_LEGS])


def network(p, x, mean, std, memory, xp=np):
    """One step: inputs and memory in, action and new memory out. `memory` has shape (2, ..., MEMORY)."""
    x = look(p, both_sides(x, mean, std, xp), xp)
    memory = remember(p, x, memory, xp)
    return average(decide(p, x, memory, xp)), memory


def action_to_joints(action, xp=np):
    return xp.clip(DEFAULT_POSE + ACTION_SCALE * action, JOINT_LOW, JOINT_HIGH)


class Steer:
    """Turns the heading (rad, 0 = towards the finish) into a command. All three gaits use it.

    Normally it holds a straight line. A robot that has faced sideways for a while probably stands in a dead end:
    then it steps back, turns around and tries the other side.
    """
    PATIENCE = 3.0                      # seconds
    SIDEWAYS, OTHER_SIDE = np.radians(60), np.radians(40)

    def __init__(self):
        self.sideways = self.turning = self.side = 0.0

    def __call__(self, heading, speed):
        if abs(heading) > self.SIDEWAYS:
            self.sideways += CONTROL_DT
        else:
            self.sideways = max(0.0, self.sideways - 2 * CONTROL_DT)
        if not self.side and self.sideways > self.PATIENCE:
            self.side, self.turning = -np.sign(heading), 0.0
        if self.side:
            self.turning += CONTROL_DT
            if heading * self.side > self.OTHER_SIDE or self.turning > 6:
                self.side = self.sideways = 0.0
            else:
                return np.array([-0.10, 0.8 * self.side])
        return np.array([speed, np.clip(-2.0 * heading, -0.6, 0.6)])


class Policy:
    """Runs the trained network. Needs NumPy and nothing else."""

    def __init__(self, path):
        data = np.load(path)
        if "gate_w" not in data.files or len(data["obs_mean"]) != OBS_SIZE:
            raise ValueError(f"{path} was made by a different version of NovaWalk. "
                             "Train it again, or use the policy file that came with this version.")
        self.p = {k: data[k] for k in data.files}
        self.mean, self.std = data["obs_mean"], data["obs_std"]
        self.reset()

    def reset(self):
        self.memory = np.zeros((2, MEMORY))
        self.action, self.phase = np.zeros(8), 0.0

    def observe(self, gravity, gyro, command, view):
        moving = float(np.linalg.norm(command) > 0.03)
        clock = moving * np.array([np.sin(self.phase), np.cos(self.phase)])
        self.phase = (self.phase + 2 * np.pi * GAIT_HZ * CONTROL_DT) % (2 * np.pi)
        view = np.zeros(VIEW_SIZE) if view is None else np.asarray(view).ravel()
        return np.concatenate([np.asarray(command) * CMD_SCALE, clock, gravity, np.asarray(gyro) * GYRO_SCALE, self.action, view])

    def __call__(self, gravity, gyro, command, view=None):
        """IMU reading, command and distance picture in, eight joint targets (radians) out."""
        a, self.memory = network(self.p, self.observe(gravity, gyro, command, view), self.mean, self.std, self.memory)
        self.action = np.clip(a, -1, 1)
        return action_to_joints(self.action)
