"""Test bench: runs any controller on the simulated NovaQ in ordinary MuJoCo (no GPU needed)."""
from dataclasses import dataclass, field
from functools import lru_cache

import mujoco
import numpy as np

from .policy import Policy, Steer
from . import vision
from .robot import CAMERA_EVERY, CAMERA_FOV, CAMERA_POS, CONTROL_DT, LEGS, ROOT, STAND_HEIGHT, STILL_STEPS, SUBSTEPS, build_xml
from .stock_gait import StockGait
from .terrain import course_xml
from .trot import TunedTrot

POLICY_FILE = ROOT / "policies" / "novawalk.npz"
CONTROLLERS = {
    "stock": lambda: _Stock(),
    "trot": lambda: TunedTrot(),
    "policy": lambda: Policy(POLICY_FILE),
}
NAMES = {"stock": "NovaQ stock gait", "trot": "Tuned classical trot", "policy": "NovaWalk policy (RL)"}


class _Stock:
    """The stock gait ignores the sensors, exactly like the firmware does."""
    def __init__(self):
        self.gait = StockGait()

    def reset(self):
        self.gait.reset()

    def __call__(self, gravity, gyro, command, view=None):
        return self.gait()


@lru_cache
def _eyes():
    return vision.Eyes()


@dataclass
class Robot:
    """How this particular robot differs from the ideal one."""
    grip: float = 0.8
    payload: float = 0.0          # kg strapped to the back
    strength: float = 1.0         # 1 = fresh battery, 0.6 = a tired one
    dead_servo: int = -1          # index of a joint that holds its standing angle
    horn: np.ndarray = field(default_factory=lambda: np.zeros(8))
    delay: int = 1                # physics steps of command latency (4 ms each)
    sensor_noise: float = 1.0
    camera_tilt: float = 0.0      # rad, how crooked the webcam is mounted

    @staticmethod
    def random(seed):
        """The spread you would expect between eight student builds of the same kit."""
        r = np.random.default_rng(10_000 + seed)
        return Robot(grip=r.uniform(0.6, 1.0), payload=r.uniform(0, 0.10), strength=r.uniform(0.8, 1.05),
                     horn=r.uniform(-0.05, 0.05, 8), delay=int(r.integers(0, 5)),
                     camera_tilt=np.radians(r.uniform(-3, 3)))


def look_around(model, data, rays, sky=np.inf):
    """The exact answer: shoot a ray through every part of the picture and measure how far it gets. Nothing above `sky` counts."""
    body, n = data.body("trunk"), len(rays)
    R = body.xmat.reshape(3, 3)
    geom, far = np.zeros(n, np.int32), np.zeros(n)
    start, rays = body.xpos + R @ CAMERA_POS, rays @ R.T
    mujoco.mj_multiRay(model, data, start, rays.ravel(), np.array([1, 1, 0, 0, 0, 0], np.uint8), 1, -1, geom, far, None, n, vision.FAR)
    return vision.nearness(np.where((geom >= 0) & (start[2] + rays[:, 2] * far < sky), far, vision.FAR)).reshape(vision.ROWS, vision.COLS)


class Sim:
    """`eyes=True`: the robot gets a rendered webcam photo and has to judge the distances itself, like the real one.
    `eyes=False`: it gets the exact distances. That is faster and needs no graphics, but it is easier."""

    def __init__(self, ground=None, robot=None, visual=False, seed=0, x=0.0, eyes=False):
        self.robot, self.eyes = robot or Robot(), _eyes() if eyes is True else None
        visual = visual or eyes
        kw = {} if ground is None else dict(ground=ground)
        m = self.model = mujoco.MjModel.from_xml_string(build_xml(visual=visual, **kw))
        rb = self.robot
        for leg in LEGS:
            m.geom(f"{leg}_foot").friction[0] = rb.grip
        trunk = m.body("trunk").id
        if rb.payload:
            old = m.body_mass[trunk]
            m.body_ipos[trunk] = (m.body_ipos[trunk] * old + np.array([0, 0, 0.075]) * rb.payload) / (old + rb.payload)
            m.body_mass[trunk] += rb.payload
        m.actuator_forcerange[:] *= rb.strength
        mujoco.mj_setConst(m, mujoco.MjData(m))
        a, b = np.cos(rb.camera_tilt), np.sin(rb.camera_tilt)
        self.rays = vision.ray_directions(CAMERA_FOV).reshape(-1, 3) @ np.array([[a, 0, -b], [0, 1, 0], [b, 0, a]])
        if eyes:
            m.cam_quat[m.camera("webcam").id] = turned(m.cam_quat[m.camera("webcam").id], rb.camera_tilt)
            m.vis.quality.shadowsize, m.vis.quality.offsamples = 1024, 0                 # small pictures need no fine shadows
            self.camera = mujoco.Renderer(m, *vision.PHOTO)
        self.data = mujoco.MjData(m)
        self.rng = np.random.default_rng(seed)
        self.junk = self.data.qpos[15:].copy()
        self.reset(x)
        if len(self.junk):                                               # let the loose junk fall into place first
            mujoco.mj_step(m, self.data, 300)
            self.junk = self.data.qpos[15:].copy()
            self.reset(x)

    def reset(self, x=0.0):
        d = self.data
        mujoco.mj_resetData(self.model, d)
        d.qpos[:3] = [x, 0, STAND_HEIGHT + 0.004]
        d.qpos[7:15] = np.radians([45, 5] * 4)
        d.qpos[15:] = self.junk
        d.ctrl[:] = self.last = d.qpos[7:15].copy()
        self.heading, self.energy, self.time = 0.0, 0.0, 0.0
        n = self.robot.sensor_noise
        self.bias = self.rng.normal(0, [.015 * n] * 2 + [.004 * n] + [.01 * n] * 3)
        # Like run_on_robot.py: average the gyro readings while standing still, and subtract that from now on.
        self.gyro_offset = self.bias[3:] + self.rng.normal(0, .05 * n, (STILL_STEPS, 3)).mean(0)
        self.view = self.next_view = np.zeros((vision.ROWS, vision.COLS), np.float32)
        self.steps = 0
        mujoco.mj_forward(self.model, d)

    @property
    def true_yaw(self):
        w, x, y, z = self.data.qpos[3:7]
        return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

    def true_view(self):
        return look_around(self.model, self.data, self.rays)

    def photo(self):
        """What the webcam sees, as a small picture."""
        self.camera.update_scene(self.data, "webcam")
        return self.camera.render()

    def take_photo(self):
        """What the robot makes of the picture."""
        noise = self.robot.sensor_noise
        if self.rng.uniform() < 0.02 * noise:                                       # now and then a picture is lost
            return np.zeros((vision.ROWS, vision.COLS), np.float32)
        if self.eyes is None:
            return self.true_view()
        photo = self.photo()
        return self.eyes(photo + self.rng.normal(0, 4 * noise, photo.shape)).astype(np.float32)

    def close(self):
        """Gives the memory of the camera back. Only needed when you make many simulations with eyes."""
        if hasattr(self, "camera"):
            self.camera.close()

    def sense(self):
        """What the robot knows: which way is down, how fast it spins (IMU), and what it sees (webcam)."""
        if self.steps % CAMERA_EVERY == 0:                               # 10 pictures per second, each 0.1 s late
            self.view, self.next_view = self.next_view, self.take_photo()
        self.steps += 1
        n = self.robot.sensor_noise
        gravity = -self.data.body("trunk").xmat.reshape(3, 3)[2]
        noise = self.rng.normal(0, [.02 * n] * 3 + [.05 * n] * 3) + self.bias
        gyro = self.data.sensordata[:3] + noise[3:] - self.gyro_offset
        gravity = gravity + noise[:3]
        self.heading += turn_rate(gravity, gyro) * CONTROL_DT          # adds up small errors, like the real one
        return gravity, gyro, self.view

    def step(self, target):
        d, rb = self.data, self.robot
        target = np.clip(target, *self.model.actuator_ctrlrange.T)
        if rb.dead_servo >= 0:
            target = target.copy()
            target[rb.dead_servo] = np.radians(45 if rb.dead_servo % 2 == 0 else 5)
        for i in range(SUBSTEPS):
            d.ctrl[:] = (self.last if i < rb.delay else target) + rb.horn
            mujoco.mj_step(self.model, d)
            self.energy += np.abs(d.actuator_force * d.qvel[6:14]).sum() * self.model.opt.timestep
        self.last = target
        self.time += CONTROL_DT

    def push(self, dv):
        self.data.qvel[:2] += dv

    @property
    def fallen(self):
        return self.data.body("trunk").xmat[8] < 0.5


def turned(quat, tilt):
    """Tilts a camera down by `tilt` (rad)."""
    out = np.empty(4)
    mujoco.mju_mulQuat(out, np.array([np.cos(tilt / 2), 0, np.sin(tilt / 2), 0]), quat)
    return out


def turn_rate(gravity, gyro):
    """Turning speed seen from above. The body tilts with every step, so the gyro's z axis alone is not enough."""
    return -float(np.dot(gravity, gyro)) / float(np.linalg.norm(gravity))


def walk(sim, controller, seconds, speed=0.40, on_step=None, stop=None):
    """Walk straight ahead. Returns the (time, x, y, z, yaw) track."""
    controller.reset()
    steer, track = Steer(), []
    for k in range(int(seconds / CONTROL_DT)):
        gravity, gyro, view = sim.sense()
        sim.step(controller(gravity, gyro, steer(sim.heading, speed), view))
        track.append((sim.time, *sim.data.qpos[:3], sim.true_yaw))
        if on_step:
            on_step(sim, k)
        if sim.fallen or (stop and stop(sim)):
            break
    return np.array(track)


def course_run(controller, seed, seconds=90, speed=0.40, robot=None, level=1.0, sections=None, visual=False, on_step=None, world="mars", eyes=False):
    """One run of the Rubble Run, in one of the three worlds.

    The run ends when the robot finishes, falls, runs out of time, or is stuck (under 3 cm of progress in 10 s).
    Returns the end, the time, the distance, and which sections it got through.
    """
    ground, finish, where = course_xml(seed, level, sections, world=world, scenery=visual or eyes)
    sim = Sim(ground, robot or Robot.random(seed), visual=visual, seed=seed, eyes=eyes)
    best = {"x": -1.0, "t": 0.0, "why": "time"}

    def stop(s):
        x = s.data.qpos[0]
        if x > best["x"] + 0.03:
            best["x"], best["t"] = x, s.time
        if x >= finish:
            best["why"] = "finished"
        elif s.time - best["t"] > 10:
            best["why"] = "stuck"
        return best["why"] != "time"

    track = walk(sim, controller, seconds, speed, on_step=on_step, stop=stop)
    sim.close()
    if any(w.number for w in sim.data.warning):                          # MuJoCo starts over when the physics breaks. Never count that
        raise RuntimeError(f"The physics became unstable on course {seed} in the {world} world.")
    x = float(track[:, 1].max())
    tail = 0.12                                       # the back of the robot has to be through as well
    return dict(end="fell" if sim.fallen else best["why"], time=float(sim.time), distance=x, finish=float(finish),
                passed=[(n, x > b + tail) for n, a, b in where if x > a - .25])
