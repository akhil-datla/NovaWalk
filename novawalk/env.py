"""The training environment: thousands of NovaQs, stepped together on one GPU.

Physics runs in MuJoCo Warp (NVIDIA Warp kernels), called from JAX through MJX.
"""
from typing import NamedTuple

import jax
import jax.numpy as jp
import mujoco
import numpy as np
import warp
from mujoco import mjx

from . import terrain, vision
from .policy import BODY_SIZE, CMD_SCALE, GAIT_HZ, GYRO_SCALE, action_to_joints
from .robot import CAMERA_EVERY, CAMERA_FOV, CAMERA_POS, CONTROL_DT, FOOT_RADIUS, LEGS, STAND_HEIGHT, SUBSTEPS, build_xml

warp.config.quiet, warp.config.log_level = True, 30          # do not print a line for every compiled piece of physics

EPISODE_STEPS = 1200              # 24 seconds
GLITCH = 50.0                              # no real robot part moves this fast (m/s or rad/s)
STUCK_STEPS = 250                 # a robot that gets no farther for 5 seconds has to start again
CMD_LOW, CMD_HIGH = jp.array([-0.15, -1.0]), jp.array([0.45, 1.0])
PHASE_OFFSET = jp.array([0, jp.pi, jp.pi, 0])   # FL+BR step together, then FR+BL: a trot
SWING_HEIGHT = 0.045
CONTACTS_PER_ROBOT, CONSTRAINT_ROWS = 20, 100
OPEN_SHARE = 0.2                  # this share of the robots trains on the open ground, the rest on the courses
FROZEN_SHARE = 0.15               # this share of the robots has one servo that does not move
FROZEN_POSE = jp.radians(jp.array([45.0, 5.0] * 4))

# Where the critic may peek at the ground and the ceiling, in the robot's own frame.
PEEK_FLOOR = jp.array([[x, y] for x in (-.15, 0, .1, .2, .35, .5) for y in (-.25, -.1, 0, .1, .25)])
PEEK_CEILING = jp.array([[x, y] for x in (-.05, .1, .2, .35, .5) for y in (-.2, 0, .2)])
PRIVILEGED_SIZE = 3 + 8 + 8 + 4 + 1 + 6 + 8 + len(PEEK_FLOOR) + len(PEEK_CEILING) + 6
CRITIC_SIZE = BODY_SIZE + PRIVILEGED_SIZE

REWARDS = dict(
    track_speed=3.0, track_turn=1.5, foot_height=0.3,                        # what we want
    bump=-1.0, belly=-0.5, bounce=-0.6, wobble=-0.03, tilt=-1.0,             # how the body should move
    height=-100.0, slip=-0.12, sideways=-1.0,
    jerk=-0.02, power=-0.01, still=-0.3, fall=-50.0)                         # what is hard on the servos

# How far along each webcam ray we look for something to see.
LOOK = jp.asarray(np.geomspace(0.05, vision.FAR, 80))


class State(NamedTuple):
    """Everything one robot carries between steps. Physics state is just positions and velocities."""
    qpos: jax.Array
    qvel: jax.Array
    warm: jax.Array               # solver warm start
    feet: jax.Array               # foot positions, for foot speed
    smooth: jax.Array             # forward, sideways and turning speed, averaged over about 0.2 s
    imu: jax.Array                # last IMU reading: gravity direction and gyro
    view: jax.Array               # webcam cells the policy can use now
    next_view: jax.Array          # webcam cells still on their way
    action: jax.Array
    target: jax.Array
    command: jax.Array
    phase: jax.Array
    step: jax.Array
    imu_bias: jax.Array
    drift: jax.Array              # error of the heading that the gyro has added up
    level: jax.Array              # how hard a course this robot gets
    lane: jax.Array               # which course it is on, -1 = open ground
    start: jax.Array              # x where it started
    best: jax.Array               # the farthest x so far
    wait: jax.Array               # steps since it last got farther
    rng: jax.Array


class Env:
    def __init__(self, num_envs, seed=0):
        g = terrain.training_ground(seed)
        ground, assets, heights = terrain.ground_xml(g)
        xml = build_xml(ground, assets, visual=False, full_collision=False,
                        solver='solver="Newton" iterations="8" ls_iterations="20"')
        m = mujoco.MjModel.from_xml_string(xml)
        m.hfield_data[:] = heights
        self.mj_model, self.model = m, mjx.put_model(m, impl="warp")
        # Hitting the solver's iteration cap is normal and harmless here; do not print it thousands of times.
        if hasattr(self.model.opt._impl, "warn_overflow"):
            self.model = self.model.tree_replace({"opt._impl.warn_overflow": 0})
        # Warp shares one contact buffer between all robots, so size it for the whole crowd.
        self.blank = mjx.make_data(m, impl="warp", naconmax=CONTACTS_PER_ROBOT * num_envs, njmax=CONSTRAINT_ROWS)
        # Pack floor height, ceiling height (both in mm) and the way through (64 directions) into one number,
        # so a webcam ray needs one lookup per point.
        floor, ceiling = np.round(g["floor"] * 1000).astype(np.int32), np.round(g["ceiling"] * 1000).astype(np.int32)
        way = np.round(g["way"] / (2 * np.pi) * 64).astype(np.int32) % 64
        self.map = jp.asarray(floor | ceiling << 10 | way << 20)
        self.x0, self.y0 = float(g["xs"][0]), float(g["ys"][0])
        self.open_y = g["open_y"]
        self.lane_y, self.spots, self.finish = (jp.asarray(g[k], jp.float32) for k in ("lane_y", "spots", "finish"))
        self.feet = jp.array([m.geom(f"{leg}_foot").id for leg in LEGS])
        self.trunk = m.body("trunk").id
        self.foot_sites = jp.array([m.site(f"{leg}_foot").id for leg in LEGS])
        self.low = jp.array([m.geom(f"low{i}").id for i in range(4)])
        self.sides = jp.array([m.geom(f"{leg}_knee_ball").id for leg in LEGS])
        self.top = jp.array([m.geom(f"top{i}").id for i in range(8)])

    # ---- domain randomisation: every robot is a slightly different NovaQ -------
    def randomize(self, rng):
        """One randomised model. Returns (changed fields, numbers the critic may see, extras)."""
        m = self.model
        k = jax.random.split(rng, 14)
        u = lambda key, lo, hi, shape=(): jax.random.uniform(key, shape, minval=lo, maxval=hi)
        grip = u(k[0], 0.45, 1.1)
        mass = u(k[1], 0.85, 1.45)
        strength = u(k[2], 0.50, 1.1)
        stiffness = u(k[3], 0.7, 1.3)
        damping = u(k[4], 0.85, 1.3)
        fields = dict(
            geom_friction=m.geom_friction.at[self.feet, 0].set(grip),
            body_mass=m.body_mass.at[self.trunk].multiply(mass),
            body_inertia=m.body_inertia.at[self.trunk].multiply(mass),
            body_ipos=m.body_ipos.at[self.trunk].add(u(k[5], -0.012, 0.012, (3,))),
            actuator_gainprm=m.actuator_gainprm.at[:, 0].multiply(stiffness),
            actuator_biasprm=m.actuator_biasprm.at[:, 1].multiply(stiffness),
            actuator_forcerange=m.actuator_forcerange * strength,
            dof_damping=m.dof_damping.at[6:].multiply(damping),
            dof_armature=m.dof_armature.at[6:].multiply(u(k[6], 0.6, 1.6)),
            dof_frictionloss=m.dof_frictionloss.at[6:].multiply(u(k[7], 0.3, 2.0)))
        delay = u(k[8], 0.0, SUBSTEPS)                          # command latency, 0-20 ms
        horn = u(k[9], -0.06, 0.06, (8,))                       # servo horn misalignment, +-3.4 deg
        broken = jax.random.uniform(k[10]) < FROZEN_SHARE
        frozen = broken * jax.nn.one_hot(jax.random.randint(k[11], (), 0, 8), 8)
        # No two webcams are mounted the same: tilt up to 4 deg, turned up to 3 deg, field of view 54 to 66 deg.
        camera = u(k[12], -1, 1, (3,)) * jp.radians(jp.array([4.0, 3.0, 6.0])) + jp.array([0, 0, CAMERA_FOV])
        # Some eyes always see things too near, others too far. Two out of three are within 25%.
        camera = jp.append(camera, 0.25 * jax.random.normal(jax.random.fold_in(k[12], 1)))
        open_ground = jax.random.uniform(k[13]) < OPEN_SHARE
        seen = jp.concatenate([jp.array([grip, mass, strength, stiffness, damping, delay / SUBSTEPS]), frozen])
        return fields, seen, dict(delay=delay, horn=horn, frozen=frozen, camera=camera, open=open_ground)

    # ---- helpers ---------------------------------------------------------------
    def look_up(self, xy):
        """Floor height and ceiling height (m) at world positions."""
        i = jp.clip(((xy[..., 1] - self.y0) / terrain.CELL).round().astype(int), 0, self.map.shape[0] - 1)
        j = jp.clip(((xy[..., 0] - self.x0) / terrain.CELL).round().astype(int), 0, self.map.shape[1] - 1)
        v = self.map[i, j]
        return (v & 1023) * 1e-3, (v >> 10 & 1023) * 1e-3

    def way_at(self, xy):
        """Direction of the easiest way to the finish (rad). Only the rewards and the critic use it."""
        i = jp.clip(((xy[1] - self.y0) / terrain.CELL).round().astype(int), 0, self.map.shape[0] - 1)
        j = jp.clip(((xy[0] - self.x0) / terrain.CELL).round().astype(int), 0, self.map.shape[1] - 1)
        return (self.map[i, j] >> 20) * (2 * jp.pi / 64)

    @staticmethod
    def rotation(q):
        w, x, y, z = q
        return jp.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                         [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                         [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])

    def photo(self, q, camera, rng):
        """What the webcam tells the robot: walk along every ray until it hits something, and note how near that is."""
        tilt, turn, fov, misjudge = camera
        R = self.rotation(q[3:7])
        d = vision.ray_directions(fov, jp).reshape(-1, 3)
        d = jp.stack([d[:, 0] + tilt * d[:, 2] - turn * d[:, 1], d[:, 1] + turn * d[:, 0], d[:, 2] - tilt * d[:, 0]], -1) @ R.T
        eye = q[:3] + R @ jp.asarray(CAMERA_POS)

        def walk(seen, far):
            p = eye + far * d
            floor, ceiling = self.look_up(p[:, :2])
            hit = (p[:, 2] < floor) | ((p[:, 2] > ceiling) & (p[:, 2] < terrain.WALL_TOP))
            return jp.where((seen == vision.FAR) & hit, far, seen), None
        far, _ = jax.lax.scan(walk, jp.full(len(d), vision.FAR), LOOK)
        # Eyes make mistakes: they misjudge the whole picture a little, blur the edges, and get some spots quite wrong.
        a, b, c, e, f = jax.random.split(rng, 5)
        near = vision.nearness(far * jp.exp(misjudge + 0.12 * jax.random.normal(a)), jp).reshape(vision.ROWS, vision.COLS)
        soft = jp.pad(near, 1, mode="edge")
        soft = sum(soft[1 + i:1 + i + vision.ROWS, 1 + j:1 + j + vision.COLS] for i, j in ((0, 0), (0, 1), (1, 0), (0, -1), (-1, 0))) / 5
        near = near + jax.random.uniform(b) * (soft - near)
        patches = jax.image.resize(jax.random.normal(c, (4, 5)), near.shape, "linear")
        near = jp.clip(near * (1 + 0.20 * patches) + 0.03 * jax.random.normal(e, near.shape), 0, 1)
        return (near * (jax.random.uniform(f) > 0.03)).ravel()                                             # now and then a picture is lost

    @staticmethod
    def new_command(rng):
        """Open ground: any speed and turn."""
        a, b, b2 = jax.random.split(rng, 3)
        cmd = jax.random.uniform(a, (2,), minval=CMD_LOW, maxval=CMD_HIGH)
        kind = jax.random.uniform(b)
        cmd = jp.where(kind < 0.35, jp.array([jax.random.uniform(b2, minval=0.1, maxval=CMD_HIGH[0]), 0.0]), cmd)   # straight ahead
        cmd = jp.where((kind > 0.80) & (kind < 0.93), jp.array([0.0, 1.0]) * cmd, cmd)   # turn on the spot
        return jp.where(kind > 0.93, 0.0, cmd)                                  # stand still

    # ---- reset and step ----------------------------------------------------------
    def reset(self, rng, open_ground, level):
        rng, a, b, c, d, e, f, h = jax.random.split(rng, 8)
        u = jax.random.uniform(a, (5,))
        lane = level * terrain.VARIANTS + (u[0] * terrain.VARIANTS).astype(int)
        spot = jp.where(u[1] < 0.35, 0, (u[2] * terrain.SPOTS).astype(int))
        tidy = spot < 6                                                    # between two zones, facing the finish line
        course = self.spots[lane, spot] + jp.array([0.10 * (u[3] - 0.5), self.lane_y[lane] + jp.where(tidy, 0.64, 0.05) * (u[4] - 0.5)])
        wide = jp.array([u[3] * (terrain.TRACK_LENGTH - .5), self.open_y[0] + u[4] * (self.open_y[1] - self.open_y[0])])
        xy = jp.where(open_ground, wide, course)
        yaw = jax.random.uniform(b, minval=-1, maxval=1) * jp.where(open_ground, jp.pi, jp.where(tidy, 0.35, 1.6))
        around = jp.array([[i, j] for i in (-.1, 0, .1) for j in (-.12, 0, .12)])
        z = self.look_up(xy + around)[0].max() + STAND_HEIGHT + 0.004
        joints = jp.clip(action_to_joints(jp.zeros(8), jp) + jax.random.uniform(c, (8,), minval=-.15, maxval=.15), 0, 1.6)
        qpos = jp.concatenate([xy, z[None], jp.array([jp.cos(yaw / 2), 0, 0, jp.sin(yaw / 2)]), joints])
        command = jp.where(open_ground, self.new_command(d), jp.array([jax.random.uniform(d, minval=0.2, maxval=CMD_HIGH[0]), 0.0]))
        nothing = jp.zeros(vision.VIEW_SIZE)
        return State(qpos, jp.zeros(14), jp.zeros(14), jp.zeros((4, 3)), jp.zeros(3), jp.array([0, 0, -1., 0, 0, 0]),
                     nothing, nothing, jp.zeros(8), joints, command,
                     jax.random.uniform(e, maxval=2 * jp.pi), jp.zeros((), int),
                     jax.random.normal(f, (6,)) * jp.array([.02, .02, .005, .02, .02, .02]), 0.06 * jax.random.normal(h),
                     level, jp.where(open_ground, -1, lane), xy[0], xy[0], jp.zeros((), int), rng)

    def pack(self, s):
        """The policy's input. Same order as Policy.observe in policy.py."""
        return jp.concatenate([self.pack_body(s), s.view])

    def pack_body(self, s):
        moving = (jp.linalg.norm(s.command) > 0.03).astype(float)
        clock = moving * jp.array([jp.sin(s.phase), jp.cos(s.phase)])
        return jp.concatenate([s.command * CMD_SCALE, clock, s.imu[:3], s.imu[3:] * GYRO_SCALE, s.action])

    def step(self, models, axes, extras, seen, s, action, tick):
        """Advance every robot by 20 ms. Returns (state, reward, fell, timed_out, critic_obs, info)."""
        keys = jax.vmap(lambda r: jax.random.split(r, 6))(s.rng)
        action = jp.clip(action, -1, 1)
        qvel, target = jax.vmap(self.before)(s, action, keys[:, 1])

        # Physics: one Warp call steps the whole crowd.
        data = jax.vmap(lambda q, v, w: self.blank.replace(qpos=q, qvel=v, qacc_warmstart=w))(s.qpos, qvel, s.warm)
        warp_step = jax.vmap(mjx.step, in_axes=(axes, 0))

        def substep(d, i):
            late = (i < extras["delay"])[:, None]
            ctrl = jp.where(late, s.target, target)
            ctrl = jp.where(extras["frozen"] > 0, FROZEN_POSE, ctrl) + extras["horn"]
            return warp_step(models, d.replace(ctrl=ctrl)), None
        data, _ = jax.lax.scan(substep, data, jp.arange(SUBSTEPS))
        physics = (data.qpos, data.qvel, data.qacc_warmstart, data.site_xpos[:, self.foot_sites], data.actuator_force,
                   data.geom_xpos[:, self.low], data.geom_xpos[:, self.sides], data.geom_xpos[:, self.top])
        out = jax.vmap(self.after)(physics, seen, extras["open"], s, action, target, keys)

        # The webcam delivers 10 pictures per second, and each one arrives one picture late.
        def snap(st):
            new = jax.vmap(self.photo)(st.qpos, extras["camera"], keys[:, 5])
            return st._replace(view=jp.where((st.step > 0)[:, None], st.next_view, 0.0), next_view=new)
        return (jax.lax.cond(tick % CAMERA_EVERY == 0, snap, lambda st: st, out[0]), *out[1:])

    def before(self, s, action, rng):
        """An occasional shove, about once every 4 seconds, and the new joint targets."""
        shove = jax.random.uniform(rng, (4,), minval=-1, maxval=1)
        kick = (shove[3] > 0.99) * shove[:3] * jp.array([.3, .3, 0])
        return s.qvel.at[:3].add(kick), action_to_joints(action, jp)

    def after(self, physics, seen, open_ground, s, action, target, keys):
        rng, _, k_cmd, k_noise, k_reset, _ = keys
        q, qd, warm, foot_p, force, low, sides, top = physics

        # ---- measurements
        R = self.rotation(q[3:7])
        gravity, gyro = -R[2], qd[3:6]                            # a free joint reports spin in the body frame
        yaw = jp.arctan2(R[1, 0], R[0, 0])
        v = qd[:3]
        vx, vy = jp.cos(yaw) * v[0] + jp.sin(yaw) * v[1], -jp.sin(yaw) * v[0] + jp.cos(yaw) * v[1]
        foot_v = (foot_p - s.feet) / CONTROL_DT * (jp.abs(s.feet).sum() > 0)
        clearance = foot_p[:, 2] - FOOT_RADIUS - self.look_up(foot_p[:, :2])[0]
        touching = clearance < 0.004
        height = q[2] - self.look_up(foot_p[:, :2])[0].mean()

        # Does the body touch anything? Look just outside each corner.
        out_low = low[:, :2] + 0.022 * (low[:, :2] - q[:2]) / 0.085
        out_side = sides[:, :2] + 0.024 * (sides[:, :2] - q[:2]) / 0.14
        floor_low = self.look_up(low[:, :2])[0]
        ceiling_top = self.look_up(top[:, :2] + 0.012 * R[:2, 0])[1]
        bump = (jp.clip((top[:, 2] + 0.016 - ceiling_top) / 0.02, 0, 1).sum()
                + (self.look_up(out_low)[0] > low[:, 2] + 0.02).sum() + (self.look_up(out_side)[0] > sides[:, 2] + 0.02).sum())
        belly = (low[:, 2] - 0.012 - floor_low < 0.003).sum()

        # ---- rewards
        cmd = s.command
        moving = (jp.linalg.norm(cmd) > 0.03).astype(float)
        swing = jp.maximum(jp.sin(s.phase + PHASE_OFFSET), 0.0) * SWING_HEIGHT * moving
        # Every stride wobbles the body, so score the average motion and not each instant.
        # On a course the robot is paid for progress along the way through, so walking around a wall is worth it.
        route = self.way_at(q[:2])
        off = jp.arctan2(jp.sin(yaw - route), jp.cos(yaw - route))
        now = jp.where(open_ground, jp.array([vx, vy, qd[5]]), jp.array([jp.cos(route) * v[0] + jp.sin(route) * v[1], 0.0, qd[5]]))
        smooth = s.smooth + 0.1 * (now - s.smooth)
        speed_error = jp.sqrt((smooth[0] - cmd[0]) ** 2 + smooth[1] ** 2 + 1e-6)
        turn_error = jp.where(open_ground, jp.abs(smooth[2] - cmd[1]), 0.3 * jp.abs(off))
        room = jp.minimum(self.look_up(q[:2] + jp.array([[-.05, 0], [.1, 0], [.2, 0], [.3, 0]]) @ R[:2, :2].T)[1].min() - q[2] + height, 0.5)
        terms = dict(
            # Two parts: a straight line that pulls from any distance, and a peak that rewards precision.
            # With the peak alone, a robot that stands still feels no pull and learns to march on the spot.
            track_speed=0.5 * jp.exp(-speed_error ** 2 / 0.01) + 0.5 * (1 - speed_error / 0.2),
            track_turn=0.5 * jp.exp(-turn_error ** 2 / 0.05) + 0.5 * (1 - turn_error / 0.6),
            foot_height=jp.exp(-jp.sum((jp.maximum(clearance, 0) - swing) ** 2) / 0.0008),
            bump=bump,
            belly=belly,
            bounce=v[2] ** 2,
            wobble=jp.sum(gyro[:2] ** 2),
            tilt=jp.sum(gravity[:2] ** 2),
            height=(room > 0.26) * jp.minimum(height - 0.075, 0.0) ** 2,      # stand tall, unless something is overhead
            slip=jp.sum(touching * jp.linalg.norm(foot_v[:, :2], axis=1)),
            sideways=jp.where(open_ground, 0.0, vy ** 2),
            jerk=jp.sum((action - s.action) ** 2),
            power=jp.sum(jp.abs(force * qd[6:])),
            still=(1 - moving) * jp.sum(jp.abs(qd[6:])),
        )
        # Once in many million steps the physics glitches and a robot flies off. Restart it before it spoils the averages.
        bad = ~jp.isfinite(q).all() | ~(jp.abs(qd) < GLITCH).all()
        fell = (gravity[2] > -0.5) | bad
        farther = open_ground | (q[0] > s.best + 0.02)
        best, wait = jp.where(farther, q[0], s.best), jp.where(farther, 0, s.wait + 1)
        stuck = wait >= STUCK_STEPS
        failed = fell | stuck
        terms["fall"] = failed.astype(float)
        reward = sum(REWARDS[k] * terms[k] for k in terms) * CONTROL_DT
        reward = jp.where(bad, -1.0, jp.clip(reward, -1.0, 1.0))
        terms = {k: jp.where(bad, 0.0, v) for k, v in terms.items()}
        finished = ~open_ground & (q[0] > self.finish[jp.maximum(s.lane, 0)])
        outside = open_ground & ((jp.abs(q[0] - terrain.TRACK_LENGTH / 2) > terrain.TRACK_LENGTH / 2 + .6)
                                 | (q[1] < self.open_y[0] - .2) | (q[1] > self.open_y[1] + .2))
        timed_out = (s.step + 1 >= EPISODE_STEPS) | outside | finished

        # ---- harder courses for robots that do well, easier ones for robots that do not
        done = failed | timed_out
        way = (q[0] - s.start) / jp.maximum(cmd[0] * EPISODE_STEPS * CONTROL_DT, 0.1)
        level = s.level + (finished | (way > 0.7)).astype(int) - (~finished & (way < 0.4)).astype(int)
        anywhere = jax.random.randint(k_cmd, (), 0, terrain.LEVELS)
        level = jp.where(level >= terrain.LEVELS, anywhere, jp.maximum(level, 0))

        # ---- next state
        phase = (s.phase + 2 * jp.pi * GAIT_HZ * CONTROL_DT) % (2 * jp.pi)
        new_cmd = open_ground & (jax.random.uniform(k_cmd) < 1 / 250)       # a new command about every 5 seconds
        drift = s.drift + s.imu_bias[5] * 0.25 * CONTROL_DT
        hold = jp.array([cmd[0], jp.clip(-2.0 * (yaw + drift), -0.6, 0.6)])  # on a course: keep facing the finish line
        cmd2 = jp.where(open_ground, jp.where(new_cmd, self.new_command(k_cmd), cmd), hold)
        noise = jax.random.normal(k_noise, (6,)) * jp.array([.02, .02, .02, .1, .1, .1]) + s.imu_bias
        s2 = State(q, qd, warm, foot_p, smooth, jp.concatenate([gravity, gyro]) + noise, s.view, s.next_view, action, target,
                   cmd2, phase, s.step + 1, s.imu_bias, drift, s.level, s.lane, s.start, best, wait, rng)
        critic = self.critic_obs(s2, seen, vx, vy, touching)

        fresh = self.reset(k_reset, open_ground, level)
        s3 = jax.tree.map(lambda a, b: jp.where(done, a, b), fresh, s2)
        course = 1.0 - open_ground
        info = dict(speed_error=speed_error, turn_error=turn_error, fell=fell.astype(float), stuck=stuck.astype(float),
                    level=s.level * course / (1 - OPEN_SHARE), finished=finished * course, course_done=done * course,
                    hard_finished=finished * (s.level >= 8) * course, hard_done=done * (s.level >= 8) * course,
                    **{f"r_{k}": REWARDS[k] * terms[k] for k in terms})
        return s3, reward, failed, timed_out & ~failed, jp.nan_to_num(critic), jax.tree.map(jp.nan_to_num, info)

    def critic_obs(self, s, seen, vx, vy, touching):
        """The critic may cheat: it sees true speed, joints, contacts and the terrain. It is thrown away after training."""
        q = s.qpos
        R = self.rotation(q[3:7])
        yaw = jp.arctan2(R[1, 0], R[0, 0])
        turn = jp.array([[jp.cos(yaw), jp.sin(yaw)], [-jp.sin(yaw), jp.cos(yaw)]])
        floor = self.look_up(q[:2] + PEEK_FLOOR @ turn)[0] - q[2]
        ceiling = self.look_up(q[:2] + PEEK_CEILING @ turn)[1] - q[2]
        off = yaw - self.way_at(q[:2])
        on_course = (s.lane >= 0).astype(float)
        extra = jp.concatenate([jp.array([vx, vy, s.qvel[2]]) * 4, q[7:] - action_to_joints(jp.zeros(8), jp),
                                s.qvel[6:] * 0.2, touching.astype(float), jp.array([s.step / EPISODE_STEPS]), seen,
                                jp.clip(floor, -.4, .4) * 8, jp.clip(ceiling, -.1, .3) * 8,
                                on_course * jp.array([1, jp.sin(yaw), jp.sin(off), jp.cos(off), 4 * (q[1] - self.lane_y[jp.maximum(s.lane, 0)]), s.level / 5])])
        return jp.concatenate([self.pack_body(s), extra])
