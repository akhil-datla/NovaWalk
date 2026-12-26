"""The simulated NovaQ: geometry, masses, servos and calibration in one place.

Geometry comes from NovaQ's CAD (see tools/build_meshes.py). The servo numbers and
the calibration table come from NovaQ's repository. Masses marked "estimate" have
not been weighed: weigh your robot and replace them.

Joint convention (the same for all four legs):
    hip   0 deg = leg points sideways, 90 deg = leg points along the body
    knee  0 deg = shin vertical,      + deg = foot swings outward and up
"""
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MESHES = ROOT / "assets" / "meshes"
GEOMETRY = json.loads((MESHES / "geometry.json").read_text())

LEGS = ("FL", "FR", "BL", "BR")
SIGN = {"FL": (1, 1), "FR": (1, -1), "BL": (-1, 1), "BR": (-1, -1)}  # (front/back, left/right)
JOINTS = [f"{leg}_{j}" for leg in LEGS for j in ("hip", "knee")]      # same order as PCA9685 channels 0-7

# --- Servo: MG996R class at 6 V -------------------------------------------------
STALL_TORQUE = 1.08       # N m   (11 kg cm)
NO_LOAD_SPEED = 6.16      # rad/s (0.17 s / 60 deg)
SERVO_KP = 11.0           # N m / rad: full torque at about 6 deg of error (estimate)
SERVO_DAMPING = STALL_TORQUE / NO_LOAD_SPEED  # gives the DC-motor torque/speed line
SERVO_ARMATURE = 0.006    # kg m^2, rotor inertia seen through the gears (estimate)
SERVO_FRICTION = 0.03     # N m (estimate)

HIP_RANGE = (np.radians(-5), np.radians(95))
KNEE_RANGE = (np.radians(-15), np.radians(120))

# --- Masses in kg ----------------------------------------------------------------
# Printed parts: CAD volume x 0.684 g/cm3 (typical infill). Servos: 55 g each.
TRUNK_MASS = 0.741        # shell 0.170, 4 servos 0.220, battery 0.150, camera 0.090, electronics + wiring 0.111
SHOULDER_MASS = 0.020
SHIN_MASS = 0.071         # printed shin, foot and one servo
TOTAL_MASS = TRUNK_MASS + 4 * (SHOULDER_MASS + SHIN_MASS)

# --- Timing ----------------------------------------------------------------------
STILL_STEPS = 250             # stand still for 5 seconds before walking, to measure the error of the gyro
CONTROL_DT = 0.02         # 50 Hz, one PCA9685 PWM frame
SUBSTEPS = 5
TIMESTEP = CONTROL_DT / SUBSTEPS

# --- Foot: the TPU cap, modelled as a sphere --------------------------------------
FOOT_RADIUS = 0.010
FOOT_LOCAL = np.array([0.0048, -0.001, GEOMETRY["foot_bounds"][0][2] + FOOT_RADIUS])
STAND_HEIGHT = -GEOMETRY["foot_bounds"][0][2] - GEOMETRY["knee_z"]  # trunk origin above floor, shins vertical

# --- The webcam on top (Steren COM-122 on NovaQ). The field of view is an estimate -------
CAMERA_POS = np.array([0.083, 0.0, 0.086])     # lens, in the trunk frame
CAMERA_FOV = np.radians(60.0)                  # left to right; the picture is 4:3
CAMERA_EVERY = 5                               # one picture every 5 control steps: 10 per second, like NovaQ's own code

# --- NovaQ's calibration table (PCA9685 ticks, 12-bit at 50 Hz) --------------------
# hips: (tick at 0 deg, tick at 90 deg)   knees: (tick at vertical down, tick at vertical up)
CALIBRATION = {
    "FL_hip": (380, 175), "FL_knee": (110, 513),
    "FR_hip": (215, 440), "FR_knee": (500, 90),
    "BL_hip": (185, 405), "BL_knee": (495, 75),
    "BR_hip": (390, 175), "BR_knee": (110, 525),
}


def ticks_to_angle(joint, tick):
    a, b = CALIBRATION[joint]
    span = np.pi / 2 if joint.endswith("hip") else np.pi
    return (tick - a) / (b - a) * span


def angle_to_ticks(joint, angle):
    a, b = CALIBRATION[joint]
    span = np.pi / 2 if joint.endswith("hip") else np.pi
    return int(round(a + angle / span * (b - a)))


def _box_inertia(m, x, y, z):
    return f"{m * (y*y + z*z) / 12:.3e} {m * (x*x + z*z) / 12:.3e} {m * (x*x + y*y) / 12:.3e}"


def _leg_xml(leg, visual, full_collision):
    sx, sy = SIGN[leg]
    g = GEOMETRY
    fx, fy, fz = FOOT_LOCAL * (sx, sy, 1)
    vis = lambda part, mat: (f'<geom class="visual" type="mesh" mesh="{part}_{leg}" material="{mat}"/>' if visual else "")
    col = lambda s: s if full_collision else ""
    return f"""
      <body name="{leg}_shoulder" pos="{sx*g['hip_x']} {sy*g['hip_y']} 0">
        <joint name="{leg}_hip" class="servo" axis="0 0 {-sx*sy}" range="{HIP_RANGE[0]} {HIP_RANGE[1]}"/>
        <inertial pos="0 {sy*0.030} 0.015" mass="{SHOULDER_MASS}" diaginertia="{_box_inertia(SHOULDER_MASS, .03, .07, .04)}"/>
        {vis("shoulder", "white")}
        {col(f'<geom class="collide" type="box" pos="{-sx*0.006} {sy*0.047} 0.012" size="0.013 0.022 0.016"/>')}
        <body name="{leg}_shin" pos="0 {sy*g['femur']} {g['knee_z']}">
          <joint name="{leg}_knee" class="servo" axis="{sy} 0 0" range="{KNEE_RANGE[0]} {KNEE_RANGE[1]}"/>
          <inertial pos="{sx*0.005} 0 -0.020" mass="{SHIN_MASS}" diaginertia="{_box_inertia(SHIN_MASS, .03, .025, .08)}"/>
          {vis("shin", "white")}{vis("foot", "black")}{vis("shin_servo", "servo")}
          {col(f'<geom class="collide" type="box" pos="{sx*0.006} 0 -0.010" size="0.021 0.010 0.026"/>')}
          {col(f'<geom class="collide" type="capsule" fromto="{fx} 0 -0.040 {fx} 0 {fz}" size="0.007"/>')}
          {"" if full_collision else f'<geom name="{leg}_knee_ball" class="collide" type="sphere" pos="{sx*0.006} 0 0" size="0.016"/>'}
          <geom name="{leg}_foot" class="foot" pos="{fx} {fy} {fz}"/>
          <site name="{leg}_foot" pos="{fx} {fy} {fz}"/>
        </body>
      </body>"""


@dataclass
class Ground:
    """What the robot walks on, as MuJoCo XML."""
    geoms: str
    loose: str = ""            # things that can move
    assets: str = ""
    scenery: str = ""          # only for your eyes
    look: dict = field(default_factory=lambda: dict(sky=(".90 .66 .52", ".50 .30 .27"), haze=".80 .56 .44 1", sun=".66 .60 .54",
                                                    sun_dir="-.25 .35 -1", ambient=".32 .32 .33"))


def build_xml(ground='<geom name="floor" class="ground" type="plane" size="0 0 0.05" material="floor"/>',
              assets="", visual=True, full_collision=True, solver='iterations="50" ls_iterations="50"'):
    """Return the MuJoCo XML. `ground` and `assets` let callers swap in other terrains."""
    parts = ["base", "cover", "case", "camera", "camera_mount", "hip_servos", "trim"]
    parts += [f"{p}_{leg}" for leg in LEGS for p in ("shoulder", "shin", "foot", "shin_servo")]
    meshes = "".join(f'<mesh name="{p}" file="{p}.stl"/>' for p in parts) if visual else ""
    mats = dict(base="black", cover="white", case="white", camera="gloss", camera_mount="black",
                hip_servos="servo", trim="black")
    g = ground if isinstance(ground, Ground) else Ground(ground, assets=assets)
    trunk_vis = "".join(f'<geom class="visual" type="mesh" mesh="{p}" material="{m}"/>'
                        for p, m in mats.items()) if visual else ""
    # The full shapes are for testing. Training uses spheres at the corners, because the GPU handles those fast.
    ball = lambda x, y, z, r, extra="": f'<geom {extra} class="collide" type="sphere" pos="{x} {y} {z}" size="{r}"/>'
    corners = "".join(ball(x, y, -.012, .012, f'name="low{i}"') for i, (x, y) in enumerate(((.065, .055), (.065, -.055), (-.065, .055), (-.065, -.055))))
    corners += "".join(ball(x, y, z, .010, f'name="top{i}" contype="8" conaffinity="4"') for i, (x, y, z) in enumerate(
        ((.073, .036, .091), (.073, -.036, .091), (.055, .036, .091), (.055, -.036, .091),
         (0, .037, .056), (0, -.037, .056), (-.068, .037, .056), (-.068, -.037, .056))))
    trunk_col = ('<geom class="collide" type="box" pos="0 0 0" size="0.075 0.060 0.024"/>'
                 '<geom class="collide" type="box" pos="0.004 0 0.042" size="0.068 0.042 0.023"/>'
                 '<geom class="collide" type="box" pos="0.064 0 0.084" size="0.019 0.046 0.017"/>') if full_collision else corners
    legs = "".join(_leg_xml(leg, visual, full_collision) for leg in LEGS)
    act = "".join(f'<position name="{j}" joint="{j}" kp="{SERVO_KP}" forcerange="{-STALL_TORQUE} {STALL_TORQUE}" '
                  f'ctrlrange="{lo} {hi}"/>'
                  for j in JOINTS for lo, hi in [HIP_RANGE if j.endswith("hip") else KNEE_RANGE])
    return f"""<mujoco model="novaq">
  <size nuser_geom="1"/>
  <compiler angle="radian" meshdir="{MESHES}" autolimits="true"/>
  <option timestep="{TIMESTEP}" integrator="Euler" cone="pyramidal" {solver} sleep_tolerance="0.005"><flag sleep="{"enable" if g.loose else "disable"}"/></option>
  <statistic extent="1.5" center="0 0 0.1"/>
  <visual>
    <global offwidth="1920" offheight="1080" fovy="38"/>
    <rgba haze="{g.look["haze"]}"/>
    <headlight ambient="{g.look["ambient"]}" diffuse=".28 .28 .28" specular="0 0 0"/>
    <quality shadowsize="8192" offsamples="8"/>
    <map znear="0.003" zfar="40" shadowscale="0.6"/>
  </visual>
  <default>
    <default class="servo"><joint type="hinge" damping="{SERVO_DAMPING:.4f}" armature="{SERVO_ARMATURE}" frictionloss="{SERVO_FRICTION}"/></default>
    <default class="visual"><geom contype="0" conaffinity="0" group="2" mass="0"/></default>
    <default class="collide"><geom contype="2" conaffinity="1" group="3" mass="0" friction="0.4 0.005 0.0001" rgba="1 .4 .2 .5"/></default>
    <default class="foot"><geom type="sphere" size="{FOOT_RADIUS}" contype="2" conaffinity="1" condim="3" group="3" mass="0"
       friction="0.8 0.005 0.0001" priority="1" solref="0.01 1" rgba=".9 .3 .2 1"/></default>
    <default class="ground"><geom contype="1" conaffinity="2" friction="0.8 0.005 0.0001"/></default>
    <default class="scenery"><geom contype="0" conaffinity="0" group="1" mass="0"/></default>
    <default class="junk"><geom contype="3" conaffinity="3" condim="4" friction="0.6 0.005 0.0001"/></default>
  </default>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="{g.look["sky"][0]}" rgb2="{g.look["sky"][1]}" width="256" height="1536"/>
    <texture name="grid" type="2d" builtin="checker" rgb1=".60 .37 .27" rgb2=".56 .34 .25" mark="edge" markrgb=".44 .26 .19" width="512" height="512"/>
    <material name="floor" texture="grid" texrepeat="5 5" texuniform="true" reflectance="0.04"/>
    <material name="white" rgba=".93 .93 .91 1" specular=".25" shininess=".3"/>
    <material name="black" rgba=".075 .075 .085 1" specular=".25" shininess=".3"/>
    <material name="gloss" rgba=".04 .04 .05 1" specular=".7" shininess=".8"/>
    <material name="servo" rgba=".14 .14 .155 1" specular=".3" shininess=".4"/>
    {meshes}{g.assets}
  </asset>
  <worldbody>
    <light name="sun" pos="1 -1.5 4" dir="{g.look["sun_dir"]}" directional="true" diffuse="{g.look["sun"]}" specular=".25 .25 .25" castshadow="true"/>
    {g.geoms}{g.scenery if visual else ""}
    <body name="trunk" pos="0 0 {STAND_HEIGHT}">
      <freejoint name="root"/>
      <inertial pos="0.006 0 0.012" mass="{TRUNK_MASS}" diaginertia="{_box_inertia(TRUNK_MASS, .140, .115, .060)}"/>
      {trunk_vis}{trunk_col}
      <site name="imu" pos="0 0 0.01"/><camera name="webcam" pos="{CAMERA_POS[0]} 0 {CAMERA_POS[2]}" xyaxes="0 -1 0 0 0 1" fovy="{np.degrees(2 * np.arctan(np.tan(CAMERA_FOV / 2) * .75)):.2f}"/>{legs}
    </body>
    {g.loose}
  </worldbody>
  <actuator>{act}</actuator>
  <sensor><gyro name="gyro" site="imu"/></sensor>
</mujoco>"""
