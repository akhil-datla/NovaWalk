"""Checks on the parts that would quietly ruin a real robot if they were wrong.   Run: python -m pytest"""
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from novawalk import policy, robot, stock_gait, terrain, vision          # noqa: E402
from novawalk.sim import CONTROLLERS, POLICY_FILE, Robot, Sim, course_run, walk   # noqa: E402

needs_eyes = pytest.mark.skipif(not vision.EYES_FILE.exists(), reason="no trained eyes yet")
needs_policy = pytest.mark.skipif(not POLICY_FILE.exists(), reason="no trained policy yet")


def test_calibration_round_trip():
    for j in robot.JOINTS:
        lo, hi = robot.HIP_RANGE if j.endswith("hip") else robot.KNEE_RANGE
        for angle in np.linspace(lo, hi, 25):
            tick = robot.angle_to_ticks(j, angle)
            assert 50 <= tick <= 600                                   # the firmware's safe range
            assert abs(robot.ticks_to_angle(j, tick) - angle) < np.radians(0.5)


def test_novaq_stand_pose_is_symmetric():
    pose = np.degrees(stock_gait.stand_pose())
    assert np.allclose(pose[0::2], 45, atol=1) and np.allclose(pose[1::2], 0, atol=1)


def test_servo_obeys_its_datasheet():
    """No load: about 6.2 rad/s. Stalled: never more than 1.08 N m."""
    sim = Sim()
    m, d = sim.model, sim.data
    m.opt.gravity[:] = 0
    d.qpos[2], d.qpos[7] = 1.0, 0.0
    d.ctrl[0] = robot.HIP_RANGE[1]
    top = 0
    for _ in range(100):
        mujoco.mj_step(m, d)
        top = max(top, abs(d.qvel[6]))
        assert np.all(np.abs(d.actuator_force) <= robot.STALL_TORQUE + 1e-9)
    assert 0.75 * robot.NO_LOAD_SPEED < top <= 1.02 * robot.NO_LOAD_SPEED


def test_robot_stands_still_and_weighs_what_we_say():
    sim = Sim()
    assert sim.model.body_mass.sum() == pytest.approx(robot.TOTAL_MASS)
    for _ in range(150):
        sim.step(stock_gait.stand_pose())
    assert abs(sim.data.qpos[2] - robot.STAND_HEIGHT) < 0.004 and np.linalg.norm(sim.data.qpos[:2]) < 0.01


def test_stock_gait_walks_forward():
    sim = Sim()
    track = walk(sim, CONTROLLERS["stock"](), 10)
    assert track[-1, 1] > 0.15 and not sim.fallen


def test_policy_input_has_only_what_the_robot_can_sense():
    """Command, clock, gravity, gyro, last action and the distance picture. Never joint angles: the servos do not report them."""
    assert policy.BODY_SIZE == 2 + 2 + 3 + 3 + 8
    assert policy.OBS_SIZE == policy.BODY_SIZE + vision.COLS * vision.ROWS


def test_course_is_repeatable_and_every_zone_is_there():
    assert terrain.course_xml(3) == terrain.course_xml(3) != terrain.course_xml(4)
    for world, zones in terrain.WORLDS.items():
        _, finish, where = terrain.course_xml(5, world=world)
        assert {n for n, _, _ in where} == set(zones) and where[-1][2] < finish < where[-1][2] + 1
    g = terrain.training_ground()
    assert g["floor"].min() == 0 and g["ceiling"].min() > 0.05 and g["finish"].max() < terrain.TRACK_LENGTH


@pytest.mark.parametrize("world", terrain.WORLDS)
def test_solid_course_and_height_map_have_the_same_shape(world):
    """The policy trains on height maps and is tested on solid shapes. If one of them were mirrored, nothing would warn you."""
    ground, finish, _ = terrain.course_xml(3, world=world, loose=False)
    m = mujoco.MjModel.from_xml_string(robot.build_xml(ground, visual=False))
    d = mujoco.MjData(m)
    d.qpos[2] = 9                                                 # the robot is out of the way
    mujoco.mj_forward(m, d)
    pieces, _, _, _, soil = terrain.make_course(3, world=world)
    floor, ceiling = soil.h.copy(), np.full(soil.h.shape, terrain.OPEN_SKY)
    terrain.draw(pieces, floor, ceiling, floor.copy(), soil.x, terrain.Y)
    rng, wrong = np.random.default_rng(0), []
    for _ in range(3000):
        i, j = rng.integers(2, len(terrain.Y) - 2), np.searchsorted(soil.x, rng.uniform(0, finish))
        z = ceiling[i, j] - .012 if ceiling[i, j] < terrain.OPEN_SKY else 1.0
        hit = mujoco.mj_ray(m, d, np.array([soil.x[j], terrain.Y[i], z]), np.array([0, 0, -1.0]), np.array([1, 0, 0, 0, 0, 0], np.uint8), 1, -1, np.zeros(1, np.int32))
        wrong.append(abs(z - hit - floor[i, j]))
    assert np.median(wrong) < .001 and np.mean(np.array(wrong) > .02) < .05


@pytest.mark.parametrize("world", terrain.WORLDS)
def test_scenery_is_only_decoration(world):
    """With or without the landscape, the robot must feel exactly the same."""
    plain, pretty = (Sim(terrain.course_xml(4, world=world, scenery=on)[0], Robot(), visual=on, seed=1) for on in (False, True))
    for sim in (plain, pretty):
        for _ in range(100):
            sim.sense()
            sim.step(np.radians([45, 5] * 4))
    assert np.allclose(plain.data.qpos, pretty.data.qpos)


def test_rubble_is_loose_and_lies_on_the_ground():
    sim = Sim(terrain.course_xml(6, sections=["meteor field"])[0], Robot())
    junk = sim.data.qpos[15:].reshape(-1, 7)
    assert len(junk) > 25 and 0 < junk[:, 2].min() and junk[:, 2].max() < 0.10
    before = junk[:, :2].copy()
    c = CONTROLLERS["trot"]()
    for _ in range(400):
        gravity, gyro, view = sim.sense()
        sim.step(c(gravity, gyro, np.array([0.3, 0]), view))
    assert np.abs(sim.data.qpos[15:].reshape(-1, 7)[:, :2] - before).max() > 0.01


def test_webcam_sees_things_on_the_right_side():
    """A stack of boxes on the left must be near on the left of the picture, and something overhead must be near at the top."""
    P = terrain.Piece
    look = lambda *pieces: Sim(terrain.course_xml(0, pieces=list(pieces))[0], Robot(sensor_noise=0)).true_view()
    empty = look()
    wall = look(P("box", (0.6, 0.3, 0.17), (0.03, 0.2, 0.17))) - empty
    assert wall[:, :8].max() > .15 and abs(wall[:, 9:]).max() < .02
    beam = look(P("door", (0.5, 0, 0.32), (0.02, 0.5, 0.12), overhead=True)) - empty
    assert beam[:5].max() > .2 and abs(beam[7:]).max() < .02


@needs_eyes
@pytest.mark.parametrize("world", terrain.WORLDS)
def test_eyes_judge_distances(world):
    """On a course that the eyes never saw, their answer must be close to the exact one."""
    sim = Sim(terrain.course_xml(7, world=world, scenery=True)[0], Robot(sensor_noise=0), eyes=True)
    finish, guess, truth = terrain.make_course(7, 1.0, world=world)[1], [], []
    for x in np.linspace(0, .9 * finish, 14):
        sim.reset(x)
        soil = terrain.make_course(7, 1.0, world=world)[4]
        sim.data.qpos[2] += soil.at(x, 0, .1) if soil else 0
        mujoco.mj_forward(sim.model, sim.data)
        guess.append(sim.eyes(sim.photo()))
        truth.append(sim.true_view())
    sim.close()
    guess, truth = np.array(guess), np.array(truth)
    assert np.corrcoef(guess.ravel(), truth.ravel())[0, 1] > .9 and abs(guess - truth).mean() < .06


def test_mirroring_twice_changes_nothing():
    x = np.random.default_rng(0).normal(size=policy.OBS_SIZE)
    flip = lambda o: o[policy.MIRROR_FROM] * policy.MIRROR_SIGN
    assert np.allclose(flip(flip(x)), x) and not np.allclose(flip(x), x)


@needs_policy
def test_policy_is_the_same_on_the_left_and_right():
    p, rng = policy.Policy(POLICY_FILE), np.random.default_rng(0)
    m = n = np.zeros((2, policy.MEMORY))
    for _ in range(20):                                         # long enough for the memory to matter
        x = rng.normal(size=policy.OBS_SIZE)
        a, m = policy.network(p.p, x, p.mean, p.std, m)
        b, n = policy.network(p.p, x[policy.MIRROR_FROM] * policy.MIRROR_SIGN, p.mean, p.std, n)
        assert np.allclose(a, b[policy.SWAP_LEGS])


@needs_policy
def test_policy_commands_are_safe():
    p, rng = policy.Policy(POLICY_FILE), np.random.default_rng(0)
    for _ in range(300):                                        # even with nonsense sensor readings
        q = p(rng.normal(0, 3, 3), rng.normal(0, 20, 3), rng.uniform(-1, 1, 2), rng.uniform(size=vision.VIEW_SIZE))
        assert np.all(np.isfinite(q)) and np.all(q >= policy.JOINT_LOW) and np.all(q <= policy.JOINT_HIGH)


@needs_policy
def test_policy_beats_the_stock_gait():
    for seed in (900, 901, 902):
        ours = course_run(CONTROLLERS["policy"](), seed)
        stock = course_run(CONTROLLERS["stock"](), seed)
        assert ours["distance"] / ours["time"] > 2 * stock["distance"] / stock["time"]


@needs_policy
def test_no_sensor_was_scaled_away():
    """A physics glitch in training can make the scale of an input so large that the policy no longer notices that sensor."""
    std = np.load(POLICY_FILE)["obs_std"]
    assert std.max() < 3, f"input {std.argmax()} has a scale of {std.max():.1f}"


def test_steering_gets_out_of_a_dead_end():
    """Straight ahead it only corrects the heading. After a while of facing sideways it steps back and turns to the other side."""
    steer, step = policy.Steer(), robot.CONTROL_DT
    assert steer(0.1, .4).tolist() == [.4, -.2]
    commands = [steer(np.radians(85), .4) for _ in range(int(4 / step))]
    assert commands[0][0] == .4 and commands[-1][0] < 0 and commands[-1][1] < 0
    assert steer(np.radians(-45), .4)[0] == .4                    # far enough to the other side: walk again
