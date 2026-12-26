"""The 30 second trailer, shot by shot. 128 beats per minute, so one bar is 45 frames at 24 per second.

    python shots.py --shot build --frames 0:90 --out /content/frames      (runs on Google Colab)
"""
import argparse
import json
import math
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy                                               # noqa: E402
import numpy as np                                       # noqa: E402
from mathutils import Matrix, Quaternion, Vector         # noqa: E402

import mars                                              # noqa: E402
from mars import aim, box, lamp                          # noqa: E402
from places import Place                                 # noqa: E402

RUNS, MESH = os.environ.get("RUNS", "/content/film/runs"), os.environ.get("MESH", "/content/NovaWalk/assets/meshes")
BAR = 45


def ease(a):
    a = min(1.0, max(0.0, a))
    return a * a * (3 - 2 * a)


def out_expo(a):
    a = min(1.0, max(0.0, a))
    return 1 - 2 ** (-10 * a) if a < 1 else 1.0


def speed_ramp(frames, slow, fast, center, width):
    """Seconds of robot time for every frame: fast, slow motion around `center`, fast again."""
    f = np.arange(frames + 2)
    rate = fast - (fast - slow) * np.exp(-((f / frames - center) / width) ** 2)
    return np.concatenate([[0], np.cumsum(rate)[:-1]]) / 24


# ---- 1. The build: NovaQ's own CAD parts fly together -------------------------------------------
def build(n):
    look = mars.Look()
    look.fog_length = 1e4
    w = bpy.data.worlds.new("w")
    bpy.context.scene.world = w
    w.use_nodes = True
    w.node_tree.nodes["Background"].inputs[0].default_value = (.010, .011, .015, 1)
    floor = look("floor", (.012, .012, .015), .22, .0, coat=.3)
    box("floor", (0, 0, -.02), (8, 8, .02), floor, bevel=0)
    grid = look("grid", (.0, .1, .3), .4, glow=(.05, .30, 1.0), power=1.4)
    for k in range(-14, 15):
        box("g", (k * .25, 0, .0003), (.0008, 3.5, .0003), grid, bevel=0)
        box("g", (0, k * .25, .0003), (3.5, .0008, .0003), grid, bevel=0)
    lamp("AREA", (-1.2, -1.3, 1.5), (1.0, .82, .65), 48, .9, (0, 0, .1))
    lamp("AREA", (.9, 1.5, .9), (.25, .50, 1.0), 60, .7, (0, 0, .1))
    lamp("AREA", (1.5, -.9, .4), (1.0, .35, .12), 22, .5, (0, 0, .1))
    r = mars.Robot(look, MESH, f"{RUNS}/stand.npz", lights=False)
    p, q = r.at(1.0)
    p = p - np.array([p[0][0], p[0][1], 0])
    for e, a, b in zip(r.empties, p, q):
        e.location, e.rotation_quaternion = a, b
    # How far, and in which direction, every part starts from its place. Order = when it flies in.
    far = dict(base=(0, 0, 0, 0), hip_servos=(0, 0, .085, 1), case=(0, 0, .16, 5), trim=(0, 0, .225, 6), cover=(0, 0, -.055, 1), camera_mount=(.03, 0, .255, 7), camera=(.08, 0, .29, 8))
    parts = []
    for o in bpy.data.objects:
        if o.parent in r.empties:
            name = o.name.split(".")[0]
            if name in far:
                d, k = Vector(far[name][:3]), far[name][3]
            else:
                part, leg = name.rsplit("_", 1)
                s = Vector((1 if leg[0] == "F" else -1, 1 if leg[1] == "L" else -1, 0))
                reach = dict(shoulder=(.07, .02, 1.5), shin_servo=(.13, .05, 2.5), shin=(.19, .015, 3.5), foot=(.225, -.03, 4.5))[part]
                d = o.parent.matrix_basis.to_quaternion().inverted() @ (Vector((s.x * .75, s.y, 0)) * reach[0]) + Vector((0, 0, reach[1]))
                k = reach[2]
            parts.append((o, d, k))
    hold, fly = .22 * n, .62 * n                          # float for a moment, then snap together
    for o, d, k in parts:
        for f in range(-1, n + 2):
            a = out_expo((f - hold - k * .085 * fly) / (.40 * fly))
            drift = 1 + .05 * f / n
            o.location = d * drift * (1 - a)
            o.rotation_euler = (0, 0, .5 * (1 - a) * (1 if k % 2 else -1) * (k > 4))
            o.keyframe_insert("location", frame=f)
            o.keyframe_insert("rotation_euler", frame=f)
    cam = mars.camera(48, .9, 4.0)
    for f in range(-1, n + 2):
        a = f / n
        z = ease((a - .12) / .7)
        turn = math.radians(-62 + 74 * a)
        d = 1.50 - .72 * z
        aim(cam, f, (d * math.cos(turn), d * math.sin(turn), .40 - .21 * z), (0, 0, .185 - .08 * z))


# ---- 2. The course, zone by zone. Every step is a real simulated run --------------------------------
def zone(run, name):
    info = json.loads(str(np.load(f"{RUNS}/{run}.npz")["info"]))
    return next((a, b) for z, a, b in info["where"] if z == name)


def film(n, run, start, slow, fast, center, eye, target, lens, fstop, width=.35, dust=False, t0=None, **kw):
    """Follow the robot. `start` is a place on the course or `t0` a moment. `eye` and `target` are functions of (progress 0..1, robot position)."""
    place = Place(MESH, f"{RUNS}/{run}.npz", **kw)
    times = (place.robot.when(start) if t0 is None else t0) + speed_ramp(n, slow, fast, center, width)
    path = np.array([place.robot.at(t)[0][0] for t in times])
    k = np.exp(-np.linspace(-2, 2, 21) ** 2)
    calm = np.stack([np.convolve(np.pad(path[:, i], 10, mode="edge"), k / k.sum(), "valid") for i in range(3)], 1)      # the camera does not copy every step
    cam = mars.camera(lens, .8, fstop)
    for f in range(-1, n + 2):
        place.key(f, times[max(0, min(n, f))] + (0 if 0 <= f <= n else (f if f < 0 else f - n) * slow / 24))
        p = Vector(calm[max(0, min(n, f))])
        aim(cam, f, eye(f / n, p), target(f / n, p))
    if dust:
        mars.floating_dust(place.look, calm[n // 2] + np.array([0, 0, .3]), (1.2, .9, .4), 170, frames=n)
    return place


def colony(n):
    """The whole course in front of the dark colony."""
    place = Place(MESH, f"{RUNS}/mars.npz")
    place.key(0, .5)
    mars.floating_dust(place.look, (-3.0, 0, .9), (2.0, 1.8, .9), 200, frames=n)
    cam = mars.camera(26)
    for f in range(-1, n + 2):
        a = ease(f / n) * .6 + .4 * f / n
        aim(cam, f, (-3.0 + 1.6 * a, -2.3 + 1.1 * a, 1.05 + .50 * a), (4.0 + a, .3, .35), focus=False)


low = lambda side: (lambda s, p: (p.x + .70 - .22 * s, side * (.33 - .08 * s), p.z + .01 + .03 * s), lambda s, p: (p.x + .02, p.y * .6, p.z))
above = (lambda s, p: (p.x - .72 + .1 * s, p.y * .3, p.z + .85 - .1 * s), lambda s, p: (p.x + .32, p.y * .6, .03))


def meteor(n):
    film(n, "mars", zone("mars", "meteor field")[0] + .02, .35, 1.6, .55, *low(-1), 30, 2.0, dust=True)


def ridge(n):
    a, b = zone("mars", "impact crater")
    film(n, "mars", a + .05, .6, 2.2, .5, lambda s, p: (p.x + .85 - .35 * s, -.62 + .15 * s, .42 + .08 * s), lambda s, p: (p.x + .05, 0, p.z), 28, 3.0, dust=True)


def tunnel(n):
    a, b = zone("mars", "lava tube")
    film(n, "mars", a - .42, .7, 1.8, .45, lambda s, p: (b + .50 + .25 * s, p.y * .5 + .02, .12 + .05 * s), lambda s, p: (p.x, p.y, .10), 30, 2.4, width=.3, dust=True)


def limbo(n):
    film(n, "mars", zone("mars", "fallen slabs")[0] - .40, .30, 1.7, .52, *low(-1), 30, 3.2, width=.28, dust=True)


def weave(n):
    film(n, "mars", zone("mars", "boulder maze")[0] - .30, 1.1, 2.6, .5, *above, 26, 5.0, width=.4)


def eyes(n):
    """What the robot sees: riding on its back."""
    film(n, "jungle", zone("jungle", "log maze")[0] - .5, 1.2, 1.8, .5, lambda s, p: (p.x - .32, p.y, p.z + .20), lambda s, p: (p.x + .8, p.y * .5, p.z + .02), 20, 8.0, width=.4)


def cargo(n):
    film(n, "warehouse", zone("warehouse", "spilled cargo")[0] + .05, .8, 1.7, .5, *low(-1), 25, 2.8)


def dock(n):
    film(n, "warehouse", zone("warehouse", "loading dock")[0] - .15, .8, 1.9, .5, lambda s, p: (p.x + .85 - .30 * s, -.44 + .10 * s, .30 + .05 * s), lambda s, p: (p.x + .05, 0, p.z), 26, 3.0)


def door(n):
    film(n, "warehouse", zone("warehouse", "jammed doors")[0] - .35, .5, 1.7, .5, *low(1), 28, 3.2, width=.3)


def bank(n):
    film(n, "jungle", zone("jungle", "river bank")[0] + .05, .7, 2.0, .5, lambda s, p: (p.x + .80 - .30 * s, .60 - .12 * s, .42 + .06 * s), lambda s, p: (p.x + .05, 0, p.z), 28, 3.0)


def log(n):
    a, b = zone("jungle", "hollow log")
    film(n, "jungle", a - .40, .8, 1.9, .5, lambda s, p: (b + .48 + .20 * s, p.y * .5 + .03, .12 + .05 * s), lambda s, p: (p.x, p.y, .10), 28, 2.6, headlight=3)


def fallen(n):
    film(n, "jungle", zone("jungle", "fallen trees")[0] - .35, .5, 1.7, .5, *low(1), 28, 3.2, width=.3)


# ---- 3. Stunts ------------------------------------------------------------------------------------------
def shove(n):
    film(n, "shove", None, .28, 1.3, .52, lambda s, p: (p.x + .60 - .22 * s, -.36, p.z + .08), lambda s, p: (p.x + .02, p.y * .7, p.z), 28, 2.2, width=.24, dust=True, t0=2.35)


def broken(n):
    film(n, "broken", .35, .9, 1.7, .5, lambda s, p: (p.x - .52 + .30 * s, .36 - .05 * s, p.z + .08), lambda s, p: (p.x - .02, p.y, p.z), 28, 3.2, width=.4, dust=True, broken="BL")


def crowd(n):
    """A sea of robots: the training ground. Different real runs, started at different moments."""
    look = mars.Look()
    look.fog_length = 11
    lane = 40
    mars.landscape(look, lane)
    mars.sky(1.0, sun_power=4.2)
    rnd = random.Random(2)
    films = [np.load(f"{RUNS}/crowd{i}.npz") for i in range(4)]
    mars.Robot(look, MESH, f"{RUNS}/crowd0.npz", lights=False, y0=-500)
    parts = [(o.data, list(films[0]["quat"][0]) and o.parent.name.split(".")[0]) for o in bpy.data.objects if o.parent and o.type == "MESH"]
    names = __import__("json").loads(str(films[0]["info"]))["bodies"]
    # One lightweight mesh per body, shared by all robots.
    joined = {}
    for b in names:
        obs = [bpy.data.objects.new("j", me.copy()) for me, q in parts if q == b]
        for o in obs:
            bpy.context.scene.collection.objects.link(o)
        with bpy.context.temp_override(active_object=obs[0], selected_editable_objects=obs, selected_objects=obs):
            if len(obs) > 1:
                bpy.ops.object.join()
        joined[b] = obs[0].data
        bpy.data.objects.remove(obs[0])
    for row in range(17):
        for col in range(25):
            z, t0 = films[rnd.randrange(4)], rnd.uniform(1, 5)
            T, P, Q = z["t"], z["pos"], z["quat"]
            i0 = np.searchsorted(T, t0)
            x, y = (row * .62 + rnd.uniform(-.1, .1)), (col - 12) * .52 + rnd.uniform(-.08, .08)
            shift = np.array([x - P[i0][0][0], y - P[i0][0][1], 0])
            for k, b in enumerate(names):
                o = mars.new_object("c", joined[b])
                o.rotation_mode = "QUATERNION"
                last = None
                for f in range(0, n + 3, 2):
                    j = min(len(T) - 1, np.searchsorted(T, t0 + f / 24 * 1.25))
                    q = Quaternion(Q[j][k])
                    if last is not None and q.dot(last) < 0:
                        q = -q
                    last = q
                    o.location, o.rotation_quaternion = P[j][k] + shift, q
                    o.keyframe_insert("location", frame=f)
                    o.keyframe_insert("rotation_quaternion", frame=f)
    cam = mars.camera(24, 2.2, 4.0)
    for f in range(-1, n + 2):
        a = ease(f / n)
        aim(cam, f, (12.0 + .4 * a, -2.2 + 1.6 * a, .30 + 1.5 * a), (6.0, 0, .05))


# ---- 4. The race and the finish -----------------------------------------------------------------------------
def race(n, who):
    """The policy against the tuned classical gait, on the same course, started at the same moment. Each one fills half of the picture."""
    other = dict() if who == "policy" else dict(accent=(1.0, .25, .05), paint=(.30, .30, .32))
    place = Place(MESH, f"{RUNS}/race_{who}.npz", **other)
    times = 0.5 + np.arange(-1, n + 2) / 24 * 3.0
    x = np.convolve(np.pad([place.key(f, t)[0] for f, t in zip(range(-1, n + 2), times)], 12, mode="edge"), np.ones(25) / 25, "valid")
    cam = mars.camera(30)
    for f, x in zip(range(-1, n + 2), x):
        aim(cam, f, (x - .55, -1.30, .92), (x + .10, 0, .02), focus=False)


def lit(n):
    """The lamp is on, and the lights of the colony come back."""
    place = Place(MESH, f"{RUNS}/mars.npz", night=True)
    x = place.info["finish"]
    for f in range(-1, n + 2):
        place.key(f, float(place.robot.t[-1]) - .05)
    cam = mars.camera(22)
    mars.floating_dust(place.look, (x - 1.5, 0, .9), (2.0, 1.5, .9), 220, frames=n)
    for f in range(-1, n + 2):
        a = ease(f / n)
        aim(cam, f, (x - 1.0 - 1.9 * a, -.75 - .8 * a, .30 + .75 * a), (x + .75, .15, .45 + .35 * a), focus=False)


SHOTS = dict(build=(build, 90), crowd=(crowd, 45), lit=(lit, 90), race_policy=(lambda n: race(n, "policy"), 90), race_trot=(lambda n: race(n, "trot"), 90),
             **{f.__name__: (f, 45) for f in (colony, meteor, ridge, tunnel, limbo, weave, eyes, cargo, dock, door, bank, log, fallen, shove, broken)})

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--shot", required=True)
    p.add_argument("--frames", default="", help="first:last:step, for example 0:90 or 0:90:30")
    p.add_argument("--out", default="/content/frames")
    p.add_argument("--samples", type=int, default=48)
    p.add_argument("--scale", type=float, default=1.0)
    a = p.parse_args()
    make, n = SHOTS[a.shot]
    t = time.time()
    mars.fresh()
    mars.setup(a.samples, (int(1920 * a.scale), int((540 if a.shot.startswith("race") else 1080) * a.scale)))
    make(n)
    print(a.shot, "built in", round(time.time() - t, 1), "s", flush=True)
    s = bpy.context.scene
    s.frame_start, s.frame_end = 0, n
    os.makedirs(f"{a.out}/{a.shot}", exist_ok=True)
    first, last, step = [int(v) for v in (a.frames.split(":") + ["1"])[:3]] if a.frames else (0, n, 1)
    for f in range(first, last, step):
        path = f"{a.out}/{a.shot}/{f:04d}.jpg"
        if os.path.exists(path):
            continue
        t = time.time()
        s.frame_set(f)
        s.render.filepath = path
        bpy.ops.render.render(write_still=True)
        print(a.shot, f, round(time.time() - t, 1), "s", flush=True)
