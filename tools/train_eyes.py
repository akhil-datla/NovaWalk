"""Teach the eyes to judge distances from a webcam picture.

    python tools/train_eyes.py photos          render practice pictures of all three worlds (any computer)
    python tools/train_eyes.py train           train the network on them (needs JAX, a GPU helps)

The simulator knows the exact distance to everything, so every picture comes with the right answer for free.
"""
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from novawalk import terrain, vision             # noqa: E402

FOLDER = Path(os.environ.get("NOVA_PHOTOS", ROOT / "training_photos"))
COURSES, PHOTOS = 1080, 80                       # 360 courses in each world
POSED, CLOSE = 50, 16                            # 50 random places, 16 of them right in front of an obstacle. The other 30 come from a walk
FIRST_SEED = 300_000                             # these courses are used for nothing else


def one_course(k):
    """Take pictures on one course: first in random places, then during a real walk with the trained policy."""
    import mujoco

    from novawalk.sim import CONTROLLERS, Robot, Sim, walk
    rng, world = np.random.default_rng(k), list(terrain.WORLDS)[k % 3]
    seed, level = FIRST_SEED + k, rng.uniform(.3, 1)
    ground, finish, _ = terrain.course_xml(seed, level, world=world, scenery=True)
    sim = Sim(ground, Robot(sensor_noise=0, camera_tilt=np.radians(rng.uniform(-4, 4))), seed=k, eyes="untrained")
    m, d, (pieces, _, _, _, soil) = sim.model, sim.data, terrain.make_course(seed, level, world=world)
    m.light_dir[0] += rng.normal(0, .25, 3)                                          # another time of the day, another shade of everything
    m.light_diffuse[0] *= rng.uniform(.6, 1.3)
    m.vis.headlight.ambient[:] = m.vis.headlight.ambient * rng.uniform(.7, 1.4)
    m.mat_rgba[:, :3] = m.mat_rgba[:, :3] * rng.uniform(.75, 1.15, (m.nmat, 3))
    if rng.random() < .5:                                                            # not always, or the eyes learn to tell things apart by their shade
        m.geom_rgba[:, :3] = m.geom_rgba[:, :3] * rng.uniform(.8, 1.1, (m.ngeom, 1))
    xs, ys, floor, climbs = soil.x, terrain.Y, soil.h.copy(), soil.h.copy()
    terrain.draw([p for p in pieces if p.kind in terrain.CLIMB], floor, np.full_like(floor, terrain.OPEN_SKY), climbs, xs, ys)
    things = [p for p in pieces if p.kind not in terrain.CLIMB and p.half[2] > .03]
    photos, views = [], []
    while len(photos) < POSED:
        x, y, up = rng.uniform(-.2, finish), rng.uniform(-.34, .34), rng.uniform(.045, .12)
        yaw = rng.normal(0, .5) if rng.random() < .8 else rng.uniform(-1.8, 1.8)     # sometimes the robot looks at a wall
        if len(photos) < CLOSE:
            p = things[rng.integers(len(things))]
            x, y, yaw = p.pos[0] - p.half[0] - rng.uniform(.07, .45), np.clip(p.pos[1] + rng.normal(0, .12), -.38, .38), rng.normal(0, .35)
        near = (abs(xs - x) < .10)[None] & (abs(ys - y) < .10)[:, None]              # the robot is tilted like the ground under its feet
        py, px = np.nonzero(near)
        slope_x, slope_y, height = np.linalg.lstsq(np.stack([xs[px] - x, ys[py] - y, np.ones(len(px))], 1), climbs[near], rcond=None)[0]
        ahead, left = slope_x * np.cos(yaw) + slope_y * np.sin(yaw), slope_y * np.cos(yaw) - slope_x * np.sin(yaw)
        roll, pitch = np.arctan(left) + rng.normal(0, .08), -np.arctan(ahead) + rng.normal(0, .10)
        d.qpos[:3] = x, y, max(height, 0) + up
        q = np.empty(4)
        mujoco.mju_euler2Quat(q, np.array([yaw, pitch, roll]), "ZYX")
        d.qpos[3:7] = q
        d.qpos[7:15] = np.radians([45, 12] * 4) + rng.uniform(-.5, .6, 8)
        mujoco.mj_forward(m, d)
        view = sim.true_view()
        if (view > .985).mean() > .02:                                               # the lens is inside something
            continue
        photos.append(sim.photo().copy())
        views.append(view)

    sim.reset()
    sim.take_photo, taken, best = sim.true_view, [], [-1.0, 0.0]                     # these robots know the exact distances

    def snap(s, step):
        if step % 20 == 0:
            taken.append((s.photo().copy(), s.true_view()))

    def stop(s):
        if d.qpos[0] > best[0] + .03:
            best[:] = d.qpos[0], s.time
        return d.qpos[0] > finish or s.time - best[1] > 5
    walk(sim, CONTROLLERS["policy"](), 60, .4, on_step=snap, stop=stop)
    for i in np.linspace(0, len(taken) - 1, PHOTOS - POSED).round().astype(int):
        photos.append(taken[i][0])
        views.append(taken[i][1])
    sim.close()
    return np.array(photos, np.uint8), np.array(views, np.float16)


def take_photos():
    FOLDER.mkdir(exist_ok=True)
    start = time.time()
    with get_context("spawn").Pool(min(6, max(1, (os.cpu_count() or 2) - 2))) as pool:
        photos, views = zip(*pool.imap(one_course, range(COURSES)))
    np.savez(FOLDER / "photos.npz", photos=np.concatenate(photos), views=np.concatenate(views))
    print(f"{COURSES * PHOTOS} pictures after {(time.time() - start) / 60:.1f} minutes")


def train(epochs=40, batch=256, lr=2e-3):
    import jax
    import jax.numpy as jp
    import optax
    data = np.load(FOLDER / "photos.npz")
    photos, views = data["photos"], data["views"].astype(np.float32)
    n = len(photos) - 24 * PHOTOS                                                    # the last 24 courses are for checking
    keys = iter(jax.random.split(jax.random.PRNGKey(0), 20))
    p, last = {}, 3
    for name, out, size, _ in vision.LAYERS:
        p[name + "_w"], p[name + "_b"] = jax.nn.initializers.he_normal()(next(keys), (size, size, last, out)) * (.3 if last == out else 1), jp.zeros(out)
        last = out
    p["all_w"], p["all_b"] = jax.nn.initializers.he_normal()(next(keys), (last, last)) * .3, jp.zeros(last)
    p["mix_w"], p["mix_b"] = jax.nn.initializers.he_normal()(next(keys), (last, 64)), jp.zeros(64)
    p["out_w"], p["place"] = jax.nn.initializers.he_normal()(next(keys), (64, 1)) * .3, jp.zeros((vision.ROWS, vision.COLS)) - 1

    def network(p, x):                                                               # the same as vision.Eyes, for many pictures at once
        for name, _, size, step in vision.LAYERS:
            pad = [(size // 2, size // 2)] * 2
            y = jax.nn.relu(jax.lax.conv_general_dilated(x, p[name + "_w"], (step, step), pad, dimension_numbers=("NHWC", "HWIO", "NHWC")) + p[name + "_b"])
            x = x + y if x.shape == y.shape else y
        x = x + jax.nn.relu(x.mean((1, 2), keepdims=True) @ p["all_w"] + p["all_b"])
        x = jax.nn.relu(x @ p["mix_w"] + p["mix_b"])
        return jax.nn.sigmoid((x @ p["out_w"])[..., 0] + p["place"])

    def change(rng, x, y):
        """No two cameras show the same colors. Also flip half of the pictures."""
        a, b, c, d, e = jax.random.split(rng, 5)
        k = len(x)
        x = x * (1 + .2 * jax.random.normal(a, (k, 1, 1, 1)) + .08 * jax.random.normal(b, (k, 1, 1, 3))) + .06 * jax.random.normal(c, (k, 1, 1, 1))
        x = jp.clip(x + .03 * jax.random.normal(d, x.shape), 0, 1)
        flip = jax.random.uniform(e, (k, 1, 1)) < .5
        return jp.where(flip[..., None], x[:, :, ::-1], x), jp.where(flip, y[:, :, ::-1], y)

    total = epochs * (n // batch)
    opt = optax.adamw(optax.cosine_onecycle_schedule(total, lr, .1), weight_decay=1e-4)
    state = opt.init(p)

    @jax.jit
    def update(p, state, rng, x, y):
        x, y = change(rng, x.astype(jp.float32) / 255, y)
        loss, g = jax.value_and_grad(lambda p: jp.abs(network(p, x - .5) - y).mean())(p)
        step, state = opt.update(g, state, p)
        return optax.apply_updates(p, step), state, loss

    look, rng, start = jax.jit(network), np.random.default_rng(0), time.time()
    for e in range(epochs):
        order, losses = rng.permutation(n), []
        for i in range(n // batch):
            take = np.sort(order[i * batch:(i + 1) * batch])
            p, state, loss = update(p, state, jax.random.PRNGKey(e * 100_000 + i), photos[take], views[take])
            losses.append(loss)
        guess = np.concatenate([look(p, photos[i:i + batch].astype(np.float32) / 255 - .5) for i in range(n, len(photos), batch)])
        print(f"round {e + 1:2d}  error in training {float(np.mean(losses)):.4f}  on new courses {abs(guess - views[n:]).mean():.4f}  "
              f"correlation {np.corrcoef(guess.ravel(), views[n:].ravel())[0, 1]:.3f}  {(time.time() - start) / 60:.1f} minutes", flush=True)
        np.savez(vision.EYES_FILE, **{k: np.asarray(v, np.float32) for k, v in p.items()})


if __name__ == "__main__":
    dict(photos=take_photos, train=train)[sys.argv[1]]()
