"""Film the robot. Writes MP4 videos to media/videos and pictures to media/photos.

    python record.py                 # everything
    python record.py hero race       # only some of them
    python record.py hero --small    # a quarter of the pixels, for slow computers
    python record.py --list

Needs ffmpeg (https://ffmpeg.org) to write the videos.
"""
import argparse
import shutil
import subprocess
import sys

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from novawalk.policy import Policy, Steer
from novawalk.robot import JOINTS, ROOT, build_xml
from novawalk.sim import CAMERA_EVERY, CONTROLLERS, NAMES, Robot, Sim, look_around
from novawalk.terrain import OPEN_SKY, SECTIONS, WORLDS, course_xml, ground_xml, training_ground
from novawalk.vision import COLS, ROWS, ray_directions

VIDEOS, PHOTOS = ROOT / "media" / "videos", ROOT / "media" / "photos"
FPS = 50
SPEED = 0.40
COURSE = 18
INK, PAPER, ACCENT = (24, 26, 30), (250, 250, 248), (42, 120, 214)
SMALL = False
TINT = {"stock": (185, 188, 195), "trot": (125, 130, 140), "policy": ACCENT}


def font(size, bold=True):
    names = (["Arial Bold.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf"] if bold else
             ["Arial.ttf", "arial.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf"])
    for n in names:
        for folder in ("", "/System/Library/Fonts/Supplemental/", "/usr/share/fonts/truetype/dejavu/"):
            try:
                return ImageFont.truetype(folder + n, size)
            except OSError:
                pass
    return ImageFont.load_default(size)


class Video:
    def __init__(self, name, width, height, fps=FPS):
        if not shutil.which("ffmpeg"):
            sys.exit("ffmpeg was not found. Install it from https://ffmpeg.org/download.html and try again.")
        VIDEOS.mkdir(parents=True, exist_ok=True)
        self.path = VIDEOS / f"{name}.mp4"
        self.p = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
             "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "21", "-preset", "medium",
             "-movflags", "+faststart", str(self.path)], stdin=subprocess.PIPE)

    def add(self, frame):
        self.p.stdin.write(np.asarray(frame, np.uint8).tobytes())

    def close(self):
        self.p.stdin.close()
        assert self.p.wait() == 0, "ffmpeg failed"
        print("wrote", self.path.relative_to(ROOT), f"{self.path.stat().st_size / 1e6:.1f} MB")


def course(seed, world="mars"):
    """A course twice: as the robot sees it, and with see-through roofs for the film."""
    ground, finish, where = course_xml(seed, scenery=True, world=world)
    return (ground, course_xml(seed, see_through=True, scenery=True, world=world)[0]), finish, where


class Shot:
    """One simulation with its own controller and camera."""
    def __init__(self, controller, grounds, w, h, robot=None, speed=SPEED, seed=0, cam=(0.85, 125, -20)):
        ground, film = grounds or (None, None)
        self.sim = Sim(ground, robot or Robot(), visual=True, seed=seed, eyes=ground is not None)
        self.model = self.sim.model if film is None else mujoco.MjModel.from_xml_string(build_xml(film))
        self.data = mujoco.MjData(self.model)
        self.c, self.speed, self.steer = controller, speed, Steer()
        self.c.reset()
        self.r = mujoco.Renderer(self.model, h, w)
        self.opt = mujoco.MjvOption()
        self.opt.geomgroup[3] = 0
        self.cam = mujoco.MjvCamera()
        self.cam.distance, self.cam.azimuth, self.cam.elevation = cam
        self.look = np.array([self.sim.data.qpos[0], 0, 0.05])

    def step(self):
        if not self.sim.fallen:
            g, w, view = self.sim.sense()
            self.sim.step(self.c(g, w, self.steer(self.sim.heading, self.speed), view))
        else:
            self.sim.step(self.sim.last)

    def frame(self, follow=0.12):
        goal = np.array([*self.sim.data.qpos[:2], 0.05])
        self.look += follow * (goal - self.look)
        self.cam.lookat[:] = self.look
        self.data.qpos[:] = self.sim.data.qpos
        mujoco.mj_forward(self.model, self.data)
        self.r.update_scene(self.data, self.cam, self.opt)
        return self.r.render()

    @property
    def x(self):
        return self.sim.data.qpos[0]


def caption(frame, title, sub="", tint=ACCENT, scale=1.0):
    im = Image.fromarray(frame)
    d = ImageDraw.Draw(im, "RGBA")
    a, b = font(int(30 * scale)), font(int(23 * scale), False)
    pad, x, y = int(16 * scale), int(24 * scale), int(22 * scale)
    w = max(d.textlength(title, a), d.textlength(sub, b) if sub else 0) + 2 * pad
    h = int((76 if sub else 46) * scale) + pad
    d.rectangle([x, y, x + w, y + h], fill=(*PAPER, 232))
    d.rectangle([x, y, x + int(6 * scale), y + h], fill=(*tint, 255))
    d.text((x + pad, y + pad * 0.6), title, INK, a)
    if sub:
        d.text((x + pad, y + int(42 * scale) + pad * 0.6), sub, (80, 84, 90), b)
    return np.asarray(im)


def paste(frame, small, x, y, border=4):
    """Picture in picture."""
    out, (h, w) = frame.copy(), small.shape[:2]
    out[y - border:y + h + border, x - border:x + w + border] = PAPER
    out[y:y + h, x:x + w] = small
    return out


def draw_cells(view, w, h):
    """What the policy gets from the webcam: how near everything is. Dark blue is far away, light is near."""
    stops = np.array([(16, 24, 48), (24, 79, 149), (57, 135, 229), (158, 197, 244), (250, 250, 248)], float)
    t = np.clip(view * 1.25, 0, 1) * 4
    i = np.minimum(t.astype(int), 3)
    grid = stops[i] + (stops[i + 1] - stops[i]) * (t - i)[..., None]
    return np.asarray(Image.fromarray(grid.astype(np.uint8)).resize((w, h), Image.NEAREST))


def zone_at(where, x):
    return next((n for n, a, b in where if a - .2 <= x <= b + .12), "")


# ---- the clips --------------------------------------------------------------------
def hero(seed=COURSE):
    """The learned policy crosses a whole course. Bottom right: the webcam, and what the policy sees."""
    W, H = (640, 360) if SMALL else (1280, 720)
    ground, finish, where = course(seed)
    s = Shot(CONTROLLERS["policy"](), ground, W, H, seed=seed, cam=(1.05, 125, -30))
    w, h = W // 5, W // 5 * 3 // 4
    eye = mujoco.Renderer(s.sim.model, h, w)
    v = Video("01_novawalk_demo", W, H)
    while s.x < finish + .15 and s.sim.time < 70 and not s.sim.fallen:
        s.cam.azimuth = 125 + 25 * np.sin(s.sim.time / 6)
        s.cam.elevation += .02 * ((-48 if zone_at(where, s.x) == "lava tube" else -30) - s.cam.elevation)       # look into the tunnel from above
        s.step()
        f = caption(s.frame(), "The Rubble Run", zone_at(where, s.x).capitalize() or f"{s.sim.time:.0f} s", scale=W / 1280)
        eye.update_scene(s.sim.data, "webcam", s.opt)
        f = paste(f, eye.render(), W - w - 16, H - 2 * h - 32)
        v.add(paste(f, draw_cells(s.sim.view, w, h), W - w - 16, H - h - 16))
    v.close()


def race(seed=1001, seconds=45):
    """All three controllers on the same course, stacked. Shown at double speed. On this course the trot finishes too, after 69 seconds."""
    W, H = 1280, 360
    ground, finish, where = course(seed)
    shots = {n: Shot(CONTROLLERS[n](), ground, W, H, seed=seed, cam=(1.0, 90, -32)) for n in ("stock", "trot", "policy")}
    v = Video("02_rubble_run_race", W, 3 * H)
    done = {}
    for k in range(seconds * FPS):
        for n, s in shots.items():
            if n not in done:
                s.step()
                if s.x >= finish:
                    done[n] = f"Finished in {s.sim.time:.1f} s"
                elif s.sim.fallen:
                    done[n] = f"Fell over at {s.x:.1f} m"
        if k % 2 == 0:
            v.add(np.vstack([caption(s.frame(.2), NAMES[n], done.get(n) or f"{max(0, s.x):.1f} m   {s.sim.time:4.1f} s", TINT[n]) for n, s in shots.items()]))
        if len(done) == 3:
            break
    v.close()


def worlds(seed=COURSE, seconds=60):
    """The same policy in all three worlds. Shown at double speed."""
    W, H = 1280, 360
    names = dict(mars="Mars", warehouse="Warehouse", jungle="Jungle rescue")
    shots, done = {}, {}
    for w in WORLDS:
        ground, finish, where = course(seed, w)
        shots[w] = Shot(CONTROLLERS["policy"](), ground, W, H, seed=seed, cam=(1.0, 62, -24)), finish, where
    v = Video("06_three_worlds", W, 3 * H)
    for k in range(seconds * FPS):
        rows = []
        for w, (s, finish, where) in shots.items():
            if w not in done:
                s.step()
                if s.x >= finish or s.sim.fallen:
                    done[w] = f"Finished in {s.sim.time:.1f} s" if s.x >= finish else f"Fell over at {s.x:.1f} m"
            if k % 2 == 0:
                rows.append(caption(s.frame(.2), names[w], done.get(w) or zone_at(where, s.x).capitalize() or f"{s.sim.time:.0f} s"))
        if rows:
            v.add(np.vstack(rows))
        if len(done) == 3:
            break
    v.close()


def broken_servo(servo=4, seconds=12):
    """One servo stops working. How far does each controller still get?"""
    W, H = 640, 540
    names = ("stock", "trot", "policy")
    leg, joint = JOINTS[servo].split("_")
    label = f"Broken {dict(F='front', B='back')[leg[0]]} {dict(L='left', R='right')[leg[1]]} {joint}"
    shots = {n: Shot(CONTROLLERS[n](), None, W, H, robot=Robot(dead_servo=servo), cam=(0.95, 150, -18)) for n in names}
    v = Video("03_broken_servo", W * 3, H)
    for k in range(seconds * FPS):
        cols = []
        for n, s in shots.items():
            s.step()
            cols.append(caption(s.frame(), NAMES[n], f"{label}   {s.x:.2f} m", TINT[n], 0.85))
        v.add(np.hstack(cols))
    v.close()


def learning(seed=COURSE, seconds=20):
    """The policy at four moments of its training, on the same course."""
    W, H = 960, 540
    files = sorted((ROOT / "policies" / "checkpoints").glob("*.npz"))
    if len(files) < 4:
        return print("skipping `learning`: train with checkpoints first")
    ground = course(seed)[0]
    shots = [(f, Shot(Policy(f), ground, W, H, seed=seed, cam=(1.0, 120, -28))) for f in (*files[:3], files[-1])]
    v = Video("04_learning_progress", 2 * W, 2 * H)
    for k in range(seconds * FPS):
        fr = []
        for f, s in shots:
            s.step()
            m = int(f.stem.split("_")[-1])
            label = "Before training" if m == 0 else f"After {m} million steps"
            fr.append(caption(s.frame(), label, "Fell over" if s.sim.fallen else f"{max(0, s.x):.2f} m"))
        v.add(np.vstack([np.hstack(fr[:2]), np.hstack(fr[2:])]))
    v.close()


def training_crowd(robots_per_lane=4, seconds=8):
    """What training looks like: many robots on lanes of rising difficulty. Roofs are not drawn."""
    W, H = 1280, 720
    g = training_ground()
    ground, assets, heights = ground_xml(g)
    ground = ground.replace('hfield="ceiling"', 'hfield="ceiling" rgba="0 0 0 0"').replace('hfield="floor"', 'hfield="floor" rgba=".66 .42 .31 1"')
    m = mujoco.MjModel.from_xml_string(build_xml(ground, assets, visual=True))
    m.hfield_data[:] = heights
    roof, rays, blind = m.geom("ceiling").id, ray_directions().reshape(-1, 3), np.zeros((ROWS, COLS))
    robots, views, lanes = [], [], range(36, 54)
    for lane in lanes:
        for x in np.resize(g["spots"][lane], robots_per_lane):
            d = mujoco.MjData(m)
            d.qpos[:7] = [x, g["lane_y"][lane], 0.125, 1, 0, 0, 0]
            d.qpos[7:] = np.radians([45, 5] * 4)
            robots.append((d, CONTROLLERS["policy"]()))
            views.append((blind, blind))
    r = mujoco.Renderer(m, H, W, max_geom=60000)
    opt = mujoco.MjvOption()
    opt.geomgroup[3] = 0
    cam = mujoco.MjvCamera()
    cam.lookat[:], cam.distance, cam.elevation = [4.2, g["lane_y"][44], 0], 6.6, -36
    v = Video("05_training_crowd", W, H)
    for k in range(seconds * FPS):
        m.geom_rgba[roof, 3] = 1                                                    # the robots see the roofs, but the film does not
        for i, (d, p) in enumerate(robots):
            if k % CAMERA_EVERY == 0:
                views[i] = views[i][1], look_around(m, d, rays, OPEN_SKY - .01)
            down = -d.body("trunk").xmat.reshape(3, 3)[2]
            d.ctrl[:] = p(down, d.qvel[3:6], np.array([0.35, 0]), views[i][0])
            for _ in range(5):
                mujoco.mj_step(m, d)
        m.geom_rgba[roof, 3] = 0
        cam.azimuth = 150 + k * 0.05
        r.update_scene(robots[0][0], cam, opt)
        for d, _ in robots[1:]:
            mujoco.mjv_addGeoms(m, d, opt, mujoco.MjvPerturb(), int(mujoco.mjtCatBit.mjCAT_DYNAMIC), r.scene)
        frame = r.render()
        v.add(frame)
        if k == 2 * FPS:
            save(frame, "training_crowd")
    v.close()


def save(frame, name):
    PHOTOS.mkdir(parents=True, exist_ok=True)
    Image.fromarray(frame).save(PHOTOS / f"{name}.png", optimize=True)
    print("wrote", f"media/photos/{name}.png")


def photos(seed=COURSE):
    """Still pictures for the article."""
    W, H = 1920, 1080
    ground, finish, where = course(seed)
    s = Shot(CONTROLLERS["stock"](), None, W, H, cam=(0.60, 145, -17))
    for _ in range(3):
        s.step()
    save(s.frame(0), "novaq_simulated")

    s = Shot(CONTROLLERS["policy"](), ground, W, 640, seed=seed, cam=(6.4, 64, -20))
    s.look = np.array([finish / 2 - 1.1, 0.0, 0])
    save(s.frame(0), "rubble_run")

    s = Shot(CONTROLLERS["policy"](), ground, W // 3, 420, seed=seed, cam=(1.05, 150, -44))
    seen, eyes = {}, None
    while s.x < finish and s.sim.time < 70 and not s.sim.fallen:
        s.step()
        s.look = np.array([*s.sim.data.qpos[:2], 0.08])
        for n, a, b in where:
            if n not in seen and s.x > (a + b) / 2 - .1:
                seen[n] = caption(s.frame(0), n.capitalize(), scale=.8)
            if n == "boulder maze" and eyes is None and s.x > a - .45:
                eye = mujoco.Renderer(s.sim.model, 480, 640)
                eye.update_scene(s.sim.data, "webcam", s.opt)
                eyes = np.hstack([eye.render(), draw_cells(s.sim.take_photo(), 640, 480)])
    if len(seen) < len(SECTIONS):
        return print("the policy did not get through this course; choose another one")
    tiles = [seen[n] for n in SECTIONS] + [s.frame(0)]
    save(np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])]), "five_zones")
    save(eyes, "webcam_view")

    wide = []
    for w in WORLDS:                                       # one picture of each world
        ground, finish, where = course(seed, w)
        ground = (ground[0], None)
        s = Shot(CONTROLLERS["policy"](), ground, W, 620, seed=seed, cam=(1.9, 38, -13))
        while s.x < 1.0:
            s.step()
        s.look = np.array([s.x + .55, 0, 0.12])
        wide.append(caption(s.frame(0), dict(mars="Mars exploration", warehouse="Factory warehouse", jungle="Jungle search and rescue")[w], scale=1.5))
    save(np.vstack(wide), "three_worlds")


CLIPS = dict(photos=photos, hero=hero, race=race, worlds=worlds, servo=broken_servo, learning=learning, crowd=training_crowd)

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("clips", nargs="*", help=f"any of: {', '.join(CLIPS)}")
    p.add_argument("--list", action="store_true")
    p.add_argument("--small", action="store_true", help="smaller picture for the `hero` clip")
    a = p.parse_args()
    SMALL = a.small
    if a.list:
        sys.exit("\n".join(f"{k:10s} {f.__doc__}" for k, f in CLIPS.items()))
    unknown = [c for c in a.clips if c not in CLIPS]
    if unknown:
        p.error(f"unknown clip {unknown[0]!r}; choose from {', '.join(CLIPS)}")
    for c in a.clips or CLIPS:
        CLIPS[c]()
