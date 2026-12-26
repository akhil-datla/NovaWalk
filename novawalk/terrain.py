"""The Rubble Run, an obstacle course in three worlds, and the training ground.

A course has two parts: `soil`, the shape of the ground itself (craters, river banks), and a list of pieces that stand,
lie or hang on it. The same course is turned into two things:

* `course_xml`       solid shapes for the test course (and for your eyes), with rubble that rolls and slides
* `training_ground`  two height maps for the GPU: a floor, and an upside-down floor that acts as the ceiling

The policy trains on the height maps and is tested on the solid shapes, which it has never touched.
"""
import heapq
from dataclasses import dataclass

import numpy as np

from . import worlds
from .robot import Ground

LANE = 1.0                 # m, how wide a course is
RAIL, RAIL_HEIGHT = 0.04, 0.10       # the lane ends at a steel guard (warehouse) or a bank of soil (outdoors)
START_GAP, GAP = 0.45, 0.40          # free floor before the first obstacle, and between obstacles
OPEN_SKY = 0.60            # ceiling height where there is nothing overhead
WALL_TOP = 0.34            # tunnels end here
CELL = 0.02                # size of one square in a height map
Y = np.linspace(-LANE / 2, LANE / 2, round(LANE / CELL) + 1)            # the squares across the lane
SECTIONS = ("meteor field", "impact crater", "lava tube", "fallen slabs", "boulder maze")
# Every world asks for the same five skills: cross rubble, climb, fit through a tunnel, duck, and weave.
WORLDS = dict(mars=SECTIONS,
              warehouse=("spilled cargo", "loading dock", "conveyor tunnel", "jammed doors", "stockroom maze"),
              jungle=("root tangle", "river bank", "hollow log", "fallen trees", "log maze"))


@dataclass
class Piece:
    kind: str              # what it is: rock, root, step, slab, boulder, log ...
    pos: tuple             # center (x, y, z)
    half: tuple            # half sizes (x, y, z); for a rod: (radius, half length, 0); for a post: (radius, radius, half height)
    yaw: float = 0.0
    pitch: float = 0.0     # + = the front end points up
    roll: float = 0.0      # + = the left end points up
    overhead: bool = False
    floor: np.ndarray = None      # only for things carved out of the rock: height maps, `pos` is where they start
    ceiling: np.ndarray = None
    corners: np.ndarray = None    # only for boulders, slabs and stairs


class Soil:
    """The ground of one lane, as a height map."""
    def __init__(self, length=18.0):
        self.x = -1.0 + CELL * np.arange(round(length / CELL))
        self.h = np.zeros((len(Y), len(self.x)))
        self.bank = np.zeros_like(self.h)                # the part of it that is the edge of the lane

    def shape(self, x0, length, height):
        """Add `height(x, y)` between x0 and x0 + length. x counts from x0."""
        j = np.flatnonzero((self.x >= x0 - 1e-9) & (self.x <= x0 + length + 1e-9))
        h = np.maximum(height(self.x[j][None] - x0, Y[:, None]), 0)
        for axis in (0, 1):                              # round the edges a little
            pad = np.pad(h, [(1, 1) if a == axis else (0, 0) for a in (0, 1)], mode="edge")
            h = sum(np.take(pad, range(k, k + h.shape[axis]), axis) for k in range(3)) / 3
        self.h[:, j] += h

    def at(self, x, y, r=0.0):
        """The highest ground within r of a point."""
        i, j = [slice(max(0, int(round((c - r - o) / CELL))), int(round((c + r - o) / CELL)) + 1) for c, o in ((y, Y[0]), (x, self.x[0]))]
        part = self.h[i, j]
        return float(part.max()) if part.size else 0.0

def waves(rng, scale, layers=3):
    """Smooth random hills, about -1 to 1."""
    k = [(2 ** o / scale * np.cos(a), 2 ** o / scale * np.sin(a), .55 ** o, b) for o in range(layers) for a, b in rng.uniform(0, 2 * np.pi, (4, 2))]
    return lambda x, y: sum(w * np.sin(a * x + b * y + p) for a, b, w, p in k) / (2.2 * sum(.55 ** o for o in range(layers)))


# ---- the obstacles. `level` runs from 0 (easy) to 1 (hard) ---------------------------------------
def mix(level, easy, hard):
    return easy + (hard - easy) * level


def scatter(rng, x0, level, length, per_m2, kinds):
    """Loose things that lie where they fell. `kinds` = {name: (share, half length, half width)}; a rod has no width."""
    out, tallest, names = [], mix(level, 0.006, 0.028), list(kinds)
    for _ in range(int(per_m2 * length * LANE)):
        x, y, yaw = x0 + rng.uniform(0.05, length - 0.05), rng.uniform(-.46, .46) * LANE, rng.uniform(0, np.pi)
        h, kind = tallest * rng.uniform(0.25, 1.0), names[rng.choice(len(names), p=[kinds[n][0] for n in names])]
        _, a, b = kinds[kind]
        a = rng.uniform(*a)
        out.append(Piece(kind, (x, y, h / 2), (h / 2, a, 0) if b is None else (a, rng.uniform(*b), h / 2), yaw))
    return out


def boulder(rng, x, y, half, bottom, kind="boulder", rough=.16):
    """One big stone. `bottom` is the height of its lowest point; below zero means that it is stuck in the ground."""
    return Piece(kind, (x, y, bottom + half[2]), tuple(half), corners=worlds.stone(rng, half, 40, rough))


def stuck_rocks(rng, x0, length, count, tallest, soil=None):
    """Rocks that stick out of the ground. The robot has to climb over them or step around them."""
    out = []
    for _ in range(count):
        x, y, size, top = x0 + rng.uniform(.08, length - .08), rng.uniform(-.40, .40), rng.uniform(.035, .085), tallest * rng.uniform(.4, 1)
        half = size * np.array([rng.uniform(.9, 1.4), rng.uniform(.7, 1.1), rng.uniform(.6, .9)])
        half[2] = max(half[2], .6 * top)
        out.append(boulder(rng, x, y, half, top - 2 * half[2], "stone", .22))
    return out


def meteor_field(rng, x0, level, soil, length=1.3):
    """Rocks of every size. The small ones roll away under the feet, the big ones do not."""
    rough = waves(rng, .16)
    soil.shape(x0, length, lambda x, y: np.clip(np.minimum(x, length - x) / .10, 0, 1) * mix(level, .002, .010) * (1 + rough(x, y)))
    return stuck_rocks(rng, x0, length, 13, mix(level, .010, .050)) + scatter(rng, x0, level, length, 26, dict(rock=(1, (.02, .06), (.02, .045)))), length


def spilled_cargo(rng, x0, level, soil, length=1.2):
    """Small cartons, slats of broken pallets, cans and tools."""
    return scatter(rng, x0, level, length, 28, dict(carton=(.40, (.03, .06), (.025, .05)), slat=(.25, (.10, .20), (.018, .03)),
                                                     can=(.15, (.02, .05), None), scrap=(.20, (.02, .07), (.008, .02)))), length


def root_tangle(rng, x0, level, soil, length=1.3):
    """Roots that hold on to soft ground, with loose branches and stones between them."""
    rough, tallest, out = waves(rng, .20), mix(level, 0.006, 0.030), []
    soil.shape(x0, length, lambda x, y: np.clip(np.minimum(x, length - x) / .10, 0, 1) * mix(level, .002, .010) * (1 + rough(x, y)))
    for _ in range(int(9 * length)):
        x, y, yaw, top = x0 + rng.uniform(.08, length - .08), rng.uniform(-.38, .38), np.pi / 2 + rng.normal(0, .55), tallest * rng.uniform(.4, 1)
        radius = max(.6 * top, .008)
        half = min(rng.uniform(.10, .28), max(.05, (.49 - abs(y)) / max(.2, abs(np.sin(yaw)))))
        out.append(Piece("root", (x, y, top - radius), (radius, half, 0), yaw))
    out += stuck_rocks(rng, x0, length, 4, mix(level, .010, .040))
    return out + scatter(rng, x0, level, length, 15, dict(branch=(.5, (.05, .13), None), rock=(.5, (.02, .06), (.02, .045)))), length


def impact_crater(rng, x0, level, soil):
    """Up the steep rim, down into the bowl, up the other side and down again."""
    top = mix(level, .035, .17) * rng.uniform(.9, 1)
    out, inside = (np.tan(np.radians(mix(level, a, b) * rng.uniform(.9, 1))) for a, b in ((8, 22), (9, 24)))
    bowl, crest = rng.uniform(.05, .10), .045
    rim = bowl + top / inside + crest                                    # from the middle to the top
    length, cy, rough = 2 * (rim + crest + top / out) + .06, rng.uniform(-.12, .12), waves(rng, .13)
    far = lambda x, y: np.hypot(x - length / 2, .55 * (y - cy))

    def height(x, y):
        d = far(x, y)
        h = np.where(d < rim, (d - bowl) * inside, top - (d - rim - crest) * out)
        return np.clip(h, 0, top) * (1 + .10 * rough(x, y))
    soil.shape(x0, length, height)
    return stuck_rocks(rng, x0 + .05, length - .1, 9, mix(level, .006, .025)), length


def river_bank(rng, x0, level, soil):
    """A steep bank with roots, a dry river bed with stones, and a second bank."""
    top = mix(level, .035, .17) * rng.uniform(.9, 1)
    second = top * rng.uniform(.5, .8)
    slope = lambda a, b: np.tan(np.radians(mix(level, a, b) * rng.uniform(.9, 1)))
    runs = [top / slope(8, 22), rng.uniform(.18, .30), top / slope(9, 24), rng.uniform(.28, .40), second / slope(9, 24), rng.uniform(.12, .20), second / slope(8, 22)]
    x_of = .06 + np.concatenate([[0], np.cumsum(runs)])
    length, bend, rough = x_of[-1] + .06, waves(rng, .25, 2), waves(rng, .12)
    roots = [(x_of[0] + runs[0] * f, rng.uniform(-.25, .25)) for f in (.35, .72)] + [(x_of[4] + runs[4] * .5, rng.uniform(-.25, .25))]
    winding = lambda y: .05 * bend(0 * y, y)

    def height(x, y):
        u = x + winding(y)
        h = np.interp(u, x_of, [0, top, top, 0, 0, second, second, 0]) * (1 + .10 * rough(x, y))
        for c, slant in roots:                                           # roots across the slope work like steps
            h = h + mix(level, .003, .012) * np.exp(-((u - c - slant * y) / .016) ** 2)
        return h + (np.abs(u - (x_of[3] + x_of[4]) / 2) < runs[3] / 2) * mix(level, .002, .010) * (1 + rough(2 * x, 2 * y)) * .5
    soil.shape(x0, length, height)
    return stuck_rocks(rng, x0 + .05, length - .1, 8, mix(level, .006, .028)), length


def loading_dock(rng, x0, level, soil):
    """Four steps up, across the dock, and down a steep ramp."""
    rise, tread, top = mix(level, .009, .034) * rng.uniform(.9, 1), rng.uniform(.10, .13), rng.uniform(.30, .45)
    down, height, t, out, x = np.radians(mix(level, 8, 28) * rng.uniform(.9, 1)), 4 * rise, .010, [], x0
    for i in range(4):
        long = tread if i < 3 else top
        half = (long / 2, LANE / 2, (i + 1) * rise / 2)
        side = np.array([(-half[0] - CELL, -half[2]), (half[0], -half[2]), (half[0], half[2]), (-half[0], half[2]), (-half[0] - CELL, half[2] - rise)])      # the fronts lean back a little
        out.append(Piece("step", (x + long / 2, 0, half[2]), half, corners=np.array([(a, y, b) for a, b in side for y in (-half[1], half[1])])))
        x += long
    run = height / np.tan(down)
    out.append(Piece("ramp", (x + run / 2 - t * np.sin(down), 0, height / 2 - t * np.cos(down)), (height / np.sin(down) / 2, LANE / 2, t), 0, -down))
    return out, x + run - x0


def lava_tube(rng, x0, level, soil):
    """A winding tube through the rock. The opening is not in the middle of the lane, so the robot has to find it."""
    length, wide, roof = CELL * round(rng.uniform(.7, 1.1) / CELL), mix(level, .66, .47), mix(level, .250, .196)
    x = np.arange(0, length + CELL / 2, CELL)[None]
    middle = rng.uniform(-1, 1) * mix(level, 0, .14) + mix(level, 0, .055) * np.sin(2 * np.pi * x / rng.uniform(.8, 1.3) + rng.uniform(0, 6.3))
    a, b, mouth = waves(rng, .09), waves(rng, .11), np.exp(-np.minimum(x, length - x) / .05)
    side = np.abs(Y[:, None] - middle) - wide / 2 - .012 * a(x, Y[:, None]) - .035 * mouth       # + = inside the wall
    ragged = np.minimum(x, length - x) - .025 * (1 + waves(rng, .07)(0 * Y, Y))[:, None]            # the rock does not end in a flat face
    floor = np.clip(side / .035, 0, 1) * np.clip(ragged / .03, 0, 1) * WALL_TOP
    arch = np.clip(1 + 2 * side / wide, 0, 1.3)                                                  # 0 in the middle, 1 at the wall
    ceiling = np.where(floor > .2, WALL_TOP, np.clip(roof - .035 * arch ** 3 + .008 * b(x, Y[:, None]) + .015 * mouth, .15, WALL_TOP))
    ceiling = np.where(ragged > .012, ceiling, WALL_TOP)
    return [Piece("tube", (x0, 0, 0), (length / 2, LANE / 2, WALL_TOP / 2), overhead=True, floor=floor, ceiling=ceiling)], length


def hollow_log(rng, x0, level, soil):
    """A giant hollow tree trunk, half sunk into the ground. Its ceiling is round, so the robot has to stay in the middle."""
    length, r, roof, wood = rng.uniform(.6, 1.0), mix(level, .33, .25), mix(level, .255, .200), .036
    middle, yaw, out = rng.uniform(-1, 1) * mix(level, 0, .12), rng.uniform(-1, 1) * mix(level, 0, .16), []
    first = np.arcsin(np.clip((roof - r - .02) / -(r + wood), -1, 1))                    # where the round wall meets the ground
    for a in np.linspace(first, np.pi - first, 17):
        y, z = (r + wood) * np.cos(a), roof - r + (r + wood) * np.sin(a)
        out.append(Piece("stave", (x0 + length / 2 - y * np.sin(yaw), middle + y * np.cos(yaw), z), (wood, length / 2, 0), yaw, overhead=abs(y) < .82 * r))
    return out, length


def conveyor_tunnel(rng, x0, level, soil):
    """Under a conveyor belt: a low steel frame with rollers on the floor."""
    length, wide, roof = rng.uniform(.6, .9), mix(level, .62, .42), mix(level, .245, .192)
    middle, out = rng.uniform(-1, 1) * mix(level, 0.0, 0.16), []
    for side in (-1, 1):
        inner = middle + side * wide / 2
        out.append(Piece("frame", (x0 + length / 2, (inner + side * LANE / 2) / 2, WALL_TOP / 2), (length / 2, abs(side * LANE / 2 - inner) / 2, WALL_TOP / 2)))
    out.append(Piece("roof", (x0 + length / 2, middle, (roof + WALL_TOP) / 2), (length / 2, wide / 2, (WALL_TOP - roof) / 2), overhead=True))
    for x in np.arange(.08, length - .04, .13):
        out.append(Piece("roller", (x0 + x, middle, mix(level, .003, .011) - .016), (.016, wide / 2, 0), np.pi / 2))
    return out, length


def hanging(rng, x0, level, one):
    """Two or three things to duck under. NovaQ walks about 20 cm tall with its webcam. One side always hangs lower."""
    out, x = [], x0 + .08
    for _ in range(int(rng.integers(2, 4))):
        roll, yaw = rng.choice([-1, 1]) * np.radians(mix(level, 1, 6) * rng.uniform(.5, 1)), np.radians(mix(level, 2, 14)) * rng.uniform(-1, 1)
        out.append(one(x, mix(level, .225, .168) + rng.uniform(0, .008), roll, yaw))
        x += rng.uniform(.34, .56)
    return out, x - x0 - .25


def fallen_slabs(rng, x0, level, soil):
    """Flat rocks that came down from the cliff and got stuck between boulders. The way leads under them."""
    def one(x, low, roll, yaw):
        half = np.array([rng.uniform(.07, .13), .62, rng.uniform(.060, .085)])
        c = worlds.stone(rng, half, 60, .10) @ np.array([[1, 0, 0], [0, np.cos(roll), np.sin(roll)], [0, -np.sin(roll), np.cos(roll)]])
        c = c @ np.array([[np.cos(yaw), np.sin(yaw), 0], [-np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
        c[:, 2] -= surface(c, np.zeros(1), np.linspace(-.18, .18, 13)[:, None], -1).min()                    # its lowest point over the middle of the lane is at zero
        return Piece("slab", (x, 0, low), tuple(abs(c).max(0)), roll=roll, overhead=True, corners=c)
    return hanging(rng, x0, level, one)


def jammed_doors(rng, x0, level, soil):
    """Rolling doors that stopped halfway and got stuck at an angle."""
    def one(x, low, roll, yaw):
        up = .16
        return Piece("door", (x, 0, low + up / np.cos(roll)), (.018, .53, up), yaw * .3, 0, roll, True)
    return hanging(rng, x0, level, one)


def fallen_trees(rng, x0, level, soil):
    """Trees that lean on each other across the lane."""
    def one(x, low, roll, yaw):
        r = rng.uniform(.055, .080)
        return Piece("trunk", (x, 0, low + r / np.cos(roll)), (r, .85, 0), np.pi / 2 + 1.5 * yaw, 0, roll, True)
    return hanging(rng, x0, level, one)


def weave(rng, x0, level, block):
    """Something blocks one side of the lane, then the other. The way through is a zigzag."""
    out, x, side = [], x0 + .10, rng.choice([-1, 1])
    for _ in range(int(rng.integers(2, 4))):
        blocked = LANE * mix(level, .25, .42) * rng.uniform(.9, 1.0)
        out += block(x, side, blocked)
        x += .10 + mix(level, .85, .72) * rng.uniform(1.0, 1.15)
        side = -side
    return out, x - x0 - .35


def boulder_maze(rng, x0, level, soil):
    """Boulders as high as the robot, too steep to climb."""
    def block(x, side, blocked):
        out, edge = [], LANE / 2
        while edge > LANE / 2 - blocked + .04:
            wide = min(rng.uniform(.10, .17), max(.07, (edge - LANE / 2 + blocked) / 2 + .02))
            half = (rng.uniform(.08, .13), wide, rng.uniform(.15, .22))
            y = max(edge - wide + .02, LANE / 2 - blocked + wide)
            out.append(boulder(rng, x + rng.uniform(-.03, .03), side * y, half, -.06, rough=.18))
            edge = y - wide
        return out
    return weave(rng, x0, level, block)


def stockroom_maze(rng, x0, level, soil):
    """Drums, and pallets with cartons, left in the middle of the aisle."""
    def block(x, side, blocked):
        if rng.random() < .5:
            n = max(1, round((blocked - .02) / .20))
            r = blocked / (2 * n)
            return [Piece("barrel", (x + rng.uniform(-.03, .03), side * (LANE / 2 - r * (2 * i + 1)), .19), (r, r, .19)) for i in range(n)]
        yaw, deep, n, out = rng.uniform(-.12, .12), rng.uniform(.09, .12), max(1, round(blocked / .22)), []
        out.append(Piece("pallet", (x, side * (LANE - blocked) / 2, .025), (deep + .02, blocked / 2, .025), yaw))
        for i in range(2 * n):                                            # two layers of cartons
            w, tall = blocked / n / 2, (.075, .065)[i // n]
            out.append(Piece("box", (x + rng.uniform(-.01, .01), side * (LANE / 2 - w * (2 * (i % n) + 1)), .05 + tall + .15 * (i // n)), (deep * rng.uniform(.8, 1), w * .96, tall), yaw + rng.uniform(-.08, .08)))
        return out
    return weave(rng, x0, level, block)


def log_maze(rng, x0, level, soil):
    """Stacks of logs and old tree stumps that stand in the way."""
    def block(x, side, blocked):
        end = LANE / 2 - blocked                                          # how far it reaches into the lane
        if rng.random() < .35:
            r = rng.uniform(.09, .12)
            n = max(1, round(blocked / (2 * r)))
            r = blocked / (2 * n)
            return [Piece("stump", (x + rng.uniform(-.04, .04), side * (end + r * (2 * i + 1)), .15 + .05 * i), (r, r, .15 + .05 * i)) for i in range(n)]
        out, r, lean = [], rng.uniform(.055, .070), rng.uniform(-.25, .25)
        for row, count in ((0, 2), (1, 1)):
            for i in range(count):
                half = blocked / 2 + .09 - r
                y = side * (end + r + half + rng.uniform(0, .02))
                out.append(Piece("log", (x + (i - (count - 1) / 2) * 2 * r + lean * (y - side * LANE / 2), y, r + row * 1.75 * r), (r, half, 0), np.pi / 2 - lean))
        return out + [Piece("stump", (x + rng.uniform(-.02, .02) - lean * side * .02, side * (LANE / 2 - .06), .17), (.05, .05, .17))]
    return weave(rng, x0, level, block)


BUILD = dict(zip([z for w in WORLDS.values() for z in w],
                 (meteor_field, impact_crater, lava_tube, fallen_slabs, boulder_maze,
                  spilled_cargo, loading_dock, conveyor_tunnel, jammed_doors, stockroom_maze,
                  root_tangle, river_bank, hollow_log, fallen_trees, log_maze)))


def make_course(seed, level=1.0, sections=None, litter=True, world="mars"):
    """A random course: all five zones in random order, and one more field of junk.

    Returns (pieces, finish line x, free spots, [(section, start, end)], soil).
    """
    rng, soil = np.random.default_rng(seed), Soil()
    order = list(sections) if sections else [str(s) for s in rng.permutation(WORLDS[world])] + [WORLDS[world][0]]
    pieces, spots, where, x = [], [0.0], [], START_GAP
    for name in order:
        new, length = BUILD[name](rng, x, level, soil)
        pieces += new
        where.append((name, x, x + length))
        if litter:                       # a few loose scraps in between: a real mess does not stay in its section
            for _ in range(3):
                h = mix(level, .003, .010) * rng.uniform(.4, 1)
                pieces.append(Piece("carton" if world == "warehouse" else "rock", (x + length + rng.uniform(.05, GAP - .05), rng.uniform(-.45, .45), h / 2),
                                    (rng.uniform(.01, .03), rng.uniform(.01, .03), h / 2), rng.uniform(0, np.pi)))
        x += length + GAP
        spots.append(x - GAP / 2)
    if world != "warehouse":             # outdoors, no ground is really flat
        rough = waves(rng, .30)
        x_, edge = soil.x[None], np.abs(Y[:, None])
        bends = np.where(Y[:, None] > 0, waves(rng, .30)(x_, 0 * x_), waves(rng, .30)(x_, 0 * x_))
        soil.bank = .12 * (1 + .30 * bends) * np.clip((edge - .415 - .02 * bends) / .085, 0, 1) ** 1.3        # a bank on both sides
        soil.h += soil.bank
        soil.h += .002 + mix(level, .001, .005) * np.clip(1 + rough(soil.x[None], Y[:, None]), 0, None)
    for p in pieces:                     # put the junk on top of the ground
        if p.kind in DENSITY or p.kind in ("root", "stone", "log", "stump", "boulder"):
            y = np.clip(p.pos[1], -.38, .38)                     # not on top of the bank
            p.pos = (*p.pos[:2], p.pos[2] + soil.at(p.pos[0], y))
        elif p.overhead or p.kind == "stave":                    # the gap under something is measured from the ground below it
            middle = p.pos[0] + (p.half[0] if p.floor is not None else 0)
            up = float(soil.h[10:-10, abs(soil.x - middle) < .15].mean())
            if p.floor is None:
                p.pos = (*p.pos[:2], p.pos[2] + up)
            else:
                p.ceiling = np.where(p.ceiling < WALL_TOP, np.minimum(p.ceiling + up, WALL_TOP), p.ceiling)
    return pieces, x, spots[:-1], where, soil


# ---- solid shapes for MuJoCo --------------------------------------------------------------------
COLORS = dict(rail=".55 .57 .59 1", step=".50 .51 .53 1", ramp=".40 .41 .43 1", roller=".62 .63 .65 1", soil=".60 .37 .27 1", rock=".42 .24 .18 1", stone=".42 .24 .18 1",
              boulder=".42 .24 .18 1", slab=".42 .24 .18 1", tube=".42 .24 .18 1", root=".30 .23 .17 1", branch=".36 .28 .21 1", stave=".32 .25 .18 1", trunk=".32 .25 .18 1",
              log=".36 .28 .21 1", stump=".36 .28 .21 1", carton=".66 .50 .37 1", box=".66 .50 .37 1", slat=".57 .42 .30 1", pallet=".57 .42 .30 1", can=".62 .63 .65 1", scrap=".45 .46 .48 1",
              frame=".33 .37 .40 1", roof=".33 .37 .40 1", door=".58 .60 .62 1", barrel=".13 .27 .42 1")
RODS, POSTS = ("can", "branch", "root", "roller", "trunk", "stave", "log"), ("barrel", "stump")
CLIMB = ("step", "ramp")                    # pieces to walk on

# Loose junk, in kg/m3: stone, plastic, filled cartons, wood, cans. Roots are not in the list, because they do not move.
DENSITY = dict(rock=2200, scrap=900, carton=200, slat=600, can=1000, branch=600)


def touching(p, q):
    """Do two pieces overlap when you look at them from above?"""
    def box(p):
        a, b = (p.half[1] + p.half[0], p.half[0]) if p.kind in RODS else p.half[:2]
        u = np.array([np.cos(p.yaw), np.sin(p.yaw)])
        v = np.array([-u[1], u[0]])
        return np.array([p.pos[:2] + i * a * u + j * b * v for i in (-1, 1) for j in (-1, 1)]), (u, v)
    (c, ax), (d, ay) = box(p), box(q)
    return all((c @ n).max() > (d @ n).min() and (d @ n).max() > (c @ n).min() for n in (*ax, *ay))


def half_height(p):
    return p.half[0 if p.kind in RODS else 2]


def drop_height(p, before, soil=None):
    """Junk that lies on other junk starts above it, so that it can fall into place."""
    ground = soil.at(*p.pos[:2], min(max(p.half[:2]) + CELL, .12)) if soil else 0.0
    return max([z + 2 * half_height(q) for q, z in before if touching(p, q)] + [ground]) + 0.001


def turned(p):
    """The rotation of a piece as a quaternion: first tilt sideways, then forward, then turn."""
    (a, b, c), (d, e, f) = (np.cos([p.roll / 2, -p.pitch / 2, p.yaw / 2]), np.sin([p.roll / 2, -p.pitch / 2, p.yaw / 2]))
    if p.kind in RODS:                                 # a rod points along x before it turns, so tilting it moves its far end
        (a, d), (b, e) = (1, 0), (np.cos(-p.roll / 2), np.sin(-p.roll / 2))
    q = (c * b * a + f * e * d, c * b * d - f * e * a, c * e * a + f * b * d, f * b * a - c * e * d)
    return 'quat="%.5f %.5f %.5f %.5f"' % q


def carved(name, x0, heights, look, upside_down=False, y=None):
    """A height map as a solid shape. Returns (geom, asset)."""
    y = Y if y is None else y
    h = WALL_TOP - heights[::-1] if upside_down else heights
    low, high = float(h.min()), max(float(h.max()), float(h.min()) + 1e-4)
    rows, cols = h.shape
    size = (cols - 1) * CELL / 2, (y[-1] - y[0]) / 2
    z = WALL_TOP - low if upside_down else low
    geom = (f'<geom class="ground" type="hfield" hfield="{name}" pos="{x0 + size[0]:.4f} {(y[0] + y[-1]) / 2:.4f} {z:.5f}" '
            + ('quat="0 1 0 0" ' if upside_down else "") + look + "/>")
    data = " ".join("%.4f" % v for v in ((h[::-1] - low) / (high - low)).ravel())        # MuJoCo wants the row with the largest y first
    return geom, f'<hfield name="{name}" nrow="{rows}" ncol="{cols}" size="{size[0]:.4f} {size[1]:.4f} {high - low:.5f} 0.012" elevation="{data}"/>'


def rail_heights(soil, pieces, x):
    """How high the edge of the lane is. It follows the ground, so nobody falls off a crater."""
    edge = np.interp(x, soil.x, soil.h[[0, 1, -2, -1]].max(0)) if soil else np.zeros(len(x))
    for p in pieces:
        if p.kind in CLIMB:
            u = (x - p.pos[0]) / (p.half[0] * np.cos(p.pitch))
            edge = np.where(abs(u) <= 1, np.maximum(edge, p.pos[2] + p.half[2] + u * p.half[0] * np.sin(p.pitch)), edge)
    n = max(1, round(.06 / (x[1] - x[0])))
    wide = np.pad(edge, n, mode="edge")
    return (RAIL_HEIGHT if edge.min() == 0 else .03) + np.max([wide[k:k + len(x)] for k in range(2 * n + 1)], 0)


def straight(x, tops):
    """Guards do not copy every stair. They go straight up, along the top, and down again."""
    tops, high = tops.copy(), np.append(tops > tops.min() + 1e-4, False)
    starts, ends = np.flatnonzero(high[1:] & ~high[:-1]), np.flatnonzero(high[:-1] & ~high[1:]) + 1
    for a, b in zip(starts, ends):
        b, k = min(b, len(x) - 1), a
        while k < b:
            slopes = (tops[k + 1:b + 1] - tops[k]) / (x[k + 1:b + 1] - x[k])
            n = k + 1 + int(np.flatnonzero(slopes >= slopes.max() - 1e-9)[-1])
            tops[k:n + 1] = np.interp(x[k:n + 1], x[[k, n]], tops[[k, n]])
            k = n
    return tops


DIRECTIONS = np.arange(400) + .5
DIRECTIONS = np.stack([np.cos(DIRECTIONS * 2.39996) * np.sqrt(1 - (1 - DIRECTIONS / 200) ** 2), np.sin(DIRECTIONS * 2.39996) * np.sqrt(1 - (1 - DIRECTIONS / 200) ** 2), 1 - DIRECTIONS / 200], 1)


def surface(corners, x, y, side=1):
    """Height of the top (side = 1) or the underside (side = -1) of a stone, at points seen from its center.

    A stone is the space behind many flat planes, one for every direction. The highest point that is behind all of them is its top.
    """
    n = DIRECTIONS[side * DIRECTIONS[:, 2] > .03]
    far = (corners @ n.T).max(0)
    z = (far - np.asarray(x)[..., None] * n[:, 0] - np.asarray(y)[..., None] * n[:, 1]) / n[:, 2]
    return z.min(-1) if side > 0 else z.max(-1)


def hillsides(seed, soil, end):
    """The land next to an outdoor course. It starts as high as the bank and falls to the plain. Returns [(name, x, heights, y)]."""
    j, out = np.flatnonzero(soil.x <= end + 1e-6), []
    away, bumps = np.arange(0, .90 + CELL / 2, CELL), waves(np.random.default_rng([seed or 0, 5]), .15)
    for side, edge in ((-1, soil.h[0, j]), (1, soil.h[-1, j])):
        fall = np.clip(1.05 - away / .85, 0, 1)[:, None] ** 1.2
        h = edge[None] * fall * (1 + .22 * np.clip(away / .15, 0, 1)[:, None] * bumps(soil.x[j][None], side * away[:, None])) - .015 * (1 - fall)
        y = side * (LANE / 2 + away)
        out.append((f"hillside{side + 1}", soil.x[0], h if side > 0 else h[::-1], y if side > 0 else y[::-1]))
    return out


def course_xml(seed=None, level=1.0, sections=None, pieces=None, see_through=False, loose=True, world="mars", scenery=False, merged=True):
    """Returns (Ground, finish line x, sections). Loose junk rolls and slides when the robot steps on it. `scenery` adds the landscape."""
    finish, where, soil = 3.0, [], None
    if pieces is None:
        pieces, finish, _, where, soil = make_course(seed, level, sections, world=world)
    rng = np.random.default_rng(seed)
    end, number = finish + .8, list(WORLDS).index(world)
    out = ['<geom name="floor" class="ground" type="plane" size="0 0 0.05" material="' + ("ground" if scenery else "floor") + '"/>']
    moving, assets, skins = [], [], worlds.SKIN if scenery else {}
    junk = [(p, p.pos[2] - half_height(p)) for p in pieces if p.kind in ("stone", "root")]            # loose things can lie on these

    def looks(kind, clear=False):
        skin = skins.get(kind)
        rgba = "1 1 1 1" if skin else COLORS[kind]
        return (f'material="{skin[number]}" ' if skin else "") + f'rgba="{" ".join(rgba.split()[:3])} {.35 if clear else 1}"'

    def carve(name, *a, **k):
        geom, asset = carved(name, *a, **k)
        out.append(geom)
        assets.append(asset)
    if soil is not None and soil.h.max() > 0:
        j = soil.x <= end + 1e-6
        flat = looks("soil").replace('_soil"', '_soil_flat"').replace('"mud"', '"mud_flat"')
        carve("soil", soil.x[0], soil.h[:, j], flat)
        for name, x, h, y in hillsides(seed, soil, end):
            carve(name, x, h, flat, y=y)
    else:                                                   # steel guards, like the ones in front of real warehouse racks
        x = np.arange(-.8, end + .01, .06)
        tops, k = straight(x, rail_heights(soil, pieces, x)), 0
        for i in np.flatnonzero(tops[:-1] > tops.min() + .01) if scenery else ():      # concrete below the guards of the loading dock
            h = (min(tops[i], tops[i + 1]) - RAIL_HEIGHT * .6) / 2
            out += [f'<geom class="scenery" type="box" size=".0305 {RAIL / 2 - .002:.4f} {max(h, .005):.4f}" pos="{x[i] + .03:.3f} {side * (LANE + RAIL) / 2:.4f} {max(h, .005):.4f}" material="concrete"/>' for side in (-1, 1)]
        while k < len(x) - 1:                               # join the parts that go straight on
            n = k + 1
            while n < len(x) - 1 and abs((tops[n + 1] - tops[n]) - (tops[k + 1] - tops[k])) < 1e-3:
                n += 1
            a = np.arctan2(tops[n] - tops[k], x[n] - x[k])
            for s in (-1, 1):
                mid = ((x[k] + x[n]) / 2, s * (LANE + RAIL) / 2, (tops[k] + tops[n]) / 2 - RAIL_HEIGHT / 2)
                p = Piece("rail", mid, (np.hypot(x[n] - x[k], tops[n] - tops[k]) / 2 + .008, RAIL / 2, RAIL_HEIGHT / 2 * np.cos(a)), 0, a)
                out.append(f'<geom class="ground" type="box" size="%.4f %.4f %.4f" pos="%.4f %.4f %.4f" {turned(p)} {looks("rail")}/>' % (*p.half, *p.pos))
            k = n
    for i, p in enumerate(pieces):
        look = looks(p.kind, see_through and p.overhead or see_through and p.kind in ("frame", "stave"))
        if loose and p.kind in DENSITY:
            z = drop_height(p, junk, soil)
            junk.append((p, z))
            shape = (f'type="capsule" size="{p.half[0]:.4f} {p.half[1]:.4f}" euler="0 {np.pi / 2:.5f} 0"' if p.kind in RODS else
                     'type="box" size="%.4f %.4f %.4f"' % tuple(p.half))
            if p.kind == "rock":
                assets.append(worlds.mesh(f"rock{i}", worlds.stone(np.random.default_rng((seed or 0, i)), p.half)))
                shape = f'type="mesh" mesh="rock{i}"'
            moving.append(f'<body pos="{p.pos[0]:.4f} {p.pos[1]:.4f} {z + half_height(p):.4f}" euler="0 0 {p.yaw:.5f}"><joint type="free" armature="0.00001" damping="0.0002"/>'
                          f'<geom class="junk" {shape} density="{DENSITY[p.kind]}" {look}/></body>')
            continue
        where_ = "pos=\"%.4f %.4f %.4f\"" % tuple(p.pos)
        if p.floor is not None:
            carve(f"walls{i}", p.pos[0], np.where(p.floor > 0, p.floor, -.01), looks(p.kind, see_through))
            carve(f"roof{i}", p.pos[0], p.ceiling, looks(p.kind, see_through), upside_down=True)
        elif p.corners is not None:
            assets.append(worlds.mesh(f"boulder{i}", p.corners))
            out.append(f'<geom class="ground" type="mesh" mesh="boulder{i}" {where_} {look}/>')
        elif p.kind in RODS:                                             # MuJoCo's rods point up, ours lie along x
            u = np.array([np.cos(p.yaw) * np.cos(p.roll), np.sin(p.yaw) * np.cos(p.roll), np.sin(p.roll)]) * p.half[1]
            out.append(f'<geom class="ground" type="capsule" size="{p.half[0]:.4f}" fromto="%.4f %.4f %.4f %.4f %.4f %.4f" {look}/>' % (*(p.pos - u), *(p.pos + u)))
        elif p.kind in POSTS:
            out.append(f'<geom class="ground" type="cylinder" size="{p.half[0]:.4f} {p.half[2]:.4f}" {where_} {look}/>')
        else:
            out.append('<geom class="ground" type="box" size="%.4f %.4f %.4f"' % tuple(p.half) + f' {where_} {turned(p)} {look}/>')
    g = Ground("\n".join(out), "\n".join(moving), "".join(assets))
    if scenery:
        more, g.scenery = worlds.dress(world, seed, pieces, finish, see_through, merged)
        g.assets, g.look = more + g.assets, worlds.LOOKS[world]
    return g, finish, where


# ---- height maps for training -------------------------------------------------------------------
LEVELS, VARIANTS = 10, 9                   # nine courses for every level: three in each world
PITCH = LANE + RAIL                        # distance between two lanes
TRACK_LENGTH = 15.0
TALLER = 1.45                              # a height map has no vertical sides, so junk on it is easier to climb. Taller junk makes up for that
OPEN_LANES = 6                             # part of the ground has no rails: here the robots learn to walk and turn
SPOTS = 24                                 # places where a robot can start on each lane


def draw(pieces, floor, ceiling, base, xs, ys):
    """Draw pieces into the height maps. `base` is the ground that the robot is meant to walk on."""
    for p in pieces:
        if p.floor is not None:
            i, j = int(np.searchsorted(ys, p.pos[1] - LANE / 2 - 1e-6)), int(np.searchsorted(xs, p.pos[0] - CELL / 2))
            part = np.s_[i:i + p.floor.shape[0], j:j + p.floor.shape[1]]
            floor[part] = np.maximum(floor[part], p.floor)
            ceiling[part] = np.minimum(ceiling[part], np.where(p.ceiling < WALL_TOP, p.ceiling, ceiling[part]))
            continue
        rod = p.kind in RODS
        a, b = (p.half[1] * np.cos(p.roll), p.half[0]) if rod else (p.half[0] * np.cos(p.pitch), p.half[1] * np.cos(p.roll))
        if p.corners is not None:
            a, b = abs(p.corners[:, :2]).max(0)
        r = np.hypot(a, b)
        i = slice(*np.searchsorted(ys, [p.pos[1] - r - 1e-6, p.pos[1] + r + 1e-6]))
        j = slice(*np.searchsorted(xs, [p.pos[0] - r - 1e-6, p.pos[0] + r + 1e-6]))
        dx, dy = np.meshgrid(xs[j] - p.pos[0], ys[i] - p.pos[1])
        u, v = np.cos(p.yaw) * dx + np.sin(p.yaw) * dy, -np.sin(p.yaw) * dx + np.cos(p.yaw) * dy
        if p.corners is not None:
            top, low = surface(p.corners, dx, dy), surface(p.corners, dx, dy, -1)
            solid = top > low + .004
            if p.overhead:
                ceiling[i, j] = np.where(solid, np.minimum(ceiling[i, j], p.pos[2] + low), ceiling[i, j])
            else:
                floor[i, j] = np.where(solid, np.maximum(floor[i, j], p.pos[2] + top), floor[i, j])
                if p.kind in CLIMB:
                    base[i, j] = np.where(solid, np.maximum(base[i, j], p.pos[2] + top), base[i, j])
            continue
        if p.kind in POSTS:
            inside = np.hypot(dx, dy) <= max(p.half[0], .72 * CELL) + 1e-6
        else:
            inside = (abs(u) <= a + 1e-6) & (abs(v) <= max(b, CELL / 2) + 1e-6)
        if p.overhead:
            low = p.pos[2] + u * np.tan(p.roll) - np.sqrt(np.clip(b ** 2 - v ** 2, 0, None)) if rod else p.pos[2] - p.half[2] / np.cos(p.roll) + v * np.tan(p.roll)
            ceiling[i, j] = np.where(inside, np.minimum(ceiling[i, j], low), ceiling[i, j])
            continue
        top = p.pos[2] + (p.half[0] + p.half[2] if rod else p.half[2] / np.cos(p.pitch)) + u * np.tan(p.pitch)
        higher = inside & (top > floor[i, j])
        floor[i, j] = np.where(higher, top, floor[i, j])
        if p.kind in CLIMB:
            base[i, j] = np.where(inside, np.maximum(base[i, j], top), base[i, j])


def way_through(floor, base):
    """The direction (rad, 0 = straight ahead) of the easiest way to the finish, from every cell of one lane.

    This is Dijkstra's shortest path, where walls are closed and walking close to them or over tall junk costs extra.
    Only the rewards use it. The policy never sees it: it has to find the way with its webcam.
    """
    floor = (floor - base)[::2, ::2]                                    # 4 cm cells are fine enough
    step, (rows, cols) = 2 * CELL, floor.shape
    junk = floor                                                        # climbs are part of the way, only things on top of them are not
    near, reach = np.zeros_like(junk), int(.22 / step)
    for i in range(-reach, reach + 1):
        for j in range(-reach, reach + 1):
            d = step * np.hypot(i, j)
            wall = np.pad(junk, reach)[reach + i:reach + i + rows, reach + j:reach + j + cols] > .09
            near = np.maximum(near, wall * 8 * max(0, 1 - d / .22))
    cost = np.where(junk > .09, 60, 1 + near + 2.5 * np.clip(junk - .008, 0, None) / .02)
    far, to = np.full(rows * cols, np.inf), np.arange(rows * cols)
    queue = [(0.0, i * cols + cols - 1) for i in range(rows)]
    far[[k for _, k in queue]] = 0
    price = cost.ravel()
    while queue:
        d, k = heapq.heappop(queue)
        if d > far[k]:
            continue
        i, j = divmod(k, cols)
        for a, b, w in ((0, -1, 1), (0, 1, 1), (-1, 0, 1), (1, 0, 1), (-1, -1, 1.414), (-1, 1, 1.414), (1, -1, 1.414), (1, 1, 1.414)):
            if 0 <= i + a < rows and 0 <= j + b < cols:
                n = (i + a) * cols + j + b
                e = d + w * price[n]
                if e < far[n]:
                    far[n], to[n] = e, k
                    heapq.heappush(queue, (e, n))
    ahead = np.arange(rows * cols)
    for _ in range(6):                                                  # look about 25 cm along the way
        ahead = to[ahead]
    i, j = np.divmod(np.arange(rows * cols), cols)
    angle = np.arctan2(ahead // cols - i, ahead % cols - j).reshape(rows, cols)
    return np.repeat(np.repeat(angle, 2, 0), 2, 1).astype(np.float32)


def training_ground(seed=0):
    """Every lane is one course. Lanes with a higher number are harder.

    Returns dict(floor, ceiling, way, xs, ys, lane_y, spots, finish, open_y).
    """
    lanes = LEVELS * VARIANTS
    width = lanes * PITCH + OPEN_LANES * PITCH
    xs = np.arange(-1.0, TRACK_LENGTH + 1.0 + CELL / 2, CELL)
    ys = np.arange(0, width + CELL / 2, CELL) - width / 2
    left = -width / 2
    floor, ceiling = np.zeros((len(ys), len(xs)), np.float32), np.full((len(ys), len(xs)), OPEN_SKY, np.float32)
    base = np.zeros((len(ys), len(xs)), np.float32)
    lane_y, spots, finish, rails = np.zeros(lanes), np.zeros((lanes, SPOTS, 2)), np.zeros(lanes), np.zeros((lanes, len(xs)))
    for k in range(lanes):
        level = (k // VARIANTS) / (LEVELS - 1)
        pieces, end, free, _, soil = make_course(100_000 + 1000 * seed + k, level, world=list(WORLDS)[k % 3])
        rails[k] = rail_heights(soil, pieces, xs)
        row = round((k + .5) * PITCH / CELL)                              # the middle of the lane
        lane_y[k] = ys[row]
        part = np.s_[row - len(Y) // 2:row + len(Y) // 2 + 1]
        floor[part], base[part] = soil.h[:, :len(xs)], (soil.h - soil.bank)[:, :len(xs)]
        for p in pieces:
            tall = TALLER if p.kind in ("rock", "scrap", "carton", "slat", "can", "branch", "root") else 1.0
            ground = soil.at(p.pos[0], np.clip(p.pos[1], -.38, .38)) if tall > 1 else 0.0
            p.pos = (p.pos[0], p.pos[1] + lane_y[k], ground + (p.pos[2] - ground) * tall)
            if tall > 1 and p.kind in RODS:
                p.half = (p.half[0], p.half[1], (tall - 1) * p.half[0])          # draw() adds this to the radius
            elif tall > 1:
                p.half = (p.half[0], p.half[1], p.half[2] * tall)
        draw(pieces, floor, ceiling, base, xs, ys)
        spots[k, :6, 0], finish[k] = np.resize(free, 6), end
    for k in range(lanes + 1):
        i = abs(ys - left - k * PITCH) <= RAIL / 2 + 1e-6
        top = np.maximum(rails[min(k, lanes - 1)], rails[max(k - 1, 0)])[None]
        floor[i] = np.maximum(floor[i], top)
        ceiling[i] = OPEN_SKY
    way = np.zeros_like(floor)
    for k in range(lanes):
        i = np.flatnonzero(abs(ys - lane_y[k]) <= PITCH / 2)
        way[i] = way_through(floor[i], base[i])[:len(i), :len(xs)]
        # Also start anywhere there is room, for example in front of a wall, so the robots learn to get out of trouble.
        # A third of the places are dead ends, where the way out leads sideways or back.
        dice, n, tries = np.random.default_rng([seed, k]), 6, 0
        while n < SPOTS:
            tries += 1
            x, y = dice.uniform(0, finish[k] - .8), dice.uniform(-.36, .36)
            a, b = np.searchsorted(ys, lane_y[k] + y), np.searchsorted(xs, x)
            around = np.s_[a - 7:a + 8, b - 8:b + 9]
            dead_end = abs(np.angle(np.exp(1j * way[a, b]))) > np.radians(55)
            if n < 6 + SPOTS // 3 and tries < 4000 and not dead_end:
                continue
            if np.ptp(floor[around]) < .025 and ceiling[around].min() >= OPEN_SKY:
                spots[k, n], n = (x, y), n + 1
    # The open part: hills and junk that get taller along x.
    rng, y0 = np.random.default_rng(seed), left + lanes * PITCH + 0.1
    i, more = ys > y0, np.clip((xs[None] - xs[0] - 2.0) / 9, 0, 1)
    hills = more * (.045 * np.maximum(waves(rng, .45)(xs[None], ys[i][:, None]) + .2, 0) + .006 * (1 + waves(rng, .12)(xs[None], ys[i][:, None])))
    floor[i] = np.maximum(floor[i], hills)
    junk = []
    for _ in range(int(14 * (width / 2 - y0) * (xs[-1] - xs[0]))):
        x, y, h = rng.uniform(xs[0], xs[-1]), rng.uniform(y0, width / 2), rng.uniform(.25, 1.0)
        h *= .024 * np.clip((x - xs[0] - 2.0) / 9, 0, 1)
        ground = floor[min(np.searchsorted(ys, y), len(ys) - 1), min(np.searchsorted(xs, x), len(xs) - 1)]
        junk.append(Piece("scrap", (x, y, ground + h / 2), (rng.uniform(.01, .10), rng.uniform(.01, .05), h / 2), rng.uniform(0, np.pi)))
    draw(junk, floor, ceiling, base, xs, ys)
    return dict(floor=floor, ceiling=ceiling, way=way, xs=xs, ys=ys, lane_y=lane_y, spots=spots, finish=finish,
                open_y=(y0 + .5, width / 2 - .5))


def ground_xml(g):
    """MuJoCo geoms and assets for the two height maps. The ceiling is a floor turned upside down."""
    mid, half = [(a[0] + a[-1]) / 2 for a in (g["xs"], g["ys"])], [(a[-1] - a[0]) / 2 for a in (g["xs"], g["ys"])]
    top, drop = float(g["floor"].max()), float(OPEN_SKY - g["ceiling"].min())
    rows, cols = g["floor"].shape
    geoms = (f'<geom name="floor" class="ground" type="hfield" hfield="floor" pos="{mid[0]} {mid[1]} 0"/>'
             f'<geom name="ceiling" type="hfield" hfield="ceiling" pos="{mid[0]} {mid[1]} {OPEN_SKY}" euler="{np.pi} 0 0" contype="4" conaffinity="8" friction="0.4 0.005 0.0001"/>')
    assets = "".join(f'<hfield name="{n}" nrow="{rows}" ncol="{cols}" size="{half[0]} {half[1]} {h} 0.05"/>' for n, h in (("floor", top), ("ceiling", drop)))
    data = np.concatenate([(g["floor"] / top).ravel(), ((OPEN_SKY - g["ceiling"])[::-1] / drop).ravel()])
    return geoms, assets, data
