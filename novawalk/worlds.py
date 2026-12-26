"""How the three worlds look: Mars, a warehouse and a jungle.

Everything in this file is decoration around the course. The robot can see it with its webcam, but it cannot touch it.
The obstacles themselves are in `terrain.py`.
"""
import numpy as np

from .robot import ROOT

TEXTURES = ROOT / "assets" / "textures"
ROOF = 0.34                                    # obstacles end here, so decoration can start here
LANE_EDGE = 0.56

LOOKS = dict(
    mars=dict(sky=(".93 .70 .54", ".42 .27 .27"), haze=".86 .60 .46 1", sun=".80 .68 .56", sun_dir="-.45 .55 -.62", ambient=".36 .33 .33",
              floor="mars_soil", repeat=1.1, shine=0),
    warehouse=dict(sky=(".60 .62 .65", ".34 .36 .39"), haze=".55 .57 .60 1", sun=".58 .58 .57", sun_dir="-.15 .30 -1", ambient=".42 .42 .43",
                   floor="concrete", repeat=.7, shine=.10),
    jungle=dict(sky=(".74 .78 .68", ".36 .44 .42"), haze=".62 .67 .56 1", sun=".74 .72 .64", sun_dir="-.35 .40 -.80", ambient=".34 .35 .32",
                floor="leaves", repeat=1.3, shine=0))

# What things are made of in each world.
SKIN = dict(soil=("mars_soil", "concrete", "mud"), **{k: ("mars_rock", "mars_rock", "moss_rock") for k in ("rock", "stone", "boulder", "slab", "tube")},
            **{k: ("bark",) * 3 for k in ("root", "branch", "stave", "trunk", "log", "stump")}, **{k: ("cardboard",) * 3 for k in ("carton", "box")},
            **{k: ("wood",) * 3 for k in ("slat", "pallet")}, step=("concrete",) * 3)


def materials(world):
    names = dict(mars=["mars_soil", "mars_rock"], warehouse=["concrete", "cardboard", "wood"], jungle=["leaves", "mud", "bark", "foliage", "moss_rock"])[world]
    look = LOOKS[world]
    out = [f'<texture name="{n}" type="cube" file="{TEXTURES / n}.png"/><material name="{n}" texture="{n}" specular="0.05"/>' for n in names]
    out += [f'<texture name="{n}_wrap" type="2d" file="{TEXTURES / n}.png"/><material name="{n}_wrap" texture="{n}_wrap" specular="0.05"/>' for n in names if n in PICTURE]
    if world != "warehouse":                                               # the lane itself: the same picture, laid flat on the ground
        n = SKIN["soil"][list(LOOKS).index(world)]
        out.append(f'<texture name="{n}_flat" type="2d" file="{TEXTURES / n}.png"/><material name="{n}_flat" texture="{n}_flat" specular="0" texrepeat="1.4 1.4" texuniform="true"/>')
    out.append(f'<texture name="ground" type="2d" file="{TEXTURES / look["floor"]}.png"/><material name="ground" texture="ground" specular="0" '
               f'texrepeat="{look["repeat"]} {look["repeat"]}" texuniform="true" reflectance="{look["shine"]}"/>')
    return "".join(out)


def stone(rng, half, points=46, rough=.22):
    """The corners of a random stone that fits in a box. MuJoCo wraps a skin around them."""
    k = np.arange(points) + .5
    phi, theta = np.arccos(1 - 2 * k / points), np.pi * (1 + 5 ** .5) * k
    v = np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], 1)
    v = v / np.abs(v).max(1, keepdims=True) * .45 + v * .55                   # between a ball and a block
    waves = rng.normal(size=(4, 3)) * 1.8
    v = v * (1 + rough * np.sin(v @ waves.T + rng.uniform(0, 6, 4)).mean(1, keepdims=True) * 2 + rng.normal(0, .04, (points, 1)))
    low, high = v.min(0), v.max(0)
    return ((v - low) / (high - low) * 2 - 1) * np.asarray(half)


def mesh(name, corners):
    return f'<mesh name="{name}" vertex="{" ".join("%.4f" % c for c in np.ravel(corners))}"/>'


PICTURE = dict(wood=.45, cardboard=.40, bark=.35, foliage=.45, concrete=1.4, moss_rock=.4, mars_rock=.5)       # how many meters one picture covers


def turn(euler):
    (a, b, c), (d, e, f) = np.cos(euler), np.sin(euler)
    return np.array([[1, 0, 0], [0, a, -d], [0, d, a]]) @ np.array([[b, 0, e], [0, 1, 0], [-e, 0, b]]) @ np.array([[c, -f, 0], [f, c, 0], [0, 0, 1]])


def triangles(kind, size):
    """A simple shape as (corners, normals, positions in the picture, triangles)."""
    if kind == "box":
        v, n, t = [], [], []
        for axis in range(3):
            a, b = (axis + 1) % 3, (axis + 2) % 3
            for side in (-1, 1):
                for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                    p = np.zeros(3)
                    p[axis], p[a], p[b] = side * size[axis], i * size[a], j * size[b]
                    v.append(p)
                    n.append(np.eye(3)[axis] * side)
                    t.append((p[a], p[b]) if size[a] < size[b] else (p[b], p[a]))          # the grain follows the long side
        faces = np.array([[(k, k + 1, k + 2), (k, k + 2, k + 3)] if k // 4 % 2 else [(k, k + 2, k + 1), (k, k + 3, k + 2)] for k in range(0, 24, 4)]).reshape(-1, 3)
        return np.array(v), np.array(n), np.array(t), faces
    round_, r = 8 if max(size) < .05 or kind == "ellipsoid" and max(size) < .2 else 14, size[0]
    if kind == "cylinder":                                                               # rings of (distance from the axis, height, normal outward, normal up)
        rings = [(0, -size[1], 0, -1), (r, -size[1], 0, -1), (r, -size[1], 1, 0), (r, size[1], 1, 0), (r, size[1], 0, 1), (0, size[1], 0, 1)]
    else:
        up = np.linspace(-np.pi / 2, np.pi / 2, round_ // 2 + 1 + (kind == "capsule") * (round_ // 2 % 2))
        rings = [(np.cos(a), np.sin(a), np.cos(a), np.sin(a)) for a in up]
        if kind == "capsule":
            rings = [(r * c, r * h + np.sign(k - len(up) / 2 + .5) * size[1], c, h) for k, (c, h, _, _) in enumerate(rings)]
    a = np.linspace(0, 2 * np.pi, round_ + 1)
    v = np.array([[(q * np.cos(b), q * np.sin(b), h) for b in a] for q, h, _, _ in rings])
    n = np.array([[(o * np.cos(b), o * np.sin(b), u) for b in a] for _, _, o, u in rings])
    if kind == "ellipsoid":
        v, n = v * size, n / size
    t = np.stack([np.broadcast_to(a * (r if kind != "ellipsoid" else max(size) * .7), v.shape[:2]), v[..., 2] + v[..., 0] * (np.abs(n[..., 2]) > .7)], -1)
    k = np.arange(v.shape[0] * v.shape[1]).reshape(v.shape[:2])
    p, q, x, y = (k[i].ravel() for i in ((slice(-1), slice(-1)), (slice(-1), slice(1, None)), (slice(1, None), slice(1, None)), (slice(1, None), slice(-1))))
    faces = np.concatenate([np.stack([p, q, x], 1), np.stack([p, x, y], 1)])
    v, corner = v.reshape(-1, 3), lambda f, i, j: v[f[:, i]] - v[f[:, j]]
    faces = faces[np.linalg.norm(np.cross(corner(faces, 1, 0), corner(faces, 2, 0)), axis=1) > 1e-12]
    n = n.reshape(-1, 3)
    return v, n / np.linalg.norm(n, axis=1, keepdims=True), t.reshape(-1, 2), faces


class Scene:
    """Collects decoration as MuJoCo XML. `merged` glues shapes that look the same into one big mesh, which is much faster to draw."""
    def __init__(self, seed, merged=True):
        self.rng, self.merged, self.shapes, self.geoms, self.assets = np.random.default_rng(seed), merged, {}, [], []

    def add(self, kind, pos, size, rgba=None, material=None, euler=(0, 0, 0), extra=""):
        self.put(kind, pos, size, rgba, material, turn(euler), extra)

    def rod(self, a, b, r, kind="cylinder", rgba=None, material=None):
        a, b = np.asarray(a, float), np.asarray(b, float)
        z = (b - a) / np.linalg.norm(b - a)
        x = np.cross(z, np.eye(3)[np.argmin(abs(z))])
        x /= np.linalg.norm(x)
        self.put(kind, (a + b) / 2, (r, np.linalg.norm(b - a) / 2), rgba, material, np.stack([x, np.cross(z, x), z], 1))

    def put(self, kind, pos, size, rgba, material, rotation, extra=""):
        f = lambda v: " ".join("%.4f" % c for c in v)
        color = (*rgba, 1)[:4] if rgba else (1, 1, 1, 1)
        if self.merged and kind not in ("mesh", "hfield") and color[3] == 1:
            if material is None and color[1] > color[0] * 1.15:                          # nearly the same green counts as the same
                color = tuple(round(round(c / .06) * .06, 2) for c in color[:3]) + (1,)
            if kind == "sphere":
                kind, size = "ellipsoid", (size[0],) * 3
            self.shapes.setdefault((material, color), []).append((kind, np.asarray(pos, float), np.asarray(size, float), rotation))
            return
        paint = (f'material="{material}" ' if material else "") + (f'rgba="{f(color)}"' if rgba else "")
        size = "" if size is None else f'size="{f(size)}"'
        self.geoms.append(f'<geom class="scenery" type="{kind}" pos="{f(pos)}" {size} xyaxes="{f((*rotation[:, 0], *rotation[:, 1]))}" {paint} {extra}/>')

    def glue(self):
        """Write one mesh for every material and color."""
        text = lambda a, form: " ".join([form % c for c in np.ravel(a).tolist()])
        for i, ((material, color), shapes) in enumerate(self.shapes.items()):
            v, n, t, f, count = [], [], [], [], 0
            for kind, pos, size, R in shapes:
                a, b, c, d = triangles(kind, size)
                v.append(a @ R.T + pos)
                n.append(b @ R.T)
                t.append(c / PICTURE.get(material, 1) + pos[:2])                             # not every board gets the same part of the picture
                f.append(d + count)
                count += len(a)
            self.assets.append(f'<mesh name="glued{i}" inertia="shell" vertex="{text(np.concatenate(v), "%.4f")}" normal="{text(np.concatenate(n), "%.2f")}" '
                               f'texcoord="{text(np.concatenate(t), "%.3f")}" face="{text(np.concatenate(f), "%d")}"/>')
            look = f'material="{material + "_wrap" if material in PICTURE else material}"' if material else ""
            self.geoms.append(f'<geom class="scenery" type="mesh" mesh="glued{i}" {look} rgba="{text(color, "%.3f")}"/>')

    def stones(self, kinds, sizes, material):
        """Prepare a few stones. Returns a function that puts one of them somewhere."""
        names = []
        for i in range(kinds):
            for s in sizes:
                n = f"stone_{len(names)}_{material}"
                self.assets.append(mesh(n, stone(self.rng, s * self.rng.uniform((.8, .6, .45), (1.3, 1.0, .85)))))
                names.append((s, n))

        def put(x, y, z, size):
            near = min(sizes, key=lambda s: abs(s - size))
            n = self.rng.choice([n for s, n in names if s == near])
            self.add("mesh", (x, y, z + near * .25), None, material=material, euler=(0, 0, self.rng.uniform(0, 6.28)), extra=f'mesh="{n}"')
        return put

    def hill(self, x0, half, material, wide=.75, cell=.03):
        """A rocky hill on top of a tunnel that starts at x0. It leaves the way in and the way out free."""
        long, bumps = 2 * half, clouds(self.rng, .12, 2)
        for name, y, base, more in (("top", np.arange(-.50, .501, cell), ROOF - .005, 0), ("left", np.arange(.50, .50 + wide, cell), 0, .45), ("right", np.arange(-.50 - wide, -.499, cell), 0, .45)):
            x = np.arange(-more, long + more + cell / 2, cell)
            xx, yy = np.meshgrid(x, y)
            out = np.clip((np.abs(yy) - .50) / wide, 0, 1)
            h = (ROOF + .01 + .10 * (1 - (yy / .55) ** 2).clip(0) * np.sin(np.pi * np.clip(xx / long, .08, .92)) + .03 * bumps(xx, yy)) * (1 - out) ** 1.4
            if more:                                                       # the hill also ends slowly in front of the tunnel and behind it
                h = h * np.clip((np.minimum(xx, long - xx) + more) / more, 0, 1) ** .8
            h = np.clip(h, base + .002, None)
            low, high, n = float(h.min()), float(h.max()), f"hill_{name}_{len(self.assets)}"
            size = (x[-1] - x[0]) / 2, (y[-1] - y[0]) / 2
            self.assets.append(f'<hfield name="{n}" nrow="{len(y)}" ncol="{len(x)}" size="{size[0]:.4f} {size[1]:.4f} {high - low + 1e-4:.5f} {max(.002, low - base):.4f}" '
                               f'elevation="{" ".join("%.4f" % v for v in h[::-1].ravel())}"/>')
            self.add("hfield", (x0 + x[0] + size[0], (y[0] + y[-1]) / 2, low), None, material=material, extra=f'hfield="{n}"')

    def hills(self, finish, height, size=22.0, n=150):
        """Land around the lane. `height(x, y)` can be below zero: then the flat ground shows."""
        long = finish / 2 + size
        x, y = np.linspace(-long, long, n) + finish / 2, np.linspace(-size, size, n)
        h = height(*np.meshgrid(x, y))
        low, high = -.30, float(h.max())
        h = (np.clip(h, low, high) - low) / (high - low)
        self.assets.append(f'<hfield name="land" nrow="{n}" ncol="{n}" size="{long:.3f} {size} {high - low:.4f} 0.01" elevation="{" ".join("%.4f" % v for v in h[::-1].ravel())}"/>')
        self.add("hfield", (finish / 2, 0, low), None, material="ground", extra='hfield="land"')


def flags(s, finish):
    """Two small flags mark the finish."""
    for side in (-1, 1):
        s.rod((finish, side * .60, .05), (finish, side * .60, .62), .006, rgba=(.75, .75, .75))
        s.add("box", (finish + .07, side * .60, .57), (.065, .002, .042), (.78, .20, .07))


def clouds(rng, scale, layers=3):
    """Smooth random hills made of a few waves."""
    k, p = [], []
    for o in range(layers):
        for _ in range(5):
            a = rng.uniform(0, np.pi * 2)
            k.append((np.cos(a) * 2 ** o / scale, np.sin(a) * 2 ** o / scale, .5 ** o))
            p.append(rng.uniform(0, 6.28))
    return lambda x, y: sum(w * np.sin(a * x + b * y + q) for (a, b, w), q in zip(k, p)) / 4


def beside(x, y, finish):
    """Distance from the lane."""
    return np.hypot(np.maximum(0, np.maximum(-1.2 - x, x - finish - 1.0)), np.maximum(0, np.abs(y) - LANE_EDGE))


def mars(s, pieces, finish):
    rng, dunes, small = s.rng, clouds(s.rng, 2.6), clouds(s.rng, .7, 2)
    ridge = clouds(rng, 6.0, 4)
    craters = [(rng.uniform(-3, finish + 3), side * rng.uniform(2.6, 7), rng.uniform(.5, 1.5)) for side in (-1, 1) for _ in range(4)]

    def height(x, y):
        d = beside(x, y, finish)
        h = np.clip(d / 3, 0, 1) * (.26 * dunes(x, y) + .05 * small(x, y) + .06)
        for cx, cy, r in craters:
            q = np.hypot(x - cx, y - cy) / r
            h += r * (.16 * np.exp(-((q - 1) / .22) ** 2) - .10 * np.exp(-(q / .7) ** 4)) * np.clip(d / 1.5, 0, 1)
        far = np.clip((d - 10) / 9, 0, 1) ** 1.5
        return h + far * (2.6 + 2.2 * ridge(x, y)) - .03 * (d <= 0)
    s.hills(finish, height)
    put = s.stones(6, (.05, .12, .28, .6), "mars_rock")
    for _ in range(230):
        far = rng.random() ** 2.2
        x, y, size = rng.uniform(-4, finish + 5), rng.choice([-1, 1]) * (.66 + far * 11), .04 + rng.random() ** 2 * (.10 + .8 * far)
        if abs(y) - size > .58:
            put(x, y, max(0, float(height(x, y))), size)
    # The colony: domes with airlocks, solar panels, a radio mast, a rover and a crashed lander.
    white, grey, dark = (.80, .78, .75), (.46, .46, .48), (.10, .10, .12)
    for x, y, r in ((1.0, 5.6, 1.2), (finish * .55, 7.2, 1.7), (finish + 1, 6.0, 1.1), (3.0, -7.5, 1.4)):
        z = max(0, float(height(x, y)))
        s.add("ellipsoid", (x, y, z), (r, r, r * .85), white)
        s.rod((x, y, z + .2 * r), (x, y - np.sign(y) * 1.5 * r, z + .2 * r), .30 * r, rgba=white)
        s.rod((x, y - np.sign(y) * 1.42 * r, z + .2 * r), (x, y - np.sign(y) * 1.53 * r, z + .2 * r), .22 * r, rgba=grey)
        for a in np.arange(0, 6.28, 6.28 / 10):
            s.add("box", (x + .93 * r * np.cos(a), y + .93 * r * np.sin(a), z + .32 * r), (.03, .11 * r, .06 * r), dark, euler=(0, 0, a))
    for i in range(5):
        x, y = finish * .22 + i * 1.0, 3.3
        z = max(0, float(height(x, y)))
        s.rod((x, y, z), (x, y, z + .5), .02, rgba=grey)
        s.add("box", (x, y, z + .55), (.42, .30, .012), (.10, .09, .16), euler=(.6, rng.uniform(-.15, .15), 0))
    x, y = finish * .8, -3.2
    z = max(0, float(height(x, y)))
    s.rod((x, y, z), (x, y, z + 3.0), .025, rgba=grey)
    s.add("ellipsoid", (x, y, z + 2.6), (.34, .34, .07), white, euler=(1.0, 0, .4))
    x, y = finish * .42, -2.5                                              # the rover
    z = max(.02, float(height(x, y)))
    s.add("box", (x, y, z + .34), (.36, .22, .08), white)
    s.add("box", (x - .1, y, z + .45), (.30, .28, .012), (.10, .09, .16))
    s.rod((x + .28, y, z + .4), (x + .28, y, z + .82), .02, rgba=grey)
    s.add("box", (x + .30, y, z + .85), (.05, .09, .04), white)
    for i in (-1, 0, 1):
        for side in (-1, 1):
            s.rod((x + .30 * i, y + side * .24, z + .10), (x + .30 * i, y + side * .34, z + .10), .105, rgba=dark)
            s.rod((x + .30 * i, y + side * .24, z + .10), (x, y + side * .22, z + .30), .014, rgba=grey)
    x, y, z = finish * .66, -5.6, .55                                      # the lander
    s.rod((x, y, z), (x + 2.6, y - .8, z + .9), .62, rgba=white)
    s.add("ellipsoid", (x + 2.6, y - .8, z + .9), (.62, .62, .62), dark)
    for a in range(3):
        s.rod((x + .5, y, z), (x + .2 * a, y + 1.1 * np.cos(2.1 * a), z + 1.1 * np.sin(2.1 * a)), .05, rgba=grey)
    for p in pieces:
        c, h = np.array(p.pos), p.half
        if p.kind == "tube":                                               # the hill that the lava tube runs through
            s.hill(c[0], h[0], "mars_soil_flat")
            for _ in range(26):
                t, y = rng.uniform(.05, 2 * h[0] - .05), rng.uniform(-1.0, 1.0)
                put(c[0] + t, y, ROOF + .03 if abs(y) < .5 else .36 * max(0, 1.1 - abs(y)) / .6 - .02, rng.choice([.05, .12]))
            for x, side in [(x, side) for x in (c[0] - .06, c[0] + 2 * h[0] + .06) for side in (-1, 1)]:         # rocks at both mouths
                put(x, side * .66, .10, .28)
                put(x + .02, side * .60, .26, .12)
        elif p.kind == "slab":                                             # the boulders that hold it up
            for side in (-1, 1):
                put(c[0] + rng.uniform(-.04, .04), side * rng.uniform(.70, .76), .06, .28)
    flags(s, finish)


def warehouse(s, pieces, finish):
    rng, grey, orange, dark = s.rng, (.50, .51, .53), (.80, .27, .08), (.13, .13, .14)
    long = finish / 2 + 5
    for side in (-1, 1):
        s.add("box", (finish / 2, side * 7.6, 2.6), (long, .05, 2.6), (.62, .63, .64))
        for x in np.arange(-4, finish + 5, 2.4):
            s.add("box", (x, side * 7.5, 2.6), (.07, .07, 2.6), (.46, .47, .49))
    for x in (-4.95, finish + 4.95):
        s.add("box", (x, 0, 2.6), (.05, 7.6, 2.6), (.62, .63, .64))
    s.add("box", (finish + 4.88, 0, 1.4), (.03, 1.5, 1.4), (.42, .43, .45))          # the loading door
    for z in np.arange(.2, 2.7, .28):
        s.add("box", (finish + 4.84, 0, z), (.02, 1.5, .012), (.33, .34, .36))
    for y in (-.66, .66):
        s.add("box", (finish / 2, y, .0006), (finish / 2 + 1.4, .025, .0006), (.86, .86, .84))      # lines on the floor
    for side in (-1, 1):                                                   # pallet racks
        for row, far in enumerate((1.75, 4.6)):
            for x in np.arange(-2.6, finish + 2.6, 1.7):
                for dx in (0, 1.7):
                    for dy in (-.36, .36):
                        s.add("box", (x + dx, side * far + dy, 1.35), (.022, .022, 1.35), grey)
                for level, z in enumerate((.12, .95, 1.78, 2.6)):
                    for dy in (-.36, .36):
                        s.add("box", (x + .85, side * far + dy, z), (.85, .016, .035), orange)
                    if rng.random() < .14:
                        continue
                    for k in range(2):                                     # a pallet with cartons
                        cx, cz = x + .45 + .82 * k, z + .035
                        s.add("box", (cx, side * far, cz + .045), (.34, .34, .012), material="wood")
                        for dy in (-.28, 0, .28):
                            s.add("box", (cx, side * far + dy, cz + .018), (.34, .035, .018), material="wood")
                        for i in range(int(rng.integers(1, 5))):
                            w, d, t = rng.uniform(.10, .16), rng.uniform(.10, .16), rng.uniform(.07, .13 if i < 2 else .10)
                            px, py = ((-.17, -.17), (.17, .16), (-.17, .17), (.17, -.17))[i]
                            s.add("box", (cx + px, side * far + py, cz + .057 + t), (w, d, t), material="cardboard", euler=(0, 0, rng.normal(0, .06)))
                            s.add("box", (cx + px, side * far + py, cz + .058 + 2 * t), (w, .018, .001), (.78, .70, .58))
    for x in np.arange(-3, finish + 4, 2.6):                               # lamps
        s.add("box", (x, 0, 4.4), (.65, .09, .03), (1, 1, .97), extra='material="glow"')
        s.rod((x, 0, 4.43), (x, 0, 5.2), .01, rgba=dark)
    x, y = finish * .5, 1.02                                               # a forklift is parked beside the lane
    x += .4
    s.add("box", (x, y + .10, .26), (.34, .18, .13), orange)
    s.add("box", (x - .22, y + .10, .44), (.12, .17, .08), dark)
    for dx in (-.30, .16):
        for dy in (-.1, .28):
            s.rod((x + dx, y + dy, .75), (x + dx, y + dy, .3), .012, rgba=dark)
    s.add("box", (x - .07, y + .09, .76), (.27, .21, .012), dark)
    for dy in (-.02, .22):
        s.add("box", (x + .40, y + dy, .50), (.015, .015, .50), grey)
        s.add("box", (x + .62, y + dy, .05), (.22, .025, .008), grey)
    for dx in (-.22, .22):
        for dy in (-.10, .30):
            s.rod((x + dx, y + dy - .03, .10), (x + dx, y + dy + .03, .10), .10, rgba=dark)
    for p in pieces:
        c, h = np.array(p.pos), p.half
        if p.kind == "roof":                                               # a conveyor belt runs over the tunnel
            s.add("box", (c[0], 0, ROOF + .035), (h[0] + .25, .30, .02), dark)
            for side in (-1, 1):
                s.add("box", (c[0], side * .32, ROOF + .045), (h[0] + .25, .02, .045), grey)
            for t in np.arange(-h[0] - .1, h[0] + .1, .34):
                w = rng.uniform(.08, .13)
                s.add("box", (c[0] + t, rng.uniform(-.1, .1), ROOF + .055 + w * .8), (w, w, w * .8), material="cardboard", euler=(0, 0, rng.uniform(-.4, .4)))
        elif p.kind == "frame":                                            # the machine under the belt: a steel panel with ribs and bolts
            for t in np.arange(-h[0] + .06, h[0], .16):
                s.add("box", (c[0] + t, c[1], .17), (.008, h[1] + .002, .165), (.24, .27, .30))
            s.add("box", (c[0], np.sign(c[1]) * .50, .30), (h[0] + .02, .02, .03), (.80, .27, .08))
        elif p.kind == "door":                                             # the rest of the rolling door, its rails and its drum
            for side in (-1, 1):
                s.add("box", (c[0], side * .585, .50), (.035, .03, .50), grey)
            up = np.array([0, -np.sin(p.roll), np.cos(p.roll)])
            for t in np.arange(-h[2] + .02, h[2] + .34, .045):
                s.add("box", c + up * t, (h[0] + (.004 if t < h[2] else -.006), .53, .019), (.56, .58, .60, .3 if s.see_through else 1), euler=(p.roll, 0, p.yaw))
            s.rod((c[0], -.62, .95), (c[0], .62, .95), .07, rgba=grey)
        elif p.kind == "barrel":
            for z in (.02, .13, .25, .37):
                s.add("cylinder", (c[0], c[1], z), (h[0] + .004, .006), (.10, .21, .34))
            s.add("cylinder", (c[0], c[1], 2 * h[2]), (h[0] * .92, .002), (.20, .32, .46))
        elif p.kind == "box":                                              # tape
            s.add("box", (c[0], c[1], c[2]), (h[0] + .0008, .016, h[2] + .0008), (.74, .64, .50), euler=(0, 0, p.yaw))
        elif p.kind == "ramp":                                             # grip strips on the dock plate
            along = np.array([np.cos(p.pitch), 0, np.sin(p.pitch)])
            for t in np.arange(-h[0] + .04, h[0] - .02, .06):
                s.add("box", c + along * t + np.array([-np.sin(p.pitch), 0, np.cos(p.pitch)]) * h[2], (.006, .49, .0008), dark, euler=(0, -p.pitch, 0))
        elif p.kind == "step":                                             # concrete with a worn steel edge
            high, low = p.corners[6], p.corners[8]                            # the sloped front, see loading_dock()
            out = high - low
            s.add("box", (c[0], 0, 2 * h[2]), (h[0], .5, .0003), material="concrete")
            s.add("box", (c[0] + (low[0] + high[0]) / 2, 0, c[2] + (low[2] + high[2]) / 2), (np.hypot(out[0], out[2]) / 2, .5, .0003), material="concrete", euler=(0, -np.arctan2(out[2], out[0]), 0))
            s.add("box", (c[0] - h[0] + .008, 0, 2 * h[2] + .0004), (.008, .5, .0004), (.36, .37, .39))


def jungle(s, pieces, finish):
    rng, land, small = s.rng, clouds(s.rng, 2.4), clouds(s.rng, .6, 2)

    def height(x, y):
        d = beside(x, y, finish)
        return np.clip(d / 2.5, 0, 1) * (.22 * land(x, y) + .05 * small(x, y) + .10) + np.clip((d - 7) / 10, 0, 1) * 2.4 - .03 * (d <= 0)
    s.hills(finish, height, size=16)
    put = s.stones(5, (.06, .14, .30), "moss_rock")
    z_at = lambda x, y: max(0.0, float(height(x, y)))
    for _ in range(110):
        x, y, size = rng.uniform(-3, finish + 4), rng.choice([-1, 1]) * (.68 + rng.random() ** 1.6 * 7), .04 + .26 * rng.random() ** 2.5
        if abs(y) - size > .57:
            put(x, y, z_at(x, y), size)

    def tree(x, y, r):
        z, tall, lean = z_at(x, y), rng.uniform(4.5, 7.5), rng.normal(0, .25, 2)
        top = np.array([x + lean[0], y + lean[1], z + tall])
        s.rod((x, y, z - .1), top, r, material="bark")
        for a in rng.uniform(0, 6.28, 6):                                  # roots, and branches with leaves
            s.rod((x, y, z + 2.2 * r), (x + 3.2 * r * np.cos(a), y + 3.2 * r * np.sin(a), z - .02), r * .38, "capsule", material="bark")
        for a in rng.uniform(0, 6.28, 5):
            b = top + [rng.uniform(.6, 1.5) * np.cos(a), rng.uniform(.6, 1.5) * np.sin(a), rng.uniform(-1.4, .5)]
            s.rod(top - [0, 0, rng.uniform(.3, 1.6)], b, r * .25, material="bark")
            s.add("ellipsoid", b, (rng.uniform(.6, 1.1), rng.uniform(.6, 1.1), rng.uniform(.25, .45)), material="foliage", euler=(*rng.uniform(-.3, .3, 2), 0))

    def fern(x, y, size):
        z = z_at(x, y)
        for a in np.arange(0, 6.28, 6.28 / 9) + rng.uniform(0, .6):
            up, l = rng.uniform(.35, .95), size * rng.uniform(.7, 1.1)
            c = (x + l * np.cos(up) * np.cos(a), y + l * np.cos(up) * np.sin(a), z + l * np.sin(up))
            tint = rng.uniform(.75, 1.15)
            s.add("ellipsoid", c, (l, l * .17, .006), (.33 * tint, .41 * tint, .17 * tint), euler=(0, -up, a))
    for _ in range(46):
        tree(rng.uniform(-4, finish + 5), rng.choice([-1, 1]) * (1.35 + rng.random() * 8.5), rng.uniform(.06, .17))
    for _ in range(12):                                                    # the end of the clearing
        tree(finish + rng.uniform(3.2, 7), rng.uniform(-3, 3), rng.uniform(.08, .16))
        tree(-rng.uniform(2.8, 6), rng.uniform(-3, 3), rng.uniform(.08, .16))
    for _ in range(170):
        size = rng.uniform(.07, .19)
        fern(rng.uniform(-2.5, finish + 3.5), rng.choice([-1, 1]) * (.62 + size + rng.random() ** 1.7 * 5), size)
    for _ in range(150):                                                   # bushes, small ones near the lane and big ones far away
        far = rng.random() ** 1.5
        x, y, q = rng.uniform(-6, finish + 7), rng.choice([-1, 1]) * (1.0 + 10 * far), .10 + .9 * far * rng.uniform(.6, 1)
        if abs(y) - 1.4 * q > .60:
            for _ in range(3):
                s.add("ellipsoid", (x + rng.normal(0, .5 * q), y + rng.normal(0, .3 * q), z_at(x, y) + .45 * q), q * rng.uniform((.6, .6, .4), (1.1, 1.1, .8)), material="foliage", euler=(*rng.uniform(-.3, .3, 2), rng.uniform(0, 3)))
    for x in np.arange(-12, finish + 12, 1.5):                              # the forest behind it
        for side in (-1, 1):
            y, q = side * rng.uniform(11, 14), rng.uniform(1.4, 2.4)
            s.add("ellipsoid", (x, y, z_at(x, y) + q * .7), (q, q, q * 1.3), material="foliage")
    for y in np.arange(-11, 12, 1.6):
        for x in (-11 + rng.uniform(-1, 1), finish + 11 + rng.uniform(-1, 1)):
            q = rng.uniform(1.4, 2.4)
            s.add("ellipsoid", (x, y, q * .9), (q, q, q * 1.4), material="foliage")
    for _ in range(9):                                                     # vines between the trees
        x, side = rng.uniform(0, finish), rng.choice([-1, 1])
        s.rod((x, side * 1.3, 3.6), (x + rng.uniform(-.3, .3), side * rng.uniform(1.0, 1.3), rng.uniform(.8, 1.5)), .009, material="bark")
    # The rescue camp behind the finish line: a tent, a backpack and a beacon.
    x, orange = finish + 1.55, (.62, .27, .10)
    s.assets.append(mesh("tent", [(-.45, -.40, 0), (-.45, .40, 0), (.45, -.40, 0), (.45, .40, 0), (-.45, 0, .55), (.45, 0, .55)]))
    s.add("mesh", (x + .3, .28, -.01), None, orange, euler=(0, 0, .5), extra='mesh="tent"')
    s.assets.append(mesh("door", [(0, -.24, 0), (0, .24, 0), (0, 0, .44), (-.004, -.24, 0), (-.004, .24, 0), (-.004, 0, .44)]))
    s.add("mesh", (x + .3 - .452 * np.cos(.5), .28 - .452 * np.sin(.5), -.01), None, (.05, .05, .045), euler=(0, 0, .5), extra='mesh="door"')      # the way in
    s.add("ellipsoid", (x - .25, -.30, .10), (.09, .07, .13), (.72, .16, .10))
    s.add("box", (x - .33, -.30, .07), (.03, .05, .05), (.55, .10, .08))
    s.rod((x - .1, -.62, 0), (x - .1, -.62, .75), .012, rgba=(.6, .6, .6))
    s.add("sphere", (x - .1, -.62, .78), (.045,), (1, .35, .15), extra='material="glow"')
    for p in pieces:
        c, h = np.array(p.pos), p.half
        if p.kind == "stave":                                              # thick bark outside, light wood where the trunk was cut
            u, low = np.array([np.cos(p.yaw), np.sin(p.yaw), 0]), [q for q in pieces if q.kind == "stave" and q.yaw == p.yaw]
            middle = np.mean([low[0].pos, low[-1].pos], 0)
            top = max(q.pos[2] for q in low)
            center = np.array([middle[0], middle[1], top - (np.hypot(low[0].pos[0] - low[-1].pos[0], low[0].pos[1] - low[-1].pos[1]) / 2) ** 2 / (2 * (top - middle[2])) - (top - middle[2]) / 2])
            away = (c - center) / np.linalg.norm(c - center)
            for a, b in ((0, .030), (.5, .036)):
                turn = a * np.pi / 17
                d = away * np.cos(turn) + np.cross(u, away) * np.sin(turn)
                o = c + d * b
                s.rod(o - u * (h[1] + .042), o + u * (h[1] + .042), .044 + .006 * rng.random(), material="bark")
                s.rod(c - u * (h[1] + .038), c + u * (h[1] + .038), h[0], rgba=(.60, .46, .31))
            if p.overhead and rng.random() < .5 and not s.see_through:     # moss
                o = c + away * .07 + u * rng.uniform(-.7, .7) * h[1]
                s.add("ellipsoid", o, (rng.uniform(.06, .12), .05, .018), material="foliage")
        elif p.kind == "trunk":                                            # the tree goes on beside the lane: roots on one side, a crown on the other
            u = np.array([np.cos(p.yaw) * np.cos(p.roll), np.sin(p.yaw) * np.cos(p.roll), np.sin(p.roll)])
            side = 1 if u[2] * u[1] > 0 else -1                            # the higher end
            u = u * (1 if u[1] > 0 else -1)
            s.rod(c + u * side * .8, c + u * side * 2.1 + [0, 0, .25], h[0] * .92, material="bark")
            low = c - u * side * .85
            put(low[0], low[1] - side * .14, 0, .30)
            for a in rng.uniform(0, 6.28, 6):
                s.rod(low, low + [.18 * np.cos(a), -side * .12, .18 * np.sin(a)], h[0] * .3, "capsule", material="bark")
            for t in rng.uniform(-.45, .45, 4):                            # moss on top
                s.add("ellipsoid", c + u * t + [0, 0, h[0] * .88], (h[0] * .8, .10, .018), material="foliage")
            for t in rng.uniform(-.42, .42, 3):                            # short vines hang on the higher side
                s.rod(c + u * t - [h[0] * .9, 0, 0], c + u * t - [h[0] * 1.05, 0, rng.uniform(.03, .08)], .003, rgba=(.25, .33, .13))
        elif p.kind in ("log", "stump"):                                   # the cut faces, and some moss
            if p.kind == "stump":
                s.add("cylinder", (c[0], c[1], c[2] + h[2]), (h[0] * .93, .002), (.62, .47, .31))
                for a in rng.uniform(0, 6.28, 4):
                    out = np.array([np.cos(a), np.sin(a) * np.sign(c[1]) if abs(c[1]) > .3 else .3 * np.sin(a), 0])
                    s.rod((c[0], c[1], .06), c * [1, 1, 0] + out * h[0] * 1.35 + [0, 0, .005], h[0] * .28, "capsule", material="bark")
            else:
                u = np.array([np.cos(p.yaw), np.sin(p.yaw), 0])
                s.add("ellipsoid", c + u * rng.uniform(-.3, .3) * h[1] + [0, 0, h[0] * .85], (.05, .07, .016), material="foliage")
    flags(s, finish)


def dress(world, seed, pieces, finish, see_through=False, merged=True):
    """Returns (assets, geoms): the look of a course. `see_through` leaves out what would hide the robot."""
    s = Scene(seed or 0, merged)
    s.see_through = see_through
    pieces = [p for p in pieces if not (see_through and p.kind in ("roof", "tube"))]
    dict(mars=mars, warehouse=warehouse, jungle=jungle)[world](s, pieces, finish)
    s.glue()
    glow = '<material name="glow" emission="1"/>'
    return materials(world) + glow + "".join(s.assets), "\n".join(s.geoms)
