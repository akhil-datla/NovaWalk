"""Paint the ground, rock, wood and cardboard pictures in assets/textures. Everything is computed, nothing is downloaded.

    python tools/build_textures.py
"""
from pathlib import Path

import numpy as np
from PIL import Image

OUT, N = Path(__file__).resolve().parents[1] / "assets" / "textures", 512
rng = np.random.default_rng(7)


def noise(cells_y, cells_x=None, octaves=5, fade=.55):
    """Smooth random clouds from 0 to 1 that repeat without a seam."""
    out, total = np.zeros((N, N)), 0
    for o in range(octaves):
        a, b = cells_y * 2 ** o, (cells_x or cells_y) * 2 ** o
        if max(a, b) > N // 2:
            break
        g = rng.random((a, b))
        y, x = np.arange(N) / N * a, np.arange(N) / N * b
        i, j = y.astype(int), x.astype(int)
        s = lambda t: t * t * (3 - 2 * t)
        u, v = s(y - i)[:, None], s(x - j)[None]
        i2, j2 = (i + 1) % a, (j + 1) % b
        g = (g[np.ix_(i, j)] * (1 - v) + g[np.ix_(i, j2)] * v) * (1 - u) + (g[np.ix_(i2, j)] * (1 - v) + g[np.ix_(i2, j2)] * v) * u
        out, total = out + g * fade ** o, total + fade ** o
    out /= total
    return (out - out.min()) / (out.max() - out.min())


def shade(h, strength):
    """Light from one side, so that bumps look like bumps."""
    return 1 + strength * np.clip((h - np.roll(h, 3, 0)) + (h - np.roll(h, 3, 1)), -.5, .5)


def paint(name, t, colors, light=1.0):
    """`t` from 0 to 1 picks a color between the given ones."""
    c = np.array(colors, float)
    t = np.clip(t, 0, 1) * (len(c) - 1)
    i = np.minimum(t.astype(int), len(c) - 2)
    rgb = c[i] + (c[i + 1] - c[i]) * (t - i)[..., None]
    rgb = np.clip(rgb * (light[..., None] if np.ndim(light) else light), 0, 255).astype(np.uint8)
    OUT.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).quantize(96).save(OUT / f"{name}.png", optimize=True)
    print(f"{name:12s} {(OUT / f'{name}.png').stat().st_size / 1000:.0f} kB")


def pebbles(count, small, large):
    """Round little stones, as a height picture. They wrap around the edges."""
    h = np.zeros((N, N))
    y, x = np.mgrid[:N, :N]
    for _ in range(count):
        r, cy, cx = rng.uniform(small, large), *rng.uniform(0, N, 2)
        dy, dx = (y - cy + N / 2) % N - N / 2, (x - cx + N / 2) % N - N / 2
        h = np.maximum(h, np.clip(1 - (dx ** 2 + (dy * rng.uniform(1, 1.6)) ** 2) / r ** 2, 0, 1) ** .5 * r / large)
    return h


if __name__ == "__main__":
    dunes, grain, stones = noise(4), noise(64, octaves=3), pebbles(260, 1.5, 7)
    ripples = .5 + .5 * np.sin(2 * np.pi * (np.arange(N)[:, None] / N * 14 + 1.1 * noise(3, octaves=3)))
    paint("mars_soil", .55 * dunes + .25 * grain + .2 * ripples, [(112, 68, 50), (146, 95, 70), (172, 120, 90)],
          shade(.6 * grain + .9 * stones + .25 * ripples, .8))
    paint("mars_rock", .6 * noise(5) + .4 * grain, [(58, 42, 37), (100, 72, 61), (134, 102, 86)], shade(noise(12), 1.6))
    cracks = np.abs(noise(5, octaves=4) - .5) < .006
    paint("concrete", .7 * noise(3) + .3 * grain - .35 * cracks, [(104, 105, 106), (134, 135, 136), (152, 153, 153)], 1.0)
    paint("cardboard", .5 * noise(3) + .2 * grain + .3 * (.5 + .5 * np.sin(np.arange(N) / N * 2 * np.pi * 60))[None], [(150, 112, 80), (172, 131, 97), (186, 146, 111)])
    paint("wood", noise(2, 40, 4) * .8 + .2 * grain, [(108, 78, 54), (146, 108, 76), (172, 132, 96)])
    leaves = np.zeros((N, N))
    y, x = np.mgrid[:N, :N]
    tone = np.zeros((N, N))
    for _ in range(900):                                              # leaf after leaf falls on the ground
        cy, cx, a, l, w = *rng.uniform(0, N, 2), rng.uniform(0, np.pi), rng.uniform(9, 22), rng.uniform(4, 8)
        dy, dx = (y - cy + N / 2) % N - N / 2, (x - cx + N / 2) % N - N / 2
        u, v = np.cos(a) * dx + np.sin(a) * dy, -np.sin(a) * dx + np.cos(a) * dy
        on = (abs(u) < l) & (abs(v) < w * (1 - (u / l) ** 2))
        tone[on], leaves[on] = rng.random(), 1 - .7 * np.exp(-(v[on] / 1.0) ** 2) * .5 - .35 * abs(v[on]) / w
    paint("leaves", .15 + .75 * tone, [(58, 46, 34), (98, 74, 48), (88, 96, 52), (112, 104, 60), (128, 96, 64)], np.where(leaves > 0, .55 + .5 * leaves, .6))
    paint("bark", noise(3, 28, 4), [(44, 34, 27), (84, 66, 51), (116, 95, 74)], shade(noise(4, 32, 3), 1.5))
    paint("foliage", .6 * tone + .4 * noise(8), [(34, 42, 20), (68, 84, 38), (98, 116, 58)], np.where(leaves > 0, .6 + .45 * leaves, .55))
    paint("moss_rock", .5 * noise(4) + .5 * noise(16), [(62, 60, 54), (98, 96, 86), (84, 92, 58), (120, 118, 104)], shade(noise(12), 1.3))
    paint("mud", .6 * noise(4) + .4 * grain, [(62, 47, 34), (94, 73, 52), (118, 96, 68)], shade(noise(10), 1.2))
