"""Puts the frames together: titles, cuts, sound.

    python titles.py frames/ soundtrack.wav trailer.mp4 runs/
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

FPS, BAR, W, H = 24, 45, 1920, 1080
FACTS = Path(__file__).with_name("facts.json")            # numbers from the final test, so the trailer cannot exaggerate
F = json.loads(FACTS.read_text()) if FACTS.exists() else dict(robots="4,096", practice="? DAYS OF PRACTICE", policy="?", trot="?")
# (shot, first frame of the shot, number of frames, titles). A title is (style, text, small text)
CUT = [("build", 0, 90, ("corner", "EIGHT SERVOS. ONE WEBCAM.", "NOVAQ  /  OPEN-SOURCE QUADRUPED")),
       ("colony", 0, 45, ("center", "COLONY 7 HAS GONE DARK", "")),
       ("crowd", 0, 45, ("center", f"{F['robots']} ROBOTS LEARN TO WALK", F["practice"])),
       ("meteor", 0, 45, ("zone", "METEOR FIELD", "ZONE 01")),
       ("tunnel", 14, 22, ("zone", "LAVA TUBE", "ZONE 02")),
       ("limbo", 12, 23, ("zone", "FALLEN SLABS", "ZONE 03")),
       ("ridge", 12, 22, ("zone", "IMPACT CRATER", "ZONE 04")),
       ("weave", 12, 23, ("zone", "BOULDER MAZE", "ZONE 05")),
       ("cargo", 12, 22, ("zone", "WAREHOUSE", "WORLD 02")),
       ("dock", 12, 23, ("corner", "LOADING DOCK", "")),
       ("door", 12, 22, ("corner", "JAMMED DOORS", "")),
       ("bank", 12, 23, ("zone", "JUNGLE RESCUE", "WORLD 03")),
       ("log", 14, 22, ("corner", "HOLLOW LOG", "")),
       ("fallen", 12, 23, ("corner", "FALLEN TREES", "")),
       ("shove", 0, 45, ("corner", "SHOVED. STILL STANDING.", "")),
       ("broken", 12, 22, ("corner", "BROKEN SERVO. STILL WALKING.", "BACK LEFT HIP FROZEN")),
       ("eyes", 12, 23, ("corner", "IT SEES WITH A WEBCAM", "")),
       ("race", 0, 90, ("race", "LEARNED", "HAND-CODED")),
       ("lit", 0, 90, ("end", "NOVAWALK", "THE RUBBLE RUN"))]
RACE_START = 0.5                                          # s, the same as in shots.py
CYAN, AMBER, WHITE = (90, 200, 255), (255, 176, 32), (255, 255, 255)


METERS = dict(policy=[0.0] * 90, trot=[0.0] * 90)              # how far the two robots in the race have come, from the recorded runs


def font(size, heavy=True):
    for name in (("DIN Condensed Bold.ttf", "Impact.ttf") if heavy else ("DIN Alternate Bold.ttf", "Arial Bold.ttf")) + ("DejaVuSans-Bold.ttf",):
        for folder in ("/System/Library/Fonts/Supplemental/", "/Library/Fonts/", "/usr/share/fonts/truetype/dejavu/", ""):
            try:
                return ImageFont.truetype(folder + name, size)
            except OSError:
                pass
    return ImageFont.load_default(size)


def spaced(d, xy, text, f, fill, gap, anchor="l"):
    """Text with letter spacing. Returns its width."""
    widths = [d.textlength(c, font=f) + gap for c in text]
    x = xy[0] - (sum(widths) - gap) * dict(l=0, m=.5, r=1)[anchor]
    for c, w in zip(text, widths):
        d.text((x, xy[1]), c, font=f, fill=fill, anchor="ls")
        x += w
    return sum(widths) - gap


def title(style, text, small, i, n):
    """A transparent layer with the title for frame i of n."""
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    if style == "none":
        return layer
    d = ImageDraw.Draw(layer)
    a = min(1, i / 6)
    pop = 1 - (1 - a) ** 3
    fade = int(255 * min(1, i / 4) * min(1, (n - i) / 4))
    if style == "zone":
        x = 110 - int(60 * (1 - pop))
        spaced(d, (x, 960), text, font(150), (*WHITE, fade), 4)
        spaced(d, (x + 4, 822), small, font(44, False), (*AMBER, fade), 10)
        d.rectangle((x + 4, 985, x + 4 + int(620 * pop), 993), fill=(*AMBER, fade))
    elif style == "corner":
        spaced(d, (110, 960), text, font(104), (*WHITE, fade), 3)
        if small:
            spaced(d, (113, 1010), small, font(34, False), (*CYAN, fade), 7)
        d.rectangle((110, 850, 110 + int(170 * pop), 857), fill=(*CYAN, fade))
    elif style == "center":
        y = 235 if small else 560                            # with a second line: up in the sky, clear of the crowd
        spaced(d, (W / 2, y), text, font(128 if small else 150), (*WHITE, fade), 10 + 10 * i / n, "m")
        if small:
            spaced(d, (W / 2, y + 80), small, font(50, False), (*WHITE, fade), 9, "m")
    elif style == "race":
        b = min(255, max(0, int((i - n * .42) * 30)), fade)
        for y, name, who, color in ((H // 2 - 50, text, "policy", CYAN), (H - 50, small, "trot", AMBER)):
            spaced(d, (80, y), name, font(92), (*color, fade), 4)
            spaced(d, (W - 80, y), f"{METERS[who][min(i, 89)]:.1f} M", font(92), (*WHITE, fade), 4, "r")
            spaced(d, (W / 2, y - 8), f"FINISHED {F[who]} NEW MARS COURSES", font(40, False), (255, 255, 255, b), 3, "m")
        d.rectangle((0, H // 2 - 2, W, H // 2 + 2), fill=(0, 0, 0, 255))
    elif style == "end" and i > 18:
        a = min(1, (i - 18) / 10)
        fade = int(255 * a)
        spaced(d, (W / 2, 560), text, font(270), (*WHITE, fade), 26 + 14 * (1 - a), "m")
        spaced(d, (W / 2, 640), small + "  /  ONE POLICY, THREE WORLDS", font(48, False), (*CYAN, fade), 10, "m")
        if i > 36:
            b = int(255 * min(1, (i - 36) / 8))
            spaced(d, (W / 2, 960), "TRAINED IN SIMULATION WITH REINFORCEMENT LEARNING", font(38, False), (*WHITE, b), 6, "m")
            spaced(d, (W / 2, 1010), "AKHIL DATLA  /  DIGIKEY STUDENT AMBASSADOR, UCLA", font(32, False), (190, 200, 210, b), 5, "m")
    return layer


def grade(im, i, flash):
    """Glow, a soft vignette, a little grain, and a flash on the cut."""
    small = im.resize((W // 4, H // 4))
    bright = small.point(lambda v: max(0, v - 170) * 3).filter(ImageFilter.GaussianBlur(9)).resize((W, H))
    im = ImageChops.screen(im, bright.point(lambda v: int(v * .55)))
    x = np.asarray(im, np.float32)
    x = x * VIGNETTE + np.random.default_rng(i).normal(0, 2.6, (H, W, 1)).astype(np.float32)
    x += 255 * flash
    return Image.fromarray(np.clip(x, 0, 255).astype(np.uint8))


yy, xx = np.mgrid[-1:1:H * 1j, -1:1:W * 1j]
VIGNETTE = (1 - .30 * np.clip(xx ** 2 * .7 + yy ** 2 * .6, 0, 1.3) ** 1.6)[..., None].astype(np.float32)


def picture(folder, shot, k):
    """One frame. The race is two half pictures, one above the other."""
    if shot == "race":
        im = Image.new("RGB", (W, H))
        for i, who in enumerate(("policy", "trot")):
            im.paste(picture(folder, f"race_{who}", k).resize((W, H // 2), Image.LANCZOS), (0, i * H // 2))
        return im
    for j in range(k, -1, -1):                                 # previews are rendered with gaps
        f = Path(folder) / shot / f"{j:04d}.jpg"
        if f.exists():
            return Image.open(f).convert("RGB")
    return Image.new("RGB", (W, H), (30, 12, 8))


def main(frames, sound, out, runs=None):
    for who in METERS if runs else ():
        z = np.load(f"{runs}/race_{who}.npz")
        METERS[who] = np.interp(RACE_START + np.arange(90) / FPS * 3, z["t"], z["pos"][:, 0, 0]).clip(0)
    total = sum(n for _, _, n, _ in CUT)
    assert total == 16 * BAR, total
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-i", sound,
                          "-c:v", "libx264", "-crf", "21", "-preset", "slow", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "256k", "-movflags", "+faststart", "-shortest", out], stdin=subprocess.PIPE)
    k = 0
    for shot, first, n, (style, text, small) in CUT:
        for i in range(n):
            im = picture(frames, shot, first + i)
            im = im if im.size == (W, H) else im.resize((W, H), Image.LANCZOS)
            j = k - sum(m for s, _, m, _ in CUT[:[c[0] for c in CUT].index(shot)])
            im = grade(im, k, max(0, .28 - .09 * j) if k and shot not in ("colony", "crowd") else 0)
            layer = title(style, text, small, j, n)
            shade = layer.getchannel("A").filter(ImageFilter.GaussianBlur(14)).point(lambda v: min(255, int(v * (2.2 if style == "end" else .75))))
            im.paste((0, 0, 0), (0, 0), shade)
            im.paste(layer, (0, 0), layer)
            if k < 8:
                im = im.point(lambda v: int(v * k / 8))
            if total - k < 10:
                im = im.point(lambda v: int(v * (total - k) / 10))
            p.stdin.write(np.asarray(im, np.uint8).tobytes())
            k += 1
    p.stdin.close()
    p.wait()
    print("wrote", out, k / FPS, "s")


if __name__ == "__main__":
    main(*sys.argv[1:5])
