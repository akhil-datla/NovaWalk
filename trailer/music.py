"""The trailer's soundtrack, made from scratch with NumPy (so it is free to use). 16 bars at 128 bpm = 30 s.

    python music.py soundtrack.wav
"""
import sys
import wave

import numpy as np

SR, BPM = 48_000, 128
BEAT = 60 / BPM
N = int(30.0 * SR)
rng = np.random.default_rng(0)
left, right, duck = np.zeros(N + SR * 4), np.zeros(N + SR * 4), np.ones(N + SR * 4)
hz = lambda note: 440 * 2 ** ((note - 69) / 12)
at = lambda bar, beat=0.0: (bar * 4 + beat) * BEAT


def put(sound, t, gain=1.0, pan=0.0):
    i = int(t * SR)
    n = min(len(sound), len(left) - i)
    left[i:i + n] += sound[:n] * gain * np.sqrt(.5 - pan / 2) * 1.414
    right[i:i + n] += sound[:n] * gain * np.sqrt(.5 + pan / 2) * 1.414


def time_(d):
    return np.arange(int(d * SR)) / SR


def filt(x, cutoff, high=False):
    """A smooth filter in the frequency domain."""
    f, X = np.fft.rfftfreq(len(x), 1 / SR), np.fft.rfft(x)
    g = 1 / np.sqrt(1 + (f / cutoff) ** 6)
    return np.fft.irfft(X * (np.sqrt(1 - g ** 2) if high else g), len(x))


def saw(f, d, detune=(0,)):
    t = time_(d)
    return sum(2 * ((t * f * 2 ** (c / 1200) + rng.uniform()) % 1) - 1 for c in detune) / len(detune)


def kick(d=.42):
    t = time_(d)
    return np.tanh(2.2 * np.sin(2 * np.pi * (46 * t + 26 * (1 - np.exp(-t * 32)) / 6.5)) * np.exp(-t * 7)) + .3 * rng.normal(size=len(t)) * np.exp(-t * 400)


def clap(d=.30):
    t = time_(d)
    e = sum(np.exp(-np.maximum(t - o, 0) * 90) * (t >= o) for o in (0, .011, .022)) * .5 + np.exp(-t * 17) * .6
    return filt(filt(rng.normal(size=len(t)), 900, True), 9000) * e


def hat(d=.06):
    t = time_(d)
    return filt(rng.normal(size=len(t)), 7500, True) * np.exp(-t * 70)


def boom(d=3.2):
    t = time_(d)
    return np.tanh(3 * np.sin(2 * np.pi * (30 * t + 9 * (1 - np.exp(-t * 7)))) * np.exp(-t * 1.5)) + .5 * filt(rng.normal(size=len(t)), 500) * np.exp(-t * 3) * 3


def riser(d):
    t = time_(d)
    x = rng.normal(size=len(t))
    out, step = np.zeros(len(t)), len(t) // 24
    for k in range(24):
        a, b = max(0, (k - 1) * step), min(len(t), (k + 2) * step)
        w = np.hanning(b - a)
        out[a:b] += filt(x[a:b], 250 * 2 ** (k / 24 * 5.4), True) * w
    tone = np.sin(2 * np.pi * np.cumsum(110 * 2 ** (3 * (t / d) ** 2)) / SR)
    return (out * .5 + .25 * tone) * (t / d) ** 2


def clank(f, d=.5):
    """Metal: parts of the robot snapping together."""
    t = time_(d)
    return sum(np.sin(2 * np.pi * f * m * t + m) * np.exp(-t * (9 + 5 * i)) / (i + 1) for i, m in enumerate((1, 1.51, 2.37, 3.11, 4.63, 6.2))) * .5 + filt(rng.normal(size=len(t)), 3000, True) * np.exp(-t * 120) * .5


ROOTS = [38, 38, 34, 36]                         # D  D  Bb  C
# ---- bars 0-1: the build. Servo ticks, metal, a rising pulse -------------------------------------------
put(boom(), 0, .55)
for k in range(32):
    t = k * BEAT / 4
    put(hat(.03), t, .10 + .006 * k, (-1) ** k * .4)
for k, b in enumerate((1.6, 2.1, 2.6, 3.1, 3.6, 4.1, 4.5, 4.9, 5.3, 5.7, 6.0, 6.3, 6.6)):
    put(clank(260 + 45 * (k % 5)), b * BEAT, .16, rng.uniform(-.6, .6))
put(riser(at(2)), 0, .22)
for b in range(8):
    put(filt(saw(hz(26), BEAT * .9, (-8, 7)), 170 + 40 * b) * np.exp(-time_(BEAT * .9) * 3), b * BEAT, .55)
# ---- bars 2-3: the colony is dark. Pads and a heartbeat ----------------------------------------------------
put(boom(), at(2), .85)
for bar, chord in ((2, (50, 57, 62, 65)), (3, (46, 53, 58, 65))):
    d = 4 * BEAT + .5
    env = np.minimum(1, time_(d) / .4) * np.minimum(1, (d - time_(d)) / .5)
    for k, n in enumerate(chord):
        put(filt(saw(hz(n), d, (-11, 0, 10)), 900) * env, at(bar), .13, (k - 1.5) * .3)
    for b in (0, .5, 2, 2.5):
        put(kick(), at(bar, b), .5)
put(riser(4 * BEAT), at(3), .42)
for k in range(8):
    put(clap(), at(3, 3) + k * BEAT / 8, .08 + .05 * k)
# ---- bars 4-13: full drive ------------------------------------------------------------------------------------
arp = [62, 65, 69, 74, 69, 65, 62, 57]
for bar in range(4, 14):
    root = ROOTS[bar % 4]
    if bar % 4 == 0:
        put(boom(), at(bar), .8)
        put(filt(rng.normal(size=int(1.6 * SR)), 5000, True) * np.exp(-time_(1.6) * 2.6), at(bar), .20)
    for b in range(4):
        put(kick(), at(bar, b), .95)
        i = int(at(bar, b) * SR)
        d = int(.24 * SR)
        duck[i:i + d] = np.minimum(duck[i:i + d], .25 + .75 * np.linspace(0, 1, d) ** 1.4)
        if b % 2:
            put(clap(), at(bar, b), .42)
        for k in range(4):
            put(hat(.10 if k == 2 else .04), at(bar, b + k / 4), .20 if k == 2 else .10, .25 * (-1) ** k)
    grow = 500 + 260 * (bar - 4)
    for k in range(16):
        if k % 4 == 0:
            continue
        d = BEAT / 4 * .95
        x = np.tanh(2.5 * filt(saw(hz(root), d, (-9, 9)), grow)) * np.exp(-time_(d) * 5)
        put(x, at(bar, k / 4), .34)
        put(np.sin(2 * np.pi * hz(root - 0) * time_(d)) * np.exp(-time_(d) * 3), at(bar, k / 4), .32)
    if bar >= 6:
        for k in range(16):
            n = arp[k % 8] + {38: 0, 34: -4, 36: -2}[root] + (12 if bar >= 10 and k % 3 == 0 else 0)
            d = BEAT / 4 * 1.6
            put(filt(saw(hz(n), d, (-7, 7)), 1400 + 260 * (bar - 6)) * np.exp(-time_(d) * 9), at(bar, k / 4), .20, .5 * np.sin(k * .8))
    if bar in (5, 9, 13):
        for k in range(6):
            put(clap(), at(bar, 3) + k * BEAT / 6, .12 + .05 * k)
put(riser(4 * BEAT), at(13), .40)
# ---- bars 14-15: the beacon is on -----------------------------------------------------------------------------------
put(boom(3.7), at(14), 1.1)
put(filt(rng.normal(size=int(3.4 * SR)), 4000, True) * np.exp(-time_(3.4) * 1.5), at(14), .26)
d = 8 * BEAT
env = np.minimum(1, time_(d) / .03) * np.exp(-time_(d) * .45) * np.minimum(1, (d - time_(d)) / 1.0)
for k, n in enumerate((38, 50, 57, 62, 66, 69, 74)):                       # D major: the good ending
    put(filt(saw(hz(n), d, (-12, -4, 5, 11)), 2600) * env, at(14), .17, (k - 3) * .22)
for k, n in enumerate((86, 81, 78, 74)):
    t = time_(1.6)
    put(np.sin(2 * np.pi * hz(n) * t) * np.exp(-t * 3), at(14, .5 + k * .5), .12, (-1) ** k * .5)

mix = np.stack([left, right])[:, :N] * (.35 + .65 * duck[:N])
for wet, delay in ((.10, .211), (.07, .347), (.05, .523)):                    # a little space
    k = int(delay * SR)
    mix[:, k:] += wet * np.stack([filt(mix[1, :-k], 3500), filt(mix[0, :-k], 3500)])
mix = np.tanh(mix * 1.15 / np.quantile(abs(mix), .998))
fade = np.minimum(1, (N - np.arange(N)) / (.5 * SR))
out = (mix * fade * .89 * 32767).astype(np.int16).T
with wave.open(sys.argv[1] if len(sys.argv) > 1 else "soundtrack.wav", "wb") as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
    w.writeframes(out.tobytes())
print("wrote", out.shape[0] / SR, "s")
