"""Draw the charts for the article from the files in results/.

    python tools/make_charts.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from novawalk.terrain import WORLDS          # noqa: E402
OUT = ROOT / "media" / "photos"
INK, QUIET, GRID, PAPER = "#191919", "#666666", "#e6e6e6", "#ffffff"
COLOR = {"stock": "#b9bcc3", "trot": "#7d828c", "policy": "#257de0"}
NAME = {"stock": "NovaQ stock gait", "trot": "Tuned classical trot", "policy": "NovaWalk policy (RL)"}
plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 12, "axes.edgecolor": QUIET, "text.color": INK,
                     "axes.labelcolor": QUIET, "xtick.color": QUIET, "ytick.color": QUIET, "figure.facecolor": PAPER,
                     "axes.facecolor": PAPER, "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=170, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    print("wrote", f"media/photos/{name}.png")


def bars(name, title, groups, value, unit="%"):
    """Grouped bars. `groups` is [(label, key)], `value(results of one controller, key)` gives the height."""
    data = json.loads((ROOT / "results" / "evaluation.json").read_text())["controllers"]
    fig, ax = plt.subplots(figsize=(11, 4.6))
    top = max(value(data[c], k) for c in data for _, k in groups)
    for g, (_, key) in enumerate(groups):
        for i, c in enumerate(data):
            v = value(data[c], key)
            ax.bar(g + (i - 1) * 0.27, v, width=0.25, color=COLOR[c], label=NAME[c] if g == 0 else None)
            ax.text(g + (i - 1) * 0.27, v + top * 0.015, f"{v:.0f}{unit}", ha="center", color=INK, fontsize=10.5, fontweight="bold" if c == "policy" else "normal")
    ax.set_xticks(range(len(groups)), [g[0] for g in groups], color=INK)
    ax.tick_params(length=0)
    ax.yaxis.set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(-0.01, 1.10), ncol=3)
    ax.set_title(title, loc="left", fontweight="bold", fontsize=14, pad=34)
    save(fig, name)


def learning_curve():
    log = json.loads((ROOT / "policies" / "training_log.json").read_text())["log"]
    x, y = [r["steps"] / 1e6 for r in log], [r["level"] + 1 for r in log]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.plot(x, y, color=COLOR["policy"], lw=2)
    ax.set(xlabel="Training steps (millions)", ylabel="Average course level (1 to 10)", ylim=(0, 10), xlim=(0, None))
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    ax.set_title("The robots move up to harder courses as they learn", loc="left", fontweight="bold", fontsize=14, pad=14)
    save(fig, "chart_learning_curve")


def zones():
    bars("chart_zones", "How often each controller gets through a Mars zone it reaches",
         [(z.capitalize(), z) for z in WORLDS["mars"]],
         lambda s, z: 100 * s["zones"][z]["passed"] / max(1, s["zones"][z]["tried"]))


def trouble():
    bars("chart_trouble", "Courses finished when something is wrong",
         [("Healthy robot", "course"), ("Weak battery\n(60% strength)", "battery"), ("Carrying 300 g", "load"), ("Slippery floor", "slippery"),
          ("One broken servo", "servo"), ("Harder course", "harder")], lambda s, k: s[k]["finished"])


if __name__ == "__main__":
    learning_curve()
    zones()
    trouble()
