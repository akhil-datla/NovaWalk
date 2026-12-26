"""Run this first. It checks your computer and tells you exactly what to fix.

    python check_setup.py
"""
import importlib
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
problems = []


def check(label, ok, fix=""):
    print(f"  [{'OK' if ok else '!!'}] {label}")
    if not ok:
        problems.append(fix)
    return ok


print(f"\nNovaWalk setup check: Python {platform.python_version()} on {platform.system()} {platform.machine()}\n")
check("Python 3.10 or newer", sys.version_info >= (3, 10),
      "Install a newer Python from https://www.python.org/downloads/ and create the virtual environment again.")
for name, package in (("numpy", "numpy"), ("mujoco", "mujoco"), ("PIL", "pillow"), ("matplotlib", "matplotlib")):
    try:
        importlib.import_module(name)
        check(f"{package} is installed", True)
    except Exception as e:   # broken installs raise more than ImportError
        check(f"{package} is installed ({type(e).__name__})", False,
              "Activate your virtual environment, then run: python -m pip install -r requirements.txt")
check("Robot model files are present", (ROOT / "assets/meshes/geometry.json").exists(),
      "Some files are missing. Download the project again and unzip all of it.")
trained = (ROOT / "policies/novawalk.npz").exists()
check("Trained policy is present", trained, "policies/novawalk.npz is missing. Download the project again, or train your own in Step 5.")
check("Trained eyes are present", (ROOT / "policies/eyes.npz").exists(), "policies/eyes.npz is missing. Download the project again.")

if not problems:
    from novawalk.sim import CONTROLLERS, Sim, walk
    sim = Sim()
    walk(sim, CONTROLLERS["stock"](), 3)
    check(f"The simulated robot walks ({sim.data.qpos[0] * 100:.0f} cm in 3 s)", sim.data.qpos[0] > 0.03 and not sim.fallen,
          "The simulation ran but the robot did not walk. Please open an issue and include this whole output.")

if problems:
    print("\nWhat to fix:")
    for i, p in enumerate(dict.fromkeys(problems), 1):
        print(f"  {i}. {p}")
    sys.exit(1)
print("\nEverything works. You are ready to go!\n")
