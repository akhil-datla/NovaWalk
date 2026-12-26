"""Copy the policy and its code into robot_app/ so it can be opened in Arduino App Lab.

    python tools/make_robot_app.py
"""
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = ["run_on_robot.py", "novawalk/__init__.py", "novawalk/policy.py", "novawalk/robot.py", "novawalk/vision.py", "novawalk/terrain.py", "novawalk/worlds.py",
         "assets/meshes/geometry.json", "policies/novawalk.npz", "policies/eyes.npz"]

if __name__ == "__main__":
    for name in FILES:
        to = ROOT / "robot_app" / "python" / name
        to.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / name, to)
    print("robot_app is ready. Open the folder in Arduino App Lab.")
