"""Build colab/NovaWalk_Training.ipynb from the source files, so the two never disagree.

    python tools/make_notebook.py
"""
import base64
import io
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = ["novawalk/*.py", "assets/meshes/*", "assets/textures/*", "train.py", "evaluate.py", "record.py", "play.py", "check_setup.py",
         "run_on_robot.py", "requirements*.txt", "policies/novawalk.npz", "policies/eyes.npz", "policies/tuned_trot.json", "LICENSE"]


def bundle():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for pattern in FILES:
            for f in sorted(ROOT.glob(pattern)):
                info = zipfile.ZipInfo(str(f.relative_to(ROOT)), (2027, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                z.writestr(info, f.read_bytes())
    return base64.b64encode(buf.getvalue()).decode()


md = lambda t: dict(cell_type="markdown", metadata={}, source=t.strip().splitlines(True))
HOME = """import os
if not os.path.isdir("/content/NovaWalk"):
    raise SystemExit("Run the Install cell first.")
os.chdir("/content/NovaWalk"); os.environ["MUJOCO_GL"] = "egl"
"""      # every cell finds the project by itself, so a restart in the middle does no harm
code = lambda t, title, home=True: dict(cell_type="code", metadata=dict(cellView="form") if title.endswith("*") else {}, outputs=[],
                             execution_count=None, source=(f"# @title {title.rstrip('*')}\n" + (HOME if home else "") + t.strip()).splitlines(True))

cells = [
    md("""
# NovaWalk: teach a robot to walk

This notebook trains the NovaQ quadruped to cross the Rubble Run, an obstacle course on Mars, in a warehouse and in a jungle, using reinforcement learning. You do not need to install anything on your computer.

**Before you start:** click **Runtime > Change runtime type**, choose **T4 GPU** and click **Save**.

Then run the cells from top to bottom. Click the play button on the left of a cell, and wait for the green check mark before you run the next one. The whole notebook takes about @@MINUTES@@ minutes.
"""),
    md("## 1. Check the GPU"),
    code("""
import shutil, subprocess
if not shutil.which("nvidia-smi") or subprocess.run("nvidia-smi", capture_output=True).returncode:
    raise SystemExit("No GPU found. Click Runtime > Change runtime type > T4 GPU > Save, then run this cell again.")
print("GPU ready:", subprocess.run("nvidia-smi --query-gpu=name --format=csv,noheader", shell=True, capture_output=True, text=True).stdout)
""", "Check the GPU", home=False),
    md("## 2. Install the simulator and unpack the project\n\nThis takes about one minute."),
    code("""
import base64, io, os, subprocess, zipfile
BUNDLE = "@@BUNDLE@@"
zipfile.ZipFile(io.BytesIO(base64.b64decode(BUNDLE))).extractall("/content/NovaWalk")
os.chdir("/content/NovaWalk")
# Tell the 3D renderer to use the NVIDIA GPU. Without this file Colab draws on the processor, which is very slow.
icd = "/usr/share/glvnd/egl_vendor.d/10_nvidia.json"
if not os.path.exists(icd):
    os.makedirs(os.path.dirname(icd), exist_ok=True)
    open(icd, "w").write('{"file_format_version": "1.0.0", "ICD": {"library_path": "libEGL_nvidia.so.0"}}')
r = subprocess.run("pip install -q -r requirements-train.txt pillow matplotlib", shell=True, capture_output=True, text=True)
print(r.stderr[-1500:] if r.returncode else "Installed.")
!python check_setup.py
""", "Install*", home=False),
    md("""## 3. Watch the hand-coded gait

This is the gait that ships with NovaQ. It is the baseline we want to beat."""),
    code("""
!python play.py --controller stock --seconds 30 --no-window
""", "Run the stock gait"),
    md("""## 4. Train the policy

The first line appears after about 3 minutes, while the GPU compiles the simulation. After that you get a new line every few seconds.

**What to look for:** `reward` should go up and `speed err` should go down. `course level` is the average difficulty the robots practice on. It starts at 1 and should climb. If you are short on time, change `STEPS` to 60000000. Do not go much lower: after 20 million steps the robot walks well, but it does not finish the difficult courses yet."""),
    code("""
STEPS = @@STEPS@@  # @param {type:"integer"}
!python -u train.py --steps $STEPS --out policies/new
""", "Train"),
    md("## 5. Plot the training curve"),
    code("""
import json, matplotlib.pyplot as plt
if not os.path.exists("policies/new/training_log.json"):
    raise SystemExit("There is no training log yet. Run the Train cell first.")
log = json.load(open("policies/new/training_log.json"))["log"]
x = [r["steps"] / 1e6 for r in log]
fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
ax[0].plot(x, [r["reward"] for r in log]); ax[0].set(title="Reward (higher is better)", xlabel="million steps")
ax[1].plot(x, [r["level"] + 1 for r in log]); ax[1].set(title="Course level, 1 to 10 (higher is better)", xlabel="million steps")
plt.tight_layout(); plt.show()
""", "Plot"),
    md("""## 6. Test your policy

This puts your new policy on courses it has never seen and compares it with the two classical gaits. The robots judge distances from rendered webcam pictures, with the trained eyes that come with the project. If you skipped training, it tests the policy that comes with the project. It takes about 15 minutes, because Colab has to draw every webcam picture."""),
    code("""
import shutil, os
if os.path.exists("policies/new/novawalk.npz"):
    shutil.copy("policies/new/novawalk.npz", "policies/novawalk.npz"); print("Testing the policy you just trained.")
!python evaluate.py --quick
""", "Test"),
    md("## 7. Film it\n\nThis takes about two minutes. The two small pictures show what the webcam sees and what the policy gets from it. Choose `worlds` to see the same policy on Mars, in a warehouse and in a jungle."),
    code("""
CLIP = "hero"  # @param ["hero", "worlds"]
!python record.py $CLIP --small
from IPython.display import Video
Video("media/videos/" + dict(hero="01_novawalk_demo", worlds="06_three_worlds")[CLIP] + ".mp4", embed=True, width=900)
""", "Film"),
    md("""## 8. Download your policy

Put `novawalk.npz` in the `policies` folder on your computer to use it there.

**When you are done, click Runtime > Disconnect and delete runtime** so you do not use up your GPU time."""),
    code("""
from google.colab import files
files.download("policies/novawalk.npz")
""", "Download"),
]


def main(steps=250_000_000, minutes=85):
    for i, c in enumerate(cells):
        c["id"] = f"cell-{i}"
    nb = dict(nbformat=4, nbformat_minor=5, cells=cells,
              metadata=dict(accelerator="GPU", colab=dict(gpuType="T4", name="NovaWalk_Training.ipynb"),
                            kernelspec=dict(name="python3", display_name="Python 3")))
    text = json.dumps(nb, indent=1).replace("@@BUNDLE@@", bundle()).replace("@@STEPS@@", str(steps)).replace("@@MINUTES@@", str(minutes))
    for i, c in enumerate(json.loads(text)["cells"]):
        assert c["source"], i
    out = ROOT / "colab" / "NovaWalk_Training.ipynb"
    out.write_text(text)
    print("wrote", out, f"{out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
