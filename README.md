# NovaWalk

Teach the open-source [NovaQ](https://github.com/xJosephMorganx/NovaQ-Quadruped-Robot) quadruped to cross rough country using reinforcement learning (RL). You do not need the robot: everything happens in simulation. Training runs for free on Google Colab.

The full tutorial is in [NovaWalk.pdf](NovaWalk.pdf).

![The simulated NovaQ climbs over rocks on Mars](media/photos/novaq_on_mars.jpg)

**The Rubble Run** is an obstacle course for a small walking robot, in three worlds:

![The robot on Mars, in a warehouse and in a jungle](media/photos/three_worlds.png)

- **Mars exploration:** a meteor field, an impact crater, a winding lava tube, rock slabs to duck under and a maze of boulders
- **Factory warehouse:** spilled cargo, a loading dock with stairs, a conveyor tunnel, rolling doors that stopped halfway, and drums and pallets in the way
- **Jungle search and rescue:** roots and branches, a steep river bank, a hollow log, fallen trees, and piles of logs in the way

Every course is random, and the rubble is loose: it rolls and slides when the robot steps on it. The climbs are up to 24 degrees steep, and nothing is marked with paint. The robot has a webcam and a motion sensor. A small neural network, the eyes, turns each webcam picture into distances. Watch the [trailer](media/videos/00_trailer.mp4) or a [full run](media/videos/01_novawalk_demo.mp4).

## Results

200 random courses in each world that no controller was tuned on, each with a slightly different robot. All of this is simulation.

| | NovaQ stock gait | Tuned classical trot | NovaWalk policy (RL) |
| --- | --- | --- | --- |
| Mars courses finished | 0 of 200 | 72 of 200 | **151 of 200** |
| Warehouse courses finished | 0 of 200 | **135 of 200** | 120 of 200 |
| Jungle courses finished | 0 of 200 | 65 of 200 | **125 of 200** |
| Middle time of finished Mars runs | - | 71 s | **43 s** |
| Finished with a weak battery (60% strength) | 0 of 80 | 0 of 80 | **58 of 80** |
| Finished with a 300 g load | 0 of 80 | 3 of 80 | **57 of 80** |
| Finished with one broken servo | 0 of 80 | 0 of 80 | **15 of 80** |
| Finished on a slippery floor | 0 of 80 | 0 of 80 | 0 of 80 |
| Finished a harder course than it trained on | 0 of 80 | 2 of 80 | **25 of 80** |
| Energy to move the same weight the same distance | 25.3 | 6.7 | **5.2** |

Both classical gaits come from people: the first ships with NovaQ, the second uses the same webcam and IMU as the policy and was tuned with about 19,000 test runs. The trot is better in the warehouse, where the floor is flat and the obstacles are regular. The policy is better on rough ground and when something is wrong with the robot. Run `python evaluate.py` to repeat this test (a bit over an hour), or `python evaluate.py --quick` for a fast check.

## Quick start

You need Python 3.10 or newer. In a terminal, inside this folder:

**Mac and Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python check_setup.py
```

**Windows (PowerShell)**

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python check_setup.py
```

Then watch the robot cross a course:

| Your computer | Command |
| --- | --- |
| Windows, Linux | `python play.py` |
| Mac | `mjpython play.py` |

A trained policy is included, so this works before you train anything.

Try `--world warehouse` or `--world jungle` for another world, `--course 2` for another course, `--level 0.5` for an easier one, `--zone "lava tube"` for a single zone, or `--controller trot` for the classical gait. The policy does not finish every course, so try a few.

## Train your own

Open `colab/NovaWalk_Training.ipynb` in [Google Colab](https://colab.research.google.com) (File > Upload notebook), choose a T4 GPU, and run the cells from top to bottom.

If you have your own NVIDIA GPU on Linux:

```bash
python -m pip install -r requirements-train.txt
python train.py
```

The eyes are ready to use. If you change how the worlds look, teach them again:

```bash
python tools/train_eyes.py photos     # takes 86,400 practice pictures in the simulator, about 30 minutes
python tools/train_eyes.py train      # needs the packages for training, about 13 minutes on a T4 GPU
```

## What is in here

| File | What it does |
| --- | --- |
| `check_setup.py` | Checks your computer and tells you what to fix |
| `play.py` | Shows the robot on the course in a 3D window |
| `evaluate.py` | Compares the stock gait, a tuned classical trot and the learned policy |
| `record.py` | Makes the videos and pictures (needs ffmpeg) |
| `run_on_robot.py`, `robot_app/` | Runs the policy on a real NovaQ (experimental, not tested on hardware) |
| `train.py` | Trains a policy (needs an NVIDIA GPU). Stops by itself when training no longer helps |
| `novawalk/terrain.py` | Builds the Rubble Run and the training ground |
| `novawalk/worlds.py` | The scenery of the three worlds |
| `novawalk/vision.py` | The eyes: a small network that turns a webcam picture into 16 x 12 distances |
| `novawalk/robot.py` | The robot: sizes, masses, servos, calibration table |
| `novawalk/env.py` | The training world: rewards and random variations |
| `novawalk/ppo.py` | The learning algorithm (PPO) |
| `novawalk/policy.py` | What the policy sees and does; runs with NumPy only |
| `novawalk/stock_gait.py` | NovaQ's hand-coded gait, copied from its firmware |
| `novawalk/trot.py` | The tuned classical trot. It uses the same webcam and motion sensor |
| `media/` | The trailer, videos (MP4) and pictures |
| `trailer/` | The film set, soundtrack and titles of the trailer (Blender, runs on Colab) |
| `tools/` | Rebuild the meshes, the textures, the notebook or the charts; tune the trot; train the eyes |

Run the tests with `python -m pip install pytest` and then `python -m pytest`.

## If something goes wrong

| What you see | What to do |
| --- | --- |
| `python: command not found` | Use `python3` (Mac, Linux) or `py` (Windows). Inside the virtual environment, `python` works everywhere. |
| `running scripts is disabled on this system` (Windows) | Run `Set-ExecutionPolicy -Scope Process RemoteSigned`, then activate again. |
| `launch_passive` or `mjpython` error (Mac) | Start the viewer with `mjpython play.py` instead of `python play.py`. |
| The 3D window does not open | Run `python play.py --no-window` to see the numbers without a window. |
| `ffmpeg was not found` | Only the videos need it. Install it from [ffmpeg.org](https://ffmpeg.org/download.html). |
| `was trained with ... inputs` | Your policy file is from another version. Train again, or use the policy that came with this version. |
| Colab: `No GPU found` | Runtime > Change runtime type > T4 GPU > Save. |
| Colab: out of memory | Runtime > Restart session, then run the cells again from the top. |

## Honest limits

- Everything here was tested in simulation only. The policy has not run on a real NovaQ.
- The original NovaQ does not have an IMU. Our policy needs one to feel tilt, so add an LSM6DSOX if you use a real robot.
- The masses, servo stiffness and friction are estimates from datasheets and CAD. Weigh and measure your robot, then update `novawalk/robot.py`.
- We made the course a little easier while we built it: the gaps in the three mazes are 58 cm wide instead of 54, and the steps of the loading dock are 3.4 cm high instead of 3.8. We decided this after we saw the policy struggle there. All three gaits face the same course, and the final test uses courses that nobody had seen.
- All three gaits share one hand-written steering rule (`Steer` in `novawalk/policy.py`): hold a straight line, and after 3 seconds of facing sideways, step back and try the other side.
- The policy trained on rubble that does not move, because that is much faster to simulate on the GPU. The test uses loose rubble.
- The eyes learned from pictures of these three simulated worlds only. Expect them to misjudge a real room. Before you use them on a real robot, train them with pictures of the place where it will walk.

## Credits and license

Made by Akhil Datla, DigiKey Student Ambassador at UCLA.

NovaQ was designed by [xJosephMorganx](https://github.com/xJosephMorganx/NovaQ-Quadruped-Robot) and is licensed under GPL-3.0. The meshes, calibration table and stock gait in this project come from that repository, so NovaWalk is GPL-3.0 as well. Physics by [MuJoCo](https://mujoco.org) and [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp).
