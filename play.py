"""Watch NovaQ walk in a live 3D window.

    python play.py                            # the learned policy on the Rubble Run
    python play.py --controller stock         # NovaQ's hand-coded gait
    python play.py --world jungle             # or: mars, warehouse
    python play.py --course 7 --level 0.5     # another course, half as hard
    python play.py --no-window                # just print the result (works anywhere)

On a Mac, use `mjpython` in place of `python` (it is installed together with MuJoCo).
In the window: drag to orbit, scroll to zoom, double-click the robot then Ctrl + right-drag to shove it.
"""
import argparse
import sys
import time

import mujoco

from novawalk.policy import Steer
from novawalk.robot import CONTROL_DT
from novawalk.sim import CONTROLLERS, NAMES, POLICY_FILE, Robot, Sim
from novawalk.terrain import WORLDS, course_xml


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--controller", choices=CONTROLLERS, default="policy")
    p.add_argument("--terrain", choices=("course", "flat"), default="course")
    p.add_argument("--speed", type=float, default=0.40, help="forward speed to ask for, in m/s (try 0.1 to 0.45)")
    p.add_argument("--course", type=int, default=11, help="which random course to use")
    p.add_argument("--level", type=float, default=1.0, help="how hard it is, from 0 to 1")
    p.add_argument("--world", choices=WORLDS, default="mars")
    p.add_argument("--zone", choices=[z for zones in WORLDS.values() for z in zones], help="practice only one zone")
    p.add_argument("--seconds", type=float, default=90, help="time limit, the same as in the test")
    p.add_argument("--no-window", action="store_true")
    a = p.parse_args()
    if a.controller == "policy" and not POLICY_FILE.exists():
        sys.exit(f"No trained policy at {POLICY_FILE}. Train one first (Step 5) or use --controller stock.")

    ground, finish = None, float("inf")
    if a.terrain == "course":
        world = next((w for w, zones in WORLDS.items() if a.zone in zones), a.world)
        ground, finish, _ = course_xml(a.course, a.level, [a.zone] if a.zone else None, world=world, scenery=True)
    # Without a window, the robot judges distances from rendered webcam photos, as in the test. With a window it gets the exact distances.
    sim = Sim(ground, Robot(), visual=not a.no_window, seed=a.course, eyes=a.no_window and a.terrain == "course" and a.controller != "stock")
    controller, steer = CONTROLLERS[a.controller](), Steer()
    controller.reset()

    def tick():
        gravity, gyro, view = sim.sense()
        sim.step(controller(gravity, gyro, steer(sim.heading, a.speed), view))
        return sim.time < a.seconds and not sim.fallen and sim.data.qpos[0] < finish

    if a.no_window:
        while tick():
            pass
    else:
        import mujoco.viewer
        try:
            window = mujoco.viewer.launch_passive(sim.model, sim.data, show_left_ui=False, show_right_ui=False)
        except RuntimeError as e:
            if "mjpython" in str(e):
                sys.exit("On a Mac the 3D window needs mjpython. Run this instead:\n\n    mjpython play.py " + " ".join(sys.argv[1:]))
            raise
        with window as w:
            w.opt.geomgroup[3] = 0
            w.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            w.cam.trackbodyid = sim.model.body("trunk").id
            w.cam.distance, w.cam.azimuth, w.cam.elevation = 0.9, 130, -20
            going = True
            while going and w.is_running():
                start = time.time()
                going = tick()
                w.sync()
                time.sleep(max(0, CONTROL_DT - (time.time() - start)))
    print(f"{NAMES[a.controller]}: {sim.data.qpos[0]:.2f} m in {sim.time:.1f} s"
          f"{' (it fell over)' if sim.fallen else ' (finished!)' if sim.data.qpos[0] >= finish else ''}")


if __name__ == "__main__":
    main()
