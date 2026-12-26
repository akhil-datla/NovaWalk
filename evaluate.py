"""The final test: NovaQ's stock gait, the tuned classical trot and the learned policy on the Rubble Run.

    python evaluate.py            # full test: 4,200 runs, a bit over an hour on a recent laptop
    python evaluate.py --quick    # a fast check with only a few runs

Every controller faces the same robots, the same courses and the same shoves. The test
courses use random seeds that were never used for tuning or training.
"""
import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np

from novawalk.robot import ROOT, TOTAL_MASS
from novawalk.sim import CONTROLLERS, NAMES, POLICY_FILE, Robot, Sim, course_run, walk
from novawalk.terrain import SECTIONS, WORLDS

SPEED = 0.40                       # forward speed asked for in every test (m/s)
FIRST_SEED = 20_000                 # nobody, and no controller, saw these courses before the final test
SHOVES = (0.4, 0.7, 1.0)           # kick from a random side (m/s)
COMMANDS = ((0.10, 0.0), (0.20, 0.0), (0.30, 0.0), (0.20, 0.6), (0.20, -0.6), (0.0, 0.8), (0.0, -0.8), (-0.10, 0.0))
WORLD_TESTS = ("warehouse", "jungle")
# The Mars course again, but something is wrong with the robot.
TROUBLE = dict(battery=("Weak battery (60% strength)", dict(strength=0.60)), load=("Carrying 300 g", dict(payload=0.30)),
               slippery=("Slippery floor", dict(grip=0.40)), servo=("One broken servo", {}))


def follow(sim, c, command):
    """Ask for a speed and a turn rate; measure what we get, averaged over 5 seconds."""
    c.reset()
    forward = turn = 0.0
    for k in range(350):
        gravity, gyro, view = sim.sense()
        sim.step(c(gravity, gyro, np.array(command), view))
        if k >= 100:
            yaw = sim.true_yaw
            forward += (np.cos(yaw) * sim.data.qvel[0] + np.sin(yaw) * sim.data.qvel[1]) / 250
            turn += sim.data.qvel[5] / 250
    return dict(speed_error=abs(forward - command[0]), turn_error=abs(turn - command[1]))


def run(job):
    test, name, seed, arg = job
    c, robot = CONTROLLERS[name](), Robot.random(seed)
    eyes = name != "stock"                    # judge distances from rendered webcam photos. The stock gait does not look at all
    if test in ("course", "harder"):
        return course_run(c, seed, speed=SPEED, level=1.0 if test == "course" else 1.2, eyes=eyes)
    if test in WORLD_TESTS:
        return course_run(c, seed, speed=SPEED, world=test, eyes=eyes)
    if test in TROUBLE:
        for k, v in TROUBLE[test][1].items():
            setattr(robot, k, v)
        if test == "servo":
            robot.dead_servo = seed % 8
        return course_run(c, seed, speed=SPEED, robot=robot, eyes=eyes)
    sim = Sim(robot=robot, seed=seed)
    if test == "command":
        return follow(sim, c, arg)
    if test == "shove":
        side = np.random.default_rng(seed).uniform(-np.pi, np.pi)

        def kick(s, k):
            if k == 150 + seed % 25:          # at a different point of the stride each time
                s.push(arg * np.array([np.cos(side), np.sin(side)]))
        walk(sim, c, 6, SPEED, on_step=kick)
        return dict(ok=not sim.fallen)
    track = walk(sim, c, 12, SPEED)                                       # flat floor
    i = np.searchsorted(track[:, 0], 2.0)     # skip the first two seconds
    dt, dx = track[-1, 0] - track[i, 0], track[-1, 1] - track[i, 1]
    return dict(speed=dx / dt, cost=sim.energy / ((TOTAL_MASS + robot.payload) * 9.81 * max(track[-1, 1], 0.05)))


def summarize(tests):
    s = {}
    for t in [t for t in ("course", "harder", *WORLD_TESTS, *TROUBLE) if t in tests]:
        r = tests[t]
        s[t] = dict(finished=round(100 * float(np.mean([x["end"] == "finished" for x in r])), 1), runs=len(r),
                    share=round(100 * float(np.mean([min(1, x["distance"] / x["finish"]) for x in r])), 1),
                    ends={e: sum(x["end"] == e for x in r) for e in ("finished", "stuck", "time", "fell")},
                    times=[round(x["time"], 1) for x in r if x["end"] == "finished"])
    tried = {z: [ok for w in ("course", *WORLD_TESTS) for x in tests[w] for n, ok in x["passed"] if n == z] for zones in WORLDS.values() for z in zones}
    s["zones"] = {z: dict(passed=int(sum(v)), tried=len(v)) for z, v in tried.items()}
    if "servo" in tests:
        s["servo_by_joint"] = [round(float(np.mean([min(1, x["distance"] / x["finish"]) for x in tests["servo"][j::8]])) * 100, 1) for j in range(8)]
    s["flat"] = dict(speed_cm_s=round(100 * float(np.median([x["speed"] for x in tests["flat"]])), 1),
                     energy=round(float(np.median([x["cost"] for x in tests["flat"]])), 2))
    s["command"] = dict(speed_error_cm_s=round(100 * float(np.mean([x["speed_error"] for x in tests["command"]])), 2),
                        turn_error_rad_s=round(float(np.mean([x["turn_error"] for x in tests["command"]])), 3))
    s["shove_survived"] = {k[6:]: round(100 * float(np.mean([x["ok"] for x in v]))) for k, v in tests.items() if k.startswith("shove")}
    return s


def main(quick=False, out=ROOT / "results" / "evaluation.json"):
    if not POLICY_FILE.exists():
        raise SystemExit(f"No policy found at {POLICY_FILE}. Train one first, or download the trained one.")
    n, w, m = (10, 5, 4) if quick else (200, 200, 80)          # courses on Mars, courses in the other worlds, all other tests
    trouble = () if quick else ("harder", *TROUBLE)
    seeds = lambda k: range(FIRST_SEED, FIRST_SEED + k)
    jobs = []
    for c in CONTROLLERS:
        jobs += [("course", c, s, None) for s in seeds(n)]
        jobs += [(t, c, s, None) for t in WORLD_TESTS for s in seeds(w)]
        jobs += [(t, c, s, None) for t in (*trouble, "flat") for s in seeds(m)]
        jobs += [("command", c, s, v) for v in COMMANDS for s in seeds(max(2, m // 8))]
        jobs += [("shove", c, s, v) for v in SHOVES for s in seeds(m)]
    start = time.time()
    cores = os.cpu_count() or 2
    print(f"{len(jobs):,} runs. This takes {'a few minutes' if quick else 'about an hour'}...", flush=True)
    with Pool(cores - 2 if cores > 4 else cores) as pool:       # leave some room for you on a big computer
        results = []
        for r in pool.imap(run, jobs, chunksize=2):
            results.append(r)
            if len(results) * 10 // len(jobs) > (len(results) - 1) * 10 // len(jobs):
                print(f"{100 * len(results) // len(jobs):3d}% done after {time.time() - start:.0f} s", flush=True)
    table = {c: {} for c in CONTROLLERS}
    for (test, c, _, arg), r in zip(jobs, results):
        table[c].setdefault(f"shove {arg}" if test == "shove" else test, []).append(r)
    summary = {c: summarize(t) for c, t in table.items()}
    if not quick:
        out.parent.mkdir(exist_ok=True)
        out.write_text(json.dumps(dict(courses=n, repeats=m, speed_command=SPEED, controllers=summary), indent=1))

    rows = [("Mars: finished", lambda s: f"{s['course']['finished']:.0f}%"),
            ("Mars: average distance", lambda s: f"{s['course']['share']:.0f}%"),
            ("Mars: middle time (s)", lambda s: f"{np.median(s['course']['times']):.0f}" if s["course"]["times"] else "-")]
    rows += [(f"  {z}", lambda s, z=z: f"{s['zones'][z]['passed']} of {s['zones'][z]['tried']}") for z in SECTIONS]
    rows += [(f"{w.capitalize()}: finished", lambda s, w=w: f"{s[w]['finished']:.0f}%") for w in WORLD_TESTS]
    rows += [(f"{'Harder course' if t == 'harder' else TROUBLE[t][0]}: finished", lambda s, t=t: f"{s[t]['finished']:.0f}%") for t in trouble]
    rows += [("Flat floor: speed (cm/s)", lambda s: f"{s['flat']['speed_cm_s']:.0f}"), ("Flat floor: energy cost", lambda s: f"{s['flat']['energy']:.1f}"),
             ("Speed error vs command (cm/s)", lambda s: f"{s['command']['speed_error_cm_s']:.1f}"),
             ("Turn error vs command (rad/s)", lambda s: f"{s['command']['turn_error_rad_s']:.2f}")]
    rows += [(f"Survives a {v:.1f} m/s shove", lambda s, v=v: f"{s['shove_survived'][str(v)]}%") for v in SHOVES]
    print(f"\n{'':40s}" + "".join(f"{NAMES[c]:>24s}" for c in summary))
    for label, f in rows:
        print(f"{label:40s}" + "".join(f"{f(summary[c]):>24s}" for c in summary))
    print("ends:", {c: s["course"]["ends"] for c, s in summary.items()})
    print(f"\n{len(jobs):,} runs in {time.time() - start:.0f} s")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--quick", action="store_true")
    main(p.parse_args().quick)
