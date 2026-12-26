"""Record real runs in the simulator, together with every shape of the world, for the film set in Blender.

    python trailer/export.py runs/                        # everything
    python trailer/export.py runs/ --only race            # just the runs whose name starts with this

Nothing is animated by hand: all steps, stumbles and saves in the trailer come from these files.
"""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from novawalk.policy import Steer                               # noqa: E402
from novawalk.robot import CONTROL_DT, LEGS                         # noqa: E402
from novawalk.sim import CONTROLLERS, Robot, Sim                    # noqa: E402
from novawalk.terrain import WORLDS, course_xml                     # noqa: E402

BODIES = ["trunk"] + [f"{leg}_{p}" for leg in LEGS for p in ("shoulder", "shin")]


def scene(m, d):
    """Every shape that is not part of the robot: what, where, how big, which color or picture."""
    out, meshes, lands = [], {}, {}
    robot = {m.body(b).id for b in BODIES}
    for g in range(m.ngeom):
        body, kind = int(m.geom_bodyid[g]), mujoco.mjtGeom(m.geom_type[g]).name[7:].lower()
        if body in robot or m.geom_group[g] == 3 or kind == "plane":
            continue
        mat = int(m.geom_matid[g])
        item = dict(kind=kind, size=m.geom_size[g].tolist(), look=m.material(mat).name if mat >= 0 else "", rgba=m.geom_rgba[g].tolist(),
                    course=int(m.geom_group[g]) == 0, body=body)
        if body:                                                                       # loose: relative to its body
            item.update(pos=m.geom_pos[g].tolist(), quat=m.geom_quat[g].tolist())
        else:
            q = np.zeros(4)
            mujoco.mju_mat2Quat(q, d.geom_xmat[g])
            item.update(pos=d.geom_xpos[g].tolist(), quat=q.tolist())
        i = int(m.geom_dataid[g])
        if kind == "mesh" and i not in meshes:
            v, f = m.mesh_vertadr[i], m.mesh_faceadr[i]
            meshes[i] = (m.mesh_vert[v:v + m.mesh_vertnum[i]].round(5).tolist(), m.mesh_face[f:f + m.mesh_facenum[i]].tolist())
        if kind == "hfield" and i not in lands:
            a, rows, cols = m.hfield_adr[i], int(m.hfield_nrow[i]), int(m.hfield_ncol[i])
            lands[i] = dict(name=m.hfield(i).name, rows=rows, cols=cols, size=m.hfield_size[i].tolist(), data=(m.hfield_data[a:a + rows * cols] * m.hfield_size[i][2]).round(4).tolist())
        if kind in ("mesh", "hfield"):
            item["shape"] = i
        out.append(item)
    return dict(geoms=out, meshes=meshes, lands=lands)


def record(job):
    """`push` = (time, sideways speed). `fair` = the same slightly different robot as in the test."""
    out, name, who, world, seed, level, sections, seconds, speed, robot, push = job
    ground, finish, where = course_xml(seed, level, sections, world=world, scenery=True, merged=False)
    sim, c = Sim(ground, robot, visual=True, seed=seed, eyes=who != "stock"), CONTROLLERS[who]()
    steer = Steer()
    everything = scene(sim.model, sim.data)
    loose = [b for b in range(1, sim.model.nbody) if sim.model.body(b).name not in BODIES]
    t, pos, quat, jpos, jquat = [], [], [], [], []
    c.reset()
    for k in range(int(seconds / CONTROL_DT)):
        gravity, gyro, view = sim.sense()
        if push and k == int(push[0] / CONTROL_DT):
            sim.push(np.array([0, push[1]]))
        sim.step(c(gravity, gyro, steer(sim.heading, speed) if speed else np.zeros(2), view))
        t.append(sim.time)
        pos.append([sim.data.body(b).xpos.copy() for b in BODIES])
        quat.append([sim.data.body(b).xquat.copy() for b in BODIES])
        jpos.append(sim.data.xpos[loose].copy())
        jquat.append(sim.data.xquat[loose].copy())
        if sim.fallen or sim.data.qpos[0] > finish + .3:
            break
    a = lambda v: np.array(v, np.float32)
    info = dict(bodies=BODIES, world=world, finish=float(finish), where=[(n, float(p), float(q)) for n, p, q in where], controller=who, loose=loose, scene=everything)
    np.savez_compressed(f"{out}/{name}.npz", t=a(t), pos=a(pos), quat=a(quat), jpos=a(jpos), jquat=a(jquat), info=json.dumps(info))
    end = "fell" if sim.fallen else "finished" if sim.data.qpos[0] > finish else "did not finish"
    return f"{name:12s} {who:7s} {end} after {sim.time:.1f} s, {sim.data.qpos[0]:.1f} of {finish:.1f} m, {len(everything['geoms'])} shapes"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out")
    p.add_argument("--only", default="")
    p.add_argument("--seeds", type=int, nargs=3, default=(11, 11, 11), help="the course in each world")
    p.add_argument("--race", type=int, default=1001)
    a = p.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    easy = ["meteor field"]
    jobs = [(w, "policy", w, s, 1.0, list(WORLDS[w]), 90, .40, Robot(), None) for w, s in zip(WORLDS, a.seeds)]
    jobs += [(f"race_{c}", c, "mars", a.race, 1.0, None, 90, .40, Robot.random(a.race), None) for c in ("policy", "trot")]
    jobs += [("stand", "policy", "mars", 1, 0.0, easy, 2, 0.0, Robot(), None),
             ("shove", "policy", "mars", 5, 0.5, easy, 8, .35, Robot(), (3.1, 1.0)),
             ("broken", "policy", "mars", 6, 0.6, easy, 12, .40, Robot(dead_servo=4), None)]
    with Pool(4) as pool:
        for line in pool.imap(record, [(a.out, *j) for j in jobs if j[0].startswith(a.only)]):
            print(line, flush=True)
