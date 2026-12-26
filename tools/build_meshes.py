"""Convert NovaQ's CAD assembly (Nova-Q.step) into the meshes used by the simulator.

You only need this if the CAD changes; the converted meshes ship in assets/meshes.

    pip install cadquery-ocp trimesh fast-simplification
    python tools/build_meshes.py path/to/NovaQ-Quadruped-Robot

CAD frame:   x = left, y = backward, z = up   (millimetres)
Robot frame: x = forward, y = left, z = up    (metres)

One leg is exported in a "canonical" pose: hip angle 0 (pointing sideways, to the
left) and knee angle 0 (shin vertical). The other three legs are mirror images.
"""
import json
import sys
from pathlib import Path

import numpy as np
import trimesh
from OCP.BRep import BRep_Tool
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.collections import Sequence_TDF_Label
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPCAFControl import STEPCAFControl_Reader
from OCP.TCollection import TCollection_ExtendedString
from OCP.TDataStd import TDataStd_Name
from OCP.TDF import TDF_Label
from OCP.TDocStd import TDocStd_Document
from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED, TopAbs_SOLID
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS
from OCP.XCAFDoc import XCAFDoc_DocumentTool, XCAFDoc_ShapeTool

OUT = Path(__file__).resolve().parents[1] / "assets" / "meshes"
CAD_TO_ROBOT = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], float) * 1e-3


def label_name(label):
    attr = TDataStd_Name()
    return attr.Get().ToExtString() if label.FindAttribute(TDataStd_Name.GetID_s(), attr) else ""


def tessellate(shape, tol=0.25):
    """Triangulate a CAD shape; returns a trimesh in world (assembly) coordinates."""
    BRepMesh_IncrementalMesh(shape, tol, False, 0.35, True)
    verts, faces, n = [], [], 0
    ex = TopExp_Explorer(shape, TopAbs_FACE)
    while ex.More():
        face = TopoDS.Face(ex.Current()) if hasattr(TopoDS, "Face") else TopoDS.Face_s(ex.Current())
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(face, loc)
        if tri is not None:
            trsf = loc.Transformation()
            for i in range(1, tri.NbNodes() + 1):
                p = tri.Node(i).Transformed(trsf)
                verts.append((p.X(), p.Y(), p.Z()))
            for i in range(1, tri.NbTriangles() + 1):
                a, b, c = tri.Triangle(i).Get()
                if face.Orientation() == TopAbs_REVERSED:
                    a, b = b, a
                faces.append((a + n - 1, b + n - 1, c + n - 1))
            n += tri.NbNodes()
        ex.Next()
    return trimesh.Trimesh(np.array(verts), np.array(faces), process=True)


def solids(shape):
    ex, out = TopExp_Explorer(shape, TopAbs_SOLID), []
    while ex.More():
        out.append(ex.Current())
        ex.Next()
    return out


def read_components(step_path):
    reader = STEPCAFControl_Reader()
    reader.SetNameMode(True)
    assert reader.ReadFile(str(step_path)) == IFSelect_RetDone, "could not read STEP file"
    doc = TDocStd_Document(TCollection_ExtendedString("novaq"))
    reader.Transfer(doc)
    tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    free = Sequence_TDF_Label()
    tool.GetFreeShapes(free)
    comps = Sequence_TDF_Label()
    XCAFDoc_ShapeTool.GetComponents_s(free.Value(1), comps)
    out = []
    for i in range(1, comps.Length() + 1):
        label, ref = comps.Value(i), TDF_Label()
        XCAFDoc_ShapeTool.GetReferredShape_s(label, ref)
        loc = XCAFDoc_ShapeTool.GetLocation_s(label)
        out.append((label_name(label), XCAFDoc_ShapeTool.GetShape_s(ref).Located(loc)))
    return out, doc


def rot(axis, angle):
    return trimesh.transformations.rotation_matrix(angle, axis)[:3, :3]


def save(mesh, name, max_faces=6000):
    if len(mesh.faces) > max_faces:
        mesh = mesh.simplify_quadric_decimation(face_count=max_faces)
    mesh.export(OUT / f"{name}.stl")
    print(f"{name:16s} {len(mesh.faces):6d} faces  extents(mm) {np.round(mesh.extents * 1e3, 1)}")


def main(repo):
    OUT.mkdir(parents=True, exist_ok=True)
    comps, _doc = read_components(Path(repo) / "Design" / "Nova-Q.step")
    get = lambda n: [s for name, s in comps if name.startswith(n)]

    def to_robot(mesh):
        m = mesh.copy()
        m.vertices = m.vertices @ CAD_TO_ROBOT.T
        return m

    # ---- trunk -----------------------------------------------------------
    trunk = {"base": get("Base:1"), "cover": get("Base:cover"), "case": get("Case:1"),
             "camera": get("Camera v1"), "camera_mount": get("camera atachment"),
             "hip_servos": get("Servos_base")}
    for name, shapes in trunk.items():
        assert len(shapes) == 1, (name, len(shapes))
        save(to_robot(tessellate(shapes[0])), name, 9000)
    trims = [trimesh.load(f) for f in sorted((Path(repo) / "Design/STL").glob("Dec_*.stl"))]
    sides = [trimesh.load(f) for f in sorted((Path(repo) / "Design/STL").glob("Dec_side*.stl"))]
    for s in sides:
        m = s.copy()
        m.apply_transform(np.diag([-1, 1, 1, 1]))
        trims.append(m)
    trim = trimesh.util.concatenate(trims)
    # Panels are modelled as flush inlays, so grow them a hair to avoid z-fighting.
    for m in (trim,):
        m.vertices[:, 0] *= 1.004
        m.vertices[:, 1] *= 1.003
    save(to_robot(trim), "trim")

    # ---- one leg (the assembly's "BR" part sits at the front-left corner) --
    shoulder = [s for n, s in comps if n == "ShoulderBR:1"][0]
    leg = [s for n, s in comps if n == "LegBR:1"][0]
    shin_servo = [s for n, s in comps if n == "MG996R_servo v1:1"][0]

    hip = np.array([57.5, -44.516, 0.0])          # hip servo axis (vertical)
    knee_pt = np.array([117.706, -59.772, 3.002])  # a point on the knee servo axis
    out_dir = np.array([np.cos(np.pi / 6), -0.5, 0.0])  # the CAD poses this hip at 30 deg
    axis = np.array([0.5, np.cos(np.pi / 6), 0.0])
    femur = float((knee_pt - hip) @ out_dir)       # hip axis -> knee axis, horizontally
    knee = hip + femur * out_dir + np.array([0, 0, knee_pt[2]])

    def canon(mesh, origin, shin):
        """CAD world -> joint-centred frame with hip = 0 and, for shin parts, knee = 0."""
        v = mesh.vertices - origin
        if shin:
            down_dir = np.array([0.433013, -0.25, -0.866025])  # the CAD poses the knee at 30 deg
            c, s = -down_dir[2], down_dir @ out_dir
            u, w = v @ out_dir, v[:, 2]
            v = np.stack([c * u + s * w, v @ axis, -s * u + c * w], 1)
        else:
            v = np.stack([v @ out_dir, v @ axis, v[:, 2]], 1)
        # (outward, axis, up) is (left, backward, up) for a leg that points straight left.
        m = trimesh.Trimesh(np.stack([-v[:, 1], v[:, 0], v[:, 2]], 1) * 1e-3, mesh.faces)
        return m

    leg_solids = sorted((tessellate(s) for s in solids(leg)), key=lambda m: -m.extents.max())
    vols = [abs(m.volume) / 1e3 for m in leg_solids]
    print("leg solids (cm3):", np.round(vols, 1))
    foot_i = int(np.argmin([m.vertices[:, 2].min() for m in leg_solids]))
    foot = canon(leg_solids[foot_i], knee, True)
    shin = canon(trimesh.util.concatenate([m for i, m in enumerate(leg_solids) if i != foot_i]), knee, True)
    parts = {"shoulder": canon(tessellate(shoulder), hip, False), "shin": shin, "foot": foot,
             "shin_servo": canon(tessellate(shin_servo), knee, True)}

    for leg_name, sx, sy in (("FL", 1, 1), ("FR", 1, -1), ("BL", -1, 1), ("BR", -1, -1)):
        for part, m in parts.items():
            m2 = m.copy()
            m2.apply_transform(np.diag([sx, sy, 1, 1]))   # trimesh flips winding when mirrored
            save(m2, f"{part}_{leg_name}", 3000)

    meta = {"hip_x": 0.044516, "hip_y": 0.0575, "femur": femur * 1e-3, "knee_z": knee_pt[2] * 1e-3,
            "foot_bounds": foot.bounds.tolist(), "shin_bounds": shin.bounds.tolist(),
            "shoulder_bounds": parts["shoulder"].bounds.tolist(),
            "shin_servo_bounds": parts["shin_servo"].bounds.tolist()}
    (OUT / "geometry.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
