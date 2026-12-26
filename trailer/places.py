"""The three worlds for Blender, built from the same shapes that the simulator uses."""
import json
import math
import os
import random

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector, noise

import mars
from mars import Look, Robot, lamp, new_object, sky

PICTURES = os.environ.get("TEXTURES", "/content/film/textures")
AIR = dict(mars=(mars.FOG, 38), warehouse=((.40, .43, .47), 60), jungle=((.20, .29, .13), 26))


def photo(look, name, file, repeat=1.0, rough=.8, bump=.4, tint=None, leaf=False):
    """A material made from one of the pictures in assets/textures, projected from all sides."""
    if name in look.made:
        return look.made[name]
    m = look(name, (.5, .5, .5), rough)
    N, L = m.node_tree.nodes, m.node_tree.links
    bsdf = next(n for n in N if n.type == "BSDF_PRINCIPLED")
    coord, size, tex = N.new("ShaderNodeTexCoord"), N.new("ShaderNodeMapping"), N.new("ShaderNodeTexImage")
    size.inputs["Scale"].default_value = (repeat,) * 3
    tex.image = bpy.data.images.load(f"{PICTURES}/{file}.png", check_existing=True)
    tex.projection, tex.projection_blend = "BOX", .35
    L.new(coord.outputs["Object"], size.inputs[0]); L.new(size.outputs[0], tex.inputs[0])
    color = tex.outputs[0]
    if tint:
        mix = N.new("ShaderNodeMix")
        mix.data_type, mix.blend_type, mix.inputs[0].default_value = "RGBA", "MULTIPLY", 1
        mix.inputs[7].default_value = (*tint, 1)
        L.new(color, mix.inputs[6])
        color = mix.outputs[2]
    L.new(color, bsdf.inputs["Base Color"])
    b = N.new("ShaderNodeBump")
    b.inputs["Strength"].default_value, b.inputs["Distance"].default_value = bump, .01
    L.new(tex.outputs[0], b.inputs["Height"]); L.new(b.outputs[0], bsdf.inputs["Normal"])
    return m


def leaf_ball(look, green, seed, leaves=520):
    """A unit ball of leaves. All bushes and tree tops are stretched copies of a few of these."""
    rnd, verts, faces = random.Random(seed), [], []
    for _ in range(leaves):
        d = Vector((rnd.gauss(0, 1), rnd.gauss(0, 1), rnd.gauss(0, 1))).normalized()
        c = d * rnd.uniform(.72, 1.05)
        side = d.cross(Vector((rnd.gauss(0, 1), rnd.gauss(0, 1), rnd.gauss(0, 1)))).normalized()
        out = (d * rnd.uniform(.1, .9) + side.cross(d) * rnd.choice([-1, 1]) + Vector((0, 0, -.35))).normalized()
        l, w, k = rnd.uniform(.16, .30), rnd.uniform(.05, .09), len(verts)
        verts += [c, c + out * l * .45 + side * w, c + out * l + Vector((0, 0, -.05)), c + out * l * .45 - side * w]
        faces.append((k, k + 1, k + 2, k + 3))
    me = bpy.data.meshes.new("leaves")
    me.from_pydata(verts, [], faces)
    me.materials.append(green)
    return me


def shape(kind, size):
    """MuJoCo's basic shapes as Blender meshes, in real size."""
    bm = bmesh.new()
    if kind == "box":
        bmesh.ops.create_cube(bm, size=2)
        bmesh.ops.scale(bm, vec=size[:3], verts=bm.verts)
        edge = min(.006, min(size[:3]) * .25)
        if edge > .0008:
            bmesh.ops.bevel(bm, geom=bm.edges[:], offset=edge, segments=2, affect="EDGES")
    elif kind in ("cylinder", "capsule"):
        bmesh.ops.create_cone(bm, cap_ends=True, segments=28, radius1=size[0], radius2=size[0], depth=2 * size[1])
        if kind == "capsule":
            for s in (-1, 1):
                bmesh.ops.create_uvsphere(bm, u_segments=20, v_segments=10, radius=size[0], matrix=Matrix.Translation((0, 0, s * size[1])))
    else:
        bmesh.ops.create_icosphere(bm, subdivisions=4, radius=1)
        bmesh.ops.scale(bm, vec=size[:3] if kind == "ellipsoid" else (size[0],) * 3, verts=bm.verts)
    me = bpy.data.meshes.new(kind)
    bm.to_mesh(me); bm.free()
    if kind != "box":
        for p in me.polygons:
            p.use_smooth = len(p.vertices) < 5
    return me


def weathered(verts, faces, seed):
    """A stone from the simulator with small bumps and worn edges."""
    bm = bmesh.new()
    vs = [bm.verts.new(v) for v in verts]
    for f in faces:
        try:
            bm.faces.new([vs[i] for i in f])
        except ValueError:
            pass
    size = sorted(max(abs(v[i]) for v in verts) for i in range(3))[1]                    # the middle one of length, width and height
    bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=5 if size > .08 else 3, use_grid_fill=True, smooth=.15)
    bm.normal_update()
    off = Vector((seed * 3.7, seed * 1.3, 0))
    for v in bm.verts:
        p = v.co / size
        v.co += v.normal * min(size, .12) * (.09 * noise.noise(p * 1.8 + off) + .045 * noise.noise(p * 5 + off))
    me = bpy.data.meshes.new("stone")
    bm.to_mesh(me); bm.free()
    for p in me.polygons:
        p.use_smooth = True
    return me


class Place:
    """One recorded run: the world, the loose things in it, and the robot. `night` = the colony lights are on."""

    def __init__(self, mesh_folder, run, night=False, **robot):
        info = json.loads(str(np.load(run)["info"]))
        world, s = info["world"], info["scene"]
        look = self.look = Look()
        look.fog_color, look.fog_length = AIR[world]
        if night:
            look.fog_color = (.115, .060, .062)
        self.robot, self.info, z = Robot(look, mesh_folder, run, **robot), info, np.load(run)
        self.jpos, self.jquat = z["jpos"], z["jquat"]
        end, jungle = info["finish"], world == "jungle"
        P = lambda name, *a: photo(look, name, name, *a)
        if world == "mars":
            mars.landscape(look, end)
            mars.colony(look, end, not night)
            sand, stone = look("sand"), look("stone")
            mats = dict(mars_soil_flat=sand, mars_soil=sand, ground=sand, mars_rock=stone)
        elif jungle:
            mats = dict(mud_flat=P("mud", 1.4, .75, .9), ground=P("leaves", 1.3, .9, .9), bark=P("bark", 1.6, .95, 1.0), moss_rock=P("moss_rock", 2.2, .95, .8),
                        glow=look("lamp", (1, .4, .15), .5, glow=(1, .35, .1), power=14))
        else:
            mats = dict(cardboard=P("cardboard", 2.5, .85, .25), wood=P("wood", 3, .7, .4), concrete=P("concrete", .55, .28, .05), glow=look("lamp", (1, 1, 1), .5, glow=(1, .96, .88), power=9))
        greens = [photo(look, f"foliage{i}", "foliage", 1.5, .85, .2, t) for i, t in enumerate(((1.3, 1.9, .7), (.9, 1.6, .6), (1.8, 2.1, .7)))] if jungle else []
        for g in greens:                                                           # light shines through leaves
            next(n for n in g.node_tree.nodes if n.type == "BSDF_PRINCIPLED").inputs["Transmission Weight"].default_value = .15
        balls = [leaf_ball(look, greens[i % 3], i) for i in range(6)] if jungle else []
        stones = {i: weathered(*v, int(i)) for i, v in s["meshes"].items() if len(v[0]) > 8}
        flat = {i: self.plain(*v) for i, v in s["meshes"].items() if len(v[0]) <= 8}
        cache, rnd, index = {}, random.Random(3), {b: i for i, b in enumerate(info["loose"])}
        self.loose, self.lands = [], []
        for g in s["geoms"]:
            kind, size, at = g["kind"], g["size"], Matrix.Translation(g["pos"]) @ Quaternion(g["quat"]).to_matrix().to_4x4()
            if world == "mars" and not g["course"] and (g["look"] not in mats or g["pos"][1] ** 2 > 4) and abs(g["pos"][1]) > .7 or g["look"] == "ground" and world == "mars":
                continue                                                           # the film has its own, finer colony and landscape
            if g["look"] == "foliage":
                scale = Matrix.Diagonal((*[max(v, .02) * 1.12 for v in size], 1))
                new_object("leaves", balls[rnd.randrange(6)], None, at @ Matrix.Rotation(rnd.uniform(0, 6), 4, "Z") @ scale)
                continue
            if g["look"] in mats:
                mat = mats[g["look"]]
            else:
                c = tuple(round(v ** 2.2, 3) for v in g["rgba"][:3])
                metal = max(c) - min(c) < .03 and world == "warehouse"
                mat = look(f"c{c}", c, .34 if metal else .5, .75 if metal else .05, bump=.05, scale=40)
            if kind == "hfield":
                new_object("land", self.land(s["lands"][str(g["shape"])], g), mat, at, smooth=True)
                continue
            if kind == "mesh":
                me = (stones if str(g["shape"]) in stones else flat)[str(g["shape"])]
                me = me if not me.materials or me.materials[0] == mat else me.copy()
            else:
                key = (kind, *[round(v, 4) for v in size])
                if key not in cache:
                    cache[key] = shape(kind, size)
                me = cache[key]
                if me.materials and me.materials[0] != mat:
                    me = me.copy()
            me.materials.clear()
            me.materials.append(mat)
            o = new_object(kind, me)
            if g["body"]:
                o.rotation_mode = "QUATERNION"
                self.loose.append((o, index[g["body"]], at))
            else:
                o.matrix_world = at
        if world == "mars":
            mars.beacon(look, end + .75, night)
            if night:
                sky(.45, sun_power=.55, fog=look.fog_color)
            else:
                sky(1.0)
            return
        me = bpy.data.meshes.new("floor")
        me.from_pydata([(-40, -40, -.02 * jungle), (60, -40, -.02 * jungle), (60, 40, -.02 * jungle), (-40, 40, -.02 * jungle)], [], [(0, 1, 2, 3)])
        new_object("floor", me, mats["ground" if jungle else "concrete"])
        if jungle:
            self.leaves(end)
        self.light(jungle)

    @staticmethod
    def plain(verts, faces):
        me = bpy.data.meshes.new("plain")
        me.from_pydata(verts, [], faces)
        return me

    def land(self, land, g):
        """A height map as a mesh. Steep parts of tunnels stay sharp."""
        n, m, (w, d, _, _) = land["rows"], land["cols"], land["size"]
        x, y, h = np.linspace(-w, w, m), np.linspace(-d, d, n), np.array(land["data"]).reshape(n, m)
        if land["name"] == "soil" or land["name"].startswith("hillside"):
            self.lands.append((x + g["pos"][0], y + g["pos"][1], h + g["pos"][2]))
        X, Y = np.meshgrid(x, y)
        me = bpy.data.meshes.new(land["name"])
        k = np.arange(n * m).reshape(n, m)
        faces = np.stack([k[:-1, :-1], k[:-1, 1:], k[1:, 1:], k[1:, :-1]], -1).reshape(-1, 4)
        if land["name"].startswith("walls"):                                       # only the walls, not the floor between them
            faces = faces[h.ravel()[faces].max(1) > .012]
        me.from_pydata(np.stack([X, Y, h], -1).reshape(-1, 3).tolist(), [], faces.tolist())
        return me

    def ground(self, x, y):
        """How high the ground is at a point, for things that lie on it."""
        for xs, ys, h in self.lands:
            if ys[0] - 1e-6 <= y <= ys[-1] + 1e-6 and xs[0] <= x <= xs[-1]:
                return float(h[min(len(ys) - 1, round((y - ys[0]) / (ys[1] - ys[0]))), min(len(xs) - 1, round((x - xs[0]) / (xs[1] - xs[0])))])
        return 0.0

    def leaves(self, end):
        """Real leaves lie on the ground, most of them beside the lane."""
        rnd, dry = random.Random(5), [photo(self.look, f"dry{i}", "leaves", 4, .8, .3, t) for i, t in enumerate(((1.7, 1.1, .7), (1.2, 1.3, .7), (2.0, 1.5, .8)))]
        kinds = []
        for i in range(9):
            l, w, k = rnd.uniform(.016, .034), rnd.uniform(.006, .011), rnd.uniform(.002, .008)
            me = bpy.data.meshes.new("leaf")
            me.from_pydata([(-l, 0, .001), (0, w, k), (l, 0, .002), (0, -w, k), (0, 0, k * .4)], [], [(0, 4, 1), (4, 2, 1), (0, 3, 4), (3, 2, 4)])
            me.materials.append(dry[i % 3])
            kinds.append(me)
        for _ in range(5200):
            x, y = rnd.uniform(-1, end + .7), rnd.gauss(0, 1.1)
            if (abs(y) > .66 or abs(y) < .46) and rnd.random() < (1 if abs(y) > .66 else .35):               # not on the steep sides
                o = new_object("leaf", kinds[rnd.randrange(9)])
                o.matrix_world = Matrix.Translation((x, y, self.ground(x, y) + .002)) @ Matrix.Rotation(rnd.uniform(0, 6.3), 4, "Z")

    def light(self, jungle):
        end = self.info["finish"]
        if jungle:
            sky(2.6, sun=(math.radians(36), 0, math.radians(120)), sun_power=15.0, fog=AIR["jungle"][0])
            ramp = next(n for n in bpy.context.scene.world.node_tree.nodes if n.type == "VALTORGB")
            for e, c in zip(ramp.color_ramp.elements, ((.24, .33, .16), (.34, .44, .24), (.50, .60, .38), (.66, .78, .72))):
                e.color = (*c, 1)
            next(o for o in bpy.data.objects if o.type == "LIGHT" and o.data.type == "SUN").data.color = (1.0, .90, .70)
        else:
            w = bpy.data.worlds.new("hall")
            bpy.context.scene.world, w.use_nodes = w, True
            w.node_tree.nodes["Background"].inputs[0].default_value = (.30, .34, .40, 1)
            w.node_tree.nodes["Background"].inputs[1].default_value = .28
            for x in np.arange(-3, end + 4, 2.6):
                lamp("AREA", (x, 0, 4.3), (1.0, .95, .86), 70, 1.2, (x, 0, 0))
            lamp("AREA", (end + 4, -1.5, 2.2), (.45, .65, 1.0), 120, 2.0, (end * .4, 0, 0))

    def key(self, frame, t):
        """Move the robot and the loose junk to where they were at time t."""
        r = self.robot
        i = int(np.clip(np.searchsorted(r.t, t) - 1, 0, len(r.t) - 2))
        a = float(np.clip((t - r.t[i]) / (r.t[i + 1] - r.t[i]), 0, 1))
        for o, j, at in self.loose:
            q = Quaternion(self.jquat[i][j]).slerp(Quaternion(self.jquat[i + 1][j]), a)
            m = Matrix.Translation(self.jpos[i][j] * (1 - a) + self.jpos[i + 1][j] * a) @ q.to_matrix().to_4x4() @ at
            o.location = m.to_translation()
            q = m.to_quaternion()
            o.rotation_quaternion = -q if o.get("last") is not None and Quaternion(o["last"]).dot(q) < 0 else q
            o["last"] = list(o.rotation_quaternion)
            o.keyframe_insert("location", frame=frame)
            o.keyframe_insert("rotation_quaternion", frame=frame)
        return r.key(frame, t)
