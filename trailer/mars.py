"""The film set: a wrecked Mars colony around the real course, in Blender (pip install bpy).

Everything the robot touches sits exactly where it is in the simulator. The rest is scenery.
"""
import json
import math
import os
import random

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector, noise

RUST, DUSK = (0.36, 0.13, 0.055), (0.95, 0.42, 0.20)
FOG = (0.60, 0.26, 0.14)
LANE = 1.0


# ---- materials ---------------------------------------------------------------------------------
class Look:
    """Builds materials. Every one fades into dusty air with distance."""
    fog_length, fog_color = 38.0, FOG

    def __init__(self):
        self.made = {}

    def __call__(self, name, color=(.5, .5, .5), rough=.6, metal=0.0, glow=None, power=0.0, bump=0.0, scale=8.0, spots=None, dust=0.0, stripes=None, coat=0.0):
        if name in self.made:
            return self.made[name]
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        nt = m.node_tree
        N, L = nt.nodes, nt.links
        N.clear()
        out, bsdf = N.new("ShaderNodeOutputMaterial"), N.new("ShaderNodeBsdfPrincipled")
        bsdf.inputs["Roughness"].default_value, bsdf.inputs["Metallic"].default_value = rough, metal
        bsdf.inputs["Coat Weight"].default_value = coat
        coord = N.new("ShaderNodeTexCoord")
        rgb = N.new("ShaderNodeRGB")
        rgb.outputs[0].default_value = (*color, 1)
        base = rgb.outputs[0]

        def noise_tex(s, detail=8.0, rough_=.6, source="Object"):
            n = N.new("ShaderNodeTexNoise")
            n.inputs["Scale"].default_value, n.inputs["Detail"].default_value, n.inputs["Roughness"].default_value = s, detail, rough_
            L.new(coord.outputs[source], n.inputs["Vector"])
            return n.outputs[0]

        def ramp(fac, a, b):
            r = N.new("ShaderNodeMapRange")
            r.inputs["From Min"].default_value, r.inputs["From Max"].default_value = a, b
            L.new(fac, r.inputs["Value"])
            return r.outputs[0]

        def mix(fac, a, b):
            x = N.new("ShaderNodeMix")
            x.data_type = "RGBA"
            L.new(fac, x.inputs[0])
            L.new(a, x.inputs[6])
            if isinstance(b, tuple):
                x.inputs[7].default_value = (*b, 1)
            else:
                L.new(b, x.inputs[7])
            return x.outputs[2]
        if stripes:
            w = N.new("ShaderNodeTexWave")
            w.wave_type, w.bands_direction = "BANDS", "DIAGONAL"
            w.inputs["Scale"].default_value = stripes[1]
            L.new(coord.outputs["Object"], w.inputs["Vector"])
            base = mix(ramp(w.outputs[1], .48, .52), base, stripes[0])
        if spots:
            base = mix(ramp(noise_tex(scale * .6), .42, .62), base, spots)
        if dust:                                  # Mars dust settles on everything that faces up
            geo, sep = N.new("ShaderNodeNewGeometry"), N.new("ShaderNodeSeparateXYZ")
            L.new(geo.outputs["Normal"], sep.inputs[0])
            up, cloud, mul = ramp(sep.outputs[2], .1, .95), ramp(noise_tex(5.0), .35, .75), N.new("ShaderNodeMath")
            mul.operation = "MULTIPLY"
            add = N.new("ShaderNodeMath")
            add.operation, add.inputs[1].default_value = "MULTIPLY", dust * 1.6
            L.new(up, mul.inputs[0]); L.new(cloud, mul.inputs[1]); L.new(mul.outputs[0], add.inputs[0])
            add.use_clamp = True
            base = mix(add.outputs[0], base, (.30, .115, .05))
        L.new(base, bsdf.inputs["Base Color"])
        if bump:
            b = N.new("ShaderNodeBump")
            b.inputs["Strength"].default_value, b.inputs["Distance"].default_value = min(1, bump), .02
            L.new(noise_tex(scale, 10), b.inputs["Height"])
            L.new(b.outputs[0], bsdf.inputs["Normal"])
        if glow:
            bsdf.inputs["Emission Color"].default_value, bsdf.inputs["Emission Strength"].default_value = (*glow, 1), power
        # Dusty air: mix towards the fog color with distance from the camera.
        cam, fall, fog, mx = N.new("ShaderNodeCameraData"), N.new("ShaderNodeMath"), N.new("ShaderNodeEmission"), N.new("ShaderNodeMixShader")
        div, inv, path, only = N.new("ShaderNodeMath"), N.new("ShaderNodeMath"), N.new("ShaderNodeLightPath"), N.new("ShaderNodeMath")
        div.operation, div.inputs[1].default_value = "DIVIDE", -self.fog_length
        fall.operation, inv.operation, inv.inputs[0].default_value, only.operation = "EXPONENT", "SUBTRACT", 1.0, "MULTIPLY"
        L.new(cam.outputs["View Distance"], div.inputs[0]); L.new(div.outputs[0], fall.inputs[0]); L.new(fall.outputs[0], inv.inputs[1])
        L.new(inv.outputs[0], only.inputs[0]); L.new(path.outputs["Is Camera Ray"], only.inputs[1])
        fog.inputs[0].default_value = (*self.fog_color, 1)
        L.new(only.outputs[0], mx.inputs[0]); L.new(bsdf.outputs[0], mx.inputs[1]); L.new(fog.outputs[0], mx.inputs[2])
        L.new(mx.outputs[0], out.inputs[0])
        self.made[name] = m
        return m


def new_object(name, mesh, mat=None, matrix=None, smooth=False, parent=None):
    o = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(o)
    if mat and not mesh.materials:
        mesh.materials.append(mat)
    if matrix is not None:
        o.matrix_world = matrix
    if smooth:
        mesh.shade_smooth()
    if parent:
        o.parent = parent
    return o


def box(name, center, half, mat, yaw=0.0, pitch=0.0, bevel=0.006):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=2.0)
    bmesh.ops.scale(bm, vec=half, verts=bm.verts)
    if bevel:
        bmesh.ops.bevel(bm, geom=bm.edges[:], offset=min(bevel, min(half) * .6), segments=2, affect="EDGES")
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me); bm.free()
    return new_object(name, me, mat, Matrix.Translation(center) @ Matrix.Rotation(yaw, 4, "Z") @ Matrix.Rotation(-pitch, 4, "Y"))


def tube(name, a, b, r, mat, sides=20):
    a, b = Vector(a), Vector(b)
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=sides, radius1=r, radius2=r, depth=(b - a).length)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me); bm.free()
    return new_object(name, me, mat, Matrix.Translation((a + b) / 2) @ (b - a).to_track_quat("Z", "Y").to_matrix().to_4x4(), smooth=True)


def rock(name, center, half, mat, yaw=0.0, seed=0, detail=3, rough=.35):
    """A boulder that fills the same box as the solid shape in the simulator."""
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=detail, radius=1.0)
    off = Vector((seed * 7.3, seed * 1.7, seed * 3.1))
    for v in bm.verts:
        p = v.co.copy()
        cube = max(abs(p.x), abs(p.y), abs(p.z))
        p = p.lerp(p / cube, .55)                                           # between a ball and a box
        p *= 1 + rough * noise.noise(p * 1.3 + off) + rough * .35 * noise.noise(p * 4 + off)
        v.co = p
    lim = [max(abs(v.co[i]) for v in bm.verts) for i in range(3)]
    for v in bm.verts:
        v.co = Vector(v.co[i] / lim[i] * half[i] for i in range(3))
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me); bm.free()
    return new_object(name, me, mat, Matrix.Translation(center) @ Matrix.Rotation(yaw, 4, "Z"), smooth=detail > 2)


# ---- the landscape ------------------------------------------------------------------------------
def height(x, y, lane_len):
    """Dunes everywhere, mountains far away, flat around the lane."""
    dx = max(0.0, -2.5 - x, x - lane_len - 2.5)
    d = math.hypot(dx, max(0.0, abs(y) - .75))
    near = min(1.0, d / 5.0) ** 1.4
    p = Vector((x, y, 0))
    h = .55 * noise.noise(p * .16) + .20 * noise.noise(p * .55) + .05 * noise.noise(p * 1.9)
    ridge = 1 - abs(noise.noise(p * .035 + Vector((3, 9, 1))))
    far = min(1.0, max(0.0, d - 16) / 45) ** 1.5
    return near * h + far * (17 * ridge ** 3 + 3 * noise.noise(p * .12)) - .012 - .04 * near


def landscape(look, lane_len):
    sand = look("sand", RUST, .95, bump=.6, scale=3.0, spots=(.24, .075, .032))
    me = bpy.data.meshes.new("land")
    # Fine near the lane, coarse far away.
    u = np.linspace(-1, 1, 420)
    warp = np.sign(u) * (6 * abs(u) + 104 * abs(u) ** 4)
    X, Y = warp + lane_len / 2, warp
    verts = [(x, y, height(x, y, lane_len)) for y in Y for x in X]
    n = len(X)
    faces = [(j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i) for j in range(n - 1) for i in range(n - 1)]
    me.from_pydata(verts, [], faces)
    new_object("land", me, sand, smooth=True)
    stone = look("stone", (.23, .09, .05), .9, bump=.9, scale=6.0, spots=(.36, .17, .10))
    rnd = random.Random(4)
    for i in range(260):
        far = rnd.random() ** 2
        x, y = rnd.uniform(-10, lane_len + 10), rnd.choice([-1, 1]) * (1.0 + far * 26 + rnd.random() * .6)
        s = rnd.uniform(.03, .16) * (1 + 5 * far)
        rock(f"stone{i}", (x, y, height(x, y, lane_len) + s * .25), (s * rnd.uniform(.7, 1.4), s, s * rnd.uniform(.5, .9)), stone, rnd.uniform(0, 6), i, 3)


def sky(strength=1.0, sun=(math.radians(66), 0, math.radians(148)), sun_power=4.6, fog=FOG):
    w = bpy.data.worlds.new("mars")
    bpy.context.scene.world = w
    w.use_nodes = True
    N, L = w.node_tree.nodes, w.node_tree.links
    N.clear()
    out, bg, co, sep, ramp = (N.new(f"ShaderNode{k}") for k in ("OutputWorld", "Background", "TexCoord", "SeparateXYZ", "ValToRGB"))
    e = ramp.color_ramp.elements
    e[0].position, e[0].color, e[1].position, e[1].color = .0, (*fog, 1), .75, (.045, .030, .050, 1)
    for p, c in ((.07, tuple(c * f / g for c, f, g in zip((.70, .31, .16), fog, FOG))), (.25, tuple(c * f / g for c, f, g in zip((.36, .16, .12), fog, FOG)))):
        q = e.new(p)
        q.color = (*c, 1)
    L.new(co.outputs["Generated"], sep.inputs[0]); L.new(sep.outputs[2], ramp.inputs[0]); L.new(ramp.outputs[0], bg.inputs[0])
    bg.inputs[1].default_value = strength
    L.new(bg.outputs[0], out.inputs[0])
    d = bpy.data.lights.new("sun", "SUN")
    d.energy, d.angle, d.color = sun_power, math.radians(1.2), (1.0, .72, .50)
    o = bpy.data.objects.new("sun", d)
    o.rotation_euler = sun
    bpy.context.scene.collection.objects.link(o)


def lamp(kind, pos, color, power, size=.2, target=None, spot=60):
    d = bpy.data.lights.new("lamp", kind)
    d.energy, d.color = power, color
    if kind == "AREA":
        d.size = size
    else:
        d.shadow_soft_size = size
    if kind == "SPOT":
        d.spot_size, d.spot_blend = math.radians(spot), .5
    o = bpy.data.objects.new("lamp", d)
    o.location = pos
    if target is not None:
        o.rotation_euler = (Vector(target) - Vector(pos)).to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.collection.objects.link(o)
    return o


# ---- the course, dressed up ----------------------------------------------------------------------
def colony(look, lane_len, dead=True):
    """Domes, masts, a crashed ship. `dead` = the lights are still off."""
    white = look("hullpaint", (.72, .71, .69), .42, .1, bump=.08, scale=20, dust=.4, spots=(.50, .47, .44))
    steel = look("steel", (.40, .40, .42), .38, .9, bump=.1, scale=40, dust=.35)
    dark = look("dark", (.03, .03, .035), .45, .6, dust=.25)
    win = look("window", (.02, .02, .03), .15, glow=(1.0, .62, .25), power=.05 if dead else 16)
    rnd = random.Random(9)
    for x, y, r in ((1.5, 5.2, 1.5), (5.2, 6.8, 2.1), (9.5, 5.6, 1.3), (12.8, 7.8, 1.9), (3.0, -7.0, 1.6), (8.0, -8.2, 2.2), (14.5, -6.2, 1.5)):
        z = height(x, y, lane_len)
        me = bpy.data.meshes.new("dome")
        bm = bmesh.new()
        bmesh.ops.create_uvsphere(bm, u_segments=48, v_segments=24, radius=r)
        bm.to_mesh(me); bm.free()
        new_object("dome", me, white, Matrix.Translation((x, y, z - .25 * r)) @ Matrix.Diagonal((1, 1, .82, 1)), smooth=True)
        for i in range(12):
            a = i * math.tau / 12
            box("win", (x + .955 * r * math.cos(a), y + .955 * r * math.sin(a), z + .02 * r), (.02, .11 * r, .05 * r), win, a, bevel=.004)
            tube("rib", (x + 1.0 * r * math.cos(a + .26), y + 1.0 * r * math.sin(a + .26), z - .25 * r), (x + .3 * r * math.cos(a + .26), y + .3 * r * math.sin(a + .26), z + .54 * r), .018, steel, 8)
        tube("lock", (x, y, z + .1), (x, y - math.copysign(r + .55, y), z + .1), .32 * r, white, 28)
    for i in range(9):
        x, y = rnd.uniform(-1, lane_len + 5), rnd.choice([-1, 1]) * rnd.uniform(3, 9)
        z, hgt = height(x, y, lane_len), rnd.uniform(1.6, 3.4)
        lean = Vector((rnd.uniform(-.5, .5), rnd.uniform(-.5, .5), hgt))
        tube("mast", (x, y, z), Vector((x, y, z)) + lean, .025, steel, 8)
        tube("dish", Vector((x, y, z)) + lean, Vector((x, y, z)) + lean * 1.02 + Vector((.05, 0, 0)), .28, white, 24)
    # the crashed ship
    base = Vector((lane_len * .55, 11.5, height(lane_len * .55, 11.5, lane_len) + .7))
    nose = base + Vector((-5.5, 1.2, 1.7))
    tube("ship", base, nose, 1.05, white, 40)
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=40, radius1=1.05, radius2=.12, depth=2.6)
    me = bpy.data.meshes.new("nose")
    bm.to_mesh(me); bm.free()
    d = (nose - base).normalized()
    new_object("nose", me, white, Matrix.Translation(nose + d * 1.3) @ d.to_track_quat("Z", "Y").to_matrix().to_4x4(), smooth=True)
    for a in range(4):
        q = d.to_track_quat("Z", "Y") @ Quaternion((0, 0, 1), a * math.pi / 2)
        f = box("fin", (0, 0, 0), (.9, .04, .8), dark)
        f.matrix_world = Matrix.Translation(base + d * .5) @ q.to_matrix().to_4x4() @ Matrix.Translation((1.5, 0, 0))


def beacon(look, x, on=False):
    """The goal: a rescue lamp on a tripod, just behind the finish line."""
    steel, dark = look("steel"), look("dark")
    core = look("coreon" if on else "coreoff", (.3, .3, .3), .3, glow=(1.0, .72, .38) if on else (1.0, .08, .03), power=40 if on else 3)
    top = Vector((x, 0, .62))
    for a in range(3):
        c, s = math.cos(a * math.tau / 3 + .5), math.sin(a * math.tau / 3 + .5)
        tube("leg", (x + .22 * c, .22 * s, -.01), top, .009, steel, 12)
        tube("foot", (x + .22 * c, .22 * s, -.01), (x + .22 * c, .22 * s, .008), .025, dark, 20)
    tube("base", top - Vector((0, 0, .02)), top + Vector((0, 0, .03)), .05, dark, 32)
    tube("lamp", top + Vector((0, 0, .03)), top + Vector((0, 0, .12)), .034, core, 32)
    tube("cap", top + Vector((0, 0, .12)), top + Vector((0, 0, .14)), .045, dark, 32)
    tube("aerial", top + Vector((.03, 0, .12)), top + Vector((.03, 0, .42)), .003, steel, 8)
    lamp("POINT", (x - .08, 0, .70), (1.0, .72, .40) if on else (1.0, .10, .04), 60 if on else 4, .05)


# ---- the robot --------------------------------------------------------------------------------------
class Robot:
    """NovaQ from its own CAD files, moved by the recorded simulation."""
    PARTS = dict(trunk=("base", "cover", "case", "camera", "camera_mount", "hip_servos", "trim"))
    meshes = {}

    def __init__(self, look, folder, run, accent=(.05, .45, 1.0), y0=0.0, paint=None, lights=True, broken=None, headlight=14):
        z = np.load(run, allow_pickle=False)
        self.t, self.pos, self.quat, self.info = z["t"], z["pos"].copy(), z["quat"], json.loads(str(z["info"]))
        self.pos[..., 1] += y0
        white = look("shell" + str(paint), paint or (.86, .86, .85), .32, 0, coat=.5, bump=.02, scale=60, dust=.10)
        black, servo = look("rubber", (.012, .012, .014), .5), look("servo", (.03, .03, .034), .35, coat=.4)
        led = look("led" + str(accent), accent, .3, glow=accent, power=22)
        lens = look("lens", (.0, .0, .0), .05, coat=1.0)
        mats = dict(base=black, cover=white, case=white, camera=servo, camera_mount=black, hip_servos=servo, trim=led, shoulder=white, shin=white, foot=black, shin_servo=servo)
        hurt = look("hurt", (.55, .02, .01), .35, glow=(1.0, .04, .01), power=.12) if broken else None        # the leg with the dead servo
        self.empties = []
        for i, b in enumerate(self.info["bodies"]):
            e = bpy.data.objects.new(b, None)
            e.rotation_mode = "QUATERNION"
            e.hide_render = False
            bpy.context.scene.collection.objects.link(e)
            self.empties.append(e)
            leg, _, part = b.partition("_")
            parts = self.PARTS["trunk"] if b == "trunk" else ([f"shoulder_{leg}"] if part == "shoulder" else [f"{p}_{leg}" for p in ("shin", "foot", "shin_servo")])
            for p in parts:
                kind = p.rsplit("_", 1)[0] if p[-2:] in ("FL", "FR", "BL", "BR") else p
                red = broken and p[-2:] == broken
                key = (p, str(paint), accent, red)
                if key not in Robot.meshes:
                    before = set(bpy.data.objects)
                    bpy.ops.wm.stl_import(filepath=f"{folder}/{p}.stl")
                    o = (set(bpy.data.objects) - before).pop()
                    me = o.data
                    bpy.data.objects.remove(o)
                    me.materials.clear()
                    me.materials.append(hurt if red and kind != "foot" else mats[kind])
                    me.shade_smooth_by_angle(angle=math.radians(32)) if hasattr(me, "shade_smooth_by_angle") else me.shade_flat()
                    Robot.meshes[key] = me
                new_object(p, Robot.meshes[key], parent=e)
            if b == "trunk" and lights:
                for s in (-1, 1):
                    o = tube("eye", (.0835, s * .018, .086), (.0855, s * .018, .086), .0085, lens, 24)
                    o.parent = e
                ring = tube("eyeglow", (.0832, 0, .086), (.0845, 0, .086), .0045, led, 24)
                ring.parent = e
                head = lamp("SPOT", (.095, 0, .088), (.75, .88, 1.0), headlight, .01, (1.0, 0, -.12), 62)
                head.parent = e

    def at(self, t):
        """Positions and rotations at any moment, so slow motion stays smooth."""
        i = int(np.clip(np.searchsorted(self.t, t) - 1, 0, len(self.t) - 2))
        a = float(np.clip((t - self.t[i]) / (self.t[i + 1] - self.t[i]), 0, 1))
        p = self.pos[i] * (1 - a) + self.pos[i + 1] * a
        q = [Quaternion(self.quat[i][k]).slerp(Quaternion(self.quat[i + 1][k]), a) for k in range(len(p))]
        return p, q

    def when(self, x):
        """The first moment the trunk is past x."""
        return float(self.t[np.argmax(self.pos[:, 0, 0] >= x)])

    def key(self, frame, t):
        p, q = self.at(t)
        for k, e in enumerate(self.empties):
            r = q[k]
            if e.get("last") is not None and Quaternion(e["last"]).dot(r) < 0:
                r = -r
            e["last"] = list(r)
            e.location, e.rotation_quaternion = p[k], r
            e.keyframe_insert("location", frame=frame)
            e.keyframe_insert("rotation_quaternion", frame=frame)
        return p[0]


def camera(lens=35, focus=None, fstop=2.8):
    d = bpy.data.cameras.new("cam")
    o = bpy.data.objects.new("cam", d)
    bpy.context.scene.collection.objects.link(o)
    bpy.context.scene.camera = o
    d.lens, d.clip_start, d.clip_end = lens, .01, 400
    if focus is not None:
        d.dof.use_dof, d.dof.focus_distance, d.dof.aperture_fstop = True, focus, fstop
    o.rotation_mode = "QUATERNION"
    return o


def aim(cam, frame, eye, target, roll=0.0, focus=True):
    eye, target = Vector(eye), Vector(target)
    q = (target - eye).to_track_quat("-Z", "Y") @ Quaternion((0, 0, 1), roll)
    if cam.get("last") is not None and Quaternion(cam["last"]).dot(q) < 0:
        q = -q
    cam["last"] = list(q)
    cam.location, cam.rotation_quaternion = eye, q
    cam.keyframe_insert("location", frame=frame)
    cam.keyframe_insert("rotation_quaternion", frame=frame)
    if focus and cam.data.dof.use_dof:
        cam.data.dof.focus_distance = (target - eye).length
        cam.data.dof.keyframe_insert("focus_distance", frame=frame)


def floating_dust(look, center, spread, n=160, seed=0, frames=60):
    """Grains that drift through the light."""
    rnd = random.Random(seed)
    m = look("mote", (.9, .5, .3), .9, glow=(1.0, .50, .25), power=.6)
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=1, radius=1)
    me = bpy.data.meshes.new("mote")
    bm.to_mesh(me); bm.free()
    for i in range(n):
        o = new_object("mote", me, m)
        s = rnd.uniform(.0006, .0022)
        o.scale = (s, s, s)
        p = Vector(center) + Vector(rnd.uniform(-a, a) for a in spread)
        p.z = abs(p.z)
        for f in (0, frames):
            o.location = p + Vector((-.5, .12, .05)) * f / 24 * rnd.uniform(.5, 1.2)
            o.keyframe_insert("location", frame=f)


def setup(samples=48, size=(1920, 1080), blur=True):
    s = bpy.context.scene
    s.render.engine = "CYCLES"
    s.render.resolution_x, s.render.resolution_y, s.render.fps = *size, 24
    c = s.cycles
    c.samples, c.use_adaptive_sampling, c.adaptive_threshold, c.use_denoising = samples, True, .02, True
    c.max_bounces, c.diffuse_bounces, c.glossy_bounces, c.transparent_max_bounces = 6, 3, 3, 8
    c.sample_clamp_indirect = 4.0
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for kind in os.environ.get("CYCLES", "OPTIX,CUDA").split(","):
        try:
            prefs.compute_device_type = kind
            prefs.refresh_devices()
            if any(d.type == kind for d in prefs.devices):
                for d in prefs.devices:
                    d.use = d.type == kind
                c.device, c.denoiser, c.denoising_use_gpu = "GPU", "OPENIMAGEDENOISE", True
                print("rendering with", kind, [d.name for d in prefs.devices if d.use])
                break
        except TypeError:
            pass
    s.render.use_persistent_data, s.render.use_motion_blur, s.render.motion_blur_shutter = True, blur, .45
    s.view_settings.view_transform, s.view_settings.look = "AgX", "AgX - Medium High Contrast"
    s.view_settings.exposure = .35
    s.render.image_settings.file_format, s.render.image_settings.quality = "JPEG", 96


def fresh():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    Robot.meshes = {}
