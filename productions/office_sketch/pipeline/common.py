"""Shared helpers for the office-sketch production (Blender 5.x, bpy)."""
import bpy, bmesh, math
from mathutils import Vector, Matrix, Euler

FPS = 30


# ---------------------------------------------------------------- collections
def coll(name, parent=None):
    c = bpy.data.collections.get(name)
    if c is None:
        c = bpy.data.collections.new(name)
        (parent or bpy.context.scene.collection).children.link(c)
    return c


def link(ob, collection):
    for c in ob.users_collection:
        c.objects.unlink(ob)
    collection.objects.link(ob)
    return ob


# ------------------------------------------------------------------ materials
def _bsdf(m):
    return m.node_tree.nodes.get("Principled BSDF")


def mat(name, color=(0.8, 0.8, 0.8), rough=0.5, metal=0.0, spec=0.5, emit=None,
        emit_strength=0.0, alpha=1.0, transmission=0.0, coat=0.0, sheen=0.0, ior=1.45):
    m = bpy.data.materials.get(name)
    if m:
        return m
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = _bsdf(m)
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    b.inputs["IOR"].default_value = ior
    if "Specular IOR Level" in b.inputs:
        b.inputs["Specular IOR Level"].default_value = spec
    if emit:
        b.inputs["Emission Color"].default_value = (*emit, 1)
        b.inputs["Emission Strength"].default_value = emit_strength
    if transmission:
        b.inputs["Transmission Weight"].default_value = transmission
    if coat:
        b.inputs["Coat Weight"].default_value = coat
    if sheen:
        b.inputs["Sheen Weight"].default_value = sheen
    if alpha < 1:
        b.inputs["Alpha"].default_value = alpha
    return m


def node_mat(name):
    """Return (material, nodes, links, bsdf) for procedural building."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    return m, nt.nodes, nt.links, _bsdf(m)


def tex_coord(nodes, mode="Object"):
    tc = nodes.new("ShaderNodeTexCoord")
    return tc.outputs[mode]


def ramp(nodes, stops):
    r = nodes.new("ShaderNodeValToRGB")
    el = r.color_ramp.elements
    while len(el) < len(stops):
        el.new(0.5)
    for e, (pos, col) in zip(el, stops):
        e.position = pos
        e.color = (*col, 1) if len(col) == 3 else col
    return r


def wood_mat(name, light=(0.78, 0.62, 0.42), dark=(0.55, 0.38, 0.22), scale=1.0,
             rough=0.42, axis="X", coat=0.25):
    """Plank-like wood: stretched noise grain + fine streaks, slight coat."""
    m, N, L, b = node_mat(name)
    co = tex_coord(N, "Object")
    mp = N.new("ShaderNodeMapping")
    sx = (0.08, 1.0, 1.0) if axis == "X" else (1.0, 0.08, 1.0)
    mp.inputs["Scale"].default_value = (sx[0] * scale * 6, sx[1] * scale * 6, 6 * scale)
    L.new(co, mp.inputs["Vector"])
    nz = N.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 2.0
    nz.inputs["Detail"].default_value = 8
    nz.inputs["Distortion"].default_value = 1.5
    L.new(mp.outputs[0], nz.inputs["Vector"])
    wv = N.new("ShaderNodeTexWave")
    wv.wave_type = "BANDS"
    wv.bands_direction = "Y" if axis == "X" else "X"
    wv.inputs["Scale"].default_value = 3.0
    wv.inputs["Distortion"].default_value = 6.0
    wv.inputs["Detail"].default_value = 3
    L.new(mp.outputs[0], wv.inputs["Vector"])
    mix = N.new("ShaderNodeMix")
    mix.data_type = "FLOAT"
    mix.inputs[0].default_value = 0.45
    L.new(nz.outputs["Fac"], mix.inputs[2])
    L.new(wv.outputs["Fac"], mix.inputs[3])
    r = ramp(N, [(0.25, dark), (0.75, light)])
    L.new(mix.outputs[0], r.inputs[0])
    L.new(r.outputs[0], b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = rough
    b.inputs["Coat Weight"].default_value = coat
    b.inputs["Coat Roughness"].default_value = 0.2
    bump = N.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.05
    L.new(mix.outputs[0], bump.inputs["Height"])
    L.new(bump.outputs[0], b.inputs["Normal"])
    return m


def fabric_mat(name, color, scale=180.0, rough=0.85, bump=0.15, sheen=0.12, var=0.06):
    """Woven fabric: fine noise bump + subtle colour variation + sheen."""
    m, N, L, b = node_mat(name)
    co = tex_coord(N, "Object")
    nz = N.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = scale
    nz.inputs["Detail"].default_value = 2
    L.new(co, nz.inputs["Vector"])
    nz2 = N.new("ShaderNodeTexNoise")
    nz2.inputs["Scale"].default_value = 3
    L.new(co, nz2.inputs["Vector"])
    c0 = tuple(max(0, c * (1 - var)) for c in color)
    c1 = tuple(min(1, c * (1 + var)) for c in color)
    r = ramp(N, [(0.3, c0), (0.7, c1)])
    L.new(nz2.outputs["Fac"], r.inputs[0])
    L.new(r.outputs[0], b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = rough
    b.inputs["Sheen Weight"].default_value = sheen
    b.inputs["Sheen Roughness"].default_value = 0.5
    bp = N.new("ShaderNodeBump")
    bp.inputs["Strength"].default_value = bump
    L.new(nz.outputs["Fac"], bp.inputs["Height"])
    L.new(bp.outputs[0], b.inputs["Normal"])
    return m


def knit_mat(name, color, rib_scale=55.0, axis="X", bump=0.5):
    """Rib-knit (vertical ribs) for sweaters."""
    m, N, L, b = node_mat(name)
    co = tex_coord(N, "Object")
    wv = N.new("ShaderNodeTexWave")
    wv.wave_type = "BANDS"
    wv.bands_direction = axis
    wv.wave_profile = "SIN"
    wv.inputs["Scale"].default_value = rib_scale
    wv.inputs["Distortion"].default_value = 0.3
    L.new(co, wv.inputs["Vector"])
    nz = N.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 400
    L.new(co, nz.inputs["Vector"])
    mx = N.new("ShaderNodeMath")
    mx.operation = "MULTIPLY_ADD"
    mx.inputs[1].default_value = 0.25
    L.new(nz.outputs["Fac"], mx.inputs[0])
    L.new(wv.outputs["Fac"], mx.inputs[2])
    c0 = tuple(c * 0.8 for c in color)
    r = ramp(N, [(0.2, c0), (0.9, color)])
    L.new(wv.outputs["Fac"], r.inputs[0])
    L.new(r.outputs[0], b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = 0.9
    b.inputs["Sheen Weight"].default_value = 0.2
    b.inputs["Sheen Roughness"].default_value = 0.4
    bp = N.new("ShaderNodeBump")
    bp.inputs["Strength"].default_value = bump
    bp.inputs["Distance"].default_value = 0.004
    L.new(mx.outputs[0], bp.inputs["Height"])
    L.new(bp.outputs[0], b.inputs["Normal"])
    return m


def emission_mat(name, color=(1, 1, 1), strength=10.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    e = nt.nodes.new("ShaderNodeEmission")
    e.inputs[0].default_value = (*color, 1)
    e.inputs[1].default_value = strength
    o = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(e.outputs[0], o.inputs[0])
    return m


# ----------------------------------------------------------------- primitives
def _obj_from_bm(name, bm, material=None, smooth=False):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    if material:
        me.materials.append(material)
    if smooth:
        for p in me.polygons:
            p.use_smooth = True
    return ob


def box(name, size, loc=(0, 0, 0), material=None, bevel=0.004, rot=(0, 0, 0), segs=2):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=Vector(size), verts=bm.verts)
    ob = _obj_from_bm(name, bm, material)
    ob.location = loc
    ob.rotation_euler = rot
    if bevel > 0:
        md = ob.modifiers.new("bevel", "BEVEL")
        md.width = bevel
        md.segments = segs
        md.limit_method = "ANGLE"
        md.harden_normals = False
        for p in ob.data.polygons:
            p.use_smooth = True
        add_wnormal(ob)
    return ob


def add_wnormal(ob):
    md = ob.modifiers.new("wn", "WEIGHTED_NORMAL")
    md.keep_sharp = True


def cyl(name, r, depth, loc=(0, 0, 0), material=None, verts=32, rot=(0, 0, 0), bevel=0.0,
        r2=None):
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=verts, radius1=r,
                          radius2=r if r2 is None else r2, depth=depth)
    ob = _obj_from_bm(name, bm, material, smooth=True)
    ob.location = loc
    ob.rotation_euler = rot
    if bevel:
        md = ob.modifiers.new("bevel", "BEVEL")
        md.width = bevel
        md.segments = 2
        md.limit_method = "ANGLE"
    add_wnormal(ob)
    return ob


def sphere(name, r, loc=(0, 0, 0), material=None, seg=32, rings=16, scale=(1, 1, 1)):
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=seg, v_segments=rings, radius=r)
    ob = _obj_from_bm(name, bm, material, smooth=True)
    ob.location = loc
    ob.scale = scale
    return ob


def torus(name, R, r, loc=(0, 0, 0), material=None, seg=64, rseg=16, rot=(0, 0, 0)):
    me = bpy.data.meshes.new(name)
    vs, fs = [], []
    for i in range(seg):
        a = 2 * math.pi * i / seg
        for j in range(rseg):
            b = 2 * math.pi * j / rseg
            vs.append(((R + r * math.cos(b)) * math.cos(a), (R + r * math.cos(b)) * math.sin(a),
                       r * math.sin(b)))
    for i in range(seg):
        for j in range(rseg):
            a = i * rseg + j
            b = ((i + 1) % seg) * rseg + j
            c = ((i + 1) % seg) * rseg + (j + 1) % rseg
            d = i * rseg + (j + 1) % rseg
            fs.append((a, b, c, d))
    me.from_pydata(vs, [], fs)
    for p in me.polygons:
        p.use_smooth = True
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    if material:
        me.materials.append(material)
    ob.location = loc
    ob.rotation_euler = rot
    return ob


def mesh_from(name, verts, faces, material=None, smooth=True, subsurf=0):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(v) for v in verts], [], faces)
    me.validate()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    if material:
        me.materials.append(material)
    if smooth:
        for p in me.polygons:
            p.use_smooth = True
    if subsurf:
        md = ob.modifiers.new("subd", "SUBSURF")
        md.levels = subsurf
        md.render_levels = subsurf
    return ob


def loft(name, rings, material=None, cap_start=True, cap_end=True, subsurf=2, smooth=True):
    """rings: list of lists of Vector (same length); builds a closed tube."""
    n = len(rings[0])
    verts = [v for ring in rings for v in ring]
    faces = []
    for i in range(len(rings) - 1):
        for j in range(n):
            a = i * n + j
            b = i * n + (j + 1) % n
            faces.append((a, b, b + n, a + n))
    if cap_start:
        c = sum(rings[0], Vector()) / n
        verts.append(c)
        ci = len(verts) - 1
        for j in range(n):
            faces.append((ci, (j + 1) % n, j))
    if cap_end:
        base = (len(rings) - 1) * n
        c = sum(rings[-1], Vector()) / n
        verts.append(c)
        ci = len(verts) - 1
        for j in range(n):
            faces.append((ci, base + j, base + (j + 1) % n))
    return mesh_from(name, verts, faces, material, smooth, subsurf)


def ellipse_ring(center, rx, ry, n=16, frame=None, power=2.0, phase=0.0):
    """Super-ellipse ring in the frame (x_axis, y_axis) around center."""
    xa, ya = frame if frame else (Vector((1, 0, 0)), Vector((0, 1, 0)))
    out = []
    for k in range(n):
        a = 2 * math.pi * k / n + phase
        c, s = math.cos(a), math.sin(a)
        e = 2.0 / power
        cx = math.copysign(abs(c) ** e, c)
        sy = math.copysign(abs(s) ** e, s)
        out.append(center + xa * (rx * cx) + ya * (ry * sy))
    return out


def set_parent(child, parent, keep=True):
    mw = child.matrix_world.copy()
    child.parent = parent
    if keep:
        child.matrix_parent_inverse = parent.matrix_world.inverted()


def lerp(a, b, t):
    return a + (b - a) * t


def smoothstep(t):
    t = max(0.0, min(1.0, t))
    return t * t * (3 - 2 * t)
