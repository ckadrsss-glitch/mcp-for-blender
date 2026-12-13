"""Office corridor + meeting room set.

World layout (metres, Z up):
  Meeting room  x 0..10, y 0..7, ceiling 3.0
  Corridor      x 10..12.2, y -3.5..16, ceiling 2.8 (door into room on x=10 at y 0.7..1.7)
"""
import bpy, math, random
from mathutils import Vector
from common import *

R = random.Random(7)
ROOM_H = 3.0
COR_H = 2.8
COR_X0, COR_X1 = 10.15, 12.35
DOOR_Y0, DOOR_Y1 = 0.65, 1.75


# ------------------------------------------------------------------ materials
def floor_mat(name, light, dark, plank=(1.2, 0.18), rough=0.35):
    m, N, L, b = node_mat(name)
    co = tex_coord(N, "Object")
    br = N.new("ShaderNodeTexBrick")
    br.offset = 0.37
    br.inputs["Scale"].default_value = 1.0
    br.inputs["Mortar Size"].default_value = 0.004
    br.inputs["Brick Width"].default_value = plank[0]
    br.inputs["Row Height"].default_value = plank[1]
    br.inputs["Color1"].default_value = (1, 1, 1, 1)
    br.inputs["Color2"].default_value = (0.55, 0.55, 0.55, 1)
    br.inputs["Mortar"].default_value = (0, 0, 0, 1)
    L.new(co, br.inputs["Vector"])
    mp = N.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (0.6, 9.0, 1.0)
    L.new(co, mp.inputs["Vector"])
    nz = N.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 3
    nz.inputs["Detail"].default_value = 9
    nz.inputs["Distortion"].default_value = 2
    L.new(mp.outputs[0], nz.inputs["Vector"])
    mul = N.new("ShaderNodeMix")
    mul.data_type = "RGBA"
    mul.blend_type = "MULTIPLY"
    mul.inputs[0].default_value = 0.6
    r = ramp(N, [(0.3, dark), (0.7, light)])
    L.new(nz.outputs["Fac"], r.inputs[0])
    L.new(r.outputs[0], mul.inputs[6])
    L.new(br.outputs["Color"], mul.inputs[7])
    L.new(mul.outputs[2], b.inputs["Base Color"])
    rr = N.new("ShaderNodeMapRange")
    rr.inputs[3].default_value = rough + 0.15
    rr.inputs[4].default_value = rough - 0.1
    L.new(nz.outputs["Fac"], rr.inputs[0])
    L.new(rr.outputs[0], b.inputs["Roughness"])
    bp = N.new("ShaderNodeBump")
    bp.inputs["Strength"].default_value = 0.25
    L.new(br.outputs["Fac"], bp.inputs["Height"])
    L.new(bp.outputs[0], b.inputs["Normal"])
    b.inputs["Coat Weight"].default_value = 0.15
    return m


def paint_mat(name, color, rough=0.75):
    m, N, L, b = node_mat(name)
    co = tex_coord(N, "Object")
    nz = N.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 60
    nz.inputs["Detail"].default_value = 4
    L.new(co, nz.inputs["Vector"])
    c0 = tuple(c * 0.97 for c in color)
    r = ramp(N, [(0.4, c0), (0.6, color)])
    L.new(nz.outputs["Fac"], r.inputs[0])
    L.new(r.outputs[0], b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = rough
    bp = N.new("ShaderNodeBump")
    bp.inputs["Strength"].default_value = 0.03
    L.new(nz.outputs["Fac"], bp.inputs["Height"])
    L.new(bp.outputs[0], b.inputs["Normal"])
    return m


def grid_ceiling_mat(name, color, line=(0.0, 0.0, 0.0), cell=0.6, mortar=0.01, rough=0.9,
                     holes=False):
    m, N, L, b = node_mat(name)
    co = tex_coord(N, "Object")
    br = N.new("ShaderNodeTexBrick")
    br.offset = 0.0
    br.inputs["Scale"].default_value = 1.0
    br.inputs["Brick Width"].default_value = cell
    br.inputs["Row Height"].default_value = cell
    br.inputs["Mortar Size"].default_value = mortar
    br.inputs["Color1"].default_value = (*color, 1)
    br.inputs["Color2"].default_value = (*color, 1)
    br.inputs["Mortar"].default_value = (*line, 1)
    L.new(co, br.inputs["Vector"])
    L.new(br.outputs["Color"], b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = rough
    bp = N.new("ShaderNodeBump")
    bp.inputs["Strength"].default_value = 0.4
    if holes:  # perforated acoustic panel
        vo = N.new("ShaderNodeTexVoronoi")
        vo.inputs["Scale"].default_value = 90
        vo.feature = "F1"
        L.new(co, vo.inputs["Vector"])
        mx = N.new("ShaderNodeMath")
        mx.operation = "MULTIPLY"
        L.new(vo.outputs["Distance"], mx.inputs[0])
        L.new(br.outputs["Fac"], mx.inputs[1])
        L.new(mx.outputs[0], bp.inputs["Height"])
    else:
        L.new(br.outputs["Fac"], bp.inputs["Height"])
    L.new(bp.outputs[0], b.inputs["Normal"])
    return m


def glass_mat(name, rough=0.02, tint=(0.95, 0.98, 0.97)):
    m = mat(name, tint, rough=rough, transmission=1.0, ior=1.45)
    return m


def build_materials():
    M = {}
    M["wall_room"] = paint_mat("wall_room", (0.29, 0.34, 0.37), 0.8)
    M["wall_cor"] = paint_mat("wall_cor", (0.70, 0.73, 0.73), 0.8)
    M["floor_room"] = floor_mat("floor_room", (0.13, 0.065, 0.04), (0.06, 0.028, 0.017))
    M["floor_cor"] = floor_mat("floor_cor", (0.55, 0.50, 0.46), (0.40, 0.37, 0.34), plank=(0.9, 0.2),
                               rough=0.45)
    M["ceil_room"] = grid_ceiling_mat("ceil_room", (0.025, 0.025, 0.027), (0.0, 0, 0), 0.6, 0.006,
                                      holes=True)
    M["ceil_cor"] = grid_ceiling_mat("ceil_cor", (0.75, 0.75, 0.74), (0.6, 0.6, 0.6), 0.6, 0.006)
    M["ring"] = emission_mat("ring_led", (1.0, 0.97, 0.92), 9.0)
    M["panel_led"] = emission_mat("panel_led", (1.0, 0.98, 0.95), 7.0)
    M["table_wood"] = wood_mat("table_wood", (0.68, 0.47, 0.26), (0.50, 0.32, 0.16), scale=0.8)
    M["console_wood"] = wood_mat("console_wood", (0.55, 0.30, 0.12), (0.38, 0.19, 0.07), scale=1.2)
    M["shelf_wood"] = wood_mat("shelf_wood", (0.30, 0.15, 0.07), (0.17, 0.08, 0.035), scale=1.5,
                               axis="Y")
    M["door_wood"] = wood_mat("door_wood", (0.55, 0.30, 0.14), (0.40, 0.20, 0.09), scale=0.5,
                              axis="Y")
    M["dark_metal"] = mat("dark_metal", (0.05, 0.05, 0.055), 0.35, 0.8)
    M["graphite"] = mat("graphite", (0.16, 0.17, 0.18), 0.4, 0.3)
    M["chrome"] = mat("chrome", (0.9, 0.9, 0.9), 0.12, 1.0)
    M["alu"] = mat("alu", (0.75, 0.76, 0.78), 0.3, 1.0)
    M["black_plastic"] = mat("black_plastic", (0.02, 0.02, 0.022), 0.35)
    M["black_gloss"] = mat("black_gloss", (0.01, 0.01, 0.012), 0.05, coat=1.0)
    M["white_plastic"] = mat("white_plastic", (0.9, 0.9, 0.9), 0.3)
    M["chair_fabric"] = fabric_mat("chair_fabric", (0.36, 0.38, 0.37), scale=250)
    M["sofa_fabric"] = fabric_mat("sofa_fabric", (0.32, 0.35, 0.43), scale=160, bump=0.25)
    M["curtain"] = fabric_mat("curtain", (0.24, 0.25, 0.27), scale=300, rough=0.8, sheen=0.2)
    M["leather_black"] = mat("leather_black", (0.025, 0.025, 0.027), 0.45, coat=0.3)
    M["glass"] = glass_mat("glass")
    M["glass_frost"] = mat("glass_frost", (0.62, 0.66, 0.66), rough=0.18, coat=0.6)
    M["tv_screen"] = mat("tv_screen", (0.005, 0.005, 0.006), 0.04, coat=1.0)
    M["door_grey"] = mat("door_grey", (0.06, 0.065, 0.07), 0.45)
    M["frame_grey"] = mat("frame_grey", (0.05, 0.055, 0.06), 0.4, 0.4)
    M["fridge_light"] = emission_mat("fridge_light", (0.9, 0.95, 1.0), 4.0)
    M["rubber"] = mat("rubber", (0.03, 0.03, 0.03), 0.7)
    M["red_plastic"] = mat("red_plastic", (0.6, 0.03, 0.05), 0.3)
    M["blue_plastic"] = mat("blue_plastic", (0.05, 0.12, 0.45), 0.35)
    M["orange"] = mat("orange", (0.9, 0.35, 0.03), 0.4)
    M["yellow_marker"] = mat("yellow_marker", (0.95, 0.9, 0.05), 0.35)
    M["paper"] = mat("paper", (0.92, 0.9, 0.82), 0.8)
    M["skirting"] = mat("skirting", (0.08, 0.08, 0.09), 0.5)
    return M


# --------------------------------------------------------------- architecture
def wall_with_holes(name, p0, p1, h, holes, material, thick=0.12):
    """Vertical wall from p0 to p1 (2D points), holes: list of (u0,u1,z0,z1) in metres along wall."""
    p0, p1 = Vector((*p0, 0)), Vector((*p1, 0))
    d = (p1 - p0)
    length = d.length
    d.normalize()
    n = Vector((-d.y, d.x, 0))
    # split wall into rectangles around holes
    rects = []
    cuts = sorted(holes)
    u = 0.0
    for (u0, u1, z0, z1) in cuts:
        if u0 > u:
            rects.append((u, u0, 0, h))
        if z0 > 0:
            rects.append((u0, u1, 0, z0))
        if z1 < h:
            rects.append((u0, u1, z1, h))
        u = u1
    if u < length:
        rects.append((u, length, 0, h))
    obs = []
    for i, (a, b2, z0, z1) in enumerate(rects):
        c = p0 + d * ((a + b2) / 2) + n * (thick / 2)
        ob = box(f"{name}_{i}", (b2 - a, thick, z1 - z0), (c.x, c.y, (z0 + z1) / 2), material,
                 bevel=0.0)
        ob.rotation_euler.z = math.atan2(d.y, d.x)
        obs.append(ob)
    return obs


def ring_light(name, loc, R=0.55, col=None):
    t = torus(name, R, 0.035, loc, MAT["ring"], seg=72, rseg=10)
    t.scale.z = 0.6
    housing = torus(name + "_house", R, 0.05, (loc[0], loc[1], loc[2] + 0.03), MAT["dark_metal"],
                    seg=72, rseg=10)
    for o in (t, housing):
        link(o, col)
    # actual light source for clean sampling
    ld = bpy.data.lights.new(name + "_L", "AREA")
    ld.shape = "DISK"
    ld.size = R * 2
    ld.energy = 85
    ld.color = (1.0, 0.96, 0.9)
    lo = bpy.data.objects.new(name + "_L", ld)
    lo.location = (loc[0], loc[1], loc[2] - 0.05)
    col.objects.link(lo)
    return t


# ---------------------------------------------------------------- furniture
def make_shell_chair(col):
    """Grey upholstered shell chair on chrome five-star base -> returns root empty (as collection)."""
    parts = []
    # shell: lofted bucket
    rings = []
    for i, (z, w, d, back) in enumerate([(0.0, 0.22, 0.22, 0.0), (0.04, 0.24, 0.24, 0.0),
                                         (0.08, 0.25, 0.25, 0.02), (0.22, 0.27, 0.22, 0.08),
                                         (0.42, 0.26, 0.16, 0.14), (0.52, 0.22, 0.10, 0.16)]):
        ring = []
        for k in range(24):
            a = 2 * math.pi * k / 24
            x = math.cos(a) * w
            y = math.sin(a) * d
            # open front: push front verts lower (seat), back higher
            zz = z if math.sin(a) < 0.3 or i < 3 else 0.06 + 0.02 * i
            ring.append(Vector((x, y - back, zz)))
        rings.append(ring)
    shell = loft("chair_shell", rings, MAT["chair_fabric"], cap_start=True, cap_end=False,
                 subsurf=2)
    sol = shell.modifiers.new("thick", "SOLIDIFY")
    sol.thickness = 0.035
    shell.modifiers.move(1, 0)
    shell.location.z = 0.42
    parts.append(shell)
    seat = cyl("chair_cushion", 0.21, 0.06, (0, 0.02, 0.47), MAT["chair_fabric"], bevel=0.02)
    seat.scale = (1.0, 0.95, 1)
    parts.append(seat)
    parts.append(cyl("chair_post", 0.025, 0.3, (0, 0, 0.26), MAT["chrome"]))
    parts.append(cyl("chair_post2", 0.035, 0.08, (0, 0, 0.38), MAT["black_plastic"]))
    for k in range(5):
        a = 2 * math.pi * k / 5
        leg = box(f"chair_leg{k}", (0.30, 0.04, 0.025), (math.cos(a) * 0.15, math.sin(a) * 0.15, 0.09),
                  MAT["chrome"], bevel=0.008)
        leg.rotation_euler = (0, 0.12, a)
        parts.append(leg)
        parts.append(sphere(f"chair_caster{k}", 0.028, (math.cos(a) * 0.29, math.sin(a) * 0.29, 0.03),
                            MAT["black_plastic"], 16, 8))
    for p in parts:
        link(p, col)
    return parts


def make_exec_chair(col):
    parts = []
    seat = box("exec_seat", (0.5, 0.5, 0.1), (0, 0, 0.48), MAT["leather_black"], bevel=0.04, segs=4)
    back = box("exec_back", (0.48, 0.09, 0.62), (0, 0.27, 0.86), MAT["leather_black"], bevel=0.04, segs=4)
    back.rotation_euler.x = -0.12
    head = box("exec_head", (0.36, 0.08, 0.16), (0, 0.31, 1.25), MAT["leather_black"], bevel=0.035, segs=4)
    parts += [seat, back, head]
    for s in (-1, 1):
        parts.append(box(f"exec_arm{s}", (0.05, 0.36, 0.04), (s * 0.27, 0.02, 0.68), MAT["black_plastic"],
                         bevel=0.012))
        parts.append(box(f"exec_armpost{s}", (0.04, 0.05, 0.2), (s * 0.27, 0.08, 0.57), MAT["black_plastic"],
                         bevel=0.01))
    parts.append(cyl("exec_post", 0.028, 0.32, (0, 0, 0.26), MAT["chrome"]))
    for k in range(5):
        a = 2 * math.pi * k / 5
        leg = box(f"exec_leg{k}", (0.32, 0.045, 0.03), (math.cos(a) * 0.16, math.sin(a) * 0.16, 0.09),
                  MAT["black_plastic"], bevel=0.01)
        leg.rotation_euler = (0, 0.1, a)
        parts.append(leg)
        parts.append(sphere(f"exec_caster{k}", 0.03, (math.cos(a) * 0.31, math.sin(a) * 0.31, 0.03),
                            MAT["black_plastic"], 16, 8))
    for p in parts:
        link(p, col)
    return parts


def group(name, parts, col, loc=(0, 0, 0), rotz=0.0):
    e = bpy.data.objects.new(name, None)
    e.empty_display_size = 0.3
    col.objects.link(e)
    for p in parts:
        p.parent = e
    e.location = loc
    e.rotation_euler.z = rotz
    return e


def instance_group(name, src_parts, col, loc, rotz):
    """Linked duplicates of a group of parts (cheap memory, shared meshes)."""
    e = bpy.data.objects.new(name, None)
    col.objects.link(e)
    for p in src_parts:
        q = p.copy()
        col.objects.link(q)
        q.parent = e
        q.matrix_parent_inverse.identity()
        if p.parent:
            q.location = p.location
            q.rotation_euler = p.rotation_euler
            q.scale = p.scale
    e.location = loc
    e.rotation_euler.z = rotz
    return e


def make_sofa(col, x0, x1, y0, y1):
    """Modular grey sofa, back on +y side (towards table)."""
    parts = []
    L_ = x1 - x0
    D = y1 - y0
    cx = (x0 + x1) / 2
    base = box("sofa_base", (L_, D, 0.28), (cx, (y0 + y1) / 2, 0.2), MAT["sofa_fabric"], bevel=0.05, segs=4)
    parts.append(base)
    back = box("sofa_back", (L_, 0.25, 0.42), (cx, y1 - 0.125, 0.55), MAT["sofa_fabric"], bevel=0.08, segs=5)
    parts.append(back)
    for s, x in ((-1, x0 + 0.12), (1, x1 - 0.12)):
        parts.append(box(f"sofa_arm{s}", (0.24, D, 0.55), (x, (y0 + y1) / 2, 0.36), MAT["sofa_fabric"],
                         bevel=0.07, segs=5))
    n = 3
    w = (L_ - 0.48) / n
    for i in range(n):
        x = x0 + 0.24 + w * (i + 0.5)
        c = box(f"sofa_seat{i}", (w - 0.02, D - 0.3, 0.16), (x, y0 + (D - 0.25) / 2, 0.42), MAT["sofa_fabric"],
                bevel=0.06, segs=5)
        parts.append(c)
        pb = box(f"sofa_pillow{i}", (w - 0.08, 0.2, 0.45), (x, y1 - 0.33, 0.72), MAT["sofa_fabric"],
                 bevel=0.09, segs=5)
        pb.rotation_euler.x = 0.18
        md = pb.modifiers.new("ss", "SUBSURF")
        md.levels = 1
        parts.append(pb)
    for p in parts:
        link(p, col)
    return parts


def make_curtain(col, x, y0, y1, h):
    n_u = 360
    n_v = 6
    verts, faces = [], []
    for j in range(n_v + 1):
        z = h * j / n_v
        for i in range(n_u + 1):
            y = y0 + (y1 - y0) * i / n_u
            dx = 0.045 * math.sin(y * 2 * math.pi / 0.16) + 0.012 * math.sin(y * 2 * math.pi / 0.53 + 1.3)
            dx *= (0.8 + 0.2 * (1 - j / n_v))
            verts.append((x + 0.08 + dx, y, z))
    for j in range(n_v):
        for i in range(n_u):
            a = j * (n_u + 1) + i
            faces.append((a, a + 1, a + n_u + 2, a + n_u + 1))
    ob = mesh_from("curtain", verts, faces, MAT["curtain"], subsurf=0)
    link(ob, col)
    rail = box("curtain_rail", (0.06, y1 - y0, 0.04), (x + 0.09, (y0 + y1) / 2, h + 0.02), MAT["dark_metal"])
    link(rail, col)
    return ob


def make_fridge(col, x, y, rot, name):
    parts = []
    W, D, H = 0.8, 0.7, 2.05
    body = box(name + "_body", (W, D, H), (0, 0, H / 2), MAT["black_plastic"], bevel=0.01)
    parts.append(body)
    glass = box(name + "_glass", (W - 0.08, 0.02, H - 0.3), (0, -D / 2 - 0.005, H / 2 - 0.05), MAT["glass"],
                bevel=0.0)
    parts.append(glass)
    inner = box(name + "_inner", (W - 0.1, 0.04, H - 0.35), (0, D / 2 - 0.1, H / 2 - 0.05), MAT["fridge_light"],
                bevel=0.0)
    parts.append(inner)
    logo = box(name + "_top", (W - 0.02, 0.02, 0.2), (0, -D / 2 - 0.01, H - 0.12), MAT["graphite"], bevel=0.0)
    parts.append(logo)
    cols_ = [(0.9, 0.1, 0.1), (0.1, 0.5, 0.9), (0.95, 0.7, 0.1), (0.2, 0.7, 0.25), (0.9, 0.9, 0.9),
             (0.9, 0.4, 0.05)]
    bm = [mat(f"bottle{i}", c, 0.25) for i, c in enumerate(cols_)]
    for sh in range(5):
        z = 0.25 + sh * 0.34
        parts.append(box(f"{name}_shelf{sh}", (W - 0.1, D - 0.2, 0.01), (0, 0, z), MAT["glass"], bevel=0.0))
        for k in range(7):
            m = bm[R.randrange(len(bm))]
            c = cyl(f"{name}_b{sh}_{k}", 0.032, 0.22 + R.random() * 0.05,
                    (-W / 2 + 0.1 + k * 0.1, -0.15 + R.random() * 0.05, z + 0.13), m, verts=12)
            parts.append(c)
    for p in parts:
        link(p, col)
    return group(name, parts, col, (x, y, 0), rot)


def make_door(col, name, x, y, rotz, w=0.9, h=2.1, mat_door=None, frame=None, glass=False, open_ang=0.0):
    parts = []
    fr = frame or MAT["frame_grey"]
    parts.append(box(name + "_fL", (0.06, 0.16, h + 0.06), (-w / 2 - 0.03, 0, (h + 0.06) / 2), fr))
    parts.append(box(name + "_fR", (0.06, 0.16, h + 0.06), (w / 2 + 0.03, 0, (h + 0.06) / 2), fr))
    parts.append(box(name + "_fT", (w + 0.12, 0.16, 0.06), (0, 0, h + 0.03), fr))
    hinge = bpy.data.objects.new(name + "_hinge", None)
    col.objects.link(hinge)
    hinge.location = (-w / 2, 0, 0)
    if glass:
        leaf = [box(name + "_leafF", (w, 0.04, h), (w / 2, 0, h / 2), MAT["alu"]),
                box(name + "_leafG", (w - 0.12, 0.045, h - 0.2), (w / 2, 0, h / 2 + 0.03), MAT["glass"], bevel=0)]
    else:
        leaf = [box(name + "_leaf", (w, 0.045, h), (w / 2, 0, h / 2), mat_door or MAT["door_grey"])]
    leaf.append(box(name + "_handle", (0.14, 0.02, 0.02), (w - 0.1, -0.05, 1.02), MAT["alu"], bevel=0.005))
    leaf.append(box(name + "_handle2", (0.14, 0.02, 0.02), (w - 0.1, 0.05, 1.02), MAT["alu"], bevel=0.005))
    for p in leaf:
        link(p, col)
        p.parent = hinge
    hinge.rotation_euler.z = open_ang
    for p in parts:
        link(p, col)
    g = group(name, parts + [hinge], col, (x, y, 0), rotz)
    return g, hinge


# -------------------------------------------------------------------- build
def build():
    global MAT
    MAT = build_materials()
    C = coll("SET")
    Croom = coll("ROOM", C)
    Ccor = coll("CORRIDOR", C)
    Cfurn = coll("FURNITURE", C)
    Cprops = coll("PROPS", C)

    # ---------------- meeting room shell
    fl = box("room_floor", (10.4, 7.4, 0.1), (5.0, 3.5, -0.05), MAT["floor_room"], bevel=0)
    ce = box("room_ceiling", (10.4, 7.4, 0.1), (5.0, 3.5, ROOM_H + 0.05), MAT["ceil_room"], bevel=0)
    for o in (fl, ce):
        link(o, Croom)
    walls = []
    walls += wall_with_holes("wall_S", (10, 0), (0, 0), ROOM_H, [], MAT["wall_room"])           # south
    walls += wall_with_holes("wall_W", (0, 0), (0, 7), ROOM_H, [], MAT["wall_room"])            # west
    walls += wall_with_holes("wall_N", (0, 7), (10, 7), ROOM_H, [(8.15, 9.15, 0, 2.15)], MAT["wall_room"])
    walls += wall_with_holes("wall_E", (10, 7), (10, 0), ROOM_H, [(7 - DOOR_Y1, 7 - DOOR_Y0, 0, 2.2)],
                             MAT["wall_room"], thick=0.15)
    for w in walls:
        link(w, Croom)
    # skirting boards
    for nm, sz, lc in [("sk_S", (10, 0.02, 0.07), (5, 0.01, 0.035)), ("sk_W", (0.02, 7, 0.07), (0.01, 3.5, 0.035)),
                       ("sk_N", (10, 0.02, 0.07), (5, 6.99, 0.035))]:
        link(box(nm, sz, lc, MAT["skirting"], bevel=0), Croom)
    # wall-panel seams (vertical) as in reference
    for y in (1.8, 3.6, 5.4):
        link(box(f"seamE{y}", (0.004, 0.006, ROOM_H), (9.995, y, ROOM_H / 2), MAT["skirting"], bevel=0), Croom)
    for x in (1.6, 3.2, 4.8, 6.4, 8.0):
        link(box(f"seamS{x}", (0.006, 0.004, ROOM_H), (x, 0.005, ROOM_H / 2), MAT["skirting"], bevel=0), Croom)
    # ceiling ring lights
    for i, x in enumerate((1.6, 4.0, 6.4, 8.6)):
        for j, y in enumerate((2.0, 5.0)):
            ring_light(f"ring_{i}{j}", (x, y, ROOM_H - 0.06), 0.55, Croom)
    # curtains on west wall + credenza
    make_curtain(Croom, 0.0, 0.1, 6.9, ROOM_H - 0.05)
    cred = box("credenza", (0.42, 6.6, 0.55), (0.32, 3.5, 0.275), MAT["shelf_wood"], bevel=0.01)
    cred_top = box("credenza_top", (0.44, 6.62, 0.03), (0.32, 3.5, 0.565), MAT["graphite"], bevel=0.005)
    link(cred, Cfurn); link(cred_top, Cfurn)
    # glass board on north wall
    gb = box("glass_board", (3.8, 0.02, 1.35), (4.3, 6.93, 1.5), MAT["black_gloss"], bevel=0.004)
    link(gb, Croom)
    link(box("board_tray", (1.0, 0.06, 0.02), (4.3, 6.9, 0.82), MAT["alu"]), Croom)
    # TV wall (east)
    tv = box("tv", (0.05, 1.66, 0.96), (9.94, 4.9, 1.55), MAT["black_plastic"], bevel=0.006)
    scr = box("tv_screen", (0.005, 1.62, 0.92), (9.912, 4.9, 1.55), MAT["tv_screen"], bevel=0)
    link(tv, Croom); link(scr, Croom)
    con = box("tv_console", (0.45, 2.2, 0.42), (9.75, 4.9, 0.27), MAT["console_wood"], bevel=0.008)
    con_base = box("tv_console_base", (0.4, 2.1, 0.06), (9.75, 4.9, 0.03), MAT["black_plastic"], bevel=0.0)
    link(con, Cfurn); link(con_base, Cfurn)
    # doors
    make_door(Croom, "door_N", 8.65, 6.94, math.pi, w=0.9)
    gdoor, ghinge = make_door(Croom, "door_glass", 10.0, (DOOR_Y0 + DOOR_Y1) / 2, math.pi / 2, w=1.0,
                              glass=True, open_ang=0.0)
    gdoor.name = "door_glass"
    # thermostat / switches
    link(box("thermostat", (0.09, 0.02, 0.09), (6.0, 0.01, 1.45), MAT["paper"], bevel=0.004), Croom)
    link(box("switch_N", (0.08, 0.02, 0.08), (7.8, 6.99, 1.1), MAT["white_plastic"], bevel=0.004), Croom)

    # ---------------- table + chairs
    tbl = box("table_top", (6.0, 1.4, 0.045), (4.4, 3.7, 0.745), MAT["table_wood"], bevel=0.008)
    link(tbl, Cfurn)
    for x in (2.2, 4.4, 6.6):
        link(box(f"table_leg{x}", (0.12, 0.9, 0.7), (x, 3.7, 0.36), MAT["graphite"], bevel=0.01), Cfurn)
        link(box(f"table_foot{x}", (0.5, 1.0, 0.04), (x, 3.7, 0.02), MAT["graphite"], bevel=0.008), Cfurn)
    link(box("cable_box", (0.4, 0.12, 0.01), (5.0, 3.7, 0.772), MAT["black_plastic"], bevel=0.002), Cfurn)
    link(box("cable_box2", (0.4, 0.12, 0.01), (2.9, 3.7, 0.772), MAT["black_plastic"], bevel=0.002), Cfurn)

    Ctmp = coll("TMP_PROTOS", C)
    proto = make_shell_chair(Ctmp)
    proto_root = group("CHAIR_PROTO", proto, Ctmp)
    k = 0
    for x in (2.0, 2.85, 3.7, 4.55, 5.4, 6.25):
        for side, y, rz in ((0, 2.72, 0.0), (1, 4.68, math.pi)):
            jitter = R.uniform(-0.08, 0.08)
            instance_group(f"chair_{k}", proto, Cfurn, (x + R.uniform(-0.05, 0.05), y + (0.05 if side == 0 else -0.05),
                                                       0), rz + jitter)
            k += 1
    for p in proto:
        bpy.data.objects.remove(p)
    bpy.data.objects.remove(proto_root)
    # waiting chairs at north wall
    for i, x in enumerate((6.75, 7.45)):
        parts = [box(f"wchair_seat{i}", (0.5, 0.5, 0.09), (0, 0, 0.45), MAT["chair_fabric"], bevel=0.03, segs=3),
                 box(f"wchair_back{i}", (0.5, 0.08, 0.4), (0, 0.24, 0.72), MAT["chair_fabric"], bevel=0.03, segs=3)]
        for s in (-1, 1):
            parts.append(box(f"wchair_leg{i}{s}", (0.03, 0.5, 0.45), (s * 0.24, 0, 0.22), MAT["dark_metal"], bevel=0.008))
        for p in parts:
            link(p, Cfurn)
        group(f"wchair{i}", parts, Cfurn, (x, 6.6, 0), 0.0)
    # executive chair (head of table, west end) - animated object
    ex = make_exec_chair(Cfurn)
    exe = group("exec_chair", ex, Cfurn, (0.95, 3.7, 0), math.pi / 2)
    # sofa (south)
    make_sofa(Cfurn, 3.4, 7.6, 0.45, 1.5)
    # subwoofer / speaker
    link(box("subwoofer", (0.32, 0.36, 0.42), (9.72, 3.55, 0.21), MAT["black_plastic"], bevel=0.02), Cfurn)
    link(cyl("sub_cone", 0.11, 0.02, (9.72, 3.36, 0.25), MAT["orange"], rot=(math.pi / 2, 0, 0)), Cfurn)

    # ---------------- props
    P = {}
    # game console (generic two-tone tower lying flat)
    gc = box("game_console", (0.26, 0.38, 0.09), (9.75, 5.55, 0.53), MAT["white_plastic"], bevel=0.02, segs=3)
    gcm = box("game_console_mid", (0.2, 0.39, 0.03), (9.75, 5.55, 0.53), MAT["black_plastic"], bevel=0.005)
    link(gc, Cprops); link(gcm, Cprops)
    for i, (y, m) in enumerate(((4.4, MAT["red_plastic"]), (4.65, MAT["black_plastic"]), (5.05, MAT["white_plastic"]))):
        body = box(f"pad{i}", (0.1, 0.16, 0.04), (9.7, y, 0.505), m, bevel=0.018, segs=3)
        g1 = sphere(f"pad{i}_gripL", 0.035, (9.66, y - 0.06, 0.5), m, 16, 8)
        g2 = sphere(f"pad{i}_gripR", 0.035, (9.66, y + 0.06, 0.5), m, 16, 8)
        for o in (body, g1, g2):
            link(o, Cprops)
    hp = torus("headphones", 0.09, 0.012, (9.8, 4.05, 0.52), MAT["blue_plastic"], seg=32, rseg=8, rot=(0, 1.3, 0))
    link(hp, Cprops)
    for s in (-1, 1):
        link(cyl(f"hp_cup{s}", 0.045, 0.03, (9.8, 4.05 + s * 0.09, 0.5), MAT["black_plastic"], rot=(math.pi / 2, 0, 0),
                 bevel=0.008), Cprops)
    link(box("paper_stack", (0.22, 0.3, 0.02), (9.75, 6.1, 0.5), MAT["paper"], bevel=0.002), Cprops)
    # on table: tape roll, pen cup, markers
    link(torus("tape_roll", 0.045, 0.015, (3.2, 3.55, 0.785), MAT["graphite"], seg=32, rseg=10), Cprops)
    link(cyl("pen_cup", 0.04, 0.1, (5.6, 3.95, 0.82), MAT["alu"], verts=20), Cprops)
    for i, (dx, dy, m) in enumerate(((0.01, 0.0, MAT["red_plastic"]), (-0.015, 0.01, MAT["blue_plastic"]),
                                     (0.0, -0.015, MAT["black_plastic"]))):
        c = cyl(f"pen{i}", 0.006, 0.14, (5.6 + dx, 3.95 + dy, 0.9), m, verts=8)
        c.rotation_euler = (dx * 8, dy * 8, 0)
        link(c, Cprops)
    hl = cyl("highlighter", 0.011, 0.12, (1.75, 3.45, 0.782), MAT["yellow_marker"], verts=12,
             rot=(0, math.pi / 2, 0.4))
    link(hl, Cprops)
    P["highlighter"] = hl
    rem = box("remote", (0.05, 0.18, 0.02), (6.2, 0.95, 0.51), MAT["black_plastic"], bevel=0.008)
    link(rem, Cprops)
    phone = box("phone", (0.075, 0.155, 0.009), (0, 0, 0), MAT["black_gloss"], bevel=0.006)
    link(phone, Cprops)
    P["phone"] = phone

    # ---------------- corridor
    cf = box("cor_floor", (COR_X1 - COR_X0 + 0.3, 20.0, 0.1), ((COR_X0 + COR_X1) / 2, 6.25, -0.05),
             MAT["floor_cor"], bevel=0)
    cc = box("cor_ceiling", (COR_X1 - COR_X0 + 0.3, 20.0, 0.1), ((COR_X0 + COR_X1) / 2, 6.25, COR_H + 0.05),
             MAT["ceil_cor"], bevel=0)
    link(cf, Ccor); link(cc, Ccor)
    # corridor west wall (shared with room, outer face) is at x=10.15. East wall:
    for w in wall_with_holes("cor_E", (COR_X1, 16), (COR_X1, -3.5), COR_H,
                             [(2.6, 3.5, 0, 2.1), (7.1, 8.0, 0, 2.1)],
                             MAT["wall_cor"]):
        link(w, Ccor)
    for w in wall_with_holes("cor_endN", (COR_X0, 16), (COR_X1, 16), COR_H, [], MAT["wall_cor"]):
        link(w, Ccor)
    for w in wall_with_holes("cor_endS", (COR_X1, -3.5), (COR_X0, -3.5), COR_H, [], MAT["wall_cor"]):
        link(w, Ccor)
    # west side (towards room): solid painted near door, glass partitions further north
    for w in wall_with_holes("cor_W_lo", (COR_X0, -3.5), (COR_X0, 7.2), COR_H, [(4.15, 5.25, 0, 2.2)],
                             MAT["wall_cor"], thick=0.02):
        link(w, Ccor)
    for i in range(7):
        y0 = 7.2 + i * 1.25
        panel = box(f"cor_glass{i}", (0.03, 1.2, COR_H - 0.9), (COR_X0, y0 + 0.625, 0.9 + (COR_H - 0.9) / 2),
                    MAT["glass_frost"], bevel=0)
        lower = box(f"cor_wood{i}", (0.05, 1.2, 0.9), (COR_X0, y0 + 0.625, 0.45), MAT["door_wood"], bevel=0.004)
        mull = box(f"cor_mull{i}", (0.06, 0.05, COR_H), (COR_X0, y0, COR_H / 2), MAT["frame_grey"], bevel=0.003)
        for o in (panel, lower, mull):
            link(o, Ccor)
    # back of frosted glass: dim offices
    link(box("offices_back", (0.05, 9, COR_H), (COR_X0 - 2.5, 11.7, COR_H / 2), MAT["wall_cor"], bevel=0), Ccor)
    link(box("offices_floor", (2.5, 9, 0.05), (COR_X0 - 1.25, 11.7, 0.0), MAT["floor_cor"], bevel=0), Ccor)
    # wood doors on east wall
    for i, y in enumerate((8.45, 12.95)):
        make_door(Ccor, f"cor_door{i}", COR_X1, y, -math.pi / 2, w=0.9, mat_door=MAT["door_wood"])
    link(box("doormat", (0.6, 0.9, 0.01), (COR_X1 - 0.35, 8.45, 0.005), MAT["rubber"], bevel=0), Ccor)
    # fridges + shelf near the room door
    make_fridge(Ccor, COR_X1 - 0.36, 1.25, -math.pi / 2, "fridge0")
    make_fridge(Ccor, COR_X1 - 0.36, 2.07, -math.pi / 2, "fridge1")
    shelf_parts = [box("shelf_frame", (0.4, 1.0, 1.9), (0, 0, 0.95), MAT["shelf_wood"], bevel=0.01)]
    for s in range(5):
        shelf_parts.append(box(f"shelf_board{s}", (0.36, 0.96, 0.02), (-0.02, 0, 0.15 + s * 0.4), MAT["shelf_wood"],
                               bevel=0.0))
        for k in range(5):
            c = (R.random(), R.random() * 0.6, R.random() * 0.4)
            shelf_parts.append(box(f"shelf_box{s}_{k}", (0.22, 0.14, 0.18 + R.random() * 0.1),
                                   (-0.04, -0.38 + k * 0.19, 0.26 + s * 0.4), mat(f"snack{s}{k}", c, 0.5), bevel=0.003))
    for p in shelf_parts:
        link(p, Ccor)
    group("shelf", shelf_parts, Ccor, (COR_X1 - 0.22, 3.0, 0), 0.0)
    link(box("snack_counter", (0.5, 1.2, 0.9), (COR_X1 - 0.25, 0.05, 0.45), MAT["shelf_wood"], bevel=0.01), Ccor)
    # corridor ceiling panel lights
    for i, y in enumerate(range(-3, 16, 3)):
        lp = box(f"cor_panel{i}", (0.6, 0.6, 0.02), ((COR_X0 + COR_X1) / 2, y + 0.5, COR_H - 0.01), MAT["panel_led"],
                 bevel=0)
        link(lp, Ccor)
        ld = bpy.data.lights.new(f"cor_light{i}", "AREA")
        ld.size = 0.6
        ld.energy = 85
        ld.color = (1, 0.97, 0.92)
        lo = bpy.data.objects.new(f"cor_light{i}", ld)
        lo.location = ((COR_X0 + COR_X1) / 2, y + 0.5, COR_H - 0.03)
        Ccor.objects.link(lo)
    bpy.data.collections.remove(Ctmp)
    return P


if __name__ == "__main__":
    build()
