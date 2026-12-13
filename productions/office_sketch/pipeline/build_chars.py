"""Two stylised characters (A: office guy, B: worker) with a custom humanoid + face rig.

Conventions: rest pose A-pose, character faces -Y, character's left = +X, Z up, metres.
"""
import bpy, bmesh, math, random
import numpy as np
from mathutils import Vector, Matrix, Quaternion
from common import *

# ============================================================== skeleton spec
ARM_DIR = Vector((math.cos(math.radians(52)), 0.0, -math.sin(math.radians(52))))


def skeleton_spec(c):
    """Returns ordered list of (name, head, tail, parent, deform, roll_up_vector)."""
    s = c["scale"]
    B = []

    def add(n, h, t, p, d=True, up=(0, 0, 1)):
        B.append((n, Vector(h) * s if not isinstance(h, Vector) else h * s,
                  Vector(t) * s if not isinstance(t, Vector) else t * s, p, d, Vector(up)))

    add("root", (0, 0, 0), (0, 0.25, 0), None, False)
    add("pelvis", (0, 0, 0.95), (0, 0, 1.05), "root", up=(0, -1, 0))
    add("spine1", (0, 0, 1.05), (0, 0.005, 1.17), "pelvis", up=(0, -1, 0))
    add("spine2", (0, 0.005, 1.17), (0, 0.01, 1.30), "spine1", up=(0, -1, 0))
    add("chest", (0, 0.01, 1.30), (0, 0.01, 1.445), "spine2", up=(0, -1, 0))
    add("neck", (0, 0.01, 1.445), (0, -0.002, 1.545), "chest", up=(0, -1, 0))
    add("head", (0, -0.002, 1.545), (0, -0.002, 1.80), "neck", up=(0, -1, 0))
    # face
    add("jaw", (0, 0.0, 1.635), (0, -0.088, 1.565), "head", up=(0, 0, 1))
    add("lip_up", (0, -0.085, 1.612), (0, -0.108, 1.612), "head", up=(0, 0, 1))
    add("lip_lo", (0, -0.082, 1.590), (0, -0.104, 1.590), "jaw", up=(0, 0, 1))
    for side, sx in (("L", 1), ("R", -1)):
        add(f"mouth_corner.{side}", (sx * 0.020, -0.082, 1.601), (sx * 0.026, -0.100, 1.601), "head")
        add(f"eye.{side}", (sx * 0.0355, -0.081, 1.676), (sx * 0.0355, -0.105, 1.676), "head")
        add(f"lid_up.{side}", (sx * 0.0355, -0.081, 1.676), (sx * 0.0355, -0.101, 1.680), "head")
        add(f"lid_lo.{side}", (sx * 0.0355, -0.081, 1.676), (sx * 0.0355, -0.101, 1.672), "head")
        add(f"brow.{side}", (sx * 0.036, -0.090, 1.704), (sx * 0.036, -0.108, 1.704), "head")
        add(f"cheek.{side}", (sx * 0.045, -0.075, 1.625), (sx * 0.048, -0.095, 1.625), "head")
    # arms
    for side, sx in (("L", 1), ("R", -1)):
        sh0 = Vector((sx * 0.025, 0.005, 1.405))
        sh1 = Vector((sx * 0.175, 0.012, 1.415))
        ad = Vector((sx * ARM_DIR.x, ARM_DIR.y, ARM_DIR.z))
        el = sh1 + ad * 0.29 + Vector((0, 0.005, 0))
        wr = el + ad * 0.255 + Vector((0, -0.02, 0))
        hd = (wr - el).normalized()
        ht = wr + hd * 0.095
        add(f"shoulder.{side}", sh0, sh1, "chest", up=(0, 0, 1))
        add(f"upper_arm.{side}", sh1, el, f"shoulder.{side}", up=(0, 1, 0))
        add(f"forearm.{side}", el, wr, f"upper_arm.{side}", up=(0, 1, 0))
        add(f"hand.{side}", wr, ht, f"forearm.{side}", up=(-sx, 0, 0))
        # fingers: spread along -Y (thumb side forward)
        fw = Vector((0, -1, 0))
        palm_n = hd.cross(fw).normalized()
        if side == "L":
            palm_n = -palm_n  # palm_n = back-of-hand direction for both sides
        specs = [("index", 0.026, (0.040, 0.026, 0.020)), ("middle", 0.008, (0.044, 0.029, 0.021)),
                 ("ring", -0.010, (0.041, 0.027, 0.020)), ("pinky", -0.027, (0.032, 0.021, 0.018))]
        for fname, off, lens in specs:
            base = ht + fw * off - hd * (0.004 if fname != "middle" else 0.0) - hd * abs(off) * 0.25
            p = base
            parent = f"hand.{side}"
            for k, L in enumerate(lens):
                q = p + hd * L
                add(f"{fname}{k + 1}.{side}", p, q, parent, up=tuple(palm_n))
                parent = f"{fname}{k + 1}.{side}"
                p = q
        tb = wr + hd * 0.025 + fw * 0.022 - palm_n * 0.008
        tdir = (hd * 0.55 + fw * 0.65 - palm_n * 0.3).normalized()
        p = tb
        parent = f"hand.{side}"
        for k, L in enumerate((0.034, 0.028, 0.024)):
            q = p + tdir * L
            add(f"thumb{k + 1}.{side}", p, q, parent, up=tuple(palm_n))
            parent = f"thumb{k + 1}.{side}"
            p = q
    # legs
    for side, sx in (("L", 1), ("R", -1)):
        add(f"thigh.{side}", (sx * 0.095, 0.0, 0.93), (sx * 0.098, -0.012, 0.505), "pelvis", up=(0, -1, 0))
        add(f"shin.{side}", (sx * 0.098, -0.012, 0.505), (sx * 0.1, 0.018, 0.085), f"thigh.{side}", up=(0, -1, 0))
        add(f"foot.{side}", (sx * 0.1, 0.018, 0.085), (sx * 0.104, -0.095, 0.022), f"shin.{side}", up=(0, 0, 1))
        add(f"toe.{side}", (sx * 0.104, -0.095, 0.022), (sx * 0.106, -0.155, 0.02), f"foot.{side}", up=(0, 0, 1))
        # IK controls (non deform)
        add(f"foot_ik.{side}", (sx * 0.1, 0.018, 0.085), (sx * 0.1, -0.08, 0.085), "root", False)
        add(f"knee_pole.{side}", (sx * 0.1, -0.6, 0.5), (sx * 0.1, -0.65, 0.5), "root", False)
        add(f"hand_ik.{side}", Vector((0, 0, 0)), Vector((0, 0, 0)), "root", False)  # placed below
        add(f"elbow_pole.{side}", (sx * 0.45, 0.5, 1.15), (sx * 0.45, 0.55, 1.15), "root", False)
    # fix hand_ik positions = wrist
    out = []
    for (n, h, t, p, d, up) in B:
        if n.startswith("hand_ik"):
            side = n[-1]
            hb = [b for b in B if b[0] == f"hand.{side}"][0]
            h, t = hb[1].copy(), hb[2].copy()
        out.append((n, h, t, p, d, up))
    return out


def build_armature(c, col):
    spec = skeleton_spec(c)
    arm_d = bpy.data.armatures.new(c["name"] + "_rig")
    arm = bpy.data.objects.new(c["name"] + "_rig", arm_d)
    col.objects.link(arm)
    bpy.context.view_layer.objects.active = arm
    for o in bpy.context.view_layer.objects:
        o.select_set(False)
    arm.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm_d.edit_bones
    for (n, h, t, p, d, up) in spec:
        b = eb.new(n)
        b.head, b.tail = h, t
        if (t - h).length < 1e-4:
            b.tail = h + Vector((0, 0, 0.05))
        b.use_deform = d
        try:
            b.align_roll(up)
        except Exception:
            pass
    for (n, h, t, p, d, up) in spec:
        if p:
            eb[n].parent = eb[p]
            if (eb[n].head - eb[p].tail).length < 1e-4 and not n.startswith(("foot_ik", "hand_ik")):
                eb[n].use_connect = True
    bpy.ops.object.mode_set(mode="OBJECT")
    arm.show_in_front = True
    # rotation mode
    for pb in arm.pose.bones:
        pb.rotation_mode = "QUATERNION"
    # IK constraints
    for side in ("L", "R"):
        ik = arm.pose.bones[f"shin.{side}"].constraints.new("IK")
        ik.target = arm
        ik.subtarget = f"foot_ik.{side}"
        ik.pole_target = arm
        ik.pole_subtarget = f"knee_pole.{side}"
        ik.pole_angle = math.radians(90)
        ik.chain_count = 2
        ik.use_tail = True
        cr = arm.pose.bones[f"foot.{side}"].constraints.new("COPY_ROTATION")
        cr.target = arm
        cr.subtarget = f"foot_ik.{side}"
        cr.name = "foot_rot"
        ika = arm.pose.bones[f"forearm.{side}"].constraints.new("IK")
        ika.target = arm
        ika.subtarget = f"hand_ik.{side}"
        ika.pole_target = arm
        ika.pole_subtarget = f"elbow_pole.{side}"
        ika.pole_angle = math.radians(-90)
        ika.chain_count = 2
        ika.use_tail = True
        ika.influence = 0.0
        ika.name = "arm_ik"
        crh = arm.pose.bones[f"hand.{side}"].constraints.new("COPY_ROTATION")
        crh.target = arm
        crh.subtarget = f"hand_ik.{side}"
        crh.influence = 0.0
        crh.name = "hand_rot"
    return arm


# ============================================================== skin weights
def seg_dist(P, a, b):
    ab = b - a
    t = np.clip(((P - a) @ ab) / max(ab @ ab, 1e-9), 0, 1)
    return np.linalg.norm(P - (a + t[:, None] * ab), axis=1)


def skin(ob, arm, bones, power=5.0, maxinf=3, extra=None):
    """Distance based skinning restricted to `bones`. extra(P) -> dict bone->weights override."""
    me = ob.data
    P = np.array([v.co for v in me.vertices]) if len(me.vertices) else np.zeros((0, 3))
    mw = np.array(ob.matrix_world)
    P = P @ mw[:3, :3].T + mw[:3, 3]
    W = []
    for bn in bones:
        bb = arm.data.bones[bn]
        a = np.array(bb.head_local)
        b = np.array(bb.tail_local)
        d = seg_dist(P, a, b) + 0.004
        W.append(1.0 / d ** power)
    W = np.array(W).T
    # keep top-k
    if maxinf < len(bones):
        idx = np.argsort(-W, axis=1)[:, maxinf:]
        np.put_along_axis(W, idx, 0.0, axis=1)
    W /= W.sum(1, keepdims=True)
    if extra:
        ov = extra(P)  # dict bone -> (mask_weight array)
        for bn, w in ov.items():
            if bn not in bones:
                bones = list(bones) + [bn]
                W = np.concatenate([W, np.zeros((len(P), 1))], 1)
            j = bones.index(bn)
            W *= (1 - w)[:, None]
            W[:, j] += w
    for j, bn in enumerate(bones):
        vg = ob.vertex_groups.get(bn) or ob.vertex_groups.new(name=bn)
        for i in np.nonzero(W[:, j] > 1e-3)[0]:
            vg.add([int(i)], float(W[i, j]), "REPLACE")
    md = ob.modifiers.new("Armature", "ARMATURE")
    md.object = arm
    # armature before subsurf
    while ob.modifiers.find("Armature") > 0:
        bpy.context.view_layer.objects.active = ob
        with bpy.context.temp_override(object=ob):
            bpy.ops.object.modifier_move_up(modifier="Armature")
    ob.parent = arm
    return ob


def bone_parent(ob, arm, bone):
    bpy.context.view_layer.update()
    mw = ob.matrix_world.copy()
    ob.parent = arm
    ob.parent_type = "BONE"
    ob.parent_bone = bone
    bpy.context.view_layer.update()
    ob.matrix_world = mw


# ============================================================== materials
def skin_mat(name, base=(0.58, 0.36, 0.27), stubble=0.0):
    m, N, L, b = node_mat(name)
    b.inputs["Roughness"].default_value = 0.48
    b.inputs["Subsurface Weight"].default_value = 0.25
    b.inputs["Subsurface Radius"].default_value = (1.0, 0.35, 0.2)
    b.inputs["Subsurface Scale"].default_value = 0.012
    co = tex_coord(N, "Object")
    nz = N.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 80
    nz.inputs["Detail"].default_value = 6
    L.new(co, nz.inputs["Vector"])
    nz2 = N.new("ShaderNodeTexNoise")
    nz2.inputs["Scale"].default_value = 9
    L.new(co, nz2.inputs["Vector"])
    rosy = tuple(min(1, x * y) for x, y in zip(base, (1.08, 0.88, 0.85)))
    r = ramp(N, [(0.35, base), (0.75, rosy)])
    L.new(nz2.outputs["Fac"], r.inputs[0])
    col_out = r.outputs[0]
    # blush attribute (vertex colour 'blush') and stubble attribute
    attr = N.new("ShaderNodeAttribute")
    attr.attribute_name = "blush"
    mixb = N.new("ShaderNodeMix")
    mixb.data_type = "RGBA"
    L.new(attr.outputs["Fac"], mixb.inputs[0])
    L.new(col_out, mixb.inputs[6])
    mixb.inputs[7].default_value = (0.62, 0.25, 0.20, 1)
    col_out = mixb.outputs[2]
    if stubble > 0:
        sa = N.new("ShaderNodeAttribute")
        sa.attribute_name = "stubble"
        vo = N.new("ShaderNodeTexNoise")
        vo.inputs["Scale"].default_value = 900
        L.new(co, vo.inputs["Vector"])
        mm = N.new("ShaderNodeMath")
        mm.operation = "MULTIPLY"
        mm.inputs[1].default_value = stubble
        L.new(sa.outputs["Fac"], mm.inputs[0])
        mm2 = N.new("ShaderNodeMath")
        mm2.operation = "MULTIPLY"
        L.new(mm.outputs[0], mm2.inputs[0])
        rr = N.new("ShaderNodeMapRange")
        rr.inputs[1].default_value = 0.35
        rr.inputs[2].default_value = 0.6
        L.new(vo.outputs["Fac"], rr.inputs[0])
        L.new(rr.outputs[0], mm2.inputs[1])
        mixs = N.new("ShaderNodeMix")
        mixs.data_type = "RGBA"
        L.new(mm2.outputs[0], mixs.inputs[0])
        L.new(col_out, mixs.inputs[6])
        mixs.inputs[7].default_value = (0.07, 0.045, 0.035, 1)
        col_out = mixs.outputs[2]
    L.new(col_out, b.inputs["Base Color"])
    bp = N.new("ShaderNodeBump")
    bp.inputs["Strength"].default_value = 0.08
    bp.inputs["Distance"].default_value = 0.0005
    L.new(nz.outputs["Fac"], bp.inputs["Height"])
    L.new(bp.outputs[0], b.inputs["Normal"])
    return m


def hair_mat(name, melanin=0.85, redness=0.35, rough=0.35, tint=(1, 1, 1)):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    h = nt.nodes.new("ShaderNodeBsdfHairPrincipled")
    h.parametrization = "MELANIN"
    h.inputs["Melanin"].default_value = melanin
    h.inputs["Melanin Redness"].default_value = redness
    h.inputs["Roughness"].default_value = rough
    h.inputs["Radial Roughness"].default_value = 0.4
    h.inputs["Coat"].default_value = 0.1
    h.inputs["Random Color"].default_value = 0.15
    h.inputs["Random Roughness"].default_value = 0.2
    h.inputs["Tint"].default_value = (*tint, 1)
    info = nt.nodes.new("ShaderNodeHairInfo")
    nt.links.new(info.outputs["Random"], h.inputs["Random"])
    o = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(h.outputs[0], o.inputs[0])
    return m


def stripe_mat(name, base, stripe, scale=260.0, axis="X", width=0.12):
    m, N, L, b = node_mat(name)
    co = tex_coord(N, "Object")
    wv = N.new("ShaderNodeTexWave")
    wv.wave_type = "BANDS"
    wv.bands_direction = axis
    wv.wave_profile = "SAW"
    wv.inputs["Scale"].default_value = scale
    L.new(co, wv.inputs["Vector"])
    cr = N.new("ShaderNodeMath")
    cr.operation = "LESS_THAN"
    cr.inputs[1].default_value = width
    L.new(wv.outputs["Fac"], cr.inputs[0])
    mx = N.new("ShaderNodeMix")
    mx.data_type = "RGBA"
    L.new(cr.outputs[0], mx.inputs[0])
    mx.inputs[6].default_value = (*base, 1)
    mx.inputs[7].default_value = (*stripe, 1)
    L.new(mx.outputs[2], b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = 0.7
    b.inputs["Sheen Weight"].default_value = 0.3
    nz = N.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 500
    L.new(co, nz.inputs["Vector"])
    bp = N.new("ShaderNodeBump")
    bp.inputs["Strength"].default_value = 0.08
    L.new(nz.outputs["Fac"], bp.inputs["Height"])
    L.new(bp.outputs[0], b.inputs["Normal"])
    return m


def plaid_mat(name, c1, c2, c3, scale=40):
    m, N, L, b = node_mat(name)
    co = tex_coord(N, "Object")
    out = None
    facs = []
    for ax in ("X", "Z"):
        wv = N.new("ShaderNodeTexWave")
        wv.wave_type = "BANDS"
        wv.bands_direction = ax
        wv.wave_profile = "SAW"
        wv.inputs["Scale"].default_value = scale
        L.new(co, wv.inputs["Vector"])
        lt = N.new("ShaderNodeMath")
        lt.operation = "LESS_THAN"
        lt.inputs[1].default_value = 0.35
        L.new(wv.outputs["Fac"], lt.inputs[0])
        facs.append(lt.outputs[0])
    add = N.new("ShaderNodeMath")
    add.operation = "ADD"
    L.new(facs[0], add.inputs[0])
    L.new(facs[1], add.inputs[1])
    r = ramp(N, [(0.0, c1), (0.5, c2), (1.0, c3)])
    r.color_ramp.interpolation = "CONSTANT"
    dv = N.new("ShaderNodeMath")
    dv.operation = "MULTIPLY"
    dv.inputs[1].default_value = 0.5
    L.new(add.outputs[0], dv.inputs[0])
    L.new(dv.outputs[0], r.inputs[0])
    L.new(r.outputs[0], b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = 0.9
    b.inputs["Sheen Weight"].default_value = 0.5
    return m


def eye_mat(name, iris=(0.25, 0.15, 0.07)):
    """Sclera / iris / pupil by object-space Y gradient (eye looks along -Y local)."""
    m, N, L, b = node_mat(name)
    co = tex_coord(N, "Object")
    sep = N.new("ShaderNodeSeparateXYZ")
    L.new(co, sep.inputs[0])
    # radial distance from optical axis (x,z)
    vl = N.new("ShaderNodeCombineXYZ")
    L.new(sep.outputs["X"], vl.inputs["X"])
    L.new(sep.outputs["Z"], vl.inputs["Y"])
    ln = N.new("ShaderNodeVectorMath")
    ln.operation = "LENGTH"
    L.new(vl.outputs[0], ln.inputs[0])
    # normalise by radius (object scale = radius 1 mesh)
    nz = N.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 25
    L.new(co, nz.inputs["Vector"])
    r = ramp(N, [(0.0, (0.01, 0.01, 0.01)), (0.17, (0.01, 0.01, 0.01)), (0.19, tuple(x * 0.6 for x in iris)),
                 (0.33, iris), (0.40, tuple(x * 0.5 for x in iris)), (0.43, (0.92, 0.9, 0.88)),
                 (1.0, (0.85, 0.75, 0.72))])
    # only front hemisphere shows iris
    fr = N.new("ShaderNodeMath")
    fr.operation = "GREATER_THAN"
    fr.inputs[1].default_value = 0.0
    neg = N.new("ShaderNodeMath")
    neg.operation = "MULTIPLY"
    neg.inputs[1].default_value = -1
    L.new(sep.outputs["Y"], neg.inputs[0])
    L.new(neg.outputs[0], fr.inputs[0])
    sel = N.new("ShaderNodeMix")
    sel.data_type = "FLOAT"
    L.new(fr.outputs[0], sel.inputs[0])
    sel.inputs[2].default_value = 1.0
    L.new(ln.outputs[1], sel.inputs[3])
    L.new(sel.outputs[0], r.inputs[0])
    L.new(r.outputs[0], b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = 0.15
    b.inputs["Coat Weight"].default_value = 1.0
    b.inputs["Coat Roughness"].default_value = 0.02
    b.inputs["Subsurface Weight"].default_value = 0.1
    return m


# ============================================================== hair helpers
def hair_object(name, strands, radius_root, radius_tip, material, col):
    """strands: list of lists of Vector (world/armature space)."""
    hc = bpy.data.hair_curves.new(name)
    sizes = [len(s) for s in strands]
    hc.add_curves(sizes)
    flat = []
    rad = []
    for s in strands:
        n = len(s)
        for i, p in enumerate(s):
            flat += [p.x, p.y, p.z]
            t = i / max(1, n - 1)
            rad.append(radius_root * (1 - t) + radius_tip * t)
    hc.attributes["position"].data.foreach_set("vector", flat)
    ra = hc.attributes.get("radius") or hc.attributes.new("radius", "FLOAT", "POINT")
    ra.data.foreach_set("value", rad)
    hc.materials.append(material)
    ob = bpy.data.objects.new(name, hc)
    col.objects.link(ob)
    return ob


def strand(root, direction, length, n=8, curl_r=0.0, curl_period=0.05, gravity=0.0, rng=None, wave=0.0,
           bend_to=None, phase=0.0):
    """Generate a hair strand polyline."""
    d = direction.normalized()
    # basis perpendicular
    a = d.cross(Vector((0, 0, 1)))
    if a.length < 1e-3:
        a = d.cross(Vector((1, 0, 0)))
    a.normalize()
    b = d.cross(a).normalized()
    pts = []
    pos = root.copy()
    step = length / (n - 1)
    cur = d.copy()
    for i in range(n):
        t = i / (n - 1)
        off = Vector()
        if curl_r > 0:
            ang = phase + 2 * math.pi * (t * length) / curl_period
            off = (a * math.cos(ang) + b * math.sin(ang)) * curl_r * min(1.0, t * 3)
        if wave > 0:
            off += a * math.sin(phase + t * 6.0) * wave * t
        pts.append(pos + off)
        if bend_to is not None:
            cur = (cur + bend_to * (step * 2.5)).normalized()
        cur = (cur + Vector((0, 0, -1)) * gravity * step).normalized()
        pos = pos + cur * step
    return pts


# ============================================================== geometry builders
def torso_profile(c):
    """Rings (z, half width, front depth, back depth, y-centre) for the upper garment."""
    bf = c["belly"]
    return [(0.80, 0.168, 0.118 * bf, 0.108, 0.0), (0.88, 0.172, 0.128 * bf, 0.106, 0.0),
            (0.98, 0.175, 0.133 * bf, 0.104, 0.0), (1.08, 0.172, 0.128 * bf, 0.100, 0.0),
            (1.18, 0.176, 0.118 * bf, 0.100, 0.003), (1.28, 0.186, 0.112, 0.104, 0.006),
            (1.36, 0.196, 0.104, 0.102, 0.008), (1.415, 0.176, 0.086, 0.088, 0.008),
            (1.445, 0.125, 0.07, 0.07, 0.008), (1.47, 0.066, 0.058, 0.058, 0.006)]


def torso_rings(c, inflate=0.0, n=32, zmin=None, zmax=None):
    s = c["scale"]
    rings = []
    for (z, w, f, bk, yc) in torso_profile(c):
        if zmin is not None and z < zmin:
            continue
        if zmax is not None and z > zmax:
            continue
        ring = []
        for k in range(n):
            a = 2 * math.pi * k / n
            x = math.cos(a)
            y = math.sin(a)
            p = 2.6
            ex = math.copysign(abs(x) ** (2 / p), x) * (w + inflate)
            dep = (f if y < 0 else bk) + inflate
            ey = math.copysign(abs(y) ** (2 / p), y) * dep
            ring.append(Vector((ex, ey + yc, z)) * s)
        rings.append(ring)
    return rings


def torso_front_y(c, x, z):
    prof = torso_profile(c)
    zs = [p[0] for p in prof]
    z = min(max(z, zs[0]), zs[-1])
    for i in range(len(prof) - 1):
        if prof[i][0] <= z <= prof[i + 1][0]:
            t = (z - prof[i][0]) / (prof[i + 1][0] - prof[i][0])
            w = lerp(prof[i][1], prof[i + 1][1], t)
            f = lerp(prof[i][2], prof[i + 1][2], t)
            yc = lerp(prof[i][4], prof[i + 1][4], t)
            break
    p = 2.6
    u = min(abs(x) / w, 0.999)
    return yc - f * (1 - u ** p) ** (1 / p)


def tube_along(points, radii, n=16, flat=1.0, up=Vector((0, 0, 1))):
    """Rings along a polyline with per-point radius; flat scales the 'up' axis."""
    rings = []
    for i, p in enumerate(points):
        if i == 0:
            d = points[1] - points[0]
        elif i == len(points) - 1:
            d = points[-1] - points[-2]
        else:
            d = points[i + 1] - points[i - 1]
        d.normalize()
        a = up - d * up.dot(d)
        if a.length < 1e-4:
            a = Vector((1, 0, 0)) - d * d.x
        a.normalize()
        b = d.cross(a).normalized()
        r = radii[i]
        rr = r if not isinstance(r, tuple) else r[0]
        rf = r if not isinstance(r, tuple) else r[1]
        rings.append(ellipse_ring(p, rf, rr * flat, n, (b, a)))
    return rings


def polyline(pts, n):
    """Resample a polyline through pts with n samples (Catmull-Rom-ish via linear)."""
    L = [0.0]
    for i in range(1, len(pts)):
        L.append(L[-1] + (pts[i] - pts[i - 1]).length)
    out = []
    for k in range(n):
        s = L[-1] * k / (n - 1)
        for i in range(1, len(pts)):
            if L[i] >= s - 1e-9:
                t = (s - L[i - 1]) / max(1e-9, L[i] - L[i - 1])
                out.append(pts[i - 1].lerp(pts[i], t))
                break
    return out


def lerp_profile(prof, t):
    for i in range(len(prof) - 1):
        if prof[i][0] <= t <= prof[i + 1][0]:
            u = (t - prof[i][0]) / max(1e-9, prof[i + 1][0] - prof[i][0])
            return lerp(prof[i][1], prof[i + 1][1], u)
    return prof[-1][1]


# ------------------------------------------------------------------ head
def build_head(c, arm, col, M):
    s = c["scale"]
    cen = Vector((0, -0.004, 1.668)) * s
    rx, ry, rz = 0.086 * s * c.get("head_w", 1.0), 0.104 * s, 0.124 * s
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=96, v_segments=64, radius=1.0)
    mouth_c = Vector((0, -0.1, 1.601)) * s
    eyes = [Vector((sx * 0.0355, -0.081, 1.676)) * s for sx in (1, -1)]
    cheek_f = c.get("cheeks", 1.0)
    del_faces = []
    for v in bm.verts:
        u = v.co.copy()
        x, y, z = u
        # base ellipsoid
        p = Vector((x * rx, y * ry, z * rz))
        # jaw taper: narrower towards chin, chin forward
        if z < 0:
            k = -z
            p.x *= 1 - 0.30 * k ** 1.5
            if y < 0:
                p.y *= 1 - 0.10 * k
        # back of skull fuller
        if y > 0 and z > -0.2:
            p.y *= 1.06
        # flatten face front a little
        if y < -0.3:
            p.y *= 0.97
        # forehead slope / top
        if z > 0.4:
            p.x *= 1.02
        q = cen + p
        # neck merge: bottom back pull down
        if z < -0.75 and y > -0.2:
            q.z -= 0.02 * s
        # cheeks bulge
        for sx in (1, -1):
            cc = Vector((sx * 0.052, -0.072, 1.628)) * s
            d = (q - cc).length / (0.03 * s)
            q += Vector((sx * 0.4, -1, 0.1)).normalized() * 0.006 * s * cheek_f * math.exp(-d * d)
        # brow ridge
        for sx in (1, -1):
            bc = Vector((sx * 0.036, -0.1, 1.703)) * s
            d = (q - bc).length / (0.022 * s)
            q += Vector((0, -1, 0.2)) * 0.005 * s * math.exp(-d * d)
        # eye sockets
        for e in eyes:
            d = (q - (e + Vector((0, -0.012 * s, 0)))).length / (0.02 * s)
            q += Vector((0, 1, 0)) * 0.0075 * s * math.exp(-d * d)
        # mouth area: slight protrusion (muzzle) and philtrum
        d = (q - mouth_c).length / (0.03 * s)
        q += Vector((0, -1, 0)) * 0.006 * s * math.exp(-d * d)
        # chin
        ch = Vector((0, -0.095, 1.565)) * s
        d = (q - ch).length / (0.02 * s)
        q += Vector((0, -0.6, -0.4)) * 0.006 * s * math.exp(-d * d)
        v.co = q
    bm.verts.ensure_lookup_table()
    # mouth hole
    for f in bm.faces:
        cc = f.calc_center_median()
        dx = abs(cc.x) / (0.0215 * s)
        dz = (cc.z - mouth_c.z) / (0.0040 * s)
        if cc.y < cen.y - 0.06 * s and dx * dx + dz * dz < 1.0:
            del_faces.append(f)
    bmesh.ops.delete(bm, geom=del_faces, context="FACES")
    me = bpy.data.meshes.new(c["name"] + "_head")
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(c["name"] + "_head", me)
    col.objects.link(ob)
    for pf in me.polygons:
        pf.use_smooth = True
    me.materials.append(M["skin"])
    # vertex attributes: blush + stubble
    P = np.array([v.co for v in me.vertices])
    blush = np.zeros(len(P))
    stub = np.zeros(len(P))
    for sx in (1, -1):
        cc = np.array([sx * 0.05, -0.085, 1.635]) * s
        blush += np.exp(-np.sum((P - cc) ** 2, 1) / (0.018 * s) ** 2) * 0.35
    nose_c = np.array([0, -0.125, 1.64]) * s
    blush += np.exp(-np.sum((P - nose_c) ** 2, 1) / (0.02 * s) ** 2) * 0.4
    # stubble: lower face below cheekbones, front & sides
    rel = P - np.array(cen)
    lowface = np.clip((1.648 * s - P[:, 2]) / (0.02 * s), 0, 1)
    front = np.clip((-rel[:, 1] + 0.02 * s) / (0.05 * s), 0, 1)
    side = np.clip((np.abs(rel[:, 0]) - 0.0) / (0.06 * s), 0, 1)
    neckcut = np.clip((P[:, 2] - 1.53 * s) / (0.02 * s), 0, 1)
    stub = lowface * np.maximum(front, side * 0.8) * neckcut
    # keep lips clear
    lipd = np.sqrt(((P[:, 0]) / (0.028 * s)) ** 2 + ((P[:, 2] - mouth_c.z) / (0.008 * s)) ** 2)
    stub *= np.clip(lipd - 0.9, 0, 1)
    for nm, arr in (("blush", np.clip(blush, 0, 1)), ("stubble", np.clip(stub, 0, 1))):
        at = me.attributes.new(nm, "FLOAT", "POINT")
        at.data.foreach_set("value", arr.astype(np.float32))
    md = ob.modifiers.new("subd", "SUBSURF")
    md.levels = 1
    md.render_levels = 2

    # weights: jaw region, lips, corners, cheeks, neck
    def extra(P):
        out = {}
        mz = mouth_c.z
        # jaw: below mouth line & front/lower; smooth
        below = np.clip((mz - P[:, 2]) / (0.008 * s) + 0.5, 0, 1)
        frontish = np.clip((-(P[:, 1] - cen.y) + 0.02 * s) / (0.06 * s), 0, 1)
        lowish = np.clip((1.64 * s - P[:, 2]) / (0.03 * s), 0, 1)
        wj = below * np.maximum(frontish, lowish * 0.9)
        wj *= np.clip((P[:, 2] - 1.535 * s) / (0.025 * s), 0, 1)  # not neck
        out["jaw"] = np.clip(wj, 0, 1) * 0.98
        for side, sx in (("L", 1), ("R", -1)):
            cc = np.array([sx * 0.022, -0.096, mz]) * np.array([s, s, 1])
            d = np.sqrt(np.sum((P - cc) ** 2, 1)) / (0.012 * s)
            out[f"mouth_corner.{side}"] = np.exp(-d * d) * 0.85
            ck = np.array([sx * 0.048, -0.085, 1.628 * s])
            ck[:2] *= s
            d = np.sqrt(np.sum((P - ck) ** 2, 1)) / (0.018 * s)
            out[f"cheek.{side}"] = np.exp(-d * d) * 0.7
        # upper lip rim
        dx = np.abs(P[:, 0]) / (0.022 * s)
        du = (P[:, 2] - mz) / (0.006 * s)
        fr = np.clip(-(P[:, 1] - cen.y) / (0.08 * s), 0, 1)
        out["lip_up"] = np.exp(-(dx ** 4) - ((du - 1.0) ** 2)) * fr * 0.7
        out["lip_lo"] = np.exp(-(dx ** 4) - ((du + 1.0) ** 2)) * fr * 0.7
        nk = np.clip((1.56 * s - P[:, 2]) / (0.03 * s), 0, 1) * np.clip((P[:, 1] - cen.y + 0.02 * s) / (0.04 * s), 0, 1)
        out["neck"] = nk
        return out

    skin(ob, arm, ["head"], extra=extra)

    # ---------------------------------------------------------------- nose
    nb = c.get("nose", 1.0)
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=32, v_segments=24, radius=1.0)
    for v in bm.verts:
        x, y, z = v.co
        t = (1 - z) / 2  # 0 top (bridge) .. 1 bottom (tip)
        rx = (0.0072 + 0.0105 * t ** 2.2 * nb)
        ry = (0.006 + 0.010 * t ** 1.8 * nb)
        zz = z * 0.024
        yy = y * ry - (0.003 + 0.010 * t ** 1.5) * nb
        if y > 0:
            yy = y * 0.008 - (0.003 + 0.010 * t ** 1.5) * nb * 0.2
        # tip droops down a little and underside tucks in
        if z < -0.6:
            zz += (z + 0.6) * 0.004
        v.co = Vector((x * rx, yy, zz))
    nme = bpy.data.meshes.new(c["name"] + "_nose")
    bm.to_mesh(nme)
    bm.free()
    nose = bpy.data.objects.new(c["name"] + "_nose", nme)
    col.objects.link(nose)
    nme.materials.append(M["skin"])
    for pf in nme.polygons:
        pf.use_smooth = True
    nose.location = Vector((0, -0.103, 1.648)) * s
    nose.scale = (s, s, s)
    sdn = nose.modifiers.new("subd", "SUBSURF")
    sdn.levels = 1
    sdn.render_levels = 2
    # nostril wings
    wings = []
    for sx in (1, -1):
        w = sphere(f"{c['name']}_nostril{sx}", 0.0075 * s, Vector((sx * 0.0115, -0.112, 1.628)) * s, M["skin"], 16, 10,
                   scale=(1.0, 1.2, 0.75))
        wings.append(w)
    for o in [nose] + wings:
        link(o, col)
        at = o.data.attributes.new("blush", "FLOAT", "POINT")
        at.data.foreach_set("value", np.full(len(o.data.vertices), 0.35, np.float32))
        bone_parent(o, arm, "head")
    # ---------------------------------------------------------------- ears
    for sx in (1, -1):
        e = torus(f"{c['name']}_ear{sx}", 0.017 * s, 0.0055 * s, Vector((sx * 0.087, 0.004, 1.663)) * s, M["skin"],
                  seg=24, rseg=8, rot=(0, math.radians(90 + sx * 12), math.radians(sx * 18)))
        e.scale = (1.0, 0.6, 1.0)
        e.scale = (1, 1, 1)
        e.rotation_euler = (0, math.radians(sx * 80), math.radians(sx * 15))
        e.scale = (1.35, 0.85, 1.0)
        link(e, col)
        lobe = sphere(f"{c['name']}_earlobe{sx}", 0.008 * s, Vector((sx * 0.088, 0.0, 1.644)) * s, M["skin"], 12, 8,
                      scale=(0.5, 1, 1.1))
        link(lobe, col)
        inner = sphere(f"{c['name']}_earin{sx}", 0.013 * s, Vector((sx * 0.084, 0.004, 1.665)) * s, M["skin"], 16, 10,
                       scale=(0.4, 0.9, 1.4))
        link(inner, col)
        for o in (e, lobe, inner):
            bone_parent(o, arm, "head")
    # ---------------------------------------------------------------- mouth
    lip_objs = []
    for nm, zoff, thick, bone in (("up", 0.0028, 0.0042, "lip_up"), ("lo", -0.0032, 0.0052, "lip_lo")):
        pts, radii = [], []
        for k in range(17):
            t = -1 + 2 * k / 16
            x = t * 0.0235
            bow = 0.0012 * math.exp(-((abs(t) - 0.28) / 0.18) ** 2) if nm == "up" else 0.0
            z = mouth_c.z / s + zoff * (1 - t * t) ** 0.7 + bow
            y = mouth_c.y / s + 0.002 + 0.010 * t * t
            pts.append(Vector((x, y, z)) * s)
            radii.append((max(0.0012, thick * (1 - t ** 2) ** 0.6) * s, max(0.0012, thick * 0.75 * (1 - t ** 2) ** 0.5) * s))
        lo_ = loft(f"{c['name']}_lip_{nm}", tube_along(pts, radii, n=12, up=Vector((0, 0, 1))), M["lips"], subsurf=1)
        link(lo_, col)

        def lip_extra(P, bone=bone):
            out = {bone: np.full(len(P), 0.9)}
            for side, sx in (("L", 1), ("R", -1)):
                d = np.abs(P[:, 0] - sx * 0.022 * s) / (0.009 * s)
                out[f"mouth_corner.{side}"] = np.exp(-d * d) * 0.95
            return out

        skin(lo_, arm, ["head"], extra=lip_extra)
        lip_objs.append(lo_)
    mouth_in = sphere(c["name"] + "_mouthbag", 0.02 * s, mouth_c + Vector((0, 0.018, -0.004)) * s, M["mouth"], 24, 12,
                      scale=(1.15, 0.9, 0.75))
    link(mouth_in, col)
    bone_parent(mouth_in, arm, "head")
    tu = box(c["name"] + "_teeth_up", (0.03 * s, 0.01 * s, 0.007 * s), mouth_c + Vector((0, 0.008, 0.0035)) * s, M["teeth"],
             bevel=0.002)
    tl = box(c["name"] + "_teeth_lo", (0.027 * s, 0.01 * s, 0.006 * s), mouth_c + Vector((0, 0.010, -0.0045)) * s,
             M["teeth"], bevel=0.002)
    tongue = sphere(c["name"] + "_tongue", 0.011 * s, mouth_c + Vector((0, 0.016, -0.007)) * s, M["tongue"], 16, 8,
                    scale=(1.2, 1.4, 0.5))
    for o in (tu, tl, tongue):
        link(o, col)
    bone_parent(tu, arm, "head")
    bone_parent(tl, arm, "jaw")
    bone_parent(tongue, arm, "jaw")

    # ---------------------------------------------------------------- eyes + lids
    er = 0.0162 * s
    for side, sx in (("L", 1), ("R", -1)):
        ec = Vector((sx * 0.0355, -0.081, 1.676)) * s
        eye = sphere(f"{c['name']}_eye.{side}", 1.0, ec, M["eye"], 32, 24, scale=(er, er, er))
        link(eye, col)
        cornea = sphere(f"{c['name']}_cornea.{side}", er * 0.55, ec + Vector((0, -er * 0.62, 0)), M["cornea"], 24, 12,
                        scale=(1, 0.55, 1))
        link(cornea, col)
        bone_parent(eye, arm, f"eye.{side}")
        bone_parent(cornea, arm, f"eye.{side}")
        for nm, zsgn in (("up", 1), ("lo", -1)):
            # spherical cap shell covering part of the eyeball
            bm = bmesh.new()
            bmesh.ops.create_uvsphere(bm, u_segments=32, v_segments=20, radius=er * 1.09)
            cut = 0.40 if nm == "up" else 0.50
            kill = [v for v in bm.verts if (v.co.z * zsgn) < cut * er or v.co.y > 0.35 * er]
            bmesh.ops.delete(bm, geom=kill, context="VERTS")
            lme = bpy.data.meshes.new(f"{c['name']}_lid_{nm}.{side}")
            bm.to_mesh(lme)
            bm.free()
            lid = bpy.data.objects.new(lme.name, lme)
            col.objects.link(lid)
            lme.materials.append(M["skin"])
            for pf in lme.polygons:
                pf.use_smooth = True
            lid.location = ec
            so = lid.modifiers.new("solid", "SOLIDIFY")
            so.thickness = 0.0025 * s
            so.offset = 1
            sd = lid.modifiers.new("subd", "SUBSURF")
            sd.levels = 1
            sd.render_levels = 2
            bone_parent(lid, arm, f"lid_{nm}.{side}")
            # lashes on upper lid edge
            if nm == "up":
                strands = []
                for k in range(26):
                    a = math.radians(-60 + 120 * k / 25)
                    rp = ec + Vector((math.sin(a) * er * 1.05, -math.cos(a) * er * 1.05, 0.22 * er))
                    d = Vector((math.sin(a) * 0.3, -1.0, 0.55))
                    strands.append(strand(rp, d, 0.0055 * s, n=4, bend_to=Vector((0, 0, 1))))
                lash = hair_object(f"{c['name']}_lash.{side}", strands, 0.00035 * s, 0.0001 * s, M["brow"], col)
                bone_parent(lash, arm, f"lid_up.{side}")
        # eyebrows: dense short strands along an arc
        strands = []
        rng = random.Random(11 + sx)
        bw = c.get("brow_thick", 1.0)
        for k in range(220):
            t = rng.random()
            x = sx * (0.016 + 0.040 * t)
            zc = 1.704 + 0.006 * math.sin(math.pi * min(1, t * 1.2)) - 0.004 * t
            z = zc + rng.uniform(-0.0045, 0.0045) * bw * (1.15 - 0.5 * t)
            # project to face surface
            y = -0.101 + 0.03 * (t ** 2) * 0.6
            rp = Vector((x, y, z)) * s
            d = Vector((sx * (0.8 + 0.2 * t), -0.25, 0.35 - 0.7 * t + rng.uniform(-0.2, 0.2)))
            strands.append(strand(rp, d, rng.uniform(0.007, 0.011) * s, n=4, bend_to=Vector((0, 1, -0.2))))
        brow = hair_object(f"{c['name']}_brow.{side}", strands, 0.0006 * s, 0.0002 * s, M["brow"], col)
        bone_parent(brow, arm, f"brow.{side}")
    return ob


# ------------------------------------------------------------------ scalp hair
def scalp_point(c, theta, phi, lift=0.0):
    """Point on head ellipsoid: theta azimuth (0 = front, +left), phi elevation."""
    s = c["scale"]
    cen = Vector((0, -0.004, 1.668)) * s
    rx, ry, rz = 0.088 * s * c.get("head_w", 1.0), 0.108 * s, 0.126 * s
    x = math.sin(theta) * math.cos(phi)
    y = -math.cos(theta) * math.cos(phi)
    z = math.sin(phi)
    if y > 0:
        y *= 1.06
    n = Vector((x / rx, y / ry, z / rz)).normalized()
    return cen + Vector((x * rx, y * ry, z * rz)) + n * lift, n


def build_hair(c, arm, col, M):
    rng = random.Random(3 if c["name"] == "A" else 5)
    style = c["hair"]
    s = c["scale"]
    strands = []
    def hairline_phi(th):
        front = math.cos(th)
        side = 1 - abs(front)
        return 0.40 + 0.22 * max(0, front) - 0.62 * max(0, -front) - 0.02 * side

    def groom(th0, phi0, L, n, lift0, lift1, part_th=0.0, fringe=False, curl=0.0, cper=0.03, jitter=None):
        """Strand that flows over the head surface from (th0, phi0) away from the crown."""
        pts = []
        th, ph = th0, phi0
        step = L / (n - 1)
        hang = False
        cur = None
        for i in range(n):
            t = i / (n - 1)
            lift = lerp(lift0, lift1, smoothstep(t * 1.4))
            if not hang:
                p, nrm = scalp_point(c, th, ph, lift)
                if jitter is not None:
                    p = p + jitter * (1 - 0.55 * t)
            else:  # below the skull equator on sides/back: fall straight down
                p = cur + Vector((nrm.x, nrm.y, 0)) * 0.08 * step + Vector((0, 0, -step))
            cur = p
            pts.append(p)
            # flow direction in angle space: down (phi decreasing), fan away from parting
            dth = (th - part_th)
            dth = math.atan2(math.sin(dth), math.cos(dth))
            fan = 0.25 * math.copysign(min(1.0, abs(dth) * 2), dth)
            front = math.cos(th)
            dphi = -1.0
            if fringe and front > 0.55:
                dphi = -1.0
                fan *= 0.3
            rad = 0.11 * s
            th += fan * step / rad
            ph += dphi * step / (0.125 * s)
            if ph < -0.35:
                hang = True
        # post: after leaving the surface region, fall with gravity
        out = [pts[0]]
        for i in range(1, len(pts)):
            q = pts[i]
            if (q - out[-1]).length < 1e-6:
                q = out[-1] + Vector((0, 0, -step))
            out.append(q)
        if curl > 0:
            res = []
            for i, q in enumerate(out):
                t = i / (len(out) - 1)
                d = (out[min(i + 1, len(out) - 1)] - out[max(i - 1, 0)]).normalized()
                a1 = d.cross(Vector((0, 0, 1)))
                if a1.length < 1e-3:
                    a1 = Vector((1, 0, 0))
                a1.normalize()
                b1 = d.cross(a1).normalized()
                ang = th0 * 7 + phi0 * 11 + 2 * math.pi * t * L / cper
                res.append(q + (a1 * math.cos(ang) + b1 * math.sin(ang)) * curl * min(1, t * 2.5))
            out = res
        return out

    if style == "curly":
        # voluminous curly crop: short-ish clumps lifted off the scalp, tight curls
        for i in range(820):
            th = rng.uniform(-math.pi, math.pi)
            phmin = hairline_phi(th)
            ph = phmin + (1.5 - phmin) * rng.random() ** (0.8 if math.cos(th) < -0.3 else 0.5)
            front = math.cos(th)
            L = rng.uniform(0.06, 0.085) * s * (0.85 if front > 0.6 else 1.0)
            if ph < 0.75:
                L *= 0.45 if front > -0.5 else 0.6  # short sides & nape (no curtains)
            lift1 = rng.uniform(0.028, 0.042) * s * (1.0 if ph > 0.6 else 0.75)
            for k in range(9):
                jit = Vector((rng.gauss(0, 0.005), rng.gauss(0, 0.005), rng.gauss(0, 0.004))) * s
                strands.append(groom(th + rng.gauss(0, 0.02), ph + rng.gauss(0, 0.02), L * rng.uniform(0.85, 1.1), 12,
                                     0.002 * s, lift1, part_th=0.0, curl=rng.uniform(0.006, 0.009) * s,
                                     cper=rng.uniform(0.022, 0.03) * s, jitter=jit))
        rr, rt = 0.0006 * s, 0.0003 * s
    else:
        # shaggy bowl cut with fringe, hair lies on the skull and hangs over ears
        for i in range(650):
            th = rng.uniform(-math.pi, math.pi)
            ph = rng.uniform(0.9, 1.52)
            front = math.cos(th)
            L = rng.uniform(0.13, 0.16) * s
            if front > 0.45:
                L = rng.uniform(0.065, 0.085) * s
            for k in range(10):
                jit = Vector((rng.gauss(0, 0.004), rng.gauss(0, 0.004), rng.gauss(0, 0.003))) * s
                strands.append(groom(th + rng.gauss(0, 0.03), ph + rng.gauss(0, 0.03), L * rng.uniform(0.85, 1.1), 14,
                                     0.003 * s, rng.uniform(0.012, 0.022) * s, part_th=0.0, fringe=True,
                                     curl=0.003 * s, cper=0.08 * s, jitter=jit))
        # under-layer covering the back of the skull down to the nape
        for i in range(260):
            th = math.pi + rng.uniform(-1.9, 1.9)
            ph = rng.uniform(-0.1, 0.9)
            L = rng.uniform(0.07, 0.10) * s
            for k in range(8):
                jit = Vector((rng.gauss(0, 0.004), rng.gauss(0, 0.004), rng.gauss(0, 0.003))) * s
                strands.append(groom(th + rng.gauss(0, 0.03), ph + rng.gauss(0, 0.03), L * rng.uniform(0.85, 1.1), 10,
                                     0.002 * s, 0.006 * s, part_th=math.pi, curl=0.003 * s, cper=0.08 * s, jitter=jit))
        rr, rt = 0.00065 * s, 0.0003 * s
    hair = hair_object(c["name"] + "_hair", strands, rr, rt, M["hair"], col)
    bone_parent(hair, arm, "head")
    # hair cap (dark scalp under hair to hide gaps)
    cap = sphere(c["name"] + "_scalpcap", 1.0, Vector((0, -0.004, 1.668)) * s, M["hair_cap"], 48, 24)
    cap.scale = (0.0915 * s * c.get("head_w", 1.0), 0.1150 * s, 0.1310 * s)
    link(cap, col)
    bm = bmesh.new()
    bm.from_mesh(cap.data)
    kill = []
    for v in bm.verts:
        th = math.atan2(v.co.x, -v.co.y)
        phi = math.asin(max(-1, min(1, v.co.z)))
        front = math.cos(th)
        phi_min = 0.36 + 0.25 * max(0, front) - 0.95 * max(0, -front) - 0.1 * (1 - abs(front))
        if phi < phi_min:
            kill.append(v)
    bmesh.ops.delete(bm, geom=kill, context="VERTS")
    bm.to_mesh(cap.data)
    bm.free()
    bone_parent(cap, arm, "head")

    # facial hair -----------------------------------------------------------
    beard = c["beard"]
    s = c["scale"]
    mouth_z = 1.601

    def face_surface(x, z):
        # approximate front surface by raycast against head ellipsoid
        cen = Vector((0, -0.004, 1.668))
        rx, ry, rz = 0.086 * c.get("head_w", 1.0), 0.104, 0.124
        zz = (z - cen.z) / rz
        k = -min(zz, 0)
        rxx = rx * (1 - 0.3 * k ** 1.5)
        u = (x / rxx) ** 2 + zz ** 2
        y = -ry * math.sqrt(max(0.0, 1 - u)) * (0.97 if True else 1) * (1 - 0.1 * k)
        return Vector((x, cen.y + y, z)) * s

    jaw_strands, head_strands = [], []
    if beard == "stubble":
        for k in range(5200):
            x = rng.uniform(-0.085, 0.085)
            z = rng.uniform(1.53, 1.645)
            # region mask: jawline & chin & cheeks below cheekbone
            if abs(x) < 0.03 and z > mouth_z - 0.006 and z < mouth_z + 0.004:
                continue
            if z > 1.62 and abs(x) < 0.03:
                continue
            zz_ = (z - 1.668) / 0.124
            if (x / (0.086 * (1 - 0.3 * max(0, -zz_) ** 1.5))) ** 2 + zz_ ** 2 > 0.8:
                continue  # beyond the jaw silhouette
            p = face_surface(x, z)
            if p.y > 0.03 * s:
                continue
            nrm = Vector((x * 1.3, -0.5, -0.6)).normalized()
            st = strand(p, nrm, rng.uniform(0.007, 0.013) * s, n=3, gravity=0.6)
            (jaw_strands if z < mouth_z - 0.004 else head_strands).append(st)
        rr, rt = 0.00035 * s, 0.00015 * s
    else:  # long full beard
        for k in range(3800):
            x = rng.uniform(-0.088, 0.088)
            z = rng.uniform(1.535, 1.648)
            if abs(x) < 0.028 and mouth_z - 0.007 < z < mouth_z + 0.005:
                continue
            if z > 1.615 and abs(x) < 0.03:
                continue
            p = face_surface(x, z)
            if p.y > 0.02 * s:
                continue
            # length grows towards chin
            chin = 1 - min(1, abs(x) / 0.09)
            L = (0.05 + 0.13 * chin * (1 - (z - 1.535) / 0.12) + 0.03) * s
            dirn = Vector((x * 0.6, -0.35, -1.0)).normalized()
            st = strand(p, dirn, L * rng.uniform(0.8, 1.1), n=10, gravity=0.4, wave=0.004 * s,
                        phase=rng.uniform(0, 6), bend_to=Vector((-x * 0.8, 0.25, -0.3)), curl_r=0.0025 * s,
                        curl_period=0.05 * s)
            (jaw_strands if z < mouth_z else head_strands).append(st)
        rr, rt = 0.0006 * s, 0.0002 * s
    hb = hair_object(c["name"] + "_beard_jaw", jaw_strands, rr, rt, M["beard"], col)
    bone_parent(hb, arm, "jaw")
    hh = hair_object(c["name"] + "_beard_cheek", head_strands, rr, rt, M["beard"], col)
    bone_parent(hh, arm, "head")
    # mustache
    ms = []
    for k in range(900):
        t = rng.uniform(-1, 1)
        x = t * 0.027
        z = mouth_z + 0.0065 + rng.uniform(0, 0.009) * (1 - 0.4 * abs(t))
        p = face_surface(x, z) + Vector((0, -0.003, 0)) * s
        d = Vector((t * 0.7, -0.4, -1.0)).normalized()
        L = (0.014 + 0.006 * (1 - abs(t))) * s * c.get("mustache", 1.0)
        ms.append(strand(p, d, L * rng.uniform(0.8, 1.15), n=5, gravity=0.4, bend_to=Vector((0, 0.5, -0.2))))
    mo = hair_object(c["name"] + "_mustache", ms, 0.0006 * s, 0.0002 * s, M["beard"], col)
    bone_parent(mo, arm, "lip_up")
    return hair


# ------------------------------------------------------------------ body
def bone_pts(arm, names):
    pts = [arm.data.bones[names[0]].head_local.copy()]
    for n in names:
        pts.append(arm.data.bones[n].tail_local.copy())
    return pts


def build_body(c, arm, col, M):
    s = c["scale"]
    name = c["name"]
    objs = {}
    # ---------------- neck
    nb = arm.data.bones["neck"]
    neck = loft(name + "_neck", tube_along([nb.head_local - Vector((0, 0, 0.03 * s)), nb.head_local,
                                            nb.tail_local, nb.tail_local + Vector((0, 0.0, 0.04 * s))],
                                           [0.05 * s, 0.049 * s, 0.047 * s, 0.045 * s], n=20, up=Vector((0, -1, 0))),
                M["skin"], subsurf=1)
    link(neck, col)
    skin(neck, arm, ["chest", "neck", "head"])
    objs["neck"] = neck
    # ---------------- torso garment
    top_mat = M["top"]
    rings = torso_rings(c)
    torso = loft(name + "_torso", rings, top_mat, cap_start=True, cap_end=False, subsurf=2)
    link(torso, col)
    skin(torso, arm, ["pelvis", "spine1", "spine2", "chest", "neck", "shoulder.L", "shoulder.R"], power=4)
    objs["torso"] = torso
    # hem band (ribbed) for sweater
    if c["top"] == "sweater":
        hem = loft(name + "_hem", [ring for ring in torso_rings(c, 0.004, zmax=0.80)] +
                   [[p + Vector((0, 0, 0.05 * s)) for p in torso_rings(c, 0.004, zmax=0.80)[0]]], M["rib"],
                   cap_start=False, cap_end=False, subsurf=2)
        link(hem, col)
        skin(hem, arm, ["pelvis", "spine1"])
    # ---------------- sleeves
    for side, sx in (("L", 1), ("R", -1)):
        ua, fa, hd = (arm.data.bones[f"upper_arm.{side}"], arm.data.bones[f"forearm.{side}"],
                      arm.data.bones[f"hand.{side}"])
        sh = arm.data.bones[f"shoulder.{side}"]
        p0 = sh.head_local.lerp(sh.tail_local, 0.72) + Vector((0, 0, -0.02 * s))
        pts = [p0, ua.head_local + Vector((0, 0, 0.012 * s)), ua.head_local.lerp(ua.tail_local, 0.5), ua.tail_local,
               fa.head_local.lerp(fa.tail_local, 0.5), fa.tail_local - (fa.tail_local - fa.head_local).normalized() * 0.015 * s]
        rad = [0.056, 0.060, 0.056, 0.049, 0.046, 0.039] if c["top"] == "sweater" else \
              [0.052, 0.056, 0.051, 0.046, 0.043, 0.036]
        rad = [r * s * c.get("limb", 1.0) for r in rad]
        pts = polyline(pts, 14)
        radii = [lerp_profile([(0, rad[0]), (0.15, rad[1]), (0.35, rad[2]), (0.55, rad[3]), (0.78, rad[4]),
                               (1.0, rad[5])], i / 13) for i in range(14)]
        sl = loft(f"{name}_sleeve.{side}", tube_along(pts, radii, n=20), top_mat, cap_start=True, cap_end=False,
                  subsurf=2)
        link(sl, col)
        skin(sl, arm, ["chest", f"shoulder.{side}", f"upper_arm.{side}", f"forearm.{side}", f"hand.{side}"], power=5)
        # cuff
        cdir = (fa.tail_local - fa.head_local).normalized()
        c0 = fa.tail_local - cdir * 0.05 * s
        c1 = fa.tail_local - cdir * 0.004 * s
        cuff = loft(f"{name}_cuff.{side}", tube_along([c0, c1], [rad[5] * 1.03, rad[5] * 0.98], n=20),
                    M["rib"] if c["top"] == "sweater" else top_mat, cap_start=False, cap_end=False, subsurf=2)
        link(cuff, col)
        skin(cuff, arm, [f"forearm.{side}", f"hand.{side}"])
        # ---------------- hand
        build_hand(c, arm, col, M, side)
    # ---------------- legs / trousers
    pel_mat = M["bottom"]
    seat_rings = []
    for (z, w, f, b) in [(0.96, 0.150, 0.095, 0.088), (0.90, 0.160, 0.098, 0.098), (0.85, 0.162, 0.098, 0.108),
                         (0.80, 0.152, 0.088, 0.102), (0.76, 0.125, 0.065, 0.08)]:
        ring = []
        for k in range(28):
            a = 2 * math.pi * k / 28
            x, y = math.cos(a), math.sin(a)
            ring.append(Vector((math.copysign(abs(x) ** (2 / 2.4), x) * w,
                                math.copysign(abs(y) ** (2 / 2.4), y) * (f if y < 0 else b), z)) * s)
        seat_rings.append(ring)
    seat = loft(name + "_seat", seat_rings, pel_mat, subsurf=2)
    link(seat, col)
    skin(seat, arm, ["pelvis", "thigh.L", "thigh.R", "spine1"], power=4)
    wide = c["bottom_kind"] == "overalls"
    for side, sx in (("L", 1), ("R", -1)):
        th, sh, ft = (arm.data.bones[f"thigh.{side}"], arm.data.bones[f"shin.{side}"], arm.data.bones[f"foot.{side}"])
        top = th.head_local + Vector((-sx * 0.01, 0, 0.03)) * s
        pts = polyline([top, th.head_local.lerp(th.tail_local, 0.5), th.tail_local, sh.head_local.lerp(sh.tail_local, 0.5),
                        sh.tail_local + Vector((0, 0, 0.02 * s))], 16)
        prof = [(0, 0.092), (0.25, 0.082), (0.5, 0.066), (0.75, 0.06), (1.0, 0.058)] if not wide else \
               [(0, 0.095), (0.25, 0.088), (0.5, 0.074), (0.75, 0.071), (1.0, 0.072)]
        radii = [lerp_profile(prof, i / 15) * s for i in range(16)]
        leg = loft(f"{name}_leg.{side}", tube_along(pts, radii, n=22, up=Vector((0, -1, 0))), pel_mat, cap_start=True,
                   cap_end=False, subsurf=2)
        link(leg, col)
        skin(leg, arm, ["pelvis", f"thigh.{side}", f"shin.{side}", f"foot.{side}"], power=5)
        if wide:  # reflective stripes near the hem
            for zz in (0.17, 0.24):
                rpts = [Vector((pts[-1].x, pts[-1].y, zz * s)) - Vector((0, 0, 0.012 * s)),
                        Vector((pts[-1].x, pts[-1].y, zz * s)) + Vector((0, 0, 0.012 * s))]
                rr = 0.0735 * s
                st = loft(f"{name}_reflect{zz}.{side}", tube_along(rpts, [rr, rr], n=22, up=Vector((0, -1, 0))),
                          M["reflect"], cap_start=False, cap_end=False, subsurf=1)
                link(st, col)
                skin(st, arm, [f"shin.{side}"])
        # shoe
        build_shoe(c, arm, col, M, side)
    # ---------------- character-specific garment parts
    if c["top"] == "sweater":
        build_sweater_details(c, arm, col, M)
    else:
        build_overall_details(c, arm, col, M)
    return objs


def build_hand(c, arm, col, M, side):
    s = c["scale"]
    sx = 1 if side == "L" else -1
    hb = arm.data.bones[f"hand.{side}"]
    hd = (hb.tail_local - hb.head_local).normalized()
    fw = Vector((0, -1, 0))
    pn = hd.cross(fw).normalized()
    if side == "L":
        pn = -pn  # back-of-hand normal
    parts = []
    # palm: loft along hand direction, flat
    pts = [hb.head_local - hd * 0.01 * s, hb.head_local + hd * 0.03 * s, hb.head_local + hd * 0.075 * s,
           hb.tail_local + hd * 0.004 * s]
    widths = [0.028, 0.040, 0.044, 0.041]
    thick = [0.02, 0.018, 0.016, 0.012]
    rings = []
    for p, w, t in zip(pts, widths, thick):
        rings.append(ellipse_ring(p + fw * 0.002 * s, w * s, t * s, 18, (fw, pn), power=2.6))
    palm = loft(f"{c['name']}_palm.{side}", rings, M["skin"], subsurf=0)
    link(palm, col)
    parts.append(palm)
    # fingers
    finger_r = {"index": 0.0085, "middle": 0.0088, "ring": 0.0082, "pinky": 0.0072, "thumb": 0.0105}
    for f in ("index", "middle", "ring", "pinky", "thumb"):
        bones = [arm.data.bones[f"{f}{k}.{side}"] for k in (1, 2, 3)]
        bpts = [bones[0].head_local - (bones[0].tail_local - bones[0].head_local).normalized() * 0.008 * s]
        bpts += [b.head_local for b in bones] + [bones[-1].tail_local]
        bpts = polyline(bpts, 9)
        r0 = finger_r[f] * s
        radii = [r0 * (1.05 - 0.25 * (i / 8)) for i in range(9)]
        radii[-1] *= 0.75
        fg = loft(f"{c['name']}_{f}.{side}", tube_along(bpts, radii, n=12, up=pn), M["skin"], cap_start=True,
                  cap_end=True, subsurf=0)
        link(fg, col)
        parts.append(fg)
        # fingernail
        tip = bones[-1]
        nd = (tip.tail_local - tip.head_local).normalized()
        nail = sphere(f"{c['name']}_nail_{f}.{side}", r0 * 0.75, tip.tail_local - nd * r0 * 0.9 + pn * r0 * 0.55,
                      M["nail"], 12, 6, scale=(1, 1, 1))
        nail.scale = (0.9, 0.9, 0.3)
        # orient nail to finger: align local z to pn
        rot = Vector((0, 0, 1)).rotation_difference(pn)
        nail.rotation_mode = "QUATERNION"
        nail.rotation_quaternion = rot
        link(nail, col)
        parts.append(nail)
    # join into single mesh
    for o in bpy.context.view_layer.objects:
        o.select_set(False)
    for p in parts:
        p.select_set(True)
    bpy.context.view_layer.objects.active = palm
    with bpy.context.temp_override(active_object=palm, selected_editable_objects=parts, object=palm):
        bpy.ops.object.join()
    palm.name = f"{c['name']}_hand.{side}"
    md = palm.modifiers.new("subd", "SUBSURF")
    md.levels = 1
    md.render_levels = 2
    bones = ["forearm." + side, "hand." + side] + [f"{f}{k}.{side}" for f in ("index", "middle", "ring", "pinky", "thumb")
                                                   for k in (1, 2, 3)]
    skin(palm, arm, bones, power=6, maxinf=2)
    return palm


def build_shoe(c, arm, col, M, side):
    s = c["scale"]
    sx = 1 if side == "L" else -1
    ft = arm.data.bones[f"foot.{side}"]
    x = ft.head_local.x
    if c["shoes"] == "oxford":
        prof = [(0.06, 0.035, 0.06, 0.0), (0.03, 0.045, 0.085, 0.0), (-0.02, 0.048, 0.085, 0.0),
                (-0.08, 0.05, 0.07, 0.0), (-0.13, 0.045, 0.05, 0.0), (-0.17, 0.035, 0.035, 0.0),
                (-0.185, 0.02, 0.025, 0.0)]
        m = M["shoe"]
    else:
        prof = [(0.06, 0.04, 0.05, 0.0), (0.03, 0.05, 0.07, 0.0), (-0.02, 0.055, 0.075, 0.0), (-0.08, 0.057, 0.06, 0.0),
                (-0.13, 0.052, 0.045, 0.0), (-0.175, 0.04, 0.035, 0.0), (-0.192, 0.022, 0.025, 0.0)]
        m = M["shoe"]
    rings = []
    for (y, w, h, _) in prof:
        ring = []
        for k in range(20):
            a = 2 * math.pi * k / 20
            cx, cz = math.cos(a), math.sin(a)
            zz = (cz * 0.5 + 0.5) * h
            ring.append(Vector((x + cx * w * 1.15 * (1.0 if cz > -0.5 else 1.05), y * 1.25 + 0.01, max(0.0, zz * 1.1))))
        rings.append([p * s if False else Vector((p.x, p.y * s, p.z * s)) for p in ring])
    shoe = loft(f"{c['name']}_shoe.{side}", rings, m, subsurf=2)
    link(shoe, col)
    sole = loft(f"{c['name']}_sole.{side}", [[Vector((p.x * 1.0, p.y, 0.0)) + Vector((0, 0, 0.012 * s)) for p in r]
                                               for r in [rings[0], rings[3], rings[-1]]], M["sole"], subsurf=1)
    link(sole, col)
    for o in (shoe, sole):
        skin(o, arm, [f"foot.{side}", f"toe.{side}", f"shin.{side}"], power=6, maxinf=2)


def build_sweater_details(c, arm, col, M):
    s = c["scale"]
    name = c["name"]
    # stand-up zip collar (open V at front)
    rings = []
    for (z, r) in [(1.44, 0.078), (1.475, 0.07), (1.515, 0.066), (1.535, 0.066)]:
        ring = []
        for k in range(29):
            a = math.radians(-90 + 22 + (360 - 44) * k / 28)  # gap at front (-Y)
            open_ = 1.0 + 0.25 * max(0, 1 - abs(math.sin(math.radians(-90) - a)) * 3)
            ring.append(Vector((math.cos(a) * r, math.sin(a) * r * 0.95 + 0.004, z)) * s)
        rings.append(ring)
    verts = [v for r in rings for v in r]
    faces = []
    n = 29
    for i in range(len(rings) - 1):
        for j in range(n - 1):
            a = i * n + j
            faces.append((a, a + 1, a + 1 + n, a + n))
    col_ob = mesh_from(name + "_collar", verts, faces, M["rib"], subsurf=2)
    so = col_ob.modifiers.new("solid", "SOLIDIFY")
    so.thickness = 0.008 * s
    col_ob.modifiers.move(1, 0)
    link(col_ob, col)
    skin(col_ob, arm, ["chest", "neck"])
    # dark shirt collar inside
    rings = []
    for (z, r) in [(1.45, 0.06), (1.50, 0.057), (1.525, 0.058)]:
        ring = []
        for k in range(25):
            a = math.radians(-90 + 30 + 300 * k / 24)
            ring.append(Vector((math.cos(a) * r, math.sin(a) * r + 0.003, z)) * s)
        rings.append(ring)
    verts = [v for r in rings for v in r]
    faces = [(i * 25 + j, i * 25 + j + 1, (i + 1) * 25 + j + 1, (i + 1) * 25 + j) for i in range(2) for j in range(24)]
    sc = mesh_from(name + "_shirtcollar", verts, faces, M["shirt_dark"], subsurf=2)
    so = sc.modifiers.new("solid", "SOLIDIFY")
    so.thickness = 0.003 * s
    sc.modifiers.move(1, 0)
    link(sc, col)
    skin(sc, arm, ["chest", "neck"])
    # V-gap filler: dark shirt visible in the opening
    vz = []
    for z in (1.36, 1.40, 1.44, 1.50):
        w = 0.002 + (z - 1.36) * 0.12
        y = torso_front_y(c, 0, min(z, 1.44)) + 0.003
        vz.append([Vector((-w, y, z)) * s, Vector((w, y, z)) * s])
    verts = [v for r in vz for v in r]
    faces = [(2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2) for i in range(3)]

    # zipper line + pull
    zp = []
    for z in np.linspace(1.33, 1.445, 10):
        zp.append(Vector((0, torso_front_y(c, 0, z) - 0.002, z)) * s)
    zipper = loft(name + "_zipper", tube_along(zp, [0.0025 * s] * len(zp), n=6), M["zip_metal"], subsurf=0)
    link(zipper, col)
    skin(zipper, arm, ["chest", "spine2"])
    pull = box(name + "_zippull", (0.008 * s, 0.003 * s, 0.018 * s), (0, torso_front_y(c, 0, 1.39) * s - 0.006 * s,
                                                                       1.385 * s), M["zip_metal"], bevel=0.001)
    link(pull, col)
    skin(pull, arm, ["chest"])
    # mic clip (white rounded box)
    mic = box(name + "_mic", (0.024 * s, 0.012 * s, 0.026 * s), (0, torso_front_y(c, 0, 1.36) * s - 0.009 * s, 1.355 * s),
              M["mic"], bevel=0.004, segs=3)
    link(mic, col)
    skin(mic, arm, ["chest"])


def build_overall_details(c, arm, col, M):
    s = c["scale"]
    name = c["name"]
    # shirt collar (folded, white striped)
    rings = []
    for (z, r, out) in [(1.44, 0.064, 0.0), (1.50, 0.06, 0.0), (1.53, 0.062, 0.012), (1.50, 0.072, 0.02)]:
        ring = []
        for k in range(25):
            a = math.radians(-90 + 20 + 320 * k / 24)
            ring.append(Vector((math.cos(a) * (r + out), math.sin(a) * (r + out) + 0.004, z)) * s)
        rings.append(ring)
    verts = [v for r in rings for v in r]
    faces = [(i * 25 + j, i * 25 + j + 1, (i + 1) * 25 + j + 1, (i + 1) * 25 + j) for i in range(3) for j in range(24)]
    sc = mesh_from(name + "_collar", verts, faces, M["top"], subsurf=2)
    so = sc.modifiers.new("solid", "SOLIDIFY")
    so.thickness = 0.003 * s
    sc.modifiers.move(1, 0)
    link(sc, col)
    skin(sc, arm, ["chest", "neck"])
    # placket buttons
    for i, z in enumerate((1.20, 1.28, 1.36, 1.42)):
        b = cyl(f"{name}_button{i}", 0.0045 * s, 0.002 * s, (0, torso_front_y(c, 0, z) * s - 0.002 * s, z * s), M["mic"],
                verts=12, rot=(math.pi / 2, 0, 0))
        link(b, col)
        skin(b, arm, ["chest", "spine2"])
    # bib: grid over the front torso surface
    nx, nz = 14, 12
    verts = []
    for j in range(nz + 1):
        z = 0.98 + (1.37 - 0.98) * j / nz
        w = 0.175 if z < 1.06 else lerp(0.175, 0.112, smoothstep((z - 1.06) / 0.07))
        for i in range(nx + 1):
            x = -w + 2 * w * i / nx
            y = torso_front_y(c, x * 0.97, z) - 0.009
            verts.append(Vector((x, y, z)) * s)
    faces = [(j * (nx + 1) + i, j * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i)
             for j in range(nz) for i in range(nx)]
    bib = mesh_from(name + "_bib", verts, faces, M["denim"], subsurf=2)
    so = bib.modifiers.new("solid", "SOLIDIFY")
    so.thickness = 0.004 * s
    bib.modifiers.move(1, 0)
    link(bib, col)
    skin(bib, arm, ["pelvis", "spine1", "spine2", "chest"], power=4)
    # waistband around (back part) to connect to trousers
    wb = loft(name + "_waistband", [torso_rings(c, 0.008, zmin=0.97, zmax=0.99)[0],
                                     [p + Vector((0, 0, 0.06 * s)) for p in torso_rings(c, 0.008, zmin=0.97, zmax=0.99)[0]]],
              M["denim"], cap_start=False, cap_end=False, subsurf=2)
    link(wb, col)
    skin(wb, arm, ["pelvis", "spine1"])
    # bib pocket + glasses
    pz = 1.25
    py = torso_front_y(c, 0, pz) - 0.014
    pocket = box(name + "_pocket", (0.12 * s, 0.006 * s, 0.10 * s), (0.0, py * s, pz * s), M["denim_dark"], bevel=0.003)
    link(pocket, col)
    skin(pocket, arm, ["spine2", "chest"])
    for sx in (1, -1):
        lens = torus(f"{name}_glass{sx}", 0.012 * s, 0.0012 * s, (sx * 0.015 * s, (py - 0.006) * s, (pz + 0.035) * s),
                     M["dark_frame"], seg=20, rseg=6, rot=(math.pi / 2, 0, 0))
        lens.scale = (1.0, 1.0, 0.8)
        link(lens, col)
        skin(lens, arm, ["chest"])
    temple = box(name + "_glass_temple", (0.002 * s, 0.002 * s, 0.05 * s), (0.026 * s, (py - 0.006) * s, (pz + 0.01) * s),
                 M["dark_frame"], bevel=0)
    link(temple, col)
    skin(temple, arm, ["chest"])
    # straps: from bib top corners over shoulders to back
    mic = box(name + "_mic", (0.024 * s, 0.012 * s, 0.026 * s),
              (0.03 * s, torso_front_y(c, 0.03, 1.40) * s - 0.008 * s, 1.40 * s), M["mic"], bevel=0.004, segs=3)
    link(mic, col)
    skin(mic, arm, ["chest"])
    for sx in (1, -1):
        path = [Vector((sx * 0.092, torso_front_y(c, 0.092, 1.36) - 0.012, 1.36)),
                Vector((sx * 0.098, torso_front_y(c, 0.098, 1.40) - 0.008, 1.40)),
                Vector((sx * 0.105, -0.06, 1.44)), Vector((sx * 0.11, 0.0, 1.462)),
                Vector((sx * 0.10, 0.075, 1.42)), Vector((sx * 0.07, 0.108, 1.30)),
                Vector((-sx * 0.02, 0.112, 1.18)), Vector((-sx * 0.07, 0.112, 1.02))]
        path = polyline([p * s for p in path], 22)
        rings = tube_along(path, [(0.0045 * s, 0.018 * s)] * len(path), n=8, up=Vector((0, 0, 1)))
        # orient: flat against body -> use normal from body center
        rings = []
        for i, p in enumerate(path):
            d = (path[min(i + 1, len(path) - 1)] - path[max(i - 1, 0)]).normalized()
            out = Vector((p.x * 0.3, p.y, 0 if p.z < 1.43 * s else (p.z - 1.38 * s) * 2)).normalized()
            out = (out - d * out.dot(d)).normalized()
            wv = d.cross(out).normalized()
            rings.append(ellipse_ring(p, 0.017 * s, 0.003 * s, 8, (wv, out), power=4))
        st = loft(f"{name}_strap{sx}", rings, M["denim"], subsurf=1)
        link(st, col)
        skin(st, arm, ["spine1", "spine2", "chest", "shoulder.L" if sx > 0 else "shoulder.R"], power=4)
        bk = box(f"{name}_buckle{sx}", (0.028 * s, 0.008 * s, 0.032 * s),
                 (sx * 0.093 * s, (torso_front_y(c, 0.093, 1.375) - 0.016) * s, 1.375 * s), M["buckle"], bevel=0.003)
        link(bk, col)
        skin(bk, arm, ["chest"])
        btn = cyl(f"{name}_bibbtn{sx}", 0.007 * s, 0.004 * s, (sx * 0.16 * s, (torso_front_y(c, 0.155, 1.05) - 0.012) * s,
                                                              1.05 * s), M["zip_metal"], verts=14, rot=(math.pi / 2, 0, 0))
        link(btn, col)
        skin(btn, arm, ["pelvis", "spine1"])


# ============================================================== characters
CHARS = {
    "A": dict(name="A", scale=1.0, belly=1.12, hair="curly", beard="stubble", top="sweater", bottom_kind="trousers",
              shoes="oxford", iris=(0.22, 0.12, 0.05), head_w=1.04, cheeks=1.4, nose=1.15, mustache=1.1,
              brow_thick=1.2, limb=1.05),
    "B": dict(name="B", scale=1.0, belly=1.0, hair="shaggy", beard="long", top="shirt", bottom_kind="overalls",
              shoes="slippers", iris=(0.25, 0.33, 0.38), head_w=0.98, cheeks=0.9, nose=1.05, mustache=1.3,
              brow_thick=1.0, limb=1.0),
}


def char_materials(c):
    n = c["name"]
    M = {}
    M["skin"] = skin_mat(n + "_skin", (0.58, 0.36, 0.27) if n == "A" else (0.60, 0.39, 0.30),
                         stubble=0.45 if c["beard"] == "stubble" else 0.3)
    M["lips"] = mat(n + "_lips", (0.45, 0.17, 0.14), 0.35)
    M["mouth"] = mat(n + "_mouth", (0.08, 0.02, 0.02), 0.6)
    M["teeth"] = mat(n + "_teeth", (0.88, 0.85, 0.78), 0.25)
    M["tongue"] = mat(n + "_tongue", (0.5, 0.15, 0.15), 0.4)
    M["eye"] = eye_mat(n + "_eye", c["iris"])
    M["cornea"] = mat(n + "_cornea", (1, 1, 1), 0.0, transmission=1.0, ior=1.38)
    M["nail"] = mat(n + "_nail", (0.65, 0.42, 0.36), 0.3)
    if c["hair"] == "curly":
        M["hair"] = hair_mat(n + "_hair", 0.88, 0.35, 0.33)
        M["beard"] = hair_mat(n + "_beard", 0.9, 0.3, 0.38)
        M["brow"] = hair_mat(n + "_brow", 0.92, 0.3, 0.4)
        M["hair_cap"] = mat(n + "_hcap", (0.06, 0.035, 0.02), 0.8)
    else:
        M["hair"] = hair_mat(n + "_hair", 0.72, 0.55, 0.35)
        M["beard"] = hair_mat(n + "_beard", 0.75, 0.55, 0.38)
        M["brow"] = hair_mat(n + "_brow", 0.8, 0.5, 0.4)
        M["hair_cap"] = mat(n + "_hcap", (0.12, 0.06, 0.03), 0.8)
    if c["top"] == "sweater":
        M["top"] = knit_mat(n + "_sweater", (0.52, 0.38, 0.21), rib_scale=70, axis="X", bump=0.35)
        M["rib"] = knit_mat(n + "_rib", (0.47, 0.34, 0.18), rib_scale=140, axis="X", bump=0.6)
        M["shirt_dark"] = fabric_mat(n + "_shirtdark", (0.04, 0.05, 0.08), scale=300)
        M["bottom"] = fabric_mat(n + "_trousers", (0.025, 0.025, 0.03), scale=400, sheen=0.3)
        M["shoe"] = mat(n + "_shoe", (0.02, 0.018, 0.018), 0.25, coat=0.6)
        M["sole"] = mat(n + "_sole", (0.01, 0.01, 0.01), 0.7)
    else:
        M["top"] = stripe_mat(n + "_shirt", (0.74, 0.70, 0.63), (0.36, 0.26, 0.19), scale=150, axis="X", width=0.12)
        M["rib"] = M["top"]
        M["bottom"] = fabric_mat(n + "_denim_legs", (0.018, 0.032, 0.115), scale=350, sheen=0.2, bump=0.3)
        M["denim"] = fabric_mat(n + "_denim", (0.02, 0.035, 0.12), scale=350, sheen=0.2, bump=0.3)
        M["denim_dark"] = fabric_mat(n + "_denim_dark", (0.014, 0.025, 0.09), scale=350, sheen=0.2, bump=0.3)
        M["reflect"] = mat(n + "_reflect", (0.75, 0.75, 0.78), 0.25, metal=0.6)
        M["buckle"] = mat(n + "_buckle", (0.02, 0.02, 0.02), 0.4)
        M["dark_frame"] = mat(n + "_glassframe", (0.03, 0.02, 0.02), 0.3)
        M["shoe"] = plaid_mat(n + "_slipper", (0.12, 0.14, 0.2), (0.35, 0.36, 0.4), (0.6, 0.6, 0.62), scale=35)
        M["sole"] = mat(n + "_sole", (0.08, 0.08, 0.09), 0.8)
    M["zip_metal"] = mat(n + "_zip", (0.7, 0.68, 0.62), 0.3, metal=1.0)
    M["mic"] = mat(n + "_mic", (0.9, 0.9, 0.88), 0.35)
    return M


def build_character(key, col_parent=None):
    c = CHARS[key]
    col = coll("CHAR_" + key, col_parent)
    M = char_materials(c)
    arm = build_armature(c, col)
    build_head(c, arm, col, M)
    build_hair(c, arm, col, M)
    build_body(c, arm, col, M)
    return arm


def build():
    C = coll("CHARACTERS")
    a = build_character("A", C)
    b = build_character("B", C)
    return a, b


if __name__ == "__main__":
    build()
