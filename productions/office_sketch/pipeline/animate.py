"""Animation engine: blocking -> procedural locomotion (foot IK), mocap retarget (arms/head),
contacts (hand IK), face (lip-sync, blinks, brows, gaze), props, handheld camera.

All poses are computed in Python (armature space FK) and baked as dense keyframes.
"""
import bpy, math, os, random
import numpy as np
from mathutils import Vector, Matrix, Quaternion, Euler
from bpy_extras import anim_utils
import story as S

FPS = S.FPS
NF = S.N_FRAMES
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
HEAD_SCALE = 1.12


# ===================================================================== utils
def pchip(xk, yk, x):
    """Monotone cubic interpolation (Fritsch-Carlson)."""
    xk = np.asarray(xk, float)
    yk = np.asarray(yk, float)
    n = len(xk)
    if n == 1:
        return np.full_like(x, yk[0], dtype=float)
    h = np.diff(xk)
    d = np.diff(yk) / h
    m = np.zeros(n)
    for k in range(1, n - 1):
        if d[k - 1] * d[k] <= 0:
            m[k] = 0
        else:
            w1 = 2 * h[k] + h[k - 1]
            w2 = h[k] + 2 * h[k - 1]
            m[k] = (w1 + w2) / (w1 / d[k - 1] + w2 / d[k])
    m[0] = 0.0
    m[-1] = 0.0
    x = np.clip(x, xk[0], xk[-1])
    idx = np.clip(np.searchsorted(xk, x) - 1, 0, n - 2)
    t = (x - xk[idx]) / h[idx]
    h00 = 2 * t ** 3 - 3 * t ** 2 + 1
    h10 = t ** 3 - 2 * t ** 2 + t
    h01 = -2 * t ** 3 + 3 * t ** 2
    h11 = t ** 3 - t ** 2
    return h00 * yk[idx] + h10 * h[idx] * m[idx] + h01 * yk[idx + 1] + h11 * h[idx] * m[idx + 1]


def gsmooth(a, sigma, axis=0):
    if sigma <= 0:
        return a
    r = int(3 * sigma) + 1
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    a = np.moveaxis(np.asarray(a, float), axis, 0)
    pad = np.concatenate([np.repeat(a[:1], r, 0), a, np.repeat(a[-1:], r, 0)], 0)
    out = np.zeros_like(a)
    for i, w in enumerate(k):
        out += w * pad[i:i + len(a)]
    return np.moveaxis(out, 0, axis)


def wsmooth(a, w, sigma):
    """Weighted gaussian smoothing for gappy data (w = confidence)."""
    a = np.nan_to_num(a)
    num = gsmooth(a * w[:, None] if a.ndim > 1 else a * w, sigma)
    den = gsmooth(w, sigma)
    den = den[:, None] if a.ndim > 1 else den
    return num / np.maximum(den, 1e-6)


def smoothstep(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def ss(x):
    x = max(0.0, min(1.0, x))
    return x * x * (3 - 2 * x)


def window(t, t0, t1, blend):
    """1 inside [t0,t1] with smooth ramps of length blend."""
    return ss((t - t0 + blend) / blend) * ss((t1 + blend - t) / blend) if blend > 0 else float(t0 <= t <= t1)


def look_quat(direction, up=Vector((0, 0, 1))):
    return direction.to_track_quat("-Z", "Y")


def basis_from(x=None, y=None, z=None):
    """Orthonormal 3x3 matrix (columns) from two given axes (priority y, then z, then x)."""
    if y is not None and z is not None:
        y = y.normalized()
        x = y.cross(z).normalized()
        z = x.cross(y).normalized()
    elif y is not None and x is not None:
        y = y.normalized()
        z = x.cross(y).normalized()
        x = y.cross(z).normalized()
    m = Matrix((x, y, z)).transposed()
    return m


def rot_between(a, b):
    return a.rotation_difference(b).to_matrix()


TIMES = np.arange(NF) / FPS


# ===================================================================== keyframe writer
class Baker:
    def __init__(self):
        self.curves = {}

    def channel(self, idb, path, index, values):
        key = (idb.name, path, index)
        self.curves[key] = (idb, path, index, np.asarray(values, np.float32))

    def bake(self):
        by_id = {}
        for (n, p, i), (idb, path, index, vals) in self.curves.items():
            by_id.setdefault(idb, []).append((path, index, vals))
        for idb, chans in by_id.items():
            ad = idb.animation_data_create()
            act = bpy.data.actions.new(idb.name + "_act")
            ad.action = act
            slot = act.slots.new(id_type=idb.id_type, name=idb.name)
            ad.action_slot = slot
            layer = act.layers.new("L")
            strip = layer.strips.new(type="KEYFRAME")
            cb = strip.channelbag(slot, ensure=True)
            for path, index, vals in chans:
                fc = cb.fcurves.new(path, index=index)
                n = len(vals)
                fc.keyframe_points.add(n)
                co = np.empty(2 * n, np.float32)
                co[0::2] = np.arange(1, n + 1)
                co[1::2] = vals
                fc.keyframe_points.foreach_set("co", co)
                fc.keyframe_points.foreach_set("interpolation", np.full(n, 1, np.int32))  # LINEAR
                fc.update()


# ===================================================================== data
class Mocap:
    def __init__(self):
        d = np.load(os.path.join(DATA, "mocap.npz"))
        self.PW = d["PW"]
        self.P2 = d["P2"]
        self.BS = d["BS"]
        self.names = list(d["names"])
        n = len(self.PW)
        if n < NF:
            pad = NF - n
            self.PW = np.concatenate([self.PW, np.full((pad, 33, 4), np.nan, np.float32)])
            self.P2 = np.concatenate([self.P2, np.full((pad, 33, 4), np.nan, np.float32)])
            self.BS = np.concatenate([self.BS, np.full((pad, 52), np.nan, np.float32)])
        self.label = self._labels()
        self._retarget()

    def _labels(self):
        lab = np.array([None] * NF, dtype=object)
        for (t0, t1, c) in S.SEGMENTS:
            lab[int(t0 * FPS):int(t1 * FPS) + 1] = c
        return lab

    def bs(self, name):
        return self.BS[:, self.names.index(name)]

    def _retarget(self):
        P = self.PW[:, :, :3].copy()
        P[:, :, 1] *= -1
        P[:, :, 2] *= -1
        V = self.PW[:, :, 3]
        inimg = ((self.P2[:, :, 0] > -0.02) & (self.P2[:, :, 0] < 1.02) & (self.P2[:, :, 1] > -0.02) &
                 (self.P2[:, :, 1] < 1.02))
        V = np.where(inimg, V, 0.0)
        V = np.nan_to_num(V)
        P = np.nan_to_num(P)
        n = NF
        shL, shR, hpL, hpR = P[:, 11], P[:, 12], P[:, 23], P[:, 24]
        lx = shL - shR
        lx /= np.linalg.norm(lx, axis=1, keepdims=True) + 1e-9
        up_h = (shL + shR) / 2 - (hpL + hpR) / 2
        hv = np.minimum(V[:, 23], V[:, 24])
        up_cam = np.tile([0, 1, 0], (n, 1)).astype(float)
        w = smoothstep((hv - 0.5) / 0.3)[:, None]
        up_h /= np.linalg.norm(up_h, axis=1, keepdims=True) + 1e-9
        up = up_h * w + up_cam * (1 - w)
        up -= lx * np.sum(up * lx, 1, keepdims=True)
        up /= np.linalg.norm(up, axis=1, keepdims=True) + 1e-9
        by = np.cross(up, lx)
        self.basis = np.stack([lx, by, up], 2)  # columns X(left), Y(back), Z(up)

        def body(v):
            return np.einsum("nij,ni->nj", self.basis, v)

        self.arm = {}
        for side, (s, e, wr, ix, pk) in {"L": (11, 13, 15, 19, 17), "R": (12, 14, 16, 20, 18)}.items():
            du = body(P[:, e] - P[:, s])
            df = body(P[:, wr] - P[:, e])
            dh = body((P[:, ix] + P[:, pk]) / 2 - P[:, wr])
            bk = np.cross(P[:, ix] - P[:, wr], P[:, pk] - P[:, wr]) if side == "L" else \
                np.cross(P[:, pk] - P[:, wr], P[:, ix] - P[:, wr])
            bk = body(bk)
            vis = np.minimum(np.minimum(V[:, s], V[:, e]), V[:, wr])
            conf = smoothstep((vis - 0.45) / 0.35)
            conf *= smoothstep((np.minimum(V[:, 11], V[:, 12]) - 0.5) / 0.3)
            for arr in (du, df, dh, bk):
                arr /= np.linalg.norm(arr, axis=1, keepdims=True) + 1e-9
            sm = lambda a: wsmooth(a, conf + 1e-3, 1.6)
            du, df, dh, bk = sm(du), sm(df), sm(dh), sm(bk)
            for arr in (du, df, dh, bk):
                arr /= np.linalg.norm(arr, axis=1, keepdims=True) + 1e-9
            self.arm[side] = dict(du=du, df=df, dh=dh, bk=bk, conf=gsmooth(conf, 3.0))
        # head relative to body
        eL, eR, nose = P[:, 7], P[:, 8], P[:, 0]
        hx = body(eL - eR)
        fwd = body(nose - (eL + eR) / 2)
        hx /= np.linalg.norm(hx, axis=1, keepdims=True) + 1e-9
        fwd -= hx * np.sum(fwd * hx, 1, keepdims=True)
        fwd /= np.linalg.norm(fwd, axis=1, keepdims=True) + 1e-9
        yaw = np.degrees(np.arctan2(fwd[:, 0], -fwd[:, 1]))  # + = turn to char's left
        pitch = np.degrees(np.arcsin(np.clip(fwd[:, 2], -1, 1)))
        roll = np.degrees(np.arcsin(np.clip(hx[:, 2], -1, 1)))
        hvis = np.minimum(np.minimum(V[:, 7], V[:, 8]), V[:, 0]) * smoothstep((np.minimum(V[:, 11], V[:, 12]) - 0.5) / 0.3)
        hconf = smoothstep((hvis - 0.5) / 0.3)
        ok = hconf > 0.5
        pitch -= np.median(pitch[ok]) if ok.any() else 0
        self.head = dict(yaw=wsmooth(yaw, hconf + 1e-3, 2.0), pitch=wsmooth(pitch, hconf + 1e-3, 2.0),
                         roll=wsmooth(roll, hconf + 1e-3, 2.0), conf=gsmooth(hconf, 3.0))
        # shrug: ear-shoulder vertical distance in body frame relative to shoulder width
        sw = np.linalg.norm(shL - shR, axis=1) + 1e-6
        es = body((eL + eR) / 2 - (shL + shR) / 2)[:, 2] / sw
        base = np.median(es[ok]) if ok.any() else 0.5
        self.shrug = np.clip(gsmooth(np.nan_to_num((base - es) / 0.12), 2.0), -0.3, 1.0) * self.head["conf"]
        # face blendshapes valid
        self.face_ok = ~np.isnan(self.BS[:, 0])


class Audio:
    def __init__(self):
        d = np.load(os.path.join(DATA, "audiofeat.npz"))
        db = d["db"]
        cen = d["cen"]
        hi = d["high"]
        lo = d["low"]
        mid = d["mid"]
        n = len(db)
        pad = lambda a, v: np.concatenate([a, np.full(max(0, NF - len(a)), v)])[:NF]
        db, cen, hi, lo, mid = pad(db, -80), pad(cen, 0), pad(hi, 0), pad(lo, 0), pad(mid, 0)
        speechy = TIMES < 81.2
        p20, p97 = np.percentile(db[:2400], 15), np.percentile(db[:2400], 97)
        env = np.clip((db - p20) / (p97 - p20), 0, 1) * speechy
        # attack/release follower
        out = np.zeros(NF)
        a = 0.0
        for i in range(NF):
            tgt = env[i]
            a += (tgt - a) * (0.85 if tgt > a else 0.45)
            out[i] = a
        self.open = out ** 0.85
        c = np.clip((cen - 500) / 1500, 0, 1)
        self.wide = gsmooth(c, 1.0) * self.open
        self.round = gsmooth((1 - c) * np.clip(lo / (mid + hi + 1e-9) / 3, 0, 1), 1.0) * self.open
        # closures: local minima in envelope -> press lips
        self.close = np.clip(1 - out / 0.18, 0, 1) * speechy
        self.emph = np.clip(gsmooth(np.maximum(0, env - gsmooth(env, 12)), 2) * 4, 0, 1)


# ===================================================================== rig helpers
class RigInfo:
    def __init__(self, arm):
        self.arm = arm
        self.rest = {b.name: b.matrix_local.copy() for b in arm.data.bones}
        self.rest3 = {k: v.to_3x3() for k, v in self.rest.items()}
        self.parent = {b.name: (b.parent.name if b.parent else None) for b in arm.data.bones}
        self.order = [b.name for b in arm.data.bones]  # parents before children
        self.head_pos = {b.name: b.head_local.copy() for b in arm.data.bones}
        self.tail_pos = {b.name: b.tail_local.copy() for b in arm.data.bones}


def fk_basis(rig, desired, local_rot=None):
    """desired: bone -> armature-space 3x3 rotation; local_rot: bone -> local basis Quaternion.
    returns bone -> local basis quaternion and armature-space pose rotation."""
    pose = {}
    out = {}
    for b in rig.order:
        p = rig.parent[b]
        Rp = pose[p] if p else Matrix.Identity(3)
        Rrp = rig.rest3[p] if p else Matrix.Identity(3)
        chain = Rp @ Rrp.transposed() @ rig.rest3[b]
        if b in desired:
            R = desired[b]
            q = (chain.transposed() @ R).to_quaternion()
        else:
            q = local_rot.get(b, Quaternion()) if local_rot else Quaternion()
            R = chain @ q.to_matrix()
        pose[b] = R
        out[b] = q
    return out, pose


def aim_bone(rig, b, R_parent_pose, d, hinge_x=None):
    """Armature-space rotation for bone b so its Y axis points along d (twist from hinge_x or minimal)."""
    p = rig.parent[b]
    chain = R_parent_pose @ rig.rest3[p].transposed() @ rig.rest3[b]
    y0 = chain.col[1].copy()
    if hinge_x is not None:
        x = hinge_x - d * hinge_x.dot(d)
        if x.length > 1e-4:
            return basis_from(x=x.normalized(), y=d)
    return rot_between(y0, d) @ chain


# ===================================================================== character animation
class CharAnim:
    def __init__(self, key, arm, keys, mocap, audio, other=None):
        self.key = key
        self.arm = arm
        self.rig = RigInfo(arm)
        self.mocap = mocap
        self.audio = audio
        self.rng = random.Random(1 if key == "A" else 2)
        self._trajectory(keys)

    # ---------------------------------------------------------------- blocking
    def _trajectory(self, keys):
        t = np.array([k[0] for k in keys])
        x = np.array([k[1] for k in keys])
        y = np.array([k[2] for k in keys])
        h = np.unwrap(np.radians([k[3] for k in keys]))
        sit = np.array([1.0 if k[4] == "sit" else 0.0 for k in keys])
        lean = np.array([float(k[4].split(":")[1]) if k[4].startswith("lean") else 0.0 for k in keys])
        hid = np.array([1.0 if k[4] == "hidden" else 0.0 for k in keys])
        T = TIMES
        self.x = pchip(t, x, T)
        self.y = pchip(t, y, T)
        self.h = pchip(t, h, T)
        self.sit = np.clip(pchip(t, sit, T), 0, 1)
        self.lean = np.clip(pchip(t, lean, T), 0, 1)
        self.hidden = np.clip(pchip(t, hid, T), 0, 1)
        vx = np.gradient(self.x) * FPS
        vy = np.gradient(self.y) * FPS
        self.v = gsmooth(np.hypot(vx, vy), 2)
        self.dh = np.gradient(self.h) * FPS

    def root_pos(self, i):
        return Vector((self.x[i], self.y[i], 0.0))

    def facing(self, i):
        return Vector((math.cos(self.h[i]), math.sin(self.h[i]), 0))

    def root_rot(self, i):
        return self.h[i] + math.pi / 2

    def to_local(self, i, p):
        r = self.root_rot(i)
        d = Vector(p) - self.root_pos(i)
        c, s = math.cos(-r), math.sin(-r)
        return Vector((c * d.x - s * d.y, s * d.x + c * d.y, d.z))

    def to_world(self, i, p):
        r = self.root_rot(i)
        c, s = math.cos(r), math.sin(r)
        return Vector((c * p.x - s * p.y, s * p.x + c * p.y, p.z)) + self.root_pos(i)

    # ---------------------------------------------------------------- feet
    def solve_feet(self):
        n = NF
        step_len = np.clip(0.30 + 0.22 * self.v, 0.30, 0.72)
        dd = (self.v + 0.22 * np.abs(self.dh)) / FPS
        dd = np.where(self.sit > 0.3, 0, dd)
        dd = np.where(self.v + 0.22 * np.abs(self.dh) < 0.12, 0, dd)
        phase = np.cumsum(dd / (2 * step_len))
        self.phase = phase
        self.walk_w = smoothstep((gsmooth(self.v, 3) - 0.12) / 0.35)
        feet = {}
        for side, off, lat in (("L", 0.0, 0.105), ("R", 0.5, -0.105)):
            ph = phase + off
            swing = (ph % 1.0) < 0.42
            # find swing intervals
            pos = [None] * n
            rotz = np.zeros(n)
            lift = np.zeros(n)
            i = 0
            # initial plant
            def plant_at(k):
                f = self.facing(k)
                lv = Vector((-f.y, f.x, 0)) * lat
                return self.root_pos(k) + lv + f * (0.5 * step_len[k] * self.walk_w[k]) + f * 0.01

            cur = plant_at(0)
            cur_rot = self.h[0]
            while i < n:
                if swing[i] and dd[i] > 0:
                    j = i
                    while j < n and swing[j] and (dd[j] > 0 or j == i):
                        j += 1
                    j = min(j, n - 1)
                    nxt = plant_at(j)
                    nrot = self.h[j]
                    L = max(1, j - i)
                    for k in range(i, j):
                        u = (k - i) / L
                        e = ss(u)
                        pos[k] = cur.lerp(nxt, e)
                        lift[k] = math.sin(math.pi * u) * (0.05 + 0.04 * min(1, self.v[k]))
                        rotz[k] = cur_rot + (nrot - cur_rot) * e
                    cur, cur_rot = nxt, nrot
                    i = j
                else:
                    pos[i] = cur
                    rotz[i] = cur_rot
                    i += 1
            # settle: when standing still for a while blend toward ideal stance
            ideal = [self.to_world(k, Vector((lat * 0.95, -0.01, 0))) for k in range(n)]
            still = smoothstep((gsmooth((self.v < 0.08).astype(float), 6) - 0.6) / 0.4)
            P = np.array([[p.x, p.y, 0] for p in pos])
            I = np.array([[p.x, p.y, 0] for p in ideal])
            P = P * (1 - still[:, None] * 0.6) + I * (still[:, None] * 0.6)
            rotz = rotz * (1 - still * 0.7) + self.h * still * 0.7
            feet[side] = (P, rotz, lift)
        self.feet = feet

    # ---------------------------------------------------------------- per-frame pose
    def speaking(self, i):
        t = TIMES[i]
        for (t0, t1, c) in S.SPEECH:
            if t0 <= t < t1:
                return c == self.key
        return False

    def gaze_target(self, i, others, cam_pos):
        t = TIMES[i]
        for (c, t0, t1, tg) in S.GAZE:
            if c == self.key and t0 <= t < t1:
                if tg == "cam":
                    return cam_pos[i]
                if tg in ("A", "B"):
                    o = others[tg]
                    return o.head_world[i] if hasattr(o, "head_world") else o.to_world(i, Vector((0, 0, 1.65)))
                return Vector(tg)
        return self.to_world(i, Vector((0, -2, 1.6)))

    def contacts(self):
        out = {"L": [], "R": []}
        for (c, side, t0, t1, tgt, bl) in S.CONTACTS:
            if c == self.key:
                out[side].append((t0, t1, tgt, bl))
        return out

    def idle_pose(self, t):
        for (c, t0, t1, p) in S.IDLE_POSES:
            if c == self.key and t0 - 0.4 <= t <= t1 + 0.4:
                return p, window(t, t0, t1, 0.4)
        return None, 0.0

    def compute(self, cam_pos, others, baker):
        rig = self.rig
        arm = self.arm
        mc = self.mocap
        au = self.audio
        n = NF
        self.solve_feet()
        CH = {}  # channel arrays: (bone, 'q'|'loc'|'scale') -> list

        def put(bone, kind, val):
            CH.setdefault((bone, kind), []).append(val)

        cont = self.contacts()
        ikw = {"L": np.zeros(n), "R": np.zeros(n)}
        head_world = []
        obj_loc, obj_rot = [], []
        blink_next = self.rng.uniform(1.0, 3.0)
        blink_t = -1
        # character traits
        A = self.key == "A"
        hunch = 6.0 if A else 2.0
        mc_label = np.array([l == self.key for l in mc.label])
        self.mc_on = gsmooth(mc_label.astype(float), 2.0)
        # procedural gesture noise
        nz = [self.rng.uniform(0, 100) for _ in range(12)]

        def noise(t, k, f=0.6):
            return (math.sin(t * f * 2.1 + nz[k]) * 0.6 + math.sin(t * f * 3.7 + nz[k + 1]) * 0.4)

        for i in range(n):
            t = TIMES[i]
            hidden = self.hidden[i] > 0.5
            rp = self.root_pos(i)
            if hidden:
                rp = Vector((30.0, 30.0, 0))
            obj_loc.append(rp)
            obj_rot.append(self.root_rot(i))
            walk = self.walk_w[i]
            ph = self.phase[i] * 2 * math.pi
            sit = ss(self.sit[i])
            lean = self.lean[i]
            # ---------------- pelvis (local)
            bob = -0.022 * (0.5 - 0.5 * math.cos(2 * ph)) * walk
            sway = 0.012 * math.sin(ph) * walk
            pel_stand = Vector((sway, 0.0 + 0.20 * lean, 0.945 + bob - 0.09 * lean))
            pel_sit = Vector((0.0, 0.06, 0.60))
            pel = pel_stand.lerp(pel_sit, sit)
            pel_yaw = math.radians(7) * math.sin(ph) * walk
            pel_pitch = math.radians(28) * lean * (1 - sit) + math.radians(-6) * sit
            R_pel = (Matrix.Rotation(pel_yaw, 3, "Z") @ Matrix.Rotation(pel_pitch, 3, "X"))
            desired = {}
            desired["pelvis"] = R_pel @ rig.rest3["pelvis"]
            # ---------------- spine
            lean_tot = math.radians(44) * lean + math.radians(hunch) + math.radians(10) * sit
            twist = -pel_yaw * 1.6
            tA = noise(t, 0, 0.35) * math.radians(2)
            Rs = R_pel
            for b, frac in (("spine1", 0.25), ("spine2", 0.35), ("chest", 0.40)):
                Rs = Rs @ Matrix.Rotation(lean_tot * frac, 3, "X") @ Matrix.Rotation(twist * frac + tA * frac, 3, "Z")
                desired[b] = Rs @ rig.rest3[b]
            R_chest = Rs
            # ---------------- head / neck: gaze + mocap
            gz = self.gaze_target(i, others, cam_pos)
            neck_world = self.to_world(i, Vector((0, 0, 1.55)) if sit < 0.5 else Vector((0, 0.05, 1.2)))
            d_local = self.to_local(i, gz) - self.to_local(i, neck_world)
            # express gaze direction relative to chest frame
            dl = R_chest.transposed() @ d_local
            g_yaw = math.degrees(math.atan2(dl.x, -dl.y))
            g_pitch = math.degrees(math.atan2(dl.z, math.hypot(dl.x, dl.y)))
            g_yaw = max(-75, min(75, g_yaw))
            g_pitch = max(-40, min(30, g_pitch))
            w_mc_head = mc.head["conf"][i] * self.mc_on[i]
            w_mc_head *= (1 - lean)
            mp_pitch = max(-18.0, min(15.0, mc.head["pitch"][i]))
            yaw = g_yaw * 0.75 * (1 - w_mc_head) + mc.head["yaw"][i] * w_mc_head
            pitch = g_pitch * 0.7 * (1 - w_mc_head * 0.6) + mp_pitch * w_mc_head * 0.6
            roll = max(-10.0, min(10.0, mc.head["roll"][i] * 0.5)) * w_mc_head + noise(t, 2, 0.5) * 2.0
            # when bending over, keep the face towards the work, not the ceiling
            pitch = pitch - 25.0 * lean
            # talk bob
            if self.speaking(i):
                pitch += 3.0 * au.emph[i] - 1.0
                yaw += noise(t, 3, 0.9) * 4.0
            Rh = R_chest
            for b, frac in (("neck", 0.4), ("head", 0.6)):
                Rh = Rh @ Matrix.Rotation(math.radians(yaw * frac), 3, "Z") @ \
                    Matrix.Rotation(math.radians(-pitch * frac), 3, "X") @ Matrix.Rotation(math.radians(-roll * frac), 3, "Y")
                desired[b] = Rh @ rig.rest3[b]
            R_head = Rh
            # ---------------- shoulders (shrug) and arms
            shrug = mc.shrug[i] * self.mc_on[i]
            if A and self.speaking(i):
                shrug = max(shrug, 0.25 * au.emph[i])
            for side, sx in (("L", 1), ("R", -1)):
                sh_up = math.radians(10) * shrug
                desired[f"shoulder.{side}"] = R_chest @ Matrix.Rotation(sx * sh_up, 3, "Y") @ rig.rest3[f"shoulder.{side}"]
                # procedural arm (chest frame dirs)
                sw = math.sin(ph + (0 if side == "R" else math.pi))
                du = Vector((sx * 0.22, -0.06 + 0.35 * sw * walk, -1.0)).normalized()
                bend = 0.25 + 0.25 * walk + 0.2 * max(0, -sw) * walk
                df = Vector((sx * 0.12, -math.sin(bend), -math.cos(bend))).normalized()
                # talking gestures when no mocap
                if self.speaking(i) and walk < 0.5:
                    g = 0.5 + 0.5 * noise(t, 4 + (0 if side == "L" else 1), 0.45)
                    g *= (0.7 if A else 0.35)
                    lift = g * (0.6 + 0.6 * au.emph[i])
                    du = (du + Vector((sx * 0.25 * lift, -0.35 * lift, 0.1 * lift))).normalized()
                    df = Vector((sx * (0.15 + 0.5 * lift), -math.sin(0.4 + 1.1 * lift), -math.cos(0.4 + 1.1 * lift))).normalized()
                pose_name, pw = self.idle_pose(t)
                if pose_name == "pocket_R" and side == "R":
                    du = du.lerp(Vector((-0.25, 0.12, -1)).normalized(), pw).normalized()
                    df = df.lerp(Vector((0.35, -0.55, -0.75)).normalized(), pw).normalized()
                # mocap
                ma = mc.arm[side]
                wm = ma["conf"][i] * self.mc_on[i]
                if wm > 0.01:
                    mu = Vector(ma["du"][i])
                    mf = Vector(ma["df"][i])
                    # MediaPipe overestimates abduction; keep clear of the (bulkier) stylised torso
                    mu.x = sx * max(0.2, sx * mu.x * 0.68)
                    mu.normalize()
                    mf.x *= 0.85
                    mf.normalize()
                    du = du.lerp(mu, wm).normalized()
                    df = df.lerp(mf, wm).normalized()
                # sitting: forearms forward onto table handled by IK contacts
                ua = R_chest @ du
                fa = R_chest @ df
                hinge = ua.cross(fa)
                if hinge.length < 0.05:
                    hinge = R_chest @ Vector((sx * 0.0, 0, 0)) + R_chest @ Vector((1, 0, 0)) * 1.0
                hinge.normalize()
                # hinge axis must be the bone X axis; keep orientation consistent with rest
                rest_hx = rig.rest3[f"upper_arm.{side}"].col[0]
                if hinge.dot(R_chest @ rest_hx) < 0:
                    hinge = -hinge
                Rua = basis_from(x=hinge, y=ua)
                Rfa = basis_from(x=hinge, y=fa)
                desired[f"upper_arm.{side}"] = Rua
                desired[f"forearm.{side}"] = Rfa
                # hand: continue forearm with slight wrist flex; mocap hand if available
                rest_hz = rig.rest3[f"hand.{side}"].col[2]
                hz = Rfa @ (rig.rest3[f"forearm.{side}"].transposed() @ rest_hz)
                hy = (fa + R_chest @ Vector((0, -0.1, 0)) * 0.0).normalized()
                if wm > 0.2:
                    mh = R_chest @ Vector(ma["dh"][i])
                    hy = hy.lerp(mh, 0.6 * wm).normalized()
                desired[f"hand.{side}"] = basis_from(y=hy, z=hz)
            # ---------------- contacts (hand IK targets)
            for side, sx in (("L", 1), ("R", -1)):
                w = 0.0
                tgt_local = None
                for (t0, t1, tgt, bl) in cont[side]:
                    ww = window(t, t0, t1, bl)
                    if ww > w:
                        w = ww
                        if isinstance(tgt, tuple) and tgt[0] == "hip":
                            tgt_local = Vector((sx * 0.19, 0.0, 1.0))
                        else:
                            tgt_local = self.to_local(i, Vector(tgt))
                ikw[side][i] = w
                if tgt_local is None:
                    tgt_local = rig.head_pos[f"hand.{side}"].copy()
                # hand target matrix (palm down, fingers forward)
                hy = Vector((-sx * 0.25, -1, -0.15)).normalized()
                hz = Vector((0, 0, -1))
                if tgt_local.z > 0.95 and tgt_local.y > -0.05:  # hip pose
                    hy = Vector((0, -0.2, -1)).normalized()
                    hz = Vector((sx * 1, 0, 0))
                Rt = basis_from(y=hy, z=hz)
                q = (rig.rest3[f"hand_ik.{side}"].transposed() @ Rt).to_quaternion()
                put(f"hand_ik.{side}", "q", q)
                put(f"hand_ik.{side}", "loc", rig.rest3[f"hand_ik.{side}"].transposed() @
                    (tgt_local - rig.head_pos[f"hand_ik.{side}"]))
                pole = Vector((sx * 0.6, 0.5, 1.0)) if tgt_local.z < 0.95 else Vector((sx * 0.8, 0.3, 1.1))
                put(f"elbow_pole.{side}", "loc", rig.rest3[f"elbow_pole.{side}"].transposed() @
                    (pole - rig.head_pos[f"elbow_pole.{side}"]))
            # ---------------- legs (foot IK targets in local)
            for side, sx in (("L", 1), ("R", -1)):
                P, rz, lift = self.feet[side]
                fw = Vector((P[i][0], P[i][1], 0.0))
                fl = self.to_local(i, fw)
                ankle = Vector((fl.x, fl.y + 0.02, 0.085 + lift[i]))
                # sitting feet
                sit_ankle = Vector((sx * 0.13, -0.40, 0.085))
                ankle = ankle.lerp(sit_ankle, sit)
                frot = rz[i] - self.h[i]
                frot = (frot + math.pi) % (2 * math.pi) - math.pi
                frot = frot * (1 - sit)
                pitch_f = -math.radians(18) * math.sin(math.pi * min(1, lift[i] / 0.09)) * 0.6
                Rf = Matrix.Rotation(frot, 3, "Z") @ Matrix.Rotation(pitch_f, 3, "X")
                put(f"foot_ik.{side}", "q", (rig.rest3[f"foot_ik.{side}"].transposed() @ Rf @
                                             rig.rest3[f"foot.{side}"]).to_quaternion())
                put(f"foot_ik.{side}", "loc", rig.rest3[f"foot_ik.{side}"].transposed() @
                    (ankle - rig.head_pos[f"foot_ik.{side}"]))
                knee = Vector((sx * 0.12, -0.8, 0.55)).lerp(Vector((sx * 0.15, -0.9, 0.6)), sit)
                put(f"knee_pole.{side}", "loc", rig.rest3[f"knee_pole.{side}"].transposed() @
                    (knee - rig.head_pos[f"knee_pole.{side}"]))
            # ---------------- FK solve for body
            local = {}
            # fingers: relaxed curl / grip
            hold_R = (self.key == "B" and self._phone_on(t)) or (self.key == "A" and t > S.PROPS["highlighter_A"])
            for side in ("L", "R"):
                grip = 0.0
                if side == "R" and hold_R:
                    grip = 1.0
                if ikw[side][i] > 0.5:
                    grip = 0.1
                if self.key == "A" and t > 71.5:
                    grip = 0.85
                base = 0.32 + 0.1 * noise(t, 6, 0.3)
                for f, fac in (("index", 0.8), ("middle", 1.0), ("ring", 1.1), ("pinky", 1.2)):
                    c = (base * fac) * (1 - grip) + 1.35 * grip
                    for k in (1, 2, 3):
                        local[f"{f}{k}.{side}"] = Quaternion(Vector((1, 0, 0)), -c * (0.8 if k == 1 else 1.0))
                for k in (1, 2, 3):
                    local[f"thumb{k}.{side}"] = Quaternion(Vector((1, 0, 0)), -(0.15 + 0.5 * grip))
            # ---------------- face
            self._face(i, t, local, R_head, cam_pos, others, gz)
            q, pose = fk_basis(rig, desired, local)
            for b in ("pelvis", "spine1", "spine2", "chest", "neck", "head", "shoulder.L", "shoulder.R", "upper_arm.L",
                      "upper_arm.R", "forearm.L", "forearm.R", "hand.L", "hand.R"):
                put(b, "q", q[b])
            for b, qq in local.items():
                put(b, "q", qq)
            # pelvis translation (local to bone rest)
            put("pelvis", "loc", rig.rest3["pelvis"].transposed() @ (pel - rig.head_pos["pelvis"]))
            # head world position (for others' gaze)
            hw = self.to_world(i, pel + R_pel @ Vector((0, 0, 0.0)) + R_chest @ Vector((0, 0.0, 0.7)) * 1.0)
            head_world.append(self.to_world(i, Vector((pel.x, pel.y - 0.03, pel.z + 0.72 - 0.25 * lean))))
        self.head_world = head_world
        # ---------------- bake channels
        ob = arm
        locs = np.array([[p.x, p.y, p.z] for p in obj_loc])
        for k in range(3):
            baker.channel(ob, "location", k, locs[:, k])
        baker.channel(ob, "rotation_euler", 2, np.unwrap(np.array(obj_rot)))
        for (b, kind), vals in CH.items():
            path = f'pose.bones["{b}"].' + {"q": "rotation_quaternion", "loc": "location", "scale": "scale"}[kind]
            if kind == "q":
                arr = np.array([[v.w, v.x, v.y, v.z] for v in vals])
                # keep quaternion continuity
                for j in range(1, len(arr)):
                    if np.dot(arr[j], arr[j - 1]) < 0:
                        arr[j] = -arr[j]
                for k in range(4):
                    baker.channel(ob, path, k, arr[:, k])
            else:
                arr = np.array([[v.x, v.y, v.z] for v in vals])
                for k in range(3):
                    baker.channel(ob, path, k, arr[:, k])
        # head scale (stylised proportions)
        pb = arm.pose.bones["head"]
        pb.scale = (HEAD_SCALE, HEAD_SCALE, HEAD_SCALE)
        # IK influences
        for side in ("L", "R"):
            baker.channel(ob, f'pose.bones["forearm.{side}"].constraints["arm_ik"].influence', 0, ikw[side])
            baker.channel(ob, f'pose.bones["hand.{side}"].constraints["hand_rot"].influence', 0, ikw[side] * 0.9)

    def _phone_on(self, t):
        for (t0, t1, on) in S.PROPS["phone_B"]:
            if t0 <= t < t1:
                return on
        return False

    # ---------------------------------------------------------------- face
    def _face(self, i, t, local, R_head, cam_pos, others, gz):
        rig = self.rig
        mc = self.mocap
        au = self.audio
        A = self.key == "A"
        speak = self.speaking(i)
        face_vis = mc.face_ok[i] and mc.label[i] == self.key
        o = au.open[i] if speak else 0.0
        wide = au.wide[i] if speak else 0.0
        rnd = au.round[i] if speak else 0.0
        cls = au.close[i] if speak else 1.0
        smile = 0.0
        frown = 0.25 if A else 0.0
        brow_up = 0.0
        brow_dn = 0.35 if A else 0.0
        blink = 0.0
        if face_vis:
            jo = mc.bs("jawOpen")[i]
            o = 0.55 * min(1.0, jo / 0.45) + 0.45 * o
            rnd = max(rnd, 0.8 * (mc.bs("mouthFunnel")[i] + mc.bs("mouthPucker")[i]))
            smile = 0.5 * (mc.bs("mouthSmileLeft")[i] + mc.bs("mouthSmileRight")[i])
            wide = max(wide, 0.6 * (mc.bs("mouthStretchLeft")[i] + mc.bs("mouthStretchRight")[i]))
            brow_up = mc.bs("browInnerUp")[i] * 1.2 + 0.5 * (mc.bs("browOuterUpLeft")[i] + mc.bs("browOuterUpRight")[i])
            brow_dn = 0.5 * (mc.bs("browDownLeft")[i] + mc.bs("browDownRight")[i]) * 1.5
            bl = 0.5 * (mc.bs("eyeBlinkLeft")[i] + mc.bs("eyeBlinkRight")[i])
            blink = max(0.0, (bl - 0.35) / 0.4)
        else:
            if speak:
                brow_up += 0.6 * au.emph[i]
        # procedural blinks
        if not face_vis or blink < 0.1:
            if not hasattr(self, "_blinks"):
                rng = random.Random(7 if A else 9)
                bt, self._blinks = 0.5, []
                while bt < 90:
                    bt += rng.uniform(2.0, 4.8)
                    self._blinks.append(bt)
            for bt in self._blinks:
                if bt <= t < bt + 0.2:
                    u = (t - bt) / 0.2
                    blink = max(blink, math.sin(math.pi * u) ** 0.6)
        o = max(0.0, min(1.0, o))
        jaw = math.radians(1.5 + 19 * o)
        X = Vector((1, 0, 0))

        def lq(b, axis_arm, ang):
            return Quaternion(rig.rest3[b].transposed() @ axis_arm, ang)

        def ll(b, d_arm):
            return rig.rest3[b].transposed() @ d_arm

        local["jaw"] = lq("jaw", X, jaw)
        self._loc = getattr(self, "_loc", {})
        LOC = {}
        LOC["lip_lo"] = ll("lip_lo", Vector((0, -0.0015 * rnd, -0.0012 * o + 0.0008 * cls)))
        LOC["lip_up"] = ll("lip_up", Vector((0, -0.002 * rnd, 0.0012 * o - 0.0006 * cls)))
        for side, sx in (("L", 1), ("R", -1)):
            cx = sx * (0.0028 * wide - 0.0045 * rnd + 0.0015 * smile)
            cz = 0.0022 * smile - 0.0016 * frown - 0.001 * o
            LOC[f"mouth_corner.{side}"] = ll(f"mouth_corner.{side}", Vector((cx, -0.002 * rnd, cz)))
            LOC[f"cheek.{side}"] = ll(f"cheek.{side}", Vector((0, -0.001 * smile, 0.0025 * smile)))
            # brows: raise / furrow (inner end down via rotation)
            LOC[f"brow.{side}"] = ll(f"brow.{side}", Vector((-sx * 0.0015 * brow_dn, -0.001 * brow_up,
                                                             0.0045 * brow_up - 0.003 * brow_dn)))
            local[f"brow.{side}"] = lq(f"brow.{side}", Vector((0, 1, 0)), -sx * math.radians(14) * (brow_dn - 0.4 * brow_up))
            # eyes aim at gaze target
            eye_rest = rig.head_pos[f"eye.{side}"]
            # approx eye world position from head transform
            d = (gz - self.head_world_est(i, eye_rest))
            dl = R_head.transposed() @ (Matrix.Rotation(-self.root_rot(i), 3, "Z") @ d)
            yaw = math.atan2(dl.x, -dl.y)
            pit = math.atan2(dl.z, math.hypot(dl.x, dl.y))
            yaw = max(-0.6, min(0.6, yaw))
            pit = max(-0.45, min(0.35, pit))
            Re = Matrix.Rotation(yaw, 3, "Z") @ Matrix.Rotation(-pit, 3, "X")
            local[f"eye.{side}"] = (rig.rest3[f"eye.{side}"].transposed() @ Re @ rig.rest3[f"eye.{side}"]).to_quaternion()
            up_open = (0.10 if A else 0.04) + 0.25 * pit
            lid_up = math.radians(-4 + 50 * blink) + up_open * 0.5 - math.radians(8) * brow_up + math.radians(6) * brow_dn
            local[f"lid_up.{side}"] = lq(f"lid_up.{side}", X, lid_up)
            local[f"lid_lo.{side}"] = lq(f"lid_lo.{side}", X, -math.radians(2 + 16 * blink + 6 * smile))
        self._pending_locs = LOC
        for b, v in LOC.items():
            self._loc.setdefault(b, []).append(v)

    def head_world_est(self, i, p_local_rest):
        # rough: eye position in world from root & pelvis height
        lean = self.lean[i]
        sit = ss(self.sit[i])
        z = p_local_rest.z - 0.07 * lean - 0.35 * sit
        y = p_local_rest.y - 0.25 * lean
        return self.to_world(i, Vector((p_local_rest.x, y, z)))

    def bake_face_locs(self, baker):
        for b, vals in self._loc.items():
            arr = np.array([[v.x, v.y, v.z] for v in vals])
            for k in range(3):
                baker.channel(self.arm, f'pose.bones["{b}"].location', k, arr[:, k])


# ===================================================================== camera
class CamAnim:
    def __init__(self, chars):
        self.chars = chars

    def resolve_pos(self, spec, i):
        if isinstance(spec[0], str):
            c = self.chars[spec[0]]
            f = c.facing(i)
            lat = Vector((-f.y, f.x, 0))
            return c.root_pos(i) + f * spec[2] + lat * spec[1] + Vector((0, 0, spec[3]))
        return Vector(spec)

    def resolve_look(self, spec, i):
        if isinstance(spec[0], str):
            c = self.chars[spec[0]]
            part = spec[1]
            dz = spec[2]
            if part == "head":
                base = c.head_world[i]
            elif part == "chest":
                base = c.head_world[i] + Vector((0, 0, -0.3))
            else:
                base = c.head_world[i] + Vector((0, 0, -0.65))
            return base + Vector((0, 0, dz))
        return Vector(spec)

    def compute(self, baker, cam_ob):
        keys = S.CAM
        kt = np.array([k[0] for k in keys])
        n = NF
        pos_out, quat_out, lens_out = [], [], []
        rng = random.Random(42)
        ph = [rng.uniform(0, 100) for _ in range(12)]
        prev_q = None
        for i in range(n):
            t = TIMES[i]
            j = int(np.clip(np.searchsorted(kt, t, side="right") - 1, 0, len(keys) - 1))
            k0 = keys[j]
            k1 = keys[min(j + 1, len(keys) - 1)]
            span = max(1e-6, k1[0] - k0[0])
            u = (t - k0[0]) / span if k1 is not k0 else 0.0
            u = max(0.0, min(1.0, u))
            e = ss(u)
            p0 = self.resolve_pos(k0[1], i)
            p1 = self.resolve_pos(k1[1], i)
            pos = p0.lerp(p1, e)
            l0 = self.resolve_look(k0[2], i)
            l1 = self.resolve_look(k1[2], i)
            q0 = look_quat(l0 - pos)
            q1 = look_quat(l1 - pos)
            q = q0.slerp(q1, e)
            # handheld noise
            amp = 1.0
            n_rot = Euler((math.radians(0.55 * amp) * (math.sin(t * 1.3 + ph[0]) * 0.6 + math.sin(t * 3.1 + ph[1]) * 0.4),
                           math.radians(0.6 * amp) * (math.sin(t * 1.1 + ph[2]) * 0.6 + math.sin(t * 2.7 + ph[3]) * 0.4),
                           math.radians(0.5 * amp) * (math.sin(t * 0.9 + ph[4]) * 0.6 + math.sin(t * 2.3 + ph[5]) * 0.4)))
            q = q @ n_rot.to_quaternion()
            spd = (p1 - p0).length / span
            bob = 0.012 * min(1.0, spd / 1.0) * math.sin(t * 2 * math.pi * 1.8)
            pos = pos + Vector((0.006 * math.sin(t * 1.7 + ph[6]), 0.006 * math.sin(t * 1.3 + ph[7]),
                                0.005 * math.sin(t * 2.1 + ph[8]) + bob))
            if prev_q is not None and prev_q.dot(q) < 0:
                q = -q
            prev_q = q
            pos_out.append(pos)
            quat_out.append(q)
            lens_out.append(k0[3])
        P = np.array([[p.x, p.y, p.z] for p in pos_out])
        Q = np.array([[q.w, q.x, q.y, q.z] for q in quat_out])
        cam_ob.rotation_mode = "QUATERNION"
        for k in range(3):
            baker.channel(cam_ob, "location", k, P[:, k])
        for k in range(4):
            baker.channel(cam_ob, "rotation_quaternion", k, Q[:, k])
        self.pos = [Vector(p) for p in P]
        return self.pos


def prelim_cam_positions(chars):
    """Camera positions (needed for gaze) before head positions exist: use root-based estimates."""
    for c in chars.values():
        c.head_world = [c.to_world(i, Vector((0, -0.03, 1.66 - 0.07 * c.lean[i] - 0.36 * ss(c.sit[i]))))
                        for i in range(NF)]
    cam = CamAnim(chars)
    out = []
    keys = S.CAM
    kt = np.array([k[0] for k in keys])
    for i in range(NF):
        t = TIMES[i]
        j = int(np.clip(np.searchsorted(kt, t, side="right") - 1, 0, len(keys) - 1))
        k0, k1 = keys[j], keys[min(j + 1, len(keys) - 1)]
        u = ss((t - k0[0]) / max(1e-6, k1[0] - k0[0]))
        out.append(cam.resolve_pos(k0[1], i).lerp(cam.resolve_pos(k1[1], i), u))
    return out


# ===================================================================== props / set animation
def animate_props(baker, chars, mocap):
    # exec chair
    ch = bpy.data.objects.get("exec_chair")
    if ch:
        keys = [(0.0, 0.72, 4.8, 125), (9.6, 0.72, 4.8, 125), (10.4, 0.92, 3.7, 90), (21.9, 0.92, 3.7, 90),
                (22.7, 0.74, 3.98, 104), (66.4, 0.74, 3.98, 104), (67.3, 0.92, 3.68, 90), (85.2, 0.92, 3.68, 90)]
        t = [k[0] for k in keys]
        for idx, comp in ((0, 1), (1, 2)):
            baker.channel(ch, "location", idx, pchip(t, [k[comp] for k in keys], TIMES))
        baker.channel(ch, "location", 2, np.zeros(NF))
        baker.channel(ch, "rotation_euler", 2, np.radians(pchip(t, [k[3] for k in keys], TIMES)))
    # glass door hinge
    hg = bpy.data.objects.get("door_glass_hinge")
    if hg:
        keys = [(0, 0), (4.0, 0), (4.6, -95), (6.4, -95), (7.4, 0), (76.8, 0), (77.4, -90), (78.6, -90), (79.6, 0),
                (85.2, 0)]
        baker.channel(hg, "rotation_euler", 2, np.radians(pchip([k[0] for k in keys], [k[1] for k in keys], TIMES)))
    # highlighter: table copy hides, hand copy shows
    hl = bpy.data.objects.get("highlighter")
    th = S.PROPS["highlighter_A"]
    if hl:
        hand = hl.copy()
        hand.name = "highlighter_hand"
        bpy.context.scene.collection.objects.link(hand)
        armA = chars["A"].arm
        hand.parent = armA
        hand.parent_type = "BONE"
        hand.parent_bone = "hand.R"
        hand.matrix_parent_inverse.identity()
        hand.location = (0.0, -0.005, 0.03)  # relative to bone tail
        hand.rotation_euler = (0, 0, math.radians(90))
        vis = (TIMES >= th).astype(float)
        baker.channel(hl, "hide_render", 0, 1 - (1 - vis))
        baker.channel(hand, "hide_render", 0, 1 - vis)
    ph = bpy.data.objects.get("phone")
    if ph:
        armB = chars["B"].arm
        ph.parent = armB
        ph.parent_type = "BONE"
        ph.parent_bone = "hand.R"
        ph.matrix_parent_inverse.identity()
        ph.location = (0.012, -0.02, 0.018)
        ph.rotation_euler = (math.radians(90), 0, math.radians(90))
        on = np.array([1.0 if chars["B"]._phone_on(t) else 0.0 for t in TIMES])
        baker.channel(ph, "hide_render", 0, 1 - on)


def run(cam_ob):
    mocap = Mocap()
    audio = Audio()
    armA = bpy.data.objects["A_rig"]
    armB = bpy.data.objects["B_rig"]
    A = CharAnim("A", armA, S.A_KEYS, mocap, audio)
    B = CharAnim("B", armB, S.B_KEYS, mocap, audio)
    chars = {"A": A, "B": B}
    cam_pos = prelim_cam_positions(chars)
    baker = Baker()
    A.compute(cam_pos, chars, baker)
    B.compute(cam_pos, chars, baker)
    A.bake_face_locs(baker)
    B.bake_face_locs(baker)
    cam = CamAnim(chars)
    cam.compute(baker, cam_ob)
    animate_props(baker, chars, mocap)
    # end fade via exposure
    sc = bpy.context.scene
    e = np.zeros(NF)
    t0, t1 = S.END_FADE
    e = -2.6 * smoothstep((TIMES - t0) / (t1 - t0))
    baker.channel(sc, "view_settings.exposure", 0, e)
    baker.bake()
    return chars
