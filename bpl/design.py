"""BPL-X1: the car's geometry, defined once and used twice.

  bpl/meshes.py  writes these parts as .obj files for the MuJoCo model
  tools/drawings.py  draws the A3 drawing set from the very same numbers

Frame: metres, X forward, Y left, Z up. Origin O on the ground, on the centre line, at mid-wheelbase.
Every number here is a concept value sized from the public 2026 single-seater envelope
(wheelbase 3400, width about 1900). Nothing is taken from a real car.
"""
from __future__ import annotations
import math
import numpy as np

WHEELBASE, TRACK_F, TRACK_R, R_WHEEL, W_FRONT, W_REAR = 3.40, 1.62, 1.56, 0.36, 0.28, 0.375
R_RIM = 0.235
SHELF_K = 0.82          # upper body half-width / lower body half-width (the shoulder shelf)
N_LOWER, N_UPPER = 4.0, 2.4   # superellipse exponents below and above the shoulder

# B1 main body: station = (x, half-width w, z bottom, z top, z shoulder)
BODY_STATIONS = [
    (2.70, 0.045, 0.200, 0.260, 0.235),
    (2.40, 0.100, 0.170, 0.320, 0.250),
    (2.00, 0.150, 0.150, 0.400, 0.270),
    (1.50, 0.200, 0.120, 0.470, 0.290),
    (1.00, 0.270, 0.090, 0.550, 0.300),
    (0.50, 0.340, 0.080, 0.600, 0.300),
    (0.00, 0.370, 0.080, 0.620, 0.300),
    (-0.50, 0.360, 0.080, 0.620, 0.300),
    (-1.00, 0.300, 0.090, 0.560, 0.300),
    (-1.50, 0.210, 0.110, 0.460, 0.290),
    (-2.00, 0.120, 0.150, 0.370, 0.270),
    (-2.30, 0.050, 0.210, 0.300, 0.255),
]
# B2 canopy and B3 spine: station = (x, half-width, z bottom, z top), plain superellipse n = 2.2
CANOPY_STATIONS = [(1.15, 0.020, 0.500, 0.520), (0.90, 0.160, 0.480, 0.720), (0.55, 0.250, 0.500, 0.900),
                   (0.20, 0.270, 0.500, 0.960), (-0.20, 0.250, 0.500, 0.950), (-0.60, 0.190, 0.500, 0.860),
                   (-0.95, 0.100, 0.480, 0.720)]
SPINE_STATIONS = [(-0.55, 0.150, 0.450, 0.840), (-1.00, 0.135, 0.430, 0.800), (-1.40, 0.100, 0.400, 0.720),
                  (-1.80, 0.050, 0.350, 0.610), (-2.10, 0.022, 0.320, 0.490), (-2.28, 0.010, 0.290, 0.400)]
# B4 sidepod (left; the right one is mirrored): station = (x, half-width, z bottom, z top, y centre), n = 3.0
POD_STATIONS = [(0.75, 0.100, 0.200, 0.460, 0.560), (0.55, 0.200, 0.120, 0.520, 0.560),
                (0.10, 0.240, 0.090, 0.520, 0.560), (-0.50, 0.230, 0.090, 0.460, 0.540),
                (-1.00, 0.180, 0.090, 0.360, 0.480), (-1.30, 0.120, 0.090, 0.270, 0.400),
                (-1.70, 0.050, 0.090, 0.170, 0.300)]
# B5 floor planform, right half from the front: (x, y); 12 mm thick, underside at z = 0.082
FLOOR_OUTLINE = [(1.30, 0.20), (1.22, 0.62), (0.90, 0.74), (-1.10, 0.76), (-1.28, 0.58), (-1.50, 0.54)]
FLOOR_Z = (0.082, 0.094)
# wings: name -> chord, span, thickness ratio, camber ratio, incidence deg, sweep, leading-edge point (x, 0, z)
WINGS = dict(
    fw_main=dict(chord=0.36, span=1.86, thick=0.10, camber=0.07, aoa=4.0, sweep=0.0, le=(2.76, 0.0, 0.110)),
    fw_flap=dict(chord=0.22, span=1.80, thick=0.09, camber=0.10, aoa=20.0, sweep=0.0, le=(2.44, 0.0, 0.185)),
    rw_main=dict(chord=0.38, span=1.20, thick=0.11, camber=0.10, aoa=8.0, sweep=0.0, le=(-1.85, 0.0, 0.880)),
    rw_flap=dict(chord=0.22, span=1.20, thick=0.10, camber=0.10, aoa=24.0, sweep=0.0, le=(-2.17, 0.0, 0.975)),
    beam=dict(chord=0.20, span=0.90, thick=0.10, camber=0.08, aoa=10.0, sweep=0.0, le=(-1.97, 0.0, 0.420)),
)
ACTIVE = dict(fw_flap=18.0, rw_flap=22.0)     # flap rotation in straight mode, degrees (matches bpl/sim.py)
# boxes: name -> centre, half sizes, pitch deg
BOXES = dict(
    fw_ep_l=((2.53, 0.938, 0.200), (0.270, 0.008, 0.120), 0.0), fw_ep_r=((2.53, -0.938, 0.200), (0.270, 0.008, 0.120), 0.0),
    fw_pyl_l=((2.52, 0.070, 0.158), (0.110, 0.008, 0.040), 0.0), fw_pyl_r=((2.52, -0.070, 0.158), (0.110, 0.008, 0.040), 0.0),
    rw_ep_l=((-2.07, 0.608, 0.760), (0.290, 0.008, 0.260), 0.0), rw_ep_r=((-2.07, -0.608, 0.760), (0.290, 0.008, 0.260), 0.0),
    rw_pylon=((-1.74, 0.0, 0.700), (0.040, 0.012, 0.220), -22.0),
    diffuser=((-1.80, 0.0, 0.150), (0.300, 0.500, 0.006), -13.0),
    light_bar=((-2.335, 0.0, 0.300), (0.012, 0.300, 0.018), 0.0),
)
# suspension pick-up points, left side (mirrored for the right): inner (x offset from axle, y, z) -> outer at the upright
ARM_INNER = dict(front=0.17, rear=0.20)
ARM_PTS = [("upper fwd", 0.32, 0.44, 0.47), ("upper aft", -0.30, 0.44, 0.47),
           ("lower fwd", 0.34, 0.19, 0.22), ("lower aft", -0.32, 0.19, 0.22)]   # name, dx inner, z inner, z outer


def _pchip(x, y):
    """Monotone cubic interpolation (PCHIP, Fritsch-Carlson) through (x, y); y may have several columns.
    Written out here so the app needs only NumPy. Returns a function of one x value."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    h = np.diff(x)
    d = np.diff(y, axis=0) / h[:, None]
    m = np.zeros_like(y)
    w1, w2 = 2 * h[1:] + h[:-1], h[1:] + 2 * h[:-1]
    ok = d[:-1] * d[1:] > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        hm = (w1 + w2)[:, None] / (w1[:, None] / d[:-1] + w2[:, None] / d[1:])
    m[1:-1] = np.where(ok, hm, 0.0)

    def end(h0, h1, d0, d1):
        e = ((2 * h0 + h1) * d0 - h0 * d1) / (h0 + h1)
        e = np.where(np.sign(e) != np.sign(d0), 0.0, e)
        return np.where((np.sign(d0) != np.sign(d1)) & (np.abs(e) > 3 * np.abs(d0)), 3 * d0, e)
    m[0], m[-1] = end(h[0], h[1], d[0], d[1]), end(h[-1], h[-2], d[-1], d[-2])

    def f(xx):
        i = int(np.clip(np.searchsorted(x, xx) - 1, 0, len(x) - 2))
        t = (xx - x[i]) / h[i]
        return ((2 * t ** 3 - 3 * t ** 2 + 1) * y[i] + (t ** 3 - 2 * t ** 2 + t) * h[i] * m[i]
                + (-2 * t ** 3 + 3 * t ** 2) * y[i + 1] + (t ** 3 - t ** 2) * h[i] * m[i + 1])
    return f


def _super_ring(w, zb, zt, n=2.2, y0=0.0, m=56):
    th = np.linspace(0, 2 * np.pi, m, endpoint=False)
    c, s = np.cos(th), np.sin(th)
    y = y0 + w * np.sign(c) * np.abs(c) ** (2 / n)
    z = 0.5 * (zb + zt) + 0.5 * (zt - zb) * np.sign(s) * np.abs(s) ** (2 / n)
    return np.column_stack([y, z])


def _shelf_ring(w, zb, zt, zs, k=SHELF_K, m=33):
    th = np.linspace(0, np.pi, m)
    c, s = np.cos(th), np.sin(th)
    lo = np.column_stack([w * np.sign(c) * np.abs(c) ** (2 / N_LOWER), zs - (zs - zb) * np.abs(s) ** (2 / N_LOWER)])
    up = np.column_stack([-k * w * np.sign(c) * np.abs(c) ** (2 / N_UPPER), zs + (zt - zs) * np.abs(s) ** (2 / N_UPPER)])
    lo[0], lo[-1], up[0], up[-1] = (w, zs), (-w, zs), (-k * w, zs), (k * w, zs)
    return np.vstack([lo, up])


def _loft(stations, ring, n_between=6):
    """Skin rings through the stations. Between stations every column is a monotone cubic (PCHIP) in x."""
    st = np.array(stations, float)
    x = st[:, 0]
    order = np.argsort(x)
    f = _pchip(x[order], st[order, 1:])
    xs = []
    for a, b in zip(x[:-1], x[1:]):
        xs += list(np.linspace(a, b, n_between, endpoint=False))
    xs.append(x[-1])
    rings = [ring(*f(xx)) for xx in xs]
    m = len(rings[0])
    V = [(xx, p[0], p[1]) for xx, r in zip(xs, rings) for p in r]
    F = []
    for i in range(len(xs) - 1):
        for j in range(m):
            a, b = i * m + j, i * m + (j + 1) % m
            F += [(a, a + m, b), (b, a + m, b + m)]
    for i, flip in ((0, False), (len(xs) - 1, True)):
        ctr = len(V)
        V.append(tuple(np.mean(np.array(V[i * m:(i + 1) * m]), axis=0)))
        for j in range(m):
            a, b = i * m + j, i * m + (j + 1) % m
            F.append((ctr, a, b) if not flip else (ctr, b, a))
    return np.array(V, float), np.array(F, int)


def _box(centre, half, pitch_deg=0.0):
    s = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float) * np.array(half)
    a = math.radians(pitch_deg)
    R = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    V = s @ R.T + np.array(centre)
    F = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]
    return V, np.array(F, int)


def _cyl_y(centre, r, half_w, n=72):
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.column_stack([r * np.cos(th), r * np.sin(th)])
    V = [(centre[0] + p[0], centre[1] - half_w, centre[2] + p[1]) for p in ring] + \
        [(centre[0] + p[0], centre[1] + half_w, centre[2] + p[1]) for p in ring]
    F = []
    for j in range(n):
        a, b = j, (j + 1) % n
        F += [(a, a + n, b), (b, a + n, b + n)]
    c0, c1 = len(V), len(V) + 1
    V += [(centre[0], centre[1] - half_w, centre[2]), (centre[0], centre[1] + half_w, centre[2])]
    for j in range(n):
        a, b = j, (j + 1) % n
        F += [(c0, a, b), (c1, b + n, a + n)]
    return np.array(V, float), np.array(F, int)


def _rod(p0, p1, r=0.012, n=10):
    p0, p1 = np.array(p0, float), np.array(p1, float)
    ax = p1 - p0
    L = np.linalg.norm(ax)
    ax /= L
    u = np.cross(ax, [0, 0, 1.0]); u /= np.linalg.norm(u)
    v = np.cross(ax, u)
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = [r * (math.cos(t) * u + math.sin(t) * v) for t in th]
    V = [p0 + q for q in ring] + [p1 + q for q in ring] + [p0, p1]
    F = []
    for j in range(n):
        a, b = j, (j + 1) % n
        F += [(a, a + n, b), (b, a + n, b + n), (2 * n, a, b), (2 * n + 1, b + n, a + n)]
    return np.array(V, float), np.array(F, int)


def _wing(spec):
    from .meshes import airfoil
    V, F = airfoil(spec["chord"], spec["span"], thick=spec["thick"], camber=spec["camber"], aoa_deg=spec["aoa"],
                   sweep=spec["sweep"], n=22)
    return np.asarray(V, float) + np.array(spec["le"]), np.array(F, int)


def _floor():
    half = FLOOR_OUTLINE
    poly = half + [(x, -y) for x, y in reversed(half)]
    n = len(poly)
    z0, z1 = FLOOR_Z
    V = [(x, y, z0) for x, y in poly] + [(x, y, z1) for x, y in poly] + [(0, 0, z0), (0, 0, z1)]
    F = []
    for j in range(n):
        a, b = j, (j + 1) % n
        F += [(a, a + n, b), (b, a + n, b + n), (2 * n, a, b), (2 * n + 1, b + n, a + n)]
    return np.array(V, float), np.array(F, int)


def wheel_centres():
    xf, xr = WHEELBASE / 2, -WHEELBASE / 2
    return dict(fl=(xf, TRACK_F / 2, R_WHEEL), fr=(xf, -TRACK_F / 2, R_WHEEL),
                rl=(xr, TRACK_R / 2, R_WHEEL), rr=(xr, -TRACK_R / 2, R_WHEEL))


def hardpoints():
    """Suspension pick-up points as (tag-less name, inner point, outer point), both sides."""
    out = []
    for axle, x, tw in (("front", WHEELBASE / 2, TRACK_F), ("rear", -WHEELBASE / 2, TRACK_R)):
        for side, s in (("L", 1), ("R", -1)):
            yo = s * (tw / 2 - 0.20)
            for name, dx, zi, zo in ARM_PTS:
                out.append((f"{axle} {side} {name}", (x + dx, s * ARM_INNER[axle], zi), (x, yo, zo)))
            out.append((f"{axle} {side} pushrod", (x + 0.05, s * ARM_INNER[axle], 0.42), (x, yo, 0.24)))
    return out


def parts(with_running_gear=True):
    """name -> dict(V, F, mat, item, sim). item = BOM item number. sim = written to the MuJoCo model as a mesh."""
    P = {}

    def add(name, VF, mat, item, sim=True):
        P[name] = dict(V=VF[0], F=VF[1], mat=mat, item=item, sim=sim)

    add("body", _loft(BODY_STATIONS, _shelf_ring), "body", 1)
    add("canopy", _loft(CANOPY_STATIONS, lambda w, zb, zt: _super_ring(w, zb, zt, 2.2)), "glass", 2)
    add("spine", _loft(SPINE_STATIONS, lambda w, zb, zt: _super_ring(w, zb, zt, 2.2)), "body", 3)
    add("pod_l", _loft(POD_STATIONS, lambda w, zb, zt, y0: _super_ring(w, zb, zt, 3.0, y0)), "body", 4)
    add("pod_r", _loft([(x, w, zb, zt, -y0) for x, w, zb, zt, y0 in POD_STATIONS],
                       lambda w, zb, zt, y0: _super_ring(w, zb, zt, 3.0, y0)), "body", 4)
    add("floor", _floor(), "carbon", 5)
    add("diffuser", _box(*BOXES["diffuser"]), "carbon", 6)
    add("fw_main", _wing(WINGS["fw_main"]), "carbon", 7)
    add("fw_flap", _wing(WINGS["fw_flap"]), "accent", 8)
    for k in ("fw_ep_l", "fw_ep_r"):
        add(k, _box(*BOXES[k]), "carbon", 9)
    for k in ("fw_pyl_l", "fw_pyl_r"):
        add(k, _box(*BOXES[k]), "carbon", 10)
    add("rw_main", _wing(WINGS["rw_main"]), "carbon", 11)
    add("rw_flap", _wing(WINGS["rw_flap"]), "accent", 12)
    for k in ("rw_ep_l", "rw_ep_r"):
        add(k, _box(*BOXES[k]), "carbon", 13)
    add("rw_pylon", _box(*BOXES["rw_pylon"]), "carbon", 14)
    add("beam", _wing(WINGS["beam"]), "carbon", 15)
    add("light_bar", _box(*BOXES["light_bar"]), "light", 16)
    if with_running_gear:
        for k, c in wheel_centres().items():
            front = k[0] == "f"
            hw = (W_FRONT if front else W_REAR) / 2
            add(f"wheel_{k}", _cyl_y(c, R_WHEEL, hw), "tyre", 17 if front else 18, sim=False)
            add(f"rim_{k}", _cyl_y(c, R_RIM, hw + 0.004, n=60), "rim", 17 if front else 18, sim=False)
        for i, (name, p0, p1) in enumerate(hardpoints()):
            add(f"arm_{i}", _rod(p0, p1, 0.010 if "pushrod" in name else 0.012), "carbon", 19, sim=False)
    return P
