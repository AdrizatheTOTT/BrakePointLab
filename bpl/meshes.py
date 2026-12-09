"""Procedural meshes for the car body and the circuit (written as .obj so MuJoCo can load them)."""
from __future__ import annotations
import os
import numpy as np


def _orient(verts, faces, open_surface=False):
    """Make triangle winding consistent: outward for closed bodies, upward for flat ribbons."""
    V = np.asarray(verts, float)
    F = np.asarray(faces, int)
    if len(F) == 0:
        return faces
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    if open_surface:
        return faces
    else:
        ctr = V.mean(axis=0)
        flip = np.einsum("ij,ij->i", a - ctr, np.cross(b - ctr, c - ctr)).sum() < 0
    return [(f[0], f[2], f[1]) for f in faces] if flip else faces


def write_obj(path, verts, faces, open_surface=False):
    faces = _orient(verts, faces, open_surface)
    with open(path, "w") as f:
        for v in verts:
            f.write(f"v {v[0]:.5f} {v[1]:.5f} {v[2]:.5f}\n")
        for a, b, c in faces:
            f.write(f"f {a + 1} {b + 1} {c + 1}\n")


def loft(sections, n=28, expo=2.6, y0=0.0):
    """Skin a body through cross-sections (x, half_width, z_bottom, z_top). Superellipse sections."""
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    V, F = [], []
    for (x, w, zb, zt) in sections:
        c, s = np.cos(th), np.sin(th)
        y = y0 + w * np.sign(c) * np.abs(c) ** (2 / expo)
        z = 0.5 * (zb + zt) + 0.5 * (zt - zb) * np.sign(s) * np.abs(s) ** (2 / expo)
        V += [(x, yy, zz) for yy, zz in zip(y, z)]
    m = len(sections)
    for i in range(m - 1):
        for j in range(n):
            a, b = i * n + j, i * n + (j + 1) % n
            c2, d = a + n, b + n
            F += [(a, c2, b), (b, c2, d)]
    # caps
    for i, flip in ((0, False), (m - 1, True)):
        ctr = len(V)
        V.append(tuple(np.mean(np.array(V[i * n:(i + 1) * n]), axis=0)))
        for j in range(n):
            a, b = i * n + j, i * n + (j + 1) % n
            F.append((ctr, a, b) if not flip else (ctr, b, a))
    return np.array(V), F


def airfoil(chord, span, thick=0.12, camber=0.06, aoa_deg=0.0, n=18, sweep=0.0, inverted=True):
    """Extruded cambered airfoil along y, centred on y=0. Inverted (race car) by default. Leading edge at x=0."""
    xs = 0.5 * (1 - np.cos(np.linspace(0, np.pi, n)))
    yt = 5 * thick * (0.2969 * np.sqrt(xs) - 0.126 * xs - 0.3516 * xs ** 2 + 0.2843 * xs ** 3 - 0.1036 * xs ** 4)
    yc = camber * 4 * xs * (1 - xs)
    up = np.column_stack([xs, yc + yt])
    lo = np.column_stack([xs[::-1], (yc - yt)[::-1]])[1:-1]
    prof = np.vstack([up, lo])
    if inverted:
        prof[:, 1] *= -1
    a = np.radians(aoa_deg) * (1 if inverted else -1)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    prof = (prof * chord) @ R.T
    k = len(prof)
    V, F = [], []
    for side, yy in enumerate((-span / 2, span / 2)):
        V += [(-p[0] - sweep * abs(yy), yy, p[1]) for p in prof]
    for j in range(k):
        a0, b0 = j, (j + 1) % k
        F += [(a0, b0, a0 + k), (b0, b0 + k, a0 + k)]
    for i, flip in ((0, True), (1, False)):
        ctr = len(V)
        V.append(tuple(np.mean(np.array(V[i * k:(i + 1) * k]), axis=0)))
        for j in range(k):
            a0, b0 = i * k + j, i * k + (j + 1) % k
            F.append((ctr, a0, b0) if not flip else (ctr, b0, a0))
    return np.array(V), F


def ribbon(left, right, z=0.0, mask=None):
    """Flat strip between two polylines of a closed circuit (triangles facing up)."""
    n = len(left)
    V = [(p[0], p[1], z) for p in left] + [(p[0], p[1], z) for p in right]
    F = []
    for i in range(n):
        if mask is not None and not mask[i]:
            continue
        j = (i + 1) % n
        F += [(i, n + i, j), (j, n + i, n + j)]
    if F:
        a, b, c2 = (np.array(V[k]) for k in F[0])
        if np.cross(b - a, c2 - a)[2] < 0:
            F = [(f[0], f[2], f[1]) for f in F]
    used = sorted({k for f in F for k in f})
    remap = {k: a for a, k in enumerate(used)}
    V = np.array([V[k] for k in used])
    F = [(remap[a], remap[b], remap[c]) for a, b, c in F]
    if len(F) == 0:
        return V, F
    # give the strip a 3 cm underside so MuJoCo sees a solid, not a zero-volume sheet
    m = len(V)
    Vb = V.copy()
    Vb[:, 2] -= 0.03
    F = F + [(a + m, c + m, b + m) for a, b, c in F]
    return np.vstack([V, Vb]), F


def build_car_meshes(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    parts = {}
    parts["tub"] = loft([(2.82, .035, .215, .255), (2.60, .07, .20, .30), (2.20, .115, .19, .36),
                         (1.70, .165, .17, .43), (1.10, .23, .11, .50), (0.55, .30, .09, .57),
                         (0.00, .33, .09, .60), (-0.60, .31, .09, .56), (-1.20, .23, .11, .47),
                         (-1.75, .13, .15, .38), (-2.10, .06, .21, .33)], expo=3.0)
    parts["cover"] = loft([(0.02, .10, .52, .64), (-0.22, .15, .50, .93), (-0.55, .15, .48, .95),
                           (-1.00, .11, .44, .84), (-1.50, .06, .40, .66), (-2.00, .018, .34, .46)], expo=2.2)
    for name, sgn in (("pod_l", 1), ("pod_r", -1)):
        parts[name] = loft([(0.62, .16, .16, .50), (0.35, .25, .11, .54), (-0.20, .27, .09, .50),
                            (-0.80, .22, .09, .38), (-1.35, .12, .09, .24), (-1.70, .05, .09, .16)],
                           expo=3.2, y0=sgn * 0.52)
    parts["fw_main"] = airfoil(0.34, 1.86, thick=0.10, camber=0.07, aoa_deg=4, sweep=0.10)
    parts["fw_flap1"] = airfoil(0.20, 1.80, thick=0.09, camber=0.09, aoa_deg=14, sweep=0.10)
    parts["fw_flap2"] = airfoil(0.15, 1.74, thick=0.09, camber=0.10, aoa_deg=24, sweep=0.10)
    parts["rw_main"] = airfoil(0.36, 1.16, thick=0.11, camber=0.10, aoa_deg=8)
    parts["rw_flap"] = airfoil(0.20, 1.16, thick=0.10, camber=0.10, aoa_deg=0)
    parts["beam"] = airfoil(0.20, 0.86, thick=0.10, camber=0.08, aoa_deg=10)
    files = {}
    for k, (V, F) in parts.items():
        p = os.path.join(out_dir, f"{k}.obj")
        write_obj(p, V, F)
        files[k] = f"{k}.obj"
    return files


def build_track_meshes(track, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    c, nrm, hw = track.center, track.nrm, track.half_width
    files = {}

    def save(name, VF):
        V, F = VF
        if len(F):
            write_obj(os.path.join(out_dir, f"{name}.obj"), V, F, open_surface=True)
            files[name] = f"{name}.obj"

    save("asphalt", ribbon(c + nrm * (hw + 0.3), c - nrm * (hw + 0.3), z=0.0))
    save("line_l", ribbon(c + nrm * hw, c + nrm * (hw - 0.18), z=0.012))
    save("line_r", ribbon(c - nrm * (hw - 0.18), c - nrm * hw, z=0.012))
    # kerbs on both sides of every real corner, striped every 2 stations
    corner = np.abs(track.kappa) > 1 / 260
    corner = corner | np.roll(corner, 3) | np.roll(corner, -3)
    idx = np.arange(track.n)
    for colour, phase in (("kerb_a", 0), ("kerb_b", 1)):
        mask = corner & ((idx // 2) % 2 == phase)
        Vl, Fl = ribbon(c + nrm * (hw + 1.5), c + nrm * (hw + 0.02), z=0.009, mask=mask)
        Vr, Fr = ribbon(c - nrm * (hw + 0.02), c - nrm * (hw + 1.5), z=0.009, mask=mask)
        if len(Fl) + len(Fr):
            V = np.vstack([Vl, Vr])
            F = Fl + [(a + len(Vl), b + len(Vl), d + len(Vl)) for a, b, d in Fr]
            save(colour, (V, F))
    # run-off (lighter tarmac) outside the kerbs
    save("runoff", ribbon(c + nrm * (hw + 7), c - nrm * (hw + 7), z=-0.035))
    return files
