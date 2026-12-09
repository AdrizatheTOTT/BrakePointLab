"""Circuit geometry, minimum-curvature racing line and quasi-steady-state lap simulation.

Everything here is plain NumPy so you can read it top to bottom:
  1. Track            closed spline through control points, resampled every DS metres
  2. racing_line()    choose a lateral offset at every station so total curvature^2 is minimal
  3. speed_profile()  fastest speed the tyres/engine/brakes allow along a path (forward-backward pass)
"""
from __future__ import annotations
import numpy as np

DS = 4.0  # station spacing [m]

# Control points [m] of the centre line, driven clockwise. Start/finish is at the first point.
CONTROL_POINTS = np.array([
    (-150, 0), (150, 0), (430, 0), (560, -40), (600, -150), (540, -250), (410, -280),
    (330, -350), (350, -450), (470, -500), (540, -590), (480, -690), (320, -710),
    (130, -660), (-20, -580), (-170, -610), (-320, -570), (-370, -450), (-290, -350),
    (-170, -310), (-150, -215), (-270, -165), (-450, -190), (-560, -130), (-540, -30),
    (-420, 0),
], dtype=float)
HALF_WIDTH = 6.5  # track is 13 m wide


def _periodic_spline(points: np.ndarray, n_dense: int = 4000) -> np.ndarray:
    """Closed centripetal Catmull-Rom curve through the points, densely sampled."""
    P = np.asarray(points, float)
    n = len(P)
    out = []
    per_seg = max(8, n_dense // n)
    for i in range(n):
        p0, p1, p2, p3 = P[i - 1], P[i], P[(i + 1) % n], P[(i + 2) % n]
        t0 = 0.0
        t1 = t0 + np.linalg.norm(p1 - p0) ** 0.5
        t2 = t1 + np.linalg.norm(p2 - p1) ** 0.5
        t3 = t2 + np.linalg.norm(p3 - p2) ** 0.5
        t = np.linspace(t1, t2, per_seg, endpoint=False)[:, None]
        a1 = (t1 - t) / (t1 - t0) * p0 + (t - t0) / (t1 - t0) * p1
        a2 = (t2 - t) / (t2 - t1) * p1 + (t - t1) / (t2 - t1) * p2
        a3 = (t3 - t) / (t3 - t2) * p2 + (t - t2) / (t3 - t2) * p3
        b1 = (t2 - t) / (t2 - t0) * a1 + (t - t0) / (t2 - t0) * a2
        b2 = (t3 - t) / (t3 - t1) * a2 + (t - t1) / (t3 - t1) * a3
        out.append((t2 - t) / (t2 - t1) * b1 + (t - t1) / (t2 - t1) * b2)
    return np.vstack(out)


def _resample_closed(xy: np.ndarray, ds: float) -> np.ndarray:
    d = np.linalg.norm(np.diff(np.vstack([xy, xy[:1]]), axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(d)])
    length = s[-1]
    n = int(round(length / ds))
    si = np.arange(n) * (length / n)
    ext = np.vstack([xy, xy[:1]])
    return np.column_stack([np.interp(si, s, ext[:, 0]), np.interp(si, s, ext[:, 1])])


def _smooth_closed(xy: np.ndarray, passes: int) -> np.ndarray:
    for _ in range(passes):
        xy = 0.25 * np.roll(xy, 1, 0) + 0.5 * xy + 0.25 * np.roll(xy, -1, 0)
    return xy


def path_geometry(xy: np.ndarray):
    """Arc length, unit tangent, left normal and signed curvature (left turn positive) of a closed path."""
    nxt, prv = np.roll(xy, -1, 0), np.roll(xy, 1, 0)
    seg = np.linalg.norm(nxt - xy, axis=1)
    s = np.concatenate([[0], np.cumsum(seg)[:-1]])
    tan = nxt - prv
    tan /= np.linalg.norm(tan, axis=1)[:, None]
    nrm = np.column_stack([-tan[:, 1], tan[:, 0]])
    # curvature from the circle through three consecutive points
    a, b, c = prv, xy, nxt
    cross = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    la, lb, lc = (np.linalg.norm(b - a, axis=1), np.linalg.norm(c - b, axis=1), np.linalg.norm(c - a, axis=1))
    kappa = 2 * cross / np.maximum(la * lb * lc, 1e-9)
    return s, seg, tan, nrm, kappa


class Track:
    def __init__(self, control_points=CONTROL_POINTS, half_width=HALF_WIDTH, ds=DS):
        dense = _periodic_spline(control_points)
        c = _resample_closed(dense, ds)
        c = _resample_closed(_smooth_closed(c, 6), ds)
        self.center = c
        self.half_width = float(half_width)
        self.s, self.seg, self.tan, self.nrm, self.kappa = path_geometry(c)
        self.length = float(self.seg.sum())
        self.n = len(c)
        self.ds = self.length / self.n
        self.left = c + self.nrm * half_width
        self.right = c - self.nrm * half_width
        self.heading = np.arctan2(self.tan[:, 1], self.tan[:, 0])
        self._line = None

    # ---- localisation -------------------------------------------------------------------
    def locate(self, x: float, y: float, hint: int | None = None, path: np.ndarray | None = None):
        """Nearest station index on `path` (centre line by default) and signed lateral offset (left +)."""
        P = self.center if path is None else path
        n = len(P)
        if hint is None:
            i = int(np.argmin((P[:, 0] - x) ** 2 + (P[:, 1] - y) ** 2))
        else:
            idx = (hint + np.arange(-6, 14)) % n
            i = int(idx[np.argmin((P[idx, 0] - x) ** 2 + (P[idx, 1] - y) ** 2)])
        j = (i + 1) % n
        h = (i - 1) % n
        # project on the neighbouring segments for a continuous arc-length coordinate
        best = None
        for a, b in ((h, i), (i, j)):
            ab = P[b] - P[a]
            L2 = float(ab @ ab)
            t = float(np.clip(((x - P[a, 0]) * ab[0] + (y - P[a, 1]) * ab[1]) / L2, 0, 1))
            q = P[a] + t * ab
            d2 = (x - q[0]) ** 2 + (y - q[1]) ** 2
            if best is None or d2 < best[0]:
                lat = (ab[0] * (y - q[1]) - ab[1] * (x - q[0])) / L2 ** 0.5
                best = (d2, a, t, lat)
        _, a, t, lat = best
        return a, t, lat

    # ---- racing line --------------------------------------------------------------------
    def racing_line(self, margin: float = 1.3, iters: int = 400):
        """Minimum-curvature line inside the track.

        Points are p_i = c_i + n_i * normal_i. The discrete second derivative of p is linear in n,
        so "sum of curvature^2" is a quadratic  1/2 n'Hn + g'n  with box limits |n| <= w - margin.
        Solved with ADMM (one matrix factorisation, then cheap iterations).
        """
        if self._line is not None:
            return self._line
        n = self.n
        I = np.eye(n)
        D2 = (np.roll(I, -1, 1) - 2 * I + np.roll(I, 1, 1)) / self.ds ** 2
        w = self.half_width - margin
        off = np.zeros(n)
        nrm = self.nrm.copy()
        base = self.center.copy()
        for _outer in range(3):  # re-linearise around the current line
            Ax, Ay = D2 * nrm[:, 0][None, :], D2 * nrm[:, 1][None, :]
            bx, by = D2 @ base[:, 0], D2 @ base[:, 1]
            H = Ax.T @ Ax + Ay.T @ Ay + 1e-7 * I
            g = Ax.T @ bx + Ay.T @ by
            rho = 1e-4
            K = np.linalg.inv(H + rho * I)
            z, u = off.copy(), np.zeros(n)
            for _ in range(iters):
                x = K @ (rho * (z - u) - g)
                z = np.clip(x + u, -w, w)
                u += x - z
            off = z
        line = self.center + self.nrm * off[:, None]
        self._line = {"xy": line, "offset": off}
        s, seg, tan, _, kappa = path_geometry(line)
        self._line.update(s=s, seg=seg, tan=tan, kappa=kappa, heading=np.arctan2(tan[:, 1], tan[:, 0]),
                          length=float(seg.sum()))
        return self._line


# ---- quasi-steady-state lap simulation ------------------------------------------------------
def ers_power(v, car):
    """Electric power available at speed v: full below the cut-off speed, tapering to zero near top speed."""
    if v >= car.get("v_cut", 1e9):
        return 0.0
    return car.get("p_ers", 0.0) * min(1.0, max(0.0, (car.get("v_taper_end", 95.8) - v) / 15.3))


def speed_profile(seg, kappa, car: dict, grip_scale: float = 1.0, open_mask=None, car_open: dict | None = None,
                  laps: int = 2):
    """Fastest speed at every station of a closed path, limited by tyres, power and brakes.

    This is a quasi-steady-state (QSS) lap simulation - the first tool a race team runs:
      1. corner limit   m v^2 k = mu (m g + downforce)            -> a speed ceiling at every station
      2. forward pass   accelerate with whatever grip the corner leaves over (friction circle)
      3. backward pass  brake as late as the tyres allow
    car keys: m, mu, cla, cda, rho, p_ice, p_ers, v_cut, f_max, rear_static, aero_front, h_cg, wheelbase,
              v_cap, brake_use, brake_rear (rear brake share, for energy recovery)
    open_mask/car_open: stations driven with the wings open (lower cla/cda).
    """
    g = 9.81
    m, mu, rho = car["m"], car["mu"] * grip_scale, car["rho"]
    n = len(seg)
    k = np.abs(kappa)
    if open_mask is not None and car_open is not None:
        kdf = 0.5 * rho * np.where(open_mask, car_open["cla"], car["cla"])
        kdr = 0.5 * rho * np.where(open_mask, car_open["cda"], car["cda"])
    else:
        kdf = np.full(n, 0.5 * rho * car["cla"])
        kdr = np.full(n, 0.5 * rho * car["cda"])
    brake_use = car.get("brake_use", 0.95)

    den = m * k - mu * kdf
    v = np.minimum(np.where(den > 1e-9, np.sqrt(mu * m * g / np.maximum(den, 1e-9)), car["v_cap"]), car["v_cap"])

    def a_grip(i, vv):
        return mu * (g + kdf[i] * vv * vv / m)

    def drive_force(i, vv):
        p = car["p_ice"] + ers_power(vv, car)
        f = min(car["f_max"], p / max(vv, 6.0))
        fz_r = m * g * car["rear_static"] + kdf[i] * vv * vv * (1 - car["aero_front"])
        f_trac = 0.96 * mu * fz_r / (1 - mu * car["h_cg"] / car["wheelbase"])
        left = max(0.0, 1 - (vv * vv * k[i] / a_grip(i, vv)) ** 2) ** 0.5
        return min(f, f_trac * left)

    for _ in range(laps):
        for i in range(n):
            j = (i + 1) % n
            vv = v[i]
            a = (drive_force(i, vv) - kdr[i] * vv * vv) / m
            v[j] = min(v[j], max(vv * vv + 2 * a * seg[i], 0.0) ** 0.5)
    for _ in range(laps):
        for i in range(n - 1, -1, -1):
            j = (i + 1) % n
            vv = v[j]
            left = max(0.0, 1 - (vv * vv * k[j] / a_grip(j, vv)) ** 2) ** 0.5
            a = a_grip(j, vv) * left * brake_use + kdr[j] * vv * vv / m
            v[i] = min(v[i], (vv * vv + 2 * a * seg[i]) ** 0.5)
    vn = np.roll(v, -1)
    vm = 0.5 * (v + vn)
    dt = seg / vm
    ax = (vn ** 2 - v ** 2) / (2 * seg)
    # energy bookkeeping: tractive force = m a + drag. ICE covers the first p_ice, the battery tops up.
    f_trac = m * ax + kdr * vm * vm
    p = f_trac * vm
    ers_avail = np.array([ers_power(x, car) for x in vm])
    deploy_p = np.clip(p - car["p_ice"], 0.0, ers_avail)
    regen_p = 0.85 * np.minimum(car.get("p_ers", 0.0), car.get("brake_rear", 0.42) * np.clip(-f_trac, 0, None) * vm)
    return {"v": v, "ax": ax, "ay": v ** 2 * kappa, "t": np.concatenate([[0], np.cumsum(dt)[:-1]]),
            "lap_time": float(dt.sum()), "deploy_j": float((deploy_p * dt).sum()),
            "regen_j": float((regen_p * dt).sum()), "deploy_p": deploy_p, "regen_p": regen_p}
