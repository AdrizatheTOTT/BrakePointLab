"""Small drawing engine: orthographic hidden-line views of triangle meshes, laid out on A3 sheets (matplotlib PDF)."""
import math, textwrap
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Rectangle, Circle

K = "#111111"
VIS, THIN, HAIR = 0.9, 0.45, 0.28
BASES = dict(front=((-1, 0, 0), (0, 0, 1), (0, 1, 0)),      # seen from the car's left side, nose to the left
             plan=((-1, 0, 0), (0, -1, 0), (0, 0, 1)),       # seen from above, first-angle (far side at the top)
             left=((0, 1, 0), (0, 0, 1), (1, 0, 0)))         # seen from the nose, placed right of the front view


def render_view(parts, name, res=0.0015, crease_deg=35.0, eps=0.008):
    """Return visible line segments [(a0, b0, a1, b1)] in metres for one orthographic view."""
    u, v, w = (np.array(x, float) for x in BASES[name])
    names = list(parts)
    proj = {k: (parts[k]["V"] @ u, parts[k]["V"] @ v, parts[k]["V"] @ w) for k in names}
    a0 = min(p[0].min() for p in proj.values()) - 0.02
    b0 = min(p[1].min() for p in proj.values()) - 0.02
    W = int((max(p[0].max() for p in proj.values()) + 0.02 - a0) / res) + 2
    H = int((max(p[1].max() for p in proj.values()) + 0.02 - b0) / res) + 2
    zb = np.full((H, W), -1e9)
    idb = np.full((H, W), -1, np.int32)
    for pid, k in enumerate(names):
        A, B, Z = proj[k]
        px, py = (A - a0) / res, (B - b0) / res
        for f in parts[k]["F"]:
            x0, x1, x2 = px[f]; y0, y1, y2 = py[f]
            den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
            if abs(den) < 1e-12:
                continue
            xa, xb = max(int(min(x0, x1, x2)), 0), min(int(max(x0, x1, x2)) + 1, W - 1)
            ya, yb = max(int(min(y0, y1, y2)), 0), min(int(max(y0, y1, y2)) + 1, H - 1)
            if xb < xa or yb < ya:
                continue
            gx, gy = np.meshgrid(np.arange(xa, xb + 1) + 0.5, np.arange(ya, yb + 1) + 0.5)
            l0 = ((y1 - y2) * (gx - x2) + (x2 - x1) * (gy - y2)) / den
            l1 = ((y2 - y0) * (gx - x2) + (x0 - x2) * (gy - y2)) / den
            l2 = 1 - l0 - l1
            inside = (l0 >= -1e-6) & (l1 >= -1e-6) & (l2 >= -1e-6)
            if not inside.any():
                continue
            z = l0 * Z[f[0]] + l1 * Z[f[1]] + l2 * Z[f[2]]
            sub_z, sub_i = zb[ya:yb + 1, xa:xb + 1], idb[ya:yb + 1, xa:xb + 1]
            upd = inside & (z > sub_z)
            sub_z[upd] = z[upd]; sub_i[upd] = pid
    import cv2
    zmin = cv2.erode(zb, np.ones((3, 3), np.uint8))
    segs = []
    cosc = math.cos(math.radians(crease_deg))
    for pid, k in enumerate(names):
        V, F = parts[k]["V"], parts[k]["F"]
        n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        nl = np.linalg.norm(n, axis=1)
        ok = nl > 1e-14
        n[ok] /= nl[ok][:, None]
        if np.einsum("ij,ij->i", V[F[:, 0]] - V.mean(axis=0), n).sum() < 0:
            n = -n
        fw = n @ w
        em = {}
        for fi, f in enumerate(F):
            if not ok[fi]:
                continue
            for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
                em.setdefault((min(a, b), max(a, b)), []).append(fi)
        A, B, Z = proj[k]
        for (a, b), fs in em.items():
            if len(fs) != 2:
                continue
            f1, f2 = fs
            if max(fw[f1], fw[f2]) <= 1e-9:
                continue
            if not (n[f1] @ n[f2] < cosc or fw[f1] * fw[f2] <= 0):
                continue
            L = math.hypot(A[b] - A[a], B[b] - B[a])
            kk = max(int(L / res), 1) + 1
            t = np.linspace(0, 1, kk)
            pa, pb, pz = A[a] + t * (A[b] - A[a]), B[a] + t * (B[b] - B[a]), Z[a] + t * (Z[b] - Z[a])
            ix = np.clip(((pa - a0) / res).astype(int), 0, W - 1)
            iy = np.clip(((pb - b0) / res).astype(int), 0, H - 1)
            vis = pz >= zmin[iy, ix] - eps
            s = None
            for i in range(kk):
                if vis[i] and s is None:
                    s = i
                if (not vis[i] or i == kk - 1) and s is not None:
                    e = i if vis[i] else i - 1
                    if e > s or kk == 2:
                        segs.append((pa[s], pb[s], pa[e], pb[e]))
                    s = None
    # lines where two different parts meet (same depth, different part)
    for dy, dx in ((0, 1), (1, 0)):
        i0, i1 = idb[:H - dy, :W - dx], idb[dy:, dx:]
        z0, z1 = zb[:H - dy, :W - dx], zb[dy:, dx:]
        m = (i0 != i1) & (i0 >= 0) & (i1 >= 0) & (np.abs(z0 - z1) < 0.02)
        ys, xs = np.nonzero(m)
        for y, x in zip(ys, xs):
            if dx:
                segs.append((a0 + (x + 1) * res, b0 + y * res, a0 + (x + 1) * res, b0 + (y + 1) * res))
            else:
                segs.append((a0 + x * res, b0 + (y + 1) * res, a0 + (x + 1) * res, b0 + (y + 1) * res))
    return np.array(segs)


class View:
    """A view placed on the sheet: the projection of the origin sits at (ox, oy) mm."""
    def __init__(self, ax, name, segs, ox, oy, scale, origin=(0, 0, 0)):
        self.ax, self.name, self.ox, self.oy, self.k = ax, name, ox, oy, 1000.0 / scale
        self.u, self.v, self.w = (np.array(x, float) for x in BASES[name])
        self.o = np.array(origin, float)
        o_a, o_b = self.o @ self.u, self.o @ self.v
        S = np.asarray(segs).copy()
        S[:, [0, 2]] = ox + (S[:, [0, 2]] - o_a) * self.k
        S[:, [1, 3]] = oy + (S[:, [1, 3]] - o_b) * self.k
        ax.add_collection(LineCollection(S.reshape(-1, 2, 2), colors=K, linewidths=VIS * 0.62, capstyle="round", zorder=3))
        self.box = (S[:, [0, 2]].min(), S[:, [1, 3]].min(), S[:, [0, 2]].max(), S[:, [1, 3]].max())

    def p(self, pt):
        """Paper position of a 3D point given in vehicle coordinates (metres)."""
        d = np.array(pt, float) - self.o
        return self.ox + (d @ self.u) * self.k, self.oy + (d @ self.v) * self.k

    def origin_mark(self, label="O"):
        x, y = self.ox, self.oy
        self.ax.add_patch(Circle((x, y), 1.3, fill=False, lw=THIN, ec=K, zorder=6))
        self.ax.plot([x - 2.4, x + 2.4], [y, y], c=K, lw=THIN, zorder=6); self.ax.plot([x, x], [y - 2.4, y + 2.4], c=K, lw=THIN, zorder=6)
        self.ax.add_patch(plt.Polygon([(x, y), (x + 1.3, y), (x + 0.92, y + 0.92), (x, y + 1.3)], closed=True, fc=K, ec="none", zorder=6))
        self.ax.add_patch(plt.Polygon([(x, y), (x - 1.3, y), (x - 0.92, y - 0.92), (x, y - 1.3)], closed=True, fc=K, ec="none", zorder=6))

    def title(self, text, sub, y=None):
        x0, y0, x1, y1 = self.box
        yy = (y0 - 5.0) if y is None else y
        self.ax.text((x0 + x1) / 2, yy, text, fontsize=6.6, fontweight="bold", ha="center", va="top", zorder=6)
        self.ax.text((x0 + x1) / 2, yy - 3.2, sub, fontsize=5.0, ha="center", va="top", zorder=6)


def spread(vals, gap):
    """Push label positions apart so neighbours are at least `gap` apart, keeping order and staying near the originals."""
    idx = np.argsort(vals)
    out = np.array(vals, float)[idx]
    for _ in range(200):
        moved = False
        for i in range(len(out) - 1):
            d = out[i + 1] - out[i]
            if d < gap - 1e-6:
                s = (gap - d) / 2
                out[i] -= s; out[i + 1] += s; moved = True
        if not moved:
            break
    res = np.empty(len(out)); res[idx] = out
    return res


def ord_x(ax, xs, labels, edge, base, fs=5.0, gap=2.7):
    """Ordinate dimensions along x. Witness lines run from `edge` to `base` (base below edge if base < edge)."""
    d = 1 if base < edge else -1
    xl = spread(xs, gap)
    for x, xx, lab in zip(xs, xl, labels):
        ax.plot([x, x, xx, xx], [edge, base + d * 3.4, base + d * 1.2, base], c=K, lw=HAIR, zorder=2)
        ax.text(xx, base - d * 0.6, lab, fontsize=fs, rotation=90, ha="center", va="top" if d > 0 else "bottom", zorder=4,
                fontweight="bold" if lab == "0" else "normal")


def ord_y(ax, ys, labels, edge, base, fs=5.0, gap=2.7):
    """Ordinate dimensions along y. Witness lines run from `edge` to `base` (base left of edge if base < edge)."""
    d = 1 if base < edge else -1
    yl = spread(ys, gap)
    for y, yy, lab in zip(ys, yl, labels):
        ax.plot([edge, base + d * 3.4, base + d * 1.2, base], [y, y, yy, yy], c=K, lw=HAIR, zorder=2)
        ax.text(base - d * 0.6, yy, lab, fontsize=fs, ha="right" if d > 0 else "left", va="center", zorder=4,
                fontweight="bold" if lab == "0" else "normal")


def balloon(ax, x, y, bx, by, text, r=2.5, fs=5.0, dot=True):
    dx, dy = bx - x, by - y
    L = math.hypot(dx, dy) or 1
    ax.plot([x, bx - dx / L * r], [y, by - dy / L * r], c=K, lw=HAIR, zorder=5)
    if dot:
        ax.add_patch(Circle((x, y), 0.45, fc=K, ec="none", zorder=6))
    ax.add_patch(Circle((bx, by), r, fc="white", ec=K, lw=THIN, zorder=6))
    ax.text(bx, by - 0.1, text, fontsize=fs, ha="center", va="center", zorder=7, fontweight="bold")


def tag(ax, x, y, tx, ty, text, fs=4.8, w=None):
    """Feature tag: a boxed label with a leader to the feature point."""
    w = w or (1.9 + 1.55 * len(text))
    h = 3.2
    ax.plot([x, tx], [y, ty], c=K, lw=HAIR, zorder=5)
    ax.add_patch(Circle((x, y), 0.4, fc=K, ec="none", zorder=6))
    ax.add_patch(Rectangle((tx - w / 2, ty - h / 2), w, h, fc="white", ec=K, lw=THIN, zorder=6))
    ax.text(tx, ty - 0.1, text, fontsize=fs, ha="center", va="center", zorder=7, fontweight="bold")


def table(ax, x, ytop, colw, rows, rh=4.0, fs=5.0, aligns=None, header=True, title=None):
    if title:
        ax.text(x, ytop + 1.4, title, fontsize=fs + 1.2, fontweight="bold", va="bottom", zorder=5)
    W, n = sum(colw), len(rows)
    ax.add_patch(Rectangle((x, ytop - rh * n), W, rh * n, fill=False, lw=0.6, ec=K, zorder=4))
    if header:
        ax.add_patch(Rectangle((x, ytop - rh), W, rh, fc="#e6e9ee", ec=K, lw=0.6, zorder=3))
    for i in range(1, n):
        ax.plot([x, x + W], [ytop - rh * i] * 2, c=K, lw=0.25, zorder=4)
    cx = x
    for j, w in enumerate(colw):
        if j:
            ax.plot([cx, cx], [ytop, ytop - rh * n], c=K, lw=0.25, zorder=4)
        for i, r in enumerate(rows):
            al = (aligns[j] if aligns else "l") if not (header and i == 0) else "c"
            tx = cx + 1.0 if al == "l" else (cx + w / 2 if al == "c" else cx + w - 1.0)
            ax.text(tx, ytop - rh * (i + 0.5) - 0.1, str(r[j]), fontsize=fs, va="center", zorder=5,
                    ha={"l": "left", "c": "center", "r": "right"}[al],
                    fontweight="bold" if (header and i == 0) or j == 0 else "normal")
        cx += w
    return ytop - rh * n


def notes(ax, x, y, title, items, width=60, fs=5.2, lh=2.75):
    ax.text(x, y, title, fontsize=fs + 1.2, fontweight="bold", va="top"); y -= lh * 1.6
    for i, t in enumerate(items, 1):
        for k_, ln in enumerate(textwrap.wrap(t, width)):
            ax.text(x, y, f"{i}." if k_ == 0 else "", fontsize=fs, va="top")
            ax.text(x + 4.0, y, ln, fontsize=fs, va="top")
            y -= lh
        y -= lh * 0.25
    return y


def new_sheet():
    fig = plt.figure(figsize=(420 / 25.4, 297 / 25.4))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 420); ax.set_ylim(0, 297); ax.axis("off"); ax.set_aspect("equal")
    ax.add_patch(Rectangle((10, 10), 400, 277, fill=False, lw=0.9, ec=K))
    for i in range(1, 8):      # zone ticks
        ax.plot([10 + 50 * i] * 2, [10, 7], c=K, lw=HAIR); ax.plot([10 + 50 * i] * 2, [287, 290], c=K, lw=HAIR)
    for i, ch in enumerate("ABCDEF"):
        ax.text(7.5, 287 - 23 - 46 * i, ch, fontsize=5, ha="center", va="center")
    for i in range(8):
        ax.text(35 + 50 * i, 8.2, str(8 - i), fontsize=5, ha="center", va="center")
    return fig, ax


def first_angle_symbol(ax, x, y):
    ax.add_patch(plt.Polygon([(x, y - 2.2), (x + 7, y - 1.2), (x + 7, y + 1.2), (x, y + 2.2)], closed=True, fill=False, lw=THIN, ec=K, zorder=9))
    ax.add_patch(Circle((x + 11.5, y), 2.2, fill=False, lw=THIN, ec=K, zorder=9)); ax.add_patch(Circle((x + 11.5, y), 1.2, fill=False, lw=THIN, ec=K, zorder=9))
    ax.plot([x - 1.5, x + 15], [y, y], c=K, lw=HAIR, ls=(0, (6, 2, 1, 2)), zorder=9)


def title_block(ax, title, dwg_no, sheet, n_sheets, scale, material, tol="ISO 2768-c (concept)", date="20-12-2026",
                name="ADRIZA BANERJI", rev="A"):
    x, y, W, H = 280, 10, 130, 34
    ax.add_patch(Rectangle((x, y), W, H, fc="white", ec=K, lw=0.9, zorder=8))
    for yy in (y + 8.5, y + 17, y + 25.5):
        ax.plot([x, x + W], [yy, yy], c=K, lw=0.3, zorder=9)
    def cell(cx, cy, w, lab, val, big=False):
        ax.text(cx + 1.0, cy + 7.3, lab, fontsize=3.7, va="top", color="#444", zorder=9)
        ax.text(cx + 1.0, cy + 1.3, val, fontsize=7.4 if big else 5.6, va="bottom", fontweight="bold", zorder=9)
    def vline(cx, y0, y1):
        ax.plot([cx, cx], [y0, y1], c=K, lw=0.3, zorder=9)
    cell(x, y + 25.5, 86, "TITLE", title, big=True); vline(x + 96, y + 25.5, y + H)
    cell(x + 96, y + 25.5, 34, "PROJECT", "BRAKE POINT LAB · BPL-X1")
    cell(x, y + 17, 40, "DRAWN BY", name); vline(x + 40, y + 17, y + 25.5)
    cell(x + 40, y + 17, 26, "DATE", date); vline(x + 66, y + 17, y + 25.5)
    cell(x + 66, y + 17, 30, "DWG NO.", dwg_no); vline(x + 96, y + 17, y + 25.5)
    cell(x + 96, y + 17, 17, "REV", rev); vline(x + 113, y + 17, y + 25.5)
    cell(x + 113, y + 17, 17, "SHEET", f"{sheet} OF {n_sheets}")
    cell(x, y + 8.5, 26, "SCALE", scale); vline(x + 26, y + 8.5, y + 17)
    cell(x + 26, y + 8.5, 40, "UNITS", "mm"); vline(x + 46, y + 8.5, y + 17)
    cell(x + 46, y + 8.5, 50, "GENERAL TOLERANCE", tol); vline(x + 96, y + 8.5, y + 17)
    cell(x + 96, y + 8.5, 34, "PROJECTION", "FIRST ANGLE")
    cell(x, y, 96, "MATERIAL", material); vline(x + 96, y, y + 8.5)
    first_angle_symbol(ax, x + 106, y + 4.2)
