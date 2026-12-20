"""Draws the BPL-X1 A3 drawing set from bpl/design.py (the same geometry the MuJoCo model uses).

    python tools/drawings.py            writes runs/BPL-X1_drawing_set.pdf
"""
import os, sys, math, pickle
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt
from bpl import design as D
from bpl.model import CAR
from draw_engine import *

SC = 20
N_SHEETS = 4
P = D.parts()
mm = lambda v: f"{v * 1000:.0f}"
mm1 = lambda v: (f"{v * 1000:.1f}".rstrip("0").rstrip("."))


def get_views(cache=None):
    if cache and os.path.exists(cache):
        return pickle.load(open(cache, "rb"))
    out = {}
    for sname, pref in dict(all=None, bodywork=["body", "canopy", "spine", "pod_"]).items():
        sub = {k: v for k, v in P.items() if pref is None or any(k.startswith(p) for p in pref)}
        for vn in ("front", "plan", "left"):
            out[(sname, vn)] = render_view(sub, vn)
    return out


def bbox(names):
    V = np.vstack([P[k]["V"] for k in P if any(k.startswith(n) for n in names)])
    return V.min(0), V.max(0)


ALL_MIN, ALL_MAX = bbox([""])
TYRE_MIN, TYRE_MAX = bbox(["wheel_"])
X_CG = -D.WHEELBASE / 2 + D.WHEELBASE * (1 - CAR["rear_static"])
OX, OY_F, OY_P, OX_L = 168.0, 222.0, 140.0, 352.0     # paper positions of the origin in the three views


def place(ax, R, which, origin):
    """Front view, plan below it, view from the left on the right: first-angle arrangement."""
    o = np.array(origin, float)
    vf = View(ax, "front", R[(which, "front")], OX - o[0] * 50, OY_F + o[2] * 50, SC, origin)
    vp = View(ax, "plan", R[(which, "plan")], OX - o[0] * 50, OY_P - o[1] * 50, SC, origin)
    vl = View(ax, "left", R[(which, "left")], OX_L - o[1] * 50, OY_F + o[2] * 50, SC, origin)
    return vf, vp, vl


def ground(ax, v, x0, x1):
    y = v.p((0, 0, 0))[1]
    ax.plot([x0, x1], [y, y], c=K, lw=HAIR, zorder=2)
    for x in np.arange(x0, x1, 3.0):
        ax.plot([x, x - 1.6], [y, y - 1.6], c=K, lw=0.15, zorder=2)


def centre_line(ax, x0, y0, x1, y1):
    ax.plot([x0, x1], [y0, y1], c=K, lw=HAIR, ls=(0, (9, 2, 1.5, 2)), zorder=2)


# ------------------------------------------------------------------------------------------ sheet 1
def sheet1(R):
    fig, ax = new_sheet()
    O = (0, 0, 0)
    vf, vp, vl = place(ax, R, "all", O)
    for v in (vf, vp, vl):
        v.origin_mark()
    ground(ax, vf, vf.box[0] - 4, vf.box[2] + 4); ground(ax, vl, vl.box[0] - 3, vl.box[2] + 3)
    centre_line(ax, vp.box[0] - 4, OY_P, vp.box[2] + 4, OY_P); centre_line(ax, OX_L, OY_F - 2, OX_L, vl.box[3] + 3)
    vf.title("FRONT VIEW  (car seen from its left side)", "ORIGIN O: ground plane, centre line, mid-wheelbase.  +X forward (nose), +Z up", y=OY_F - 5)
    vp.title("PLAN  (first angle: seen from above, drawn below the front view)", "ORIGIN O as front view.  +X forward (nose), +Y to the car's left (bottom of this view)", y=vp.box[1] - 24)
    ax.text(OX_L, 284.5, "VIEW FROM LEFT  (nose-on)", fontsize=6.6, fontweight="bold", ha="center", va="top")
    ax.text(OX_L, 281.3, "ORIGIN O as front view.  +Y to the right of this view, +Z up", fontsize=5.0, ha="center", va="top")
    # ordinates: Z on the front view, X and Y on the plan
    zs = [0, D.FLOOR_Z[0], 0.300, D.R_WHEEL, 0.620, TYRE_MAX[2], 0.960, ALL_MAX[2]]
    ord_y(ax, [vf.p((0, 0, z))[1] for z in zs], [mm(z) for z in zs], vf.box[0] - 1, vf.box[0] - 13)
    ax.text(vf.box[0] - 13, vf.p((0, 0, ALL_MAX[2]))[1] + 5.5, "Z", fontsize=5.5, fontweight="bold", ha="center")
    xs = [ALL_MAX[0], 2.70, 1.70, 1.15, 0.75, 0.0, -0.95, -1.70, -2.30, ALL_MIN[0]]
    ord_x(ax, [vp.p((x, 0, 0))[0] for x in xs], [mm(x) for x in xs], vp.box[1] - 1, vp.box[1] - 13)
    ax.text(vp.box[0] - 6, vp.box[1] - 11, "X", fontsize=5.5, fontweight="bold", ha="center")
    ys = [-0.95, -D.TRACK_F / 2, -0.37, 0.0, 0.37, D.TRACK_F / 2, 0.95]
    ord_y(ax, [vp.p((0, y, 0))[1] for y in ys], [mm(y) for y in ys], vp.box[0] - 1, vp.box[0] - 13)
    ax.text(vp.box[0] - 13, vp.box[3] + 3.5, "Y", fontsize=5.5, fontweight="bold", ha="center")
    yr = [-TYRE_MAX[1], -D.TRACK_R / 2, -0.608, 0.608, D.TRACK_R / 2, TYRE_MAX[1]]
    ord_y(ax, [vp.p((0, y, 0))[1] for y in yr], [mm1(y) for y in yr], vp.box[2] + 1, vp.box[2] + 10, fs=4.7)
    # balloons: every BOM item is ballooned once, in the view that shows it
    top = 279.0
    fb = [(9, (2.60, 0.95, 0.27), 34), (1, (2.05, 0.15, 0.33), 62), (17, (1.80, 0.95, 0.62), 84), (2, (0.30, 0.27, 0.86), 150),
          (4, (-0.10, 0.80, 0.40), 172), (3, (-1.25, 0.12, 0.70), 226), (14, (-1.745, 0.012, 0.80), 246),
          (18, (-1.55, 0.97, 0.62), 262), (13, (-2.15, 0.62, 0.95), 284)]
    for it, pt, bx in fb:
        x, y = vf.p(pt); balloon(ax, x, y, bx, top, str(it))
    for it, pt, bx, by in [(16, (-2.335, 0.3, 0.30), 292, 236), (15, (-2.12, 0.45, 0.425), 296, 247)]:
        x, y = vf.p(pt); balloon(ax, x, y, bx, by, str(it))
    pb = [(8, (2.33, -0.60, 0.2), 60), (19, (1.80, -0.42, 0.4), 88), (5, (0.30, -0.745, 0.09), 150), (6, (-1.62, -0.42, 0.2), 236),
          (11, (-1.95, -0.30, 0.9), 256), (12, (-2.28, -0.20, 1.0), 276)]
    for it, pt, bx in pb:
        x, y = vp.p(pt); balloon(ax, x, y, bx, 197.5, str(it))
    for it, pt, bx in [(7, (2.6, 0.45, 0.10), 372), (10, (2.5, 0.07, 0.16), 388)]:
        x, y = vl.p(pt); balloon(ax, x, y, bx, 213, str(it))
    # CG
    for v in (vf, vp):
        x, y = v.p((X_CG, 0, CAR["h_cg"]))
        ax.add_patch(Circle((x, y), 1.1, fc="white", ec=K, lw=THIN, zorder=7))
        ax.plot([x - 1.1, x + 1.1], [y, y], c=K, lw=HAIR, zorder=8); ax.plot([x, x], [y - 1.1, y + 1.1], c=K, lw=HAIR, zorder=8)
    x, y = vf.p((X_CG, 0, CAR["h_cg"])); ax.text(x + 2.0, y + 1.6, "CG", fontsize=4.6, fontweight="bold", zorder=8)
    bom = [["ITEM", "PART", "QTY", "MATERIAL (assumed)"],
           [1, "Main body: nose, cell, tail", 1, "CFRP sandwich"], [2, "Canopy, closed", 1, "Polycarbonate"],
           [3, "Spine cover", 1, "CFRP"], [4, "Sidepod", 2, "CFRP"], [5, "Floor", 1, "CFRP"], [6, "Diffuser", 1, "CFRP"],
           [7, "Front wing main plane", 1, "CFRP"], [8, "Front wing flap, active", 1, "CFRP"],
           [9, "Front wing endplate", 2, "CFRP"], [10, "Front wing pylon", 2, "CFRP"],
           [11, "Rear wing main plane", 1, "CFRP"], [12, "Rear wing flap, active", 1, "CFRP"],
           [13, "Rear wing endplate", 2, "CFRP"], [14, "Rear wing pylon", 1, "CFRP"], [15, "Beam wing", 1, "CFRP"],
           [16, "Rear light bar", 1, "PMMA lens, LED"], [17, "Front wheel and tyre 720 x 280", 2, "Mg rim, rubber"],
           [18, "Rear wheel and tyre 720 x 375", 2, "Mg rim, rubber"], [19, "Suspension link", 20, "CFRP tube"]]
    table(ax, 312, 196, [8, 47, 8, 33], bom, rh=3.75, fs=4.8, aligns=["c", "l", "c", "l"], title="BILL OF MATERIALS")
    L, W, H = ALL_MAX[0] - ALL_MIN[0], 2 * TYRE_MAX[1], ALL_MAX[2]
    notes(ax, 312, 113, "KEY DATA", [
        f"Overall {mm(L)} long x {mm(W)} wide (over rear tyres) x {mm(H)} high.",
        f"Wheelbase {mm(D.WHEELBASE)}. Track {mm(D.TRACK_F)} front, {mm(D.TRACK_R)} rear.",
        f"Mass {CAR['mass']:.0f} kg without fuel. CG at X {mm(X_CG)}, Y 0, Z {mm(CAR['h_cg'])} ({CAR['rear_static'] * 100:.0f} % rear).",
        "Active aero: front flap 18 deg, rear flap 22 deg (sheet 3)."], width=58, fs=4.9)
    notes(ax, 16, 58, "NOTES", [
        "All dimensions in mm. Ordinate dimensions are measured from origin O. Z ordinates are on the front view, X and Y ordinates on the plan.",
        "Concept design. Every dimension is the designer's concept value, sized near the public 2026 single-seater envelope. Nothing is checked by structural analysis or CFD.",
        "This drawing is generated from bpl/design.py, the same geometry file that builds the MuJoCo model, so drawing and simulation cannot drift apart.",
        "Hidden detail is omitted. Wheels are drawn at static ride height with zero steer. Suspension links are shown as straight tubes.",
        "BOM materials are assumed for the concept and are not used by the simulation. Mass and CG are the values the simulation uses.",
        "Sheet 2 defines the body surfaces. Sheet 3 defines wings, hard points and the simulation interface. Sheet 4 shows the model and its measured results."],
          width=150, fs=5.0)
    title_block(ax, "BPL-X1 GENERAL ARRANGEMENT", "BPL-X1-001", 1, N_SHEETS, "1 : 20", "SEE BOM")
    return fig


# ------------------------------------------------------------------------------------------ sheet 2
def tag_row(ax, pts, labels, y_row, gap=6.6, x_shift=0.0):
    xs = spread([p[0] + x_shift for p in pts], gap)
    for (x, y), tx, lab in zip(pts, xs, labels):
        tag(ax, x, y, tx, y_row, lab)


def sheet2(R):
    fig, ax = new_sheet()
    lo, hi = bbox(["body"])
    O1 = tuple((lo + hi) / 2)                     # origin at the centre of the main body, as modelled
    vf, vp, vl = place(ax, R, "bodywork", O1)
    for v in (vf, vp, vl):
        v.origin_mark()
    centre_line(ax, vp.box[0] - 4, vp.oy, vp.box[2] + 4, vp.oy); centre_line(ax, vl.ox, vl.box[1] - 3, vl.ox, vl.box[3] + 3)
    o_txt = f"ORIGIN O1: centre of main body B1 (vehicle datum O is at X {mm(-O1[0])}, Y 0, Z {mm(-O1[2])} from O1)."
    vf.title("FRONT VIEW  (bodywork seen from its left side)", o_txt + "  +X forward, +Z up", y=205)
    vp.title("PLAN  (first angle)", "ORIGIN O1 as front view.  +X forward, +Y to the car's left (bottom of this view)", y=66)
    ax.text(OX_L, 284.5, "VIEW FROM LEFT  (nose-on)", fontsize=6.6, fontweight="bold", ha="center", va="top")
    ax.text(OX_L, 281.3, "ORIGIN O1 as front view.  +Y to the right of this view, +Z up", fontsize=5.0, ha="center", va="top")
    rel = lambda p: np.array(p, float) - np.array(O1)
    # body stations: line across the section in the front view, tag below
    pts, labs, rowsA = [], [], [["TAG", "X", "Y", "Z", "WIDTH", "HEIGHT", "SHOULDER Z"]]
    for i, (x, w, zb, zt, zs) in enumerate(D.BODY_STATIONS, 1):
        p0, p1 = vf.p((x, 0, zb)), vf.p((x, 0, zt))
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]], c=K, lw=HAIR, ls=(0, (4, 1.5)), zorder=4)
        pts.append(p0); labs.append(f"S{i}")
        c = rel((x, 0, (zb + zt) / 2))
        rowsA.append([f"S{i}", mm(c[0]), "0", mm1(c[2]), mm(2 * w), mm(zt - zb), mm(zs - O1[2])])
    tag_row(ax, pts, labs, 213.5, gap=7.2)
    pts, labs = [], []
    rowsB, rowsC = [["TAG", "X", "Y", "Z", "WIDTH", "HEIGHT", "SHOULDER Z"]], [["TAG", "X", "Y", "Z", "WIDTH", "HEIGHT", "SHOULDER Z"]]
    for pre, st, rows in (("C", D.CANOPY_STATIONS, rowsB), ("P", D.SPINE_STATIONS, rowsC)):
        for i, (x, w, zb, zt) in enumerate(st, 1):
            pts.append(vf.p((x, 0, zt))); labs.append(f"{pre}{i}")
            c = rel((x, 0, (zb + zt) / 2))
            rows.append([f"{pre}{i}", mm(c[0]), "0", mm1(c[2]), mm(2 * w), mm(zt - zb), "none"])
    tag_row(ax, pts, labs, 278.0, gap=7.2)
    pts, labs, rowsD = [], [], [["TAG", "X", "Y", "Z", "WIDTH", "HEIGHT", "SHOULDER Z"]]
    for i, (x, w, zb, zt, y0) in enumerate(D.POD_STATIONS, 1):
        pa, pb = vp.p((x, y0 - w, 0)), vp.p((x, y0 + w, 0))
        ax.plot([pa[0], pb[0]], [pa[1], pb[1]], c=K, lw=HAIR, ls=(0, (4, 1.5)), zorder=4)
        pts.append(pb); labs.append(f"D{i}")
        c = rel((x, y0, (zb + zt) / 2))
        rowsD.append([f"D{i}", mm(c[0]), mm(c[1]), mm1(c[2]), mm(2 * w), mm(zt - zb), "none"])
    tag_row(ax, pts, labs, 93.5, gap=7.2)
    # ordinates from O1
    zs_ = [0.08, 0.30, O1[2], 0.62, 0.96]
    ord_y(ax, [vf.p((0, 0, z))[1] for z in zs_], [mm(z - O1[2]) for z in zs_], vf.box[0] - 1, vf.box[0] - 13)
    ax.text(vf.box[0] - 13, vf.p((0, 0, 0.96))[1] + 4.5, "Z", fontsize=5.5, fontweight="bold", ha="center")
    xs_ = [2.70, 1.15, 0.75, O1[0], -0.95, -1.70, -2.30]
    ord_x(ax, [vp.p((x, 0, 0))[0] for x in xs_], [mm(x - O1[0]) for x in xs_], 88.5, 78)
    ax.text(vp.box[0] - 6, 80, "X", fontsize=5.5, fontweight="bold", ha="center")
    ys_ = [-0.80, -0.37, 0.0, 0.37, 0.80]
    ord_y(ax, [vp.p((0, y, 0))[1] for y in ys_], [mm(y) for y in ys_], vp.box[0] - 1, vp.box[0] - 13)
    ax.text(vp.box[0] - 13, vp.box[3] + 3.5, "Y", fontsize=5.5, fontweight="bold", ha="center")
    # body labels in the views
    for name, pt, dx, dy in (("B1 MAIN BODY", (1.55, 0.2, 0.36), 0, 0), ("B2 CANOPY", (0.15, 0.27, 0.78), 0, 0),
                             ("B3 SPINE", (-1.35, 0.1, 0.60), 0, 0), ("B4 SIDEPOD (LEFT)", (-0.25, 0.8, 0.33), 0, 0)):
        x, y = vf.p(pt); ax.text(x, y, name, fontsize=4.8, fontweight="bold", ha="center", va="center", zorder=7,
                                 bbox=dict(fc="white", ec="none", pad=0.6))
    x, y = vp.p((-0.25, -0.56, 0)); ax.text(x, y, "B4 SIDEPOD (RIGHT, MIRROR OF LEFT)", fontsize=4.6, fontweight="bold", ha="center", va="center", zorder=7, bbox=dict(fc="white", ec="none", pad=0.6))
    x, y = vp.p((-0.25, 0.56, 0)); ax.text(x, y, "B4 SIDEPOD (LEFT)", fontsize=4.6, fontweight="bold", ha="center", va="center", zorder=7, bbox=dict(fc="white", ec="none", pad=0.6))
    # shoulder shelf callout
    x, y = vf.p((0.9, 0.3, 0.30)); tx, ty = vf.p((1.75, 0, 0.60))
    ax.annotate("SHOULDER SHELF: flat step, horizontal,\n9 % of local width each side", xy=(x, y), xytext=(tx - 24, ty + 6), fontsize=4.6,
                arrowprops=dict(arrowstyle="-|>", lw=HAIR, color=K), zorder=7, ha="center", bbox=dict(fc="white", ec="none", pad=0.5))
    cw = [9, 14, 12, 14, 15, 15, 21]
    al = ["c", "r", "r", "r", "r", "r", "c"]
    y = table(ax, 306, 212, cw, rowsA, rh=3.5, fs=4.7, aligns=al, title="B1 MAIN BODY STATIONS  (section centre from O1)")
    y = table(ax, 306, y - 6.5, cw, rowsB, rh=3.5, fs=4.7, aligns=al, title="B2 CANOPY STATIONS")
    y = table(ax, 306, y - 6.5, cw, rowsC, rh=3.5, fs=4.7, aligns=al, title="B3 SPINE STATIONS")
    y = table(ax, 306, y - 6.5, cw, rowsD, rh=3.5, fs=4.7, aligns=al, title="B4 SIDEPOD STATIONS  (left; right pod: Y sign reversed)")
    notes(ax, 16, 58, "SURFACE DEFINITION AND NOTES", [
        "Each tagged station is one cross-section in a plane normal to X. The table gives the centre point of the section from origin O1, and its full width and height. X, Y, Z in mm.",
        f"B1 section: below the shoulder, a superellipse |y/a|^n + |z/b|^n = 1 with n = {D.N_LOWER:g}, a = half width, b = shoulder Z minus section bottom. Above the shoulder, the same law with n = {D.N_UPPER:g}, a = {D.SHELF_K:g} x half width, b = section top minus shoulder Z.",
        "B2 and B3 sections: one superellipse, n = 2.2. B4 sections: one superellipse, n = 3. Section centre is the table point; a = width / 2, b = height / 2.",
        "Between stations each of the section values (width, bottom, top, shoulder, Y centre) follows a monotone cubic (PCHIP) in X, so the surface passes exactly through every station.",
        "Bodies are closed solids with flat end caps at the first and last station. No shell, wall thickness, fillet or removed face is applied in this model: add them in CAD when the laminate is designed.",
        "B2 and B3 pass into B1 and into each other; trim at the intersection. D1 is the flat sidepod inlet face. Concept values, not checked by analysis."],
          width=158, fs=4.9)
    title_block(ax, "BPL-X1 BODY SURFACES", "BPL-X1-002", 2, N_SHEETS, "1 : 20", "CFRP (B1, B3, B4), POLYCARBONATE (B2), ASSUMED")
    return fig


# ------------------------------------------------------------------------------------------ sheet 3
LINK_T = dict(front=[0.35, 0.35, 0.65, 0.65, 0.5], rear=[0.35, 0.65, 0.65, 0.85, 0.5])


def sheet3(R):
    fig, ax = new_sheet()
    vf, vp, vl = place(ax, R, "all", (0, 0, 0))
    for v in (vf, vp, vl):
        v.origin_mark()
    ground(ax, vf, vf.box[0] - 4, vf.box[2] + 4); ground(ax, vl, vl.box[0] - 3, vl.box[2] + 3)
    centre_line(ax, vp.box[0] - 4, OY_P, vp.box[2] + 4, OY_P); centre_line(ax, OX_L, OY_F - 2, OX_L, vl.box[3] + 3)
    vf.title("FRONT VIEW  (car seen from its left side)", "ORIGIN O: ground plane, centre line, mid-wheelbase.  +X forward (nose), +Z up", y=OY_F - 5)
    vp.title("PLAN  (first angle)", "ORIGIN O as front view.  +X forward (nose), +Y to the car's left (bottom of this view)", y=74)
    ax.text(OX_L, 284.5, "VIEW FROM LEFT  (nose-on)", fontsize=6.6, fontweight="bold", ha="center", va="top")
    ax.text(OX_L, 281.3, "ORIGIN O as front view.  +Y to the right of this view, +Z up", fontsize=5.0, ha="center", va="top")
    W = D.WINGS
    wnames = [("W1", "fw_main", "Front wing main plane"), ("W2", "fw_flap", "Front wing flap"), ("W3", "rw_main", "Rear wing main plane"),
              ("W4", "rw_flap", "Rear wing flap"), ("W5", "beam", "Beam wing")]
    rowsW = [["TAG", "PART", "X", "Y", "Z", "CHORD", "SPAN", "THICK.", "CAMBER", "INCID.", "ACTIVE TRAVEL"]]
    for t, k, nm in wnames:
        w = W[k]
        rowsW.append([t, nm, mm(w["le"][0]), "0", mm(w["le"][2]), mm(w["chord"]), mm(w["span"]), f"{w['thick'] * 100:.0f} %",
                      f"{w['camber'] * 100:.0f} %", f"{w['aoa']:.0f} deg", f"{D.ACTIVE[k]:.0f} deg" if k in D.ACTIVE else "fixed"])
    B = D.BOXES
    bnames = [("E1", "fw_ep_l", "Front wing endplate, left"), ("E2", "fw_pyl_l", "Front wing pylon, left"), ("E3", "rw_ep_l", "Rear wing endplate, left"),
              ("E4", "rw_pylon", "Rear wing pylon"), ("E5", "diffuser", "Diffuser"), ("E6", "light_bar", "Rear light bar")]
    rowsE = [["TAG", "PART", "X", "Y", "Z", "L x W x H", "PITCH"]]
    for t, k, nm in bnames:
        c, h, p = B[k]
        rowsE.append([t, nm, mm(c[0]), mm(c[1]), mm(c[2]), f"{mm(2 * h[0])} x {mm(2 * h[1])} x {mm(2 * h[2])}", f"{p:.0f} deg"])
    # tags in the front view: front group to the left, rear group to the right
    for t, pt, ty in (("W1", W["fw_main"]["le"], 240.0), ("W2", W["fw_flap"]["le"], 247.0)):
        x, y = vf.p(pt); tag(ax, x, y, 20.0, ty, t)
    rear = [("W4", W["rw_flap"]["le"]), ("W3", W["rw_main"]["le"]), ("E4", B["rw_pylon"][0]), ("W5", W["beam"]["le"]),
            ("E6", B["light_bar"][0]), ("E5", B["diffuser"][0])]
    for (t, pt), ty in zip(rear, (277.0, 270.0, 261.0, 249.0, 240.0, 231.0)):
        x, y = vf.p(pt); tag(ax, x, y, 297.5, ty, t)
    # tags in the plan
    for t, pt, tx, ty in (("E1", B["fw_ep_l"][0], 28.0, 84.0), ("E2", B["fw_pyl_l"][0], 20.0, 126.0), ("E3", B["rw_ep_l"][0], 291.0, 99.0)):
        x, y = vp.p(pt); tag(ax, x, y, tx, ty, t)
    wc = D.wheel_centres()
    rowsWC = [["TAG", "WHEEL", "X", "Y", "Z", "DIA x WIDTH"],
              ["WC1", "Front left", mm(wc["fl"][0]), mm(wc["fl"][1]), mm(wc["fl"][2]), f"{mm(2 * D.R_WHEEL)} x {mm(D.W_FRONT)}"],
              ["WC2", "Rear left", mm(wc["rl"][0]), mm(wc["rl"][1]), mm(wc["rl"][2]), f"{mm(2 * D.R_WHEEL)} x {mm(D.W_REAR)}"]]
    x, y = vp.p(wc["fl"]); tag(ax, x, y, 52.0, 84.0, "WC1", w=7.5)
    x, y = vp.p(wc["rl"]); tag(ax, x, y, 272.0, 84.0, "WC2", w=7.5)
    hp = [h for h in D.hardpoints() if " L " in h[0]]
    rowsH = [["TAG", "LINK", "Xi", "Yi", "Zi", "Xo", "Yo", "Zo", "LENGTH"]]
    for grp, axle, x_shift in ((hp[:5], "front", 0.0), (hp[5:], "rear", 0.0)):
        pts, labs = [], []
        for j, (name, pi, po) in enumerate(grp):
            n = len(rowsH)
            pi, po = np.array(pi), np.array(po)
            pts.append(vp.p(pi + LINK_T[axle][j] * (po - pi))); labs.append(f"H{n}")
            rowsH.append([f"H{n}", name.replace(" L ", " ").capitalize(), mm(pi[0]), mm(pi[1]), mm(pi[2]), mm(po[0]), mm(po[1]), mm(po[2]),
                          mm1(np.linalg.norm(po - pi))])
        tag_row(ax, pts, labs, 86.5 if axle == "front" else 86.5, gap=7.0, x_shift=4.0 if axle == "front" else -14.0)
    # flap travel callouts
    x, y = vf.p((-2.27, 0, 1.02)); ax.annotate("ACTIVE FLAP: rotates 22 deg nose-down\nabout its own spanwise axis (straight mode)", xy=(x, y), xytext=(232, 283.0), fontsize=4.5,
                                             ha="center", va="center", arrowprops=dict(arrowstyle="-|>", lw=HAIR, color=K), zorder=7)
    x, y = vf.p((2.34, 0, 0.22)); ax.annotate("ACTIVE FLAP: rotates 18 deg\n(straight mode)", xy=(x, y), xytext=(62, 262.0), fontsize=4.5,
                                            ha="center", va="center", arrowprops=dict(arrowstyle="-|>", lw=HAIR, color=K), zorder=7)
    x, y = vf.p((X_CG, 0, CAR["h_cg"]))
    ax.add_patch(Circle((x, y), 1.1, fc="white", ec=K, lw=THIN, zorder=7)); ax.plot([x - 1.1, x + 1.1], [y, y], c=K, lw=HAIR, zorder=8); ax.plot([x, x], [y - 1.1, y + 1.1], c=K, lw=HAIR, zorder=8)
    ax.text(x + 2.0, y + 1.6, "CG", fontsize=4.6, fontweight="bold", zorder=8)
    from bpl.sim import aero_coeffs, STRAIGHT_MODE, P_ICE, P_ERS, default_setup
    cla, cda = aero_coeffs(default_setup()["wing"])
    C = CAR
    sim_rows = [["SIMULATION INTERFACE (MuJoCo model)", "VALUE"],
                ["Mass without fuel / default fuel", f"{C['mass']:.0f} kg / 30 kg"],
                ["CG from O (X, Y, Z)", f"{mm(X_CG)}, 0, {mm(C['h_cg'])}"],
                ["Static weight on rear axle", f"{C['rear_static'] * 100:.0f} %"],
                ["Unsprung mass per corner, front / rear", f"{C['m_unsprung_f']:.0f} / {C['m_unsprung_r']:.0f} kg"],
                ["Wheel rate, front / rear", f"{C['k_f'] / 1e3:.0f} / {C['k_r'] / 1e3:.0f} N/mm"],
                ["Damping, front / rear", f"{C['c_f'] / 1e3:.1f} / {C['c_r'] / 1e3:.1f} N s/mm"],
                ["Suspension joint: slide along Z", "-45 to +50 mm"],
                ["Steer joint: hinge about Z, at the wheel", f"+/- {math.degrees(C['steer_max']):.1f} deg command"],
                ["Wheel joint: hinge about Y", "free, driven by torque"],
                ["Tyre: sphere contact, peak friction", "1.70"],
                ["Downforce / drag area, wing level 6", f"{cla:.2f} / {cda:.2f} m2"],
                ["Straight mode scale, downforce / drag", f"{STRAIGHT_MODE['cla_scale']:.2f} / {STRAIGHT_MODE['cda_scale']:.2f}"],
                ["Engine / electric motor power", f"{P_ICE / 1e3:.0f} / {P_ERS / 1e3:.0f} kW"],
                ["Physics step / control step", "1 ms / 5 ms"]]
    y = table(ax, 306, 211, [8, 23, 11, 9, 9, 11, 9, 9, 12], rowsH, rh=3.5, fs=4.6, aligns=["c", "l"] + ["r"] * 7,
              title="SUSPENSION LINKS, LEFT SIDE  (i = inner, on body; o = outer, at upright)")
    y = table(ax, 306, y - 6.5, [9, 26, 14, 12, 12, 28], rowsWC, rh=3.5, fs=4.6, aligns=["c", "l", "r", "r", "r", "c"], title="WHEEL CENTRES, LEFT SIDE")
    y = table(ax, 306, y - 6.5, [63, 38], sim_rows, rh=3.5, fs=4.6, aligns=["l", "l"])
    yb = table(ax, 16, 56, [8, 31, 11, 7, 9, 11, 11, 11, 12, 11, 17], rowsW, rh=3.6, fs=4.7, aligns=["c", "l"] + ["r"] * 5 + ["c"] * 4,
               title="WING ELEMENTS  (X, Y, Z = centre of the leading edge, from O)")
    table(ax, 159, 56, [8, 34, 11, 9, 9, 27, 11], rowsE, rh=3.6, fs=4.7, aligns=["c", "l", "r", "r", "r", "c", "c"],
          title="PLATES AND BARS  (X, Y, Z = centre of the part, from O)")
    notes(ax, 16, yb - 3.2, "NOTES", [
        "Right-hand parts and links mirror the left: Y sign reversed. Every tag in these tables is marked in a view on this sheet. Links are 24 mm tubes (pushrods 20 mm).",
        "Wing section: NACA four-digit thickness form on a parabolic camber line, used inverted. Incidence is measured about the leading edge, nose-down positive. Aero forces in the simulation come from the coefficients in the interface table, not from these surfaces. Concept values."],
          width=165, fs=4.7, lh=2.55)
    title_block(ax, "BPL-X1 AERO, HARD POINTS, SIM INTERFACE", "BPL-X1-003", 3, N_SHEETS, "1 : 20", "SEE SHEET 1 BOM")
    return fig


# ------------------------------------------------------------------------------------------ sheet 4
def sheet4(R):
    import csv, json
    from PIL import Image
    from bpl.paths import RUNS_DIR
    fig, ax = new_sheet()
    ax.text(16, 281, "BPL-X1 IN THE MUJOCO MODEL", fontsize=8, fontweight="bold", va="top")
    ax.text(16, 276.4, "Rendered from the simulation model that sheets 1 to 3 define. Not to scale.", fontsize=5.2, va="top")
    for name, x0 in (("front", 16), ("rear", 214)):
        p = os.path.join(RUNS_DIR, f"render_{name}.png")
        if os.path.exists(p):
            im = Image.open(p)
            w, h = im.size
            im = im.crop((int(w * 0.14), int(h * 0.22), int(w * 0.86), int(h * 0.92)))
            hh = 190 * im.size[1] / im.size[0]
            ax.imshow(np.asarray(im), extent=(x0, x0 + 190, 271 - hh, 271), zorder=3, aspect="auto")
            ax.add_patch(Rectangle((x0, 271 - hh), 190, hh, fill=False, lw=0.5, ec=K, zorder=4))
            ax.text(x0, 271 - hh - 2.2, "VIEW A: front left" if name == "front" else "VIEW B: rear left", fontsize=5.2, fontweight="bold", va="top")
    def load(tag):
        p = os.path.join(RUNS_DIR, f"{tag}_lap.csv")
        if not os.path.exists(p):
            return None
        return np.array([[float(v) for v in r] for r in list(csv.reader(open(p)))[1:]])
    res = {t: json.load(open(os.path.join(RUNS_DIR, f"{t}_result.json"))) for t in ("bc", "ppo")
           if os.path.exists(os.path.join(RUNS_DIR, f"{t}_result.json"))}
    from bpl.sim import VehicleSim
    from bpl.autopilot import run_lap
    sim = VehicleSim(); auto = run_lap(sim, laps=1); at = np.array(auto["trace"])
    x0, y0, w, h = 28, 62, 250, 78
    s_plan = sim.line["s"] * sim.track.length / sim.line["length"]
    Lm = sim.track.length
    fx = lambda s: x0 + np.asarray(s) / Lm * w
    fy = lambda v: y0 + (np.asarray(v) * 3.6 - 80) / 260 * h
    ax.add_patch(Rectangle((x0, y0), w, h, fill=False, lw=0.6, ec=K, zorder=4))
    for v in range(100, 340, 50):
        ax.plot([x0, x0 + w], [fy(v / 3.6)] * 2, c="#bbbbbb", lw=0.2, zorder=2); ax.text(x0 - 1.5, fy(v / 3.6), str(v), fontsize=4.8, ha="right", va="center")
    for s in range(0, 4000, 500):
        ax.plot([fx(s)] * 2, [y0, y0 - 1.2], c=K, lw=0.3); ax.text(fx(s), y0 - 2, str(s), fontsize=4.8, ha="center", va="top")
    ax.text(x0 + w / 2, y0 - 6.5, "distance along the lap, m", fontsize=5.2, ha="center", va="top")
    ax.text(x0 - 9, y0 + h / 2, "speed, km/h", fontsize=5.2, rotation=90, ha="center", va="center")
    ax.plot(fx(s_plan), fy(sim.qss["v"]), c="#888888", lw=0.7, ls=(0, (4, 2)), zorder=5, label=f"plan (quasi-steady-state)  {sim.qss['lap_time']:.2f} s")
    ax.plot(fx(at[:, 0]), fy(at[:, 1]), c="#1f4e79", lw=0.8, zorder=6, label=f"rule-based autopilot  {auto['lap_time']:.2f} s")
    cols = dict(bc="#c8102e", ppo="#e07a10")
    names = dict(bc="learned driver, imitation only", ppo="learned driver, imitation + PPO")
    for t in ("bc", "ppo"):
        tr = load(t)
        if tr is not None and res.get(t, {}).get("lap_time"):
            ax.plot(fx(tr[:, 0]), fy(tr[:, 1]), c=cols[t], lw=0.8, zorder=7, label=f"{names[t]}  {res[t]['lap_time']:.2f} s")
    ax.legend(loc="lower left", bbox_to_anchor=(x0 + 3, y0 + 2), bbox_transform=ax.transData, fontsize=5.2, frameon=True, framealpha=1, edgecolor=K, fancybox=False)
    ax.text(x0, y0 + h + 2, "ONE FLYING LAP, SAME START, SAME CAR, SAME BATTERY RULES", fontsize=6.2, fontweight="bold", va="bottom")
    rows = [["MEASURED IN SIMULATION", "VALUE"],
            ["Circuit length", f"{Lm:.0f} m"],
            ["Planned lap, quasi-steady-state", f"{sim.qss['lap_time']:.2f} s"],
            ["Rule-based autopilot lap", f"{auto['lap_time']:.2f} s"],
            ["Autopilot top / slowest corner speed", f"{auto['v_max']:.0f} / {auto['v_min']:.0f} km/h"],
            ["Autopilot max error from racing line", f"{auto['max_line_error']:.2f} m"]]
    for t in ("bc", "ppo"):
        if t in res:
            r = res[t]
            lap = f"{r['lap_time']:.2f} s, {'valid' if r['valid'] else 'track limits exceeded'}" if r.get("lap_time") else "did not finish the lap"
            rows.append([names[t].capitalize() + " lap", lap])
            if r.get("lap_time"):
                rows.append(["   top / slowest corner speed", f"{r['v_max']:.0f} / {r['v_min']:.0f} km/h"])
                rows.append(["   battery at start / end of lap", f"{r['battery_start_end'][0] * 100:.1f} / {r['battery_start_end'][1] * 100:.1f} %"])
    extra = os.path.join(RUNS_DIR, "results_extra.json")
    if os.path.exists(extra):
        rows += json.load(open(extra))
    yb = table(ax, 300, 140, [66, 40], rows, rh=3.9, fs=4.9, aligns=["l", "l"])
    notes(ax, 16, 46, "NOTES", [
        "All values are simulation results from this model. No hardware exists. Aero coefficients, tyre grip and suspension rates are engineering estimates.",
        "The learned driver is a 2 x 128 neural network at 20 Hz. It sees the same planned line and planned speeds as the autopilot. Training steps: tools/train_bc.py, then tools/train_rl.py --resume, then tools/eval_rl.py.",
        "The body in these views is visual only: contact is by four tyre spheres and the floor plank, and aero forces come from coefficients (sheet 3)."],
          width=150, fs=5.0)
    title_block(ax, "BPL-X1 MODEL AND MEASURED RESULTS", "BPL-X1-004", 4, N_SHEETS, "NOT TO SCALE", "NOT APPLICABLE")
    return fig


if __name__ == "__main__":
    cache = sys.argv[1] if len(sys.argv) > 1 else None
    R = get_views(cache)
    from bpl.paths import RUNS_DIR
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(RUNS_DIR, "BPL-X1_drawing_set.pdf")
    only = [int(a) for a in sys.argv[3:]] or None
    sheets = [g for n, g in globals().items() if n.startswith("sheet") and callable(g)]
    with PdfPages(out) as pdf:
        for i, fn in enumerate(sorted(sheets, key=lambda f: f.__name__), 1):
            if only and i not in only:
                continue
            fig = fn(R); pdf.savefig(fig); 
            fig.savefig(out.replace(".pdf", f"_s{i}.png"), dpi=130); plt.close(fig)
    print("wrote", out)
