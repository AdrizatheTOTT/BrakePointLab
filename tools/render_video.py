"""Render an autopilot lap to an MP4 straight from MuJoCo (no screen recording needed).

    pip install "imageio[ffmpeg]"
    python tools/render_video.py                         one flying lap, 1280x720, camera cuts, telemetry overlay
    python tools/render_video.py --size 1920x1080 --out lap.mp4 --wing 8

Runs offline (not real time), so it works on any machine.
"""
import argparse, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import imageio.v2 as imageio
from PIL import Image, ImageDraw, ImageFont
from bpl.server import App
from bpl.paths import UI_DIR, RUNS_DIR

ap = argparse.ArgumentParser()
ap.add_argument("--size", default="1280x720")
ap.add_argument("--fps", type=int, default=25)
ap.add_argument("--out", default=os.path.join(RUNS_DIR, "autopilot_lap.mp4"))
ap.add_argument("--wing", type=float, default=None)
ap.add_argument("--seconds", type=float, default=0, help="stop early (0 = full lap)")
ap.add_argument("--shadows", action="store_true")
a = ap.parse_args()
W, H = (int(v) for v in a.size.lower().split("x"))
app = App(width=W, height=H, render=True, shadows=a.shadows)
S = app.sim
if a.wing:
    S.apply_setup(wing=a.wing)
app._init_renderer()
app._pil = False                      # we want raw frames, not JPEG
n = S.track.n
start = (n - int(150 / S.track.ds)) % n
S.reset(station=start, speed=float(S.qss["v"][start]) * 0.9, on_line=True)
app.mode = "auto"
ticks = int(round(200 / a.fps))


def font(name, size):
    try:
        return ImageFont.truetype(os.path.join(UI_DIR, "fonts", name), size)   # woff2 is not readable by PIL
    except Exception:
        for cand in ("DejaVuSans-Bold.ttf", "arialbd.ttf", "Arial Bold.ttf"):
            try:
                return ImageFont.truetype(cand, size)
            except Exception:
                continue
        return ImageFont.load_default()


k = H / 720
F_big, F_med, F_small = font("x", int(64 * k)), font("x", int(24 * k)), font("x", int(16 * k))
cuts = [("chase", 9), ("tv", 7), ("onboard", 8), ("chase", 8), ("tv", 7), ("rear_wing", 5), ("nose", 5)]
writer = imageio.get_writer(a.out, fps=a.fps, codec="libx264", quality=8, macro_block_size=None)
frame, t_cut, ci = 0, 0.0, 0
app.camera = cuts[0][0]
while True:
    for _ in range(ticks):
        app.tick(0.005)
    t = frame / a.fps
    if t - t_cut > cuts[ci][1]:
        ci = (ci + 1) % len(cuts)
        t_cut = t
        app.camera = cuts[ci][0]
        app._cam_az = None
    app._set_camera()
    app.renderer.update_scene(S.d, app.cam, app.opt)
    import mujoco
    for g in app._g_blob:
        S.m.geom_rgba[g, 3] = 0.0 if a.shadows else app._blob_a[g]
    app.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 1 if a.shadows else 0
    app._overlays()
    img = Image.fromarray(app.renderer.render())
    d = ImageDraw.Draw(img, "RGBA")
    m = int(28 * k)
    d.rectangle([m, H - m - int(120 * k), m + int(420 * k), H - m], fill=(10, 12, 14, 170))
    d.text((m + int(16 * k), H - m - int(112 * k)), f"{S.speed * 3.6:3.0f}", font=F_big, fill=(255, 255, 255, 255))
    d.text((m + int(150 * k), H - m - int(62 * k)), "km/h", font=F_small, fill=(190, 198, 208, 255))
    bx = m + int(215 * k)
    for j, (val, col) in enumerate(((S.ctrl["throttle"], (70, 192, 134, 255)), (S.ctrl["brake"], (229, 72, 77, 255)))):
        x0 = bx + j * int(22 * k)
        d.rectangle([x0, H - m - int(104 * k), x0 + int(14 * k), H - m - int(16 * k)], outline=(255, 255, 255, 90))
        hh = int(88 * k * val)
        d.rectangle([x0, H - m - int(16 * k) - hh, x0 + int(14 * k), H - m - int(16 * k)], fill=col)
    d.text((bx + int(52 * k), H - m - int(104 * k)), f"{S.ay / 9.81:+.1f} g lat", font=F_small, fill=(217, 178, 60, 255))
    d.text((bx + int(52 * k), H - m - int(80 * k)), f"{S.ax / 9.81:+.1f} g long", font=F_small, fill=(190, 198, 208, 255))
    d.text((bx + int(52 * k), H - m - int(56 * k)), f"ERS {S.ers_kw:+.0f} kW", font=F_small, fill=(169, 139, 245, 255))
    d.text((bx + int(52 * k), H - m - int(32 * k)), "wings open" if S.straight_open > 0.5 else "wings closed", font=F_small,
           fill=(111, 177, 255, 255) if S.straight_open > 0.5 else (140, 150, 160, 255))
    lt = S.lap_time if not S._partial else 0.0
    d.rectangle([W - m - int(300 * k), m, W - m, m + int(74 * k)], fill=(10, 12, 14, 170))
    d.text((W - m - int(284 * k), m + int(8 * k)), f"{int(lt // 60)}:{lt % 60:06.3f}", font=F_med, fill=(255, 255, 255, 255))
    d.text((W - m - int(284 * k), m + int(44 * k)), f"plan {S.qss['lap_time']:.2f} s   MuJoCo 1 kHz", font=F_small, fill=(190, 198, 208, 255))
    writer.append_data(np.asarray(img))
    frame += 1
    if S.lap >= 1 and S.s_now > 120:
        break
    if a.seconds and t > a.seconds:
        break
    if t > 200:
        break
writer.close()
app.renderer.close()
print(f"wrote {a.out}  ({frame} frames, lap {S.last_lap})")
