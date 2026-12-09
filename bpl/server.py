"""The application core: real-time MuJoCo loop + offscreen renderer + a small local web server for the UI.

Threads
  main thread   : physics, controllers and rendering (the OpenGL context must stay on one thread)
  http threads  : serve the interface, the MJPEG video stream and the JSON API
  worker threads: reference lap, setup sweeps (each on its own simulator instance)
"""
from __future__ import annotations
import csv
import io
import json
import math
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import mujoco

from . import __version__
from .paths import UI_DIR, RUNS_DIR, MODEL_DIR, CUSTOM_DIR
from .sim import VehicleSim, aero_coeffs, CTRL_EVERY, P_ICE, P_ERS, E_BATT
from .model import CAR
from .autopilot import Autopilot, run_lap
from .optimizer import sweep

CAMERAS = ["chase", "tv", "onboard", "nose", "rear_wing", "top"]


def _clean(o):
    """Make numpy types JSON-safe."""
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return [_clean(v) for v in o.tolist()]
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, float) and (math.isnan(o) or math.isinf(o)):
        return None
    return o


class App:
    def __init__(self, width=960, height=540, render=True, fps=30, shadows=False):
        self.sim = VehicleSim()
        self.ap = Autopilot(self.sim)
        self.lock = threading.RLock()
        self.mode = "drive"            # drive | auto | brake
        self.paused = False
        self.camera = "chase"
        self.show_line = True
        self.show_ghost = True
        self.shadows = shadows           # real shadow maps; off by default (a soft contact shadow is drawn instead)
        self.keys = dict(throttle=0.0, brake=0.0, steer=0.0, straight=False)
        self._steer = 0.0
        self._thr = 0.0
        self._brk = 0.0
        self.cmd_q = []
        self.width, self.height, self.fps = width, height, fps
        self.render_enabled = render
        self.frame = None
        self.frame_id = 0
        self.frame_cv = threading.Condition()
        self.rtf = 1.0
        self.render_ms = 0.0
        self.laps = []                 # completed laps this session
        self.reference = None          # autopilot lap: trace + times
        self.ref_status = "pending"
        self.sweep_state = dict(running=False, done=0, total=0, rows=[], param=None, error=None)
        self.brake_test = None
        self._brake = None
        self.static_version = 1
        self._cam_az = None
        self._last_lap_seen = 0
        self.running = True
        self.message = ""
        self.sim.reset(station=0)

    # ---- background jobs ---------------------------------------------------------------------
    def start_reference(self):
        def job():
            try:
                self.ref_status = "running"
                s2 = VehicleSim(setup=dict(self.sim.setup))
                r = run_lap(s2, laps=1)
                if r["lap_time"]:
                    self.reference = dict(lap_time=r["lap_time"], sectors=r["sectors"], predicted=r["predicted"],
                                          trace=np.array(r["trace"], float), setup=dict(s2.setup))
                    self.ref_status = "ready"
                else:
                    self.ref_status = "failed"
                self.static_version += 1
            except Exception as e:      # keep the app alive, show the reason in the UI
                self.ref_status = f"failed: {e}"
        threading.Thread(target=job, daemon=True).start()

    def start_sweep(self, param, values):
        if self.sweep_state["running"]:
            return
        st = self.sweep_state = dict(running=True, done=0, total=len(values), rows=[], param=param, error=None)

        def job():
            try:
                s2 = VehicleSim(setup=dict(self.sim.setup))

                def prog(k, n, row):
                    st["done"] = k
                    st["rows"].append(row)
                sweep(param, values, sim=s2, progress=prog)
            except Exception as e:
                st["error"] = str(e)
            st["running"] = False
        threading.Thread(target=job, daemon=True).start()

    # ---- commands from the UI ------------------------------------------------------------------
    def command(self, c: dict):
        with self.lock:
            self.cmd_q.append(c)

    def _do(self, c):
        S = self.sim
        k = c.get("cmd")
        if k == "reset":
            S.reset(station=0, on_line=(self.mode == "auto"))
            self.ap.reset()
            self._steer = self._thr = self._brk = 0.0
            self._brake = None
        elif k == "mode":
            m = c.get("mode")
            if m in ("drive", "auto", "brake"):
                self.mode = m
                self.ap.reset()
                self.ap.steer_prev = S.ctrl["steer"]
                if m == "brake":
                    self._start_brake(float(c.get("kph", 300)))
                elif m == "auto" and S.speed < 2:
                    S.reset(station=0, on_line=True)
        elif k == "brake_test":
            self.mode = "brake"
            self._start_brake(float(c.get("kph", 300)))
        elif k == "camera":
            cam = c.get("camera")
            self.camera = cam if cam in CAMERAS else CAMERAS[(CAMERAS.index(self.camera) + 1) % len(CAMERAS)]
            self._cam_az = None
        elif k == "pause":
            self.paused = bool(c.get("on", not self.paused))
        elif k == "overlay":
            if "line" in c:
                self.show_line = bool(c["line"])
            if "ghost" in c:
                self.show_ghost = bool(c["ghost"])
            if "shadows" in c:
                self.shadows = bool(c["shadows"])
        elif k == "setup":
            changes = {kk: vv for kk, vv in c.get("values", {}).items() if kk in S.setup}
            for kk in ("wing", "brake_bias", "mu", "fuel"):
                if kk in changes:
                    changes[kk] = float(changes[kk])
            if "wing" in changes:
                changes["wing"] = float(np.clip(changes["wing"], 1, 10))
            if "brake_bias" in changes:
                changes["brake_bias"] = float(np.clip(changes["brake_bias"], 0.45, 0.70))
            if "mu" in changes:
                changes["mu"] = float(np.clip(changes["mu"], 0.8, 2.0))
            if "fuel" in changes:
                changes["fuel"] = float(np.clip(changes["fuel"], 0, 110))
            S.apply_setup(**changes)
            self.static_version += 1
            if c.get("reference", True) and any(kk in changes for kk in ("wing", "mu", "fuel", "ers", "ers_mode", "active_aero", "brake_bias")):
                self.start_reference()
        elif k == "sweep":
            self.start_sweep(c.get("param", "wing"), c.get("values", [2, 4, 6, 8, 10]))
        elif k == "quit":
            self.running = False

    def _start_brake(self, kph):
        S = self.sim
        n = S.track.n
        st = (n - int(180 / S.track.ds)) % n
        S.reset(station=st, speed=kph / 3.6)
        self._brake = dict(phase="approach", v0=kph / 3.6, t0=None, d0=None, peak=0.0, kph=kph)
        self.brake_test = None

    # ---- control for one tick ------------------------------------------------------------------
    def _controls(self, dt):
        S = self.sim
        if self.mode == "auto":
            S.ctrl.update(self.ap.control())
            return
        if self.mode == "brake" and self._brake:
            b = self._brake
            if b["phase"] == "approach":
                # hold the target speed on the main straight, then hit the pedal on the start line
                S.ctrl.update(throttle=float(np.clip(0.4 + 0.5 * (b["v0"] - S.speed), 0, 1)), brake=0.0, steer=self._hold_line(),
                              straight=False)
                if S.s_now < 200 and S.s_now > 2:
                    b.update(phase="brake", t0=S.t, d0=S.dist, v0=S.speed)
            elif b["phase"] == "brake":
                S.ctrl.update(throttle=0.0, brake=1.0, steer=self._hold_line(), straight=False)
                b["peak"] = min(b["peak"], S.ax)
                if S.speed < 0.6:
                    d = S.dist - b["d0"]
                    car = S.car_params()
                    self.brake_test = dict(kph=b["v0"] * 3.6, distance=d, time=S.t - b["t0"], peak_g=-b["peak"] / 9.81,
                                           avg_g=b["v0"] ** 2 / (2 * d) / 9.81,
                                           simple=b["v0"] ** 2 / (2 * car["mu"] * 9.81), abs=S.setup["abs"])
                    b["phase"] = "done"
            else:
                S.ctrl.update(throttle=0.0, brake=1.0, steer=0.0, straight=False)
            return
        # manual: smooth the on/off keys into pedal and wheel positions
        k = self.keys
        v = S.speed
        self._thr += float(np.clip(k["throttle"] - self._thr, -6 * dt, 4 * dt))
        self._brk += float(np.clip(k["brake"] - self._brk, -8 * dt, 5 * dt))
        # keyboard steering asks for lateral g, not wheel angle: a full key press is ~92 % of the grip available
        # at this speed, so the car is on the limit but not past it
        a_lim = 0.92 * S.setup["mu"] * (9.81 + S.downforce / S.mass)
        lim = math.atan(CAR["wheelbase"] * a_lim / max(v * v, 1.0)) / CAR["steer_max"]
        tgt = k["steer"] * float(np.clip(lim, 0.02, 1.0))
        rate = 2.2 if abs(tgt) > abs(self._steer) else 3.5
        self._steer += float(np.clip(tgt - self._steer, -rate * dt, rate * dt))
        S.ctrl.update(throttle=self._thr, brake=self._brk, steer=self._steer, straight=bool(k["straight"]))

    def _hold_line(self):
        S = self.sim
        e_psi = (S.yaw - S.track.heading[S.i_c] + math.pi) % (2 * math.pi) - math.pi
        return float(np.clip((-1.2 * e_psi - 0.02 * S.lat) / CAR["steer_max"], -0.3, 0.3))

    # ---- rendering -----------------------------------------------------------------------------
    def _init_renderer(self):
        self.renderer = mujoco.Renderer(self.sim.m, self.height, self.width)
        self.cam = mujoco.MjvCamera()
        self.opt = mujoco.MjvOption()
        self.opt.geomgroup[3] = 0
        self._g_blob = [mujoco.mj_name2id(self.sim.m, mujoco.mjtObj.mjOBJ_GEOM, n) for n in ("blob", "blob2")]
        self._blob_a = {g: float(self.sim.m.geom_rgba[g, 3]) for g in self._g_blob}
        try:
            from PIL import Image  # noqa
            self._pil = True
        except Exception:
            self._pil = False

    def _set_camera(self):
        S, cam = self.sim, self.cam
        p = S.d.qpos[0:3]
        name = self.camera
        if name in ("onboard", "nose", "rear_wing"):
            cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
            cam.fixedcamid = mujoco.mj_name2id(S.m, mujoco.mjtObj.mjOBJ_CAMERA, name)
            return
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        S.m.vis.global_.fovy = 48.0
        yaw_deg = math.degrees(S.yaw)
        if name == "chase":
            if self._cam_az is None:
                self._cam_az = yaw_deg
            d = (yaw_deg - self._cam_az + 180) % 360 - 180
            self._cam_az += d * 0.12
            cam.azimuth = self._cam_az
            cam.elevation = -11
            cam.distance = 7.4 + 0.012 * S.speed
            cam.lookat[:] = [p[0] + 1.2 * math.cos(S.yaw), p[1] + 1.2 * math.sin(S.yaw), 0.75]
        elif name == "top":
            cam.azimuth = 90
            cam.elevation = -89.9
            cam.distance = 85
            cam.lookat[:] = [p[0], p[1], 0]
        elif name == "tv":
            T = S.track
            j = (int(S.i_c // 40) * 40 + 26) % T.n
            side = 1.0 if (j // 40) % 2 == 0 else -1.0
            post = np.array([*(T.center[j] + T.nrm[j] * side * (T.half_width + 9.0)), 4.2])
            tgt = np.array([p[0], p[1], 0.6])
            dvec = tgt - post
            dist = float(np.linalg.norm(dvec))
            cam.lookat[:] = tgt
            cam.distance = dist
            cam.azimuth = math.degrees(math.atan2(dvec[1], dvec[0]))
            cam.elevation = math.degrees(math.asin(dvec[2] / max(dist, 1e-6)))
            # long lens: keep the car about a quarter of the frame wide
            S.m.vis.global_.fovy = float(np.clip(math.degrees(2 * math.atan(7.0 / max(dist, 1.0))), 6.0, 48.0))

    def _add_box(self, pos, yaw, size, rgba):
        scn = self.renderer.scene
        if scn.ngeom >= scn.maxgeom:
            return
        c, s = math.cos(yaw), math.sin(yaw)
        mat = np.array([c, -s, 0, s, c, 0, 0, 0, 1], dtype=np.float64)
        mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_BOX, np.asarray(size, np.float64),
                            np.asarray(pos, np.float64), mat, np.asarray(rgba, np.float32))
        scn.ngeom += 1

    def _overlays(self):
        S = self.sim
        L, n = S.line, S.track.n
        if self.show_line and self.camera != "top":
            ax = S.qss["ax"]
            for kk in range(-6, 70):
                j = (S.i_l + kk) % n
                a = ax[j]
                if a < -3:
                    col = (0.86, 0.22, 0.18, 0.85)
                elif a < 0.5:
                    col = (0.88, 0.66, 0.16, 0.8)
                else:
                    col = (0.25, 0.72, 0.42, 0.75)
                if S.straight_mask[j]:
                    col = (0.30, 0.62, 0.92, 0.8)
                p = L["xy"][j]
                self._add_box((p[0], p[1], 0.011), L["heading"][j], (S.track.ds * 0.36, 0.11, 0.002), col)
        if self.show_ghost and self.reference is not None and S.lap_t0 is not None and not S._partial:
            tr = self.reference["trace"]
            t = S.lap_time
            if t < tr[-1, 7]:
                x = np.interp(t, tr[:, 7], tr[:, 8])
                y = np.interp(t, tr[:, 7], tr[:, 9])
                k = int(np.searchsorted(tr[:, 7], t))
                yaw = tr[min(k, len(tr) - 1), 10]
                col = (0.45, 0.75, 0.95, 0.38)
                c, s = math.cos(yaw), math.sin(yaw)
                self._add_box((x, y, 0.30), yaw, (2.4, 0.42, 0.18), col)
                self._add_box((x - 2.0 * c, y - 2.0 * s, 0.82), yaw, (0.25, 0.58, 0.05), col)
                self._add_box((x + 2.5 * c, y + 2.5 * s, 0.16), yaw, (0.2, 0.92, 0.04), col)
                for dx in (1.7, -1.7):
                    for dy in (0.8, -0.8):
                        self._add_box((x + dx * c - dy * s, y + dx * s + dy * c, 0.36), yaw, (0.36, 0.16, 0.36), col)

    def _render(self):
        t0 = time.perf_counter()
        self._set_camera()
        m = self.sim.m
        for g in self._g_blob:                       # contact shadow only when shadow maps are off
            m.geom_rgba[g, 3] = 0.0 if self.shadows else self._blob_a[g]
        self.renderer.update_scene(self.sim.d, self.cam, self.opt)
        self.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 1 if self.shadows else 0
        self._overlays()
        img = self.renderer.render()
        if self._pil:
            from PIL import Image
            buf = io.BytesIO()
            Image.fromarray(img).save(buf, format="JPEG", quality=82)
            data = buf.getvalue()
        else:
            data = None
        with self.frame_cv:
            self.frame = data
            self.frame_id += 1
            self.frame_cv.notify_all()
        self.render_ms = 0.9 * self.render_ms + 0.1 * (time.perf_counter() - t0) * 1e3

    # ---- main loop -----------------------------------------------------------------------------
    def tick(self, dt_ctrl):
        """Advance one control period with the current mode's controller."""
        with self.lock:
            cmds, self.cmd_q = self.cmd_q, []
        for c in cmds:
            try:
                self._do(c)
            except Exception as e:
                self.message = f"command failed: {e}"
        if self.paused:
            return
        self._controls(dt_ctrl)
        self.sim.step()
        S = self.sim
        if S.lap != self._last_lap_seen:
            self._last_lap_seen = S.lap
            if S.last_lap is not None:
                self.laps.append(dict(n=len(self.laps) + 1, time=S.last_lap, sectors=list(S.last_sectors or []),
                                      valid=bool(S.last_lap_valid), mode=self.mode, wing=S.setup["wing"],
                                      trace=np.array(S.last_trace, float)))
                self._save_lap(self.laps[-1])
        if S.lap == 0 and self._last_lap_seen != 0:
            self._last_lap_seen = 0

    def _save_lap(self, lap):
        try:
            name = time.strftime("lap_%Y%m%d_%H%M%S") + f"_{lap['mode']}_{lap['time']:.3f}s.csv"
            with open(os.path.join(RUNS_DIR, name), "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["s_m", "v_mps", "throttle", "brake", "steer", "ax_mps2", "ay_mps2", "t_s", "x_m", "y_m",
                            "yaw_rad", "soc"])
                w.writerows(np.round(lap["trace"], 4).tolist())
            lap["file"] = name
        except OSError:
            pass

    def run(self):
        """Blocking real-time loop (call from the main thread)."""
        if self.render_enabled:
            self._init_renderer()
        dt = self.sim.dt * CTRL_EVERY
        frame_dt = 1.0 / self.fps
        t_wall = time.perf_counter()
        t_next_frame = t_wall
        sim_t_acc = 0.0
        t_rtf = t_wall
        sim_adv = 0.0
        while self.running:
            now = time.perf_counter()
            sim_t_acc += now - t_wall
            t_wall = now
            sim_t_acc = min(sim_t_acc, 0.35)         # never try to catch up more than 350 ms
            n = 0
            while sim_t_acc >= dt and n < 80:
                self.tick(dt)
                sim_t_acc -= dt
                n += 1
                if not self.paused:
                    sim_adv += dt
            if now - t_rtf > 1.0:
                self.rtf = sim_adv / (now - t_rtf)
                t_rtf, sim_adv = now, 0.0
            if self.render_enabled and now >= t_next_frame:
                self._render()
                # slow GPU (or software rendering): drop the frame rate, never the physics rate
                fd = max(frame_dt, 2.0 * self.render_ms / 1e3)
                t_next_frame = max(t_next_frame + fd, time.perf_counter() + 0.4 * fd)
            sl = min(dt - sim_t_acc, t_next_frame - time.perf_counter())
            if sl > 0.0005:
                time.sleep(sl * 0.9)
        if self.render_enabled:
            try:
                self.renderer.close()
            except Exception:
                pass

    # ---- API payloads --------------------------------------------------------------------------
    def state(self):
        S = self.sim
        tel = S.telemetry()
        delta = None
        if self.reference is not None and S.lap_t0 is not None and not S._partial:
            tr = self.reference["trace"]
            delta = S.lap_time - float(np.interp(S.s_now, tr[:, 0], tr[:, 7]))
        cla, cda = aero_coeffs(S.setup["wing"])
        tel.update(mode=self.mode, paused=self.paused, camera=self.camera, rtf=self.rtf, render_ms=self.render_ms,
                   delta=delta, setup=S.setup, static_version=self.static_version, ref_status=self.ref_status,
                   ref_lap=self.reference["lap_time"] if self.reference else None,
                   predicted=S.qss["lap_time"], v_cut=min(S.v_cut, 100.0) * 3.6, cla=cla, cda=cda,
                   cla_now=getattr(S, "cla_now", cla), cda_now=getattr(S, "cda_now", cda), mass=S.mass,
                   brake_test=self.brake_test, brake_phase=self._brake["phase"] if self._brake else None,
                   show_line=self.show_line, show_ghost=self.show_ghost, shadows=self.shadows, message=self.message,
                   laps=[dict(n=l["n"], time=l["time"], sectors=l["sectors"], valid=l["valid"], mode=l["mode"],
                              wing=l["wing"], file=l.get("file")) for l in self.laps[-12:]],
                   sweep=dict(running=self.sweep_state["running"], done=self.sweep_state["done"],
                              total=self.sweep_state["total"]),
                   e_psi=(S.yaw - S.line["heading"][S.i_l] + math.pi) % (2 * math.pi) - math.pi,
                   kappa=float(S.line["kappa"][S.i_l]), yaw_rate=S.yaw_rate,
                   plan_ax=float(S.qss["ax"][S.i_l]), open_plan=bool(S.straight_mask[S.i_l]))
        return _clean(tel)

    def static(self):
        S, T = self.sim, self.sim.track
        ref = None
        if self.reference is not None:
            tr = self.reference["trace"]
            ref = dict(lap_time=self.reference["lap_time"], sectors=self.reference["sectors"],
                       s=tr[:, 0], v=tr[:, 1], thr=tr[:, 2], brk=tr[:, 3], t=tr[:, 7])
        return _clean(dict(
            version=__version__, mujoco=mujoco.mj_versionString(), timestep=S.dt, ctrl_hz=1 / (S.dt * CTRL_EVERY),
            track=dict(length=T.length, half_width=T.half_width, ds=T.ds, n=T.n,
                       cx=T.center[:, 0], cy=T.center[:, 1], lx=T.left[:, 0], ly=T.left[:, 1],
                       rx=T.right[:, 0], ry=T.right[:, 1], kappa=T.kappa, sectors=S.sector_idx),
            line=dict(x=S.line["xy"][:, 0], y=S.line["xy"][:, 1], s=S.line["s"], kappa=S.line["kappa"],
                      offset=S.line["offset"], length=S.line["length"]),
            plan=dict(v=S.qss["v"], ax=S.qss["ax"], ay=S.qss["ay"], lap_time=S.qss["lap_time"],
                      open=S.straight_mask, deploy_p=S.qss["deploy_p"], regen_p=S.qss["regen_p"],
                      deploy_mj=S.qss["deploy_j"] / 1e6, regen_mj=S.qss["regen_j"] / 1e6,
                      v_cut=min(S.v_cut, 100.0) * 3.6),
            car=dict(CAR, p_ice=P_ICE, p_ers=P_ERS, e_batt=E_BATT, mass_now=S.mass,
                     nq=S.m.nq, nv=S.m.nv, nbody=S.m.nbody, ngeom=S.m.ngeom, nu=S.m.nu),
            reference=ref, cameras=CAMERAS, custom_dir=CUSTOM_DIR, runs_dir=RUNS_DIR, model_dir=MODEL_DIR,
            static_version=self.static_version))

    def traces(self):
        out = []
        for l in self.laps[-6:]:
            tr = l["trace"]
            out.append(dict(n=l["n"], time=l["time"], mode=l["mode"], valid=l["valid"], s=tr[:, 0], v=tr[:, 1],
                            thr=tr[:, 2], brk=tr[:, 3], t=tr[:, 7]))
        cur = np.array(self.sim.trace, float) if len(self.sim.trace) > 1 else None
        return _clean(dict(laps=out, current=None if cur is None else dict(s=cur[:, 0], v=cur[:, 1], thr=cur[:, 2],
                                                                           brk=cur[:, 3], t=cur[:, 7])))


# ---- HTTP -----------------------------------------------------------------------------------------
MIME = {".html": "text/html; charset=utf-8", ".js": "text/javascript", ".css": "text/css", ".woff2": "font/woff2",
        ".png": "image/png", ".svg": "image/svg+xml", ".json": "application/json", ".ico": "image/x-icon"}


def make_handler(app: App):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _json(self, obj, code=200):
            data = json.dumps(obj, separators=(",", ":")).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            path = self.path.split("?")[0]
            try:
                if path == "/api/state":
                    return self._json(app.state())
                if path == "/api/static":
                    return self._json(app.static())
                if path == "/api/traces":
                    return self._json(app.traces())
                if path == "/api/sweep":
                    return self._json(_clean(app.sweep_state))
                if path == "/stream":
                    return self._stream()
                if path == "/frame.jpg":
                    data = app.frame or b""
                    self.send_response(200 if data else 503)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(data)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(data)
                    return
                if path == "/favicon.ico":
                    self.send_response(204)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if path == "/":
                    path = "/index.html"
                fp = os.path.normpath(os.path.join(UI_DIR, path.lstrip("/")))
                if not fp.startswith(os.path.normpath(UI_DIR)) or not os.path.isfile(fp):
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                with open(fp, "rb") as f:
                    data = f.read()
                self.send_response(200)
                self.send_header("Content-Type", MIME.get(os.path.splitext(fp)[1], "application/octet-stream"))
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

        def _stream(self):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            last = -1
            try:
                while app.running:
                    with app.frame_cv:
                        app.frame_cv.wait_for(lambda: app.frame_id != last, timeout=1.0)
                        data, last = app.frame, app.frame_id
                    if not data:
                        continue
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " +
                                     str(len(data)).encode() + b"\r\n\r\n" + data + b"\r\n")
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                pass

        def do_POST(self):
            try:
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(n) or b"{}")
                if self.path == "/api/input":
                    k = app.keys
                    k["throttle"] = float(np.clip(body.get("throttle", 0), 0, 1))
                    k["brake"] = float(np.clip(body.get("brake", 0), 0, 1))
                    k["steer"] = float(np.clip(body.get("steer", 0), -1, 1))
                    k["straight"] = bool(body.get("straight", False))
                    return self._json({"ok": True})
                if self.path == "/api/cmd":
                    app.command(body)
                    return self._json({"ok": True})
                self._json({"error": "unknown"}, 404)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass
            except Exception as e:
                try:
                    self._json({"error": str(e)}, 400)
                except Exception:
                    pass
    return H


def serve(app: App, port=8765):
    """Start the HTTP server on 127.0.0.1 (this computer only). Returns (server, port)."""
    last = None
    for p in range(port, port + 20):
        try:
            srv = ThreadingHTTPServer(("127.0.0.1", p), make_handler(app))
            srv.daemon_threads = True
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            return srv, p
        except OSError as e:
            last = e
    raise last
