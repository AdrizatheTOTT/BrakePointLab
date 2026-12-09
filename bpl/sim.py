"""VehicleSim: the car physics that MuJoCo does not give you for free.

MuJoCo integrates the rigid bodies, joints and tyre contacts. This file adds, every 5 ms:
  aerodynamics (downforce, drag, active aero)  ->  external force on the chassis
  power unit + ERS battery                     ->  torque on the rear wheels
  brakes with ABS, traction control            ->  torque on all four wheels
  tyre load sensitivity and surface grip       ->  friction coefficient of each tyre
and measures everything an engineer would log (speed, g, slip, loads, lap and sector times).
"""
from __future__ import annotations
import math
import numpy as np
import mujoco

from .track import Track, speed_profile
from .model import build, CAR

G = 9.81
RHO = 1.20
CTRL_EVERY = 5          # physics steps per control update (1 kHz physics, 200 Hz control)


def default_setup():
    return dict(
        wing=6,              # 1 (low drag) .. 10 (max downforce)
        ers_mode="optimal",  # "optimal": energy-neutral cut-off speed, "full": deploy everywhere
        brake_bias=0.58,     # fraction of brake torque on the front axle
        abs=True, tc=True,
        mu=1.70,             # tyre-road peak friction (dry slick)
        ers=True,            # 350 kW MGU-K available
        fuel=30.0,           # kg on board
        active_aero=True,    # autopilot opens the wings on straights (2026 "straight mode")
    )


def aero_coeffs(wing: float):
    """Downforce and drag areas [m^2] for a wing level. More wing = more grip in corners, more drag on straights."""
    w = (float(wing) - 1) / 9.0
    cla = 2.2 + 3.1 * w - 0.9 * w * w        # 2.2 .. 4.4, each extra step of wing adds a little less
    cda = 0.86 + 0.22 * w + 0.92 * w * w     # 0.86 .. 2.0, and costs a lot more drag
    return cla, cda


STRAIGHT_MODE = dict(cla_scale=0.52, cda_scale=0.66)   # wings open: far less drag, about half the downforce
P_ICE = 400e3      # W
P_ERS = 350e3      # W (2026 MGU-K)
E_BATT = 4.0e6     # J usable energy store
F_DRIVE_MAX = 13500.0
T_BRAKE_MAX = 4600.0   # N m per front wheel at 100 % pedal and 58 % bias


class VehicleSim:
    WHEELS = ("fl", "fr", "rl", "rr")

    def __init__(self, track: Track | None = None, setup: dict | None = None):
        self.track = track or Track()
        self.line = self.track.racing_line()
        self.xml, self.xml_path = build(self.track)
        self.m = mujoco.MjModel.from_xml_path(self.xml_path)
        self.d = mujoco.MjData(self.m)
        m = self.m
        nid = lambda t, n: mujoco.mj_name2id(m, t, n)
        O = mujoco.mjtObj
        self.b_chassis = nid(O.mjOBJ_BODY, "chassis")
        self.g_tyre = [nid(O.mjOBJ_GEOM, f"tyre_{w}") for w in self.WHEELS]
        self.g_ground = nid(O.mjOBJ_GEOM, "ground")
        self.j_spin = [nid(O.mjOBJ_JOINT, f"spin_{w}") for w in self.WHEELS]
        self.dof_spin = [m.jnt_dofadr[j] for j in self.j_spin]
        self.q_susp = [m.jnt_qposadr[nid(O.mjOBJ_JOINT, f"susp_{w}")] for w in self.WHEELS]
        self.q_steer = [m.jnt_qposadr[nid(O.mjOBJ_JOINT, f"steer_{w}")] for w in ("fl", "fr")]
        self.b_wheel = [nid(O.mjOBJ_BODY, f"wheel_{w}") for w in self.WHEELS]
        self.g_rwflap = nid(O.mjOBJ_GEOM, "rw_flap")
        self.g_fwflap = nid(O.mjOBJ_GEOM, "fw_flap")
        self.g_rain = nid(O.mjOBJ_GEOM, "rain_light")
        self._rw_quat0 = m.geom_quat[self.g_rwflap].copy() if self.g_rwflap >= 0 else None
        self._fw_quat0 = m.geom_quat[self.g_fwflap].copy() if self.g_fwflap >= 0 else None
        self.tyre_of_geom = {g: i for i, g in enumerate(self.g_tyre)}
        self.dt = m.opt.timestep
        self.setup = default_setup()
        if setup:
            self.setup.update(setup)
        self.sector_idx = [0, self.track.n // 3, 2 * self.track.n // 3]
        self.qss = None
        self.apply_setup()
        self.reset()

    # ---- setup -------------------------------------------------------------------------------
    def car_params(self, straight_mode=False):
        cla, cda = aero_coeffs(self.setup["wing"])
        if straight_mode:
            cla *= STRAIGHT_MODE["cla_scale"]
            cda *= STRAIGHT_MODE["cda_scale"]
        return dict(m=self.mass, mu=self.setup["mu"], cla=cla, cda=cda, rho=RHO,
                    p_ice=P_ICE, p_ers=P_ERS if self.setup["ers"] else 0.0, v_cut=getattr(self, "v_cut", 1e9),
                    p_max=P_ICE + (P_ERS if self.setup["ers"] else 0), f_max=F_DRIVE_MAX,
                    rear_static=CAR["rear_static"], aero_front=0.44, h_cg=CAR["h_cg"],
                    wheelbase=CAR["wheelbase"], v_cap=100.0, brake_rear=1 - self.setup["brake_bias"])

    def apply_setup(self, **changes):
        self.setup.update(changes)
        m = self.m
        # fuel sits at the CG: change chassis mass
        base = CAR["mass"] - 2 * CAR["m_unsprung_f"] - 2 * CAR["m_unsprung_r"]
        m.body_mass[self.b_chassis] = base + float(self.setup["fuel"])
        mujoco.mj_setConst(m, self.d)
        self.mass = float(m.body_subtreemass[self.b_chassis])
        self.cla, self.cda = aero_coeffs(self.setup["wing"])
        self.plan()

    def plan(self):
        """Quasi-steady-state lap simulation on the racing line: the target speed trace for the autopilot.

        Three decisions are made here, before the car turns a wheel:
          - how fast each station can be taken (speed_profile)
          - where the wings may open (straight mode)
          - up to what speed the battery is deployed so the lap is energy-neutral (v_cut)
        """
        L = self.line
        scale = 0.93

        def solve(v_cut):
            self.v_cut = v_cut
            car = self.car_params()
            prof = speed_profile(L["seg"], L["kappa"], car, grip_scale=scale)
            mask = np.zeros(self.track.n, bool)
            if self.setup["active_aero"]:
                ay = np.abs(prof["v"] ** 2 * L["kappa"])
                lowg = ay < 6.0
                for sh in range(1, 9):       # close the wings ~32 m before lateral load builds
                    lowg &= np.roll(ay, -sh) < 6.0
                mask = lowg & (prof["ax"] > -2.0) & (prof["v"] > 45)
                prof = speed_profile(L["seg"], L["kappa"], car, scale, mask, self.car_params(True))
                brk = prof["ax"] < -3.0
                for sh in range(1, 4):
                    brk |= np.roll(prof["ax"], -sh) < -3.0
                mask &= ~brk
            return prof, mask

        mode = self.setup.get("ers_mode", "optimal")
        if not self.setup["ers"]:
            prof, mask = solve(0.0)
        elif mode == "full":
            prof, mask = solve(1e9)          # deploy everywhere: fast early, then the battery is flat
        else:
            lo, hi = 20.0, 100.0             # bisection on the cut-off speed for an energy-neutral lap
            prof, mask = solve(hi)
            if prof["regen_j"] < prof["deploy_j"]:
                for _ in range(11):
                    mid = 0.5 * (lo + hi)
                    p, _m = solve(mid)
                    if p["regen_j"] >= p["deploy_j"]:
                        lo = mid
                    else:
                        hi = mid
                prof, mask = solve(lo)
        self.qss, self.straight_mask = prof, mask
        return prof

    # ---- state -------------------------------------------------------------------------------
    def reset(self, station: int = 0, speed: float = 0.0, lateral: float = 0.0, on_line: bool = False):
        m, d, T = self.m, self.d, self.track
        mujoco.mj_resetData(m, d)
        i = station % T.n
        if on_line:
            p, yaw = self.line["xy"][i], self.line["heading"][i]
        else:
            p, yaw = T.center[i] + T.nrm[i] * lateral, T.heading[i]
        d.qpos[0:3] = [p[0], p[1], 0.0]
        d.qpos[3:7] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
        d.qvel[0:2] = [speed * math.cos(yaw), speed * math.sin(yaw)]
        for k in self.dof_spin:
            d.qvel[k] = speed / CAR["r_wheel"]
        if speed > 1:
            df = 0.5 * RHO * self.cla * speed * speed
            for k, q in enumerate(self.q_susp):
                share = 0.44 / 2 if k < 2 else 0.56 / 2
                d.qpos[q] = df * share / (CAR['k_f'] if k < 2 else CAR['k_r'])
            d.qpos[2] = -float(np.mean([d.qpos[q] for q in self.q_susp]))
        mujoco.mj_forward(m, d)
        self.t = 0.0
        self.step_count = 0
        self.ctrl = dict(throttle=0.0, brake=0.0, steer=0.0, straight=False)
        self.soc = 0.55 if self.setup["ers"] else 0.0
        self.ers_kw = 0.0
        self.i_c = i                    # nearest centre-line station
        self.i_l = i                    # nearest racing-line station
        self.lat = float(lateral)
        self.s_prog = float(T.s[i])
        self.lap = 0
        self.lap_t0 = None if speed < 1 else 0.0
        self._partial = (i != 0)           # starting mid-lap: the run to the line is an out-lap
        self.lap_time = 0.0
        self.last_lap = None
        self.best_lap = None
        self.sectors = [None, None, None]
        self._sector_t0 = 0.0
        self._sector = 0
        self.lap_valid = True
        self.offtrack = False
        self.dist = 0.0
        self.fz = np.zeros(4)
        self.fz_f = np.full(4, self.mass * G / 4)
        self.fz_d = np.full(4, self.mass * G / 4)
        self._tc_trim = 1.0
        self._f_drive_f = 0.0
        self.slip = np.zeros(4)
        self.mu_eff = np.full(4, self.setup["mu"])
        self.abs_active = False
        self.tc_active = False
        self.straight_open = 0.0       # 0 closed .. 1 open (wing flap position)
        self.tele = {}
        self.trace = []                # (s, v, throttle, brake, steer, ax, ay) for this lap
        self.last_trace = None
        self.best_trace = None
        self.last_sectors = None
        self.last_lap_valid = False
        self.v_prev = np.zeros(3)
        self.ax = 0.0
        self.ay = 0.0
        self.downforce = 0.0
        self.drag = 0.0
        self.power = 0.0
        self.cla_now, self.cda_now = self.cla, self.cda
        self._update_measurements()
        return self.telemetry()

    # ---- helpers -----------------------------------------------------------------------------
    def _body_frame(self):
        R = self.d.xmat[self.b_chassis].reshape(3, 3)
        return R

    def _update_measurements(self):
        d, m = self.d, self.m
        R = self._body_frame()
        vw = d.qvel[0:3]
        vb = R.T @ vw
        self.v_body = vb
        self.speed = float(math.hypot(vb[0], vb[1]))
        self.yaw = math.atan2(R[1, 0], R[0, 0])
        self.yaw_rate = float(d.qvel[5])     # free joint angular velocity is in the body frame
        # tyre normal loads from the contact solver
        fz = np.zeros(4)
        f6 = np.zeros(6)
        self.bottoming = False
        for ci in range(d.ncon):
            c = d.contact[ci]
            g1, g2 = int(c.geom1), int(c.geom2)
            k = self.tyre_of_geom.get(g1, self.tyre_of_geom.get(g2))
            if k is None:
                self.bottoming = True          # the plank under the floor is touching the road
                continue
            mujoco.mj_contactForce(m, d, ci, f6)
            fz[k] += f6[0]
        self.fz = fz
        self.fz_f += (fz - self.fz_f) * 0.35      # ~15 Hz low-pass for the controllers
        self.fz_d += (fz - self.fz_d) * 0.12      # ~4 Hz low-pass for the display
        # slip ratio of each wheel
        r = CAR["r_wheel"]
        vx = vb[0]
        for k in range(4):
            w = d.qvel[self.dof_spin[k]]
            self.slip[k] = (w * r - vx) / max(abs(vx), 3.0)
        # where are we on the circuit
        x, y = d.qpos[0], d.qpos[1]
        a, tt, lat = self.track.locate(x, y, self.i_c)
        self.i_c, self.lat = a, lat
        self.s_now = float(self.track.s[a] + tt * self.track.seg[a])
        a2, t2, lat2 = self.track.locate(x, y, self.i_l, self.line["xy"])
        self.i_l, self.t_l, self.lat_line = a2, t2, lat2

    # ---- one control period ------------------------------------------------------------------
    def _apply_forces(self):
        d, m, S = self.d, self.m, self.setup
        c = self.ctrl
        R = self._body_frame()
        vb = self.v_body
        v = self.speed
        vx = vb[0]
        dtc = self.dt * CTRL_EVERY

        # --- active aero: flap moves at ~3 /s -------------------------------------------------
        target = 1.0 if c["straight"] else 0.0
        self.straight_open += float(np.clip(target - self.straight_open, -3.5 * dtc, 3.5 * dtc))
        o = self.straight_open
        cla = self.cla * (1 - (1 - STRAIGHT_MODE["cla_scale"]) * o)
        cda = self.cda * (1 - (1 - STRAIGHT_MODE["cda_scale"]) * o)
        # ground effect: a lower floor makes more downforce (kept mild and bounded)
        ride = 0.5 * (self.d.qpos[self.q_susp[2]] + self.d.qpos[self.q_susp[3]])   # +ve = rear compressed
        cla *= float(np.clip(1.0 + 2.0 * ride, 0.92, 1.08))
        q = 0.5 * RHO * v * v
        downforce = q * cla
        drag = q * cda
        self.downforce, self.drag, self.cla_now, self.cda_now = downforce, drag, cla, cda
        aero_front = 0.44
        L = CAR["wheelbase"]
        x_cg = -L / 2 + L * (1 - CAR["rear_static"])
        x_cp = L / 2 - L * (1 - aero_front)      # centre of pressure
        f_body = np.array([0.0, 0.0, -downforce])
        if v > 0.5:
            f_body[:2] -= drag * vb[:2] / v
        tq_body = np.array([0.0, (x_cp - x_cg) * downforce + (0.45 - CAR["h_cg"]) * 0.0, 0.0])
        # xfrc_applied acts at the body's centre of mass, in world coordinates
        d.xfrc_applied[self.b_chassis, 0:3] = R @ f_body
        d.xfrc_applied[self.b_chassis, 3:6] = R @ tq_body

        # --- tyre grip: load sensitivity + surface --------------------------------------------
        hw = self.track.half_width
        off_any = False
        fz_ref = self.mass * G / 4
        ycorn = (CAR["track_f"] / 2, -CAR["track_f"] / 2, CAR["track_r"] / 2, -CAR["track_r"] / 2)
        ang = self.yaw - self.track.heading[self.i_c]
        for k in range(4):
            lat_k = self.lat + ycorn[k] * math.cos(ang) + (L / 2 if k < 2 else -L / 2) * math.sin(ang)
            mu = S["mu"] * (1.0 - 0.045 * (self.fz[k] / fz_ref - 1.0))     # heavier-loaded tyre grips a bit less per newton
            mu = float(np.clip(mu, 0.75 * S["mu"], 1.10 * S["mu"]))
            if abs(lat_k) > hw + 1.6:          # beyond the kerb: run-off / grass
                mu = min(mu, 0.95 if abs(lat_k) < hw + 7 else 0.55)
                off_any = True
            self.mu_eff[k] = mu
            m.geom_friction[self.g_tyre[k], 0] = mu
        n_off = sum(1 for k in range(4)
                    if abs(self.lat + ycorn[k] * math.cos(ang) + (L / 2 if k < 2 else -L / 2) * math.sin(ang)) > hw + 1.6)
        self.offtrack = n_off == 4
        if self.offtrack:
            self.lap_valid = False

        # --- power unit ------------------------------------------------------------------------
        thr = float(np.clip(c["throttle"], 0, 1))
        brk = float(np.clip(c["brake"], 0, 1))
        r = CAR["r_wheel"]
        # state-of-charge regulator: nudge the planned cut-off speed so the battery returns to ~50 %
        self.v_cut_eff = self.v_cut * float(np.clip(1 + 1.5 * (self.soc - 0.5), 0.6, 1.35))
        p_ers = P_ERS if (S["ers"] and self.soc > 0.005 and v < self.v_cut_eff) else 0.0
        # 2026-style taper: electric power fades out between 290 and 345 km/h
        p_ers *= float(np.clip((95.8 - v) / 15.3, 0.0, 1.0))
        p_avail = P_ICE + p_ers
        f_drive = thr * min(F_DRIVE_MAX, p_avail / max(v, 6.0))
        # traction control, two layers like a real ECU:
        #  (1) model-based: never ask for more force than the rear tyres can carry (mu * load, minus what cornering uses)
        #  (2) feedback: trim further if measured wheel slip still exceeds ~8 %
        self.tc_active = False
        if S["tc"] and thr > 0:
            ay_use = min(1.0, abs(getattr(self, "ay", 0.0)) / max(S["mu"] * (G + downforce / self.mass), 1.0))
            f_cap = 0.96 * (self.mu_eff[2] * self.fz_f[2] + self.mu_eff[3] * self.fz_f[3]) * math.sqrt(max(0.05, 1 - ay_use ** 2))
            if f_drive > f_cap:
                f_drive = f_cap
                self.tc_active = True
            s_r = max(self.slip[2], self.slip[3])
            self._tc_trim += (-(s_r - 0.08) * 6.0 if s_r > 0.08 else 1.5) * dtc
            self._tc_trim = float(np.clip(self._tc_trim, 0.25, 1.0))
            f_drive *= self._tc_trim
            if self._tc_trim < 0.98:
                self.tc_active = True
        else:
            self._tc_trim = 1.0
        # the power unit cannot change torque instantly: 25 ms first-order lag
        self._f_drive_f += (f_drive - self._f_drive_f) * min(1.0, dtc / 0.025)
        f_drive = self._f_drive_f
        t_drive = f_drive * r / 2
        p_used = f_drive * max(vx, 0)
        self.ers_kw = 0.0
        if p_ers > 0 and thr > 0:
            used = float(np.clip(p_used - P_ICE, 0.0, p_ers))      # engine first, battery tops up
            self.soc -= used * dtc / E_BATT
            self.ers_kw = used / 1e3
        # --- brakes + ABS + regeneration ---------------------------------------------------------
        bias = S["brake_bias"]
        t_f = brk * T_BRAKE_MAX * (bias / 0.58)
        t_r = brk * T_BRAKE_MAX * ((1 - bias) / 0.58)
        tb = [t_f, t_f, t_r, t_r]
        self.abs_active = False
        if S["abs"] and brk > 0:
            for k in range(4):
                cap = 0.97 * self.mu_eff[k] * self.fz_f[k] * r          # most torque this tyre can hold
                if tb[k] > cap:
                    tb[k] = cap
                    self.abs_active = True
                if self.slip[k] < -0.10:
                    tb[k] *= float(np.clip(1 + (self.slip[k] + 0.10) / 0.10, 0.2, 1))
                    self.abs_active = True
        if brk > 0 and S["ers"] and v > 15:
            regen = min(P_ERS, (tb[2] + tb[3]) * max(vx, 0) / r)
            self.soc += 0.85 * regen * dtc / E_BATT
            self.ers_kw = -0.85 * regen / 1e3
        self.soc = float(np.clip(self.soc, 0.0, 1.0))
        for k in range(4):
            w = d.qvel[self.dof_spin[k]]
            t = -tb[k] * math.tanh(w / 1.5)                 # brake torque always opposes rotation
            if k >= 2:
                t += t_drive
                if thr < 0.02 and brk == 0:
                    t += -90.0 * math.tanh(w / 3)           # engine braking
            d.ctrl[2 + k] = t
        # --- steering ----------------------------------------------------------------------------
        st = float(np.clip(c["steer"], -1, 1)) * CAR["steer_max"]
        d.ctrl[0] = st
        d.ctrl[1] = st
        self.power = p_used
        self.f_drive = f_drive
        # visual: wing flaps and rain light
        if self._rw_quat0 is not None:
            a = math.radians(22.0) * o
            dq = np.array([math.cos(a / 2), 0, math.sin(a / 2), 0])
            q = np.zeros(4)
            mujoco.mju_mulQuat(q, dq, self._rw_quat0)      # rotate about the car's y axis (mesh geoms have their own frame)
            m.geom_quat[self.g_rwflap] = q
            a2 = math.radians(18.0) * o
            dq2 = np.array([math.cos(a2 / 2), 0, math.sin(a2 / 2), 0])
            mujoco.mju_mulQuat(q, dq2, self._fw_quat0)
            m.geom_quat[self.g_fwflap] = q
        if self.g_rain >= 0:
            m.geom_rgba[self.g_rain] = (1.0, 0.08, 0.05, 1) if (brk > 0.05 or self.soc < 0.1) else (0.25, 0.03, 0.03, 1)

    def step(self, n_ctrl: int = 1):
        """Advance n_ctrl control periods (5 ms each)."""
        d, m = self.d, self.m
        for _ in range(n_ctrl):
            self._apply_forces()
            v0 = self.v_body.copy()
            s0 = self.s_now
            for _ in range(CTRL_EVERY):
                mujoco.mj_step(m, d)
            self.step_count += CTRL_EVERY
            self.t += self.dt * CTRL_EVERY
            self._update_measurements()
            dtc = self.dt * CTRL_EVERY
            # accelerations in the car frame (longitudinal, lateral) from velocity change + rotation
            ax = (self.v_body[0] - v0[0]) / dtc - self.yaw_rate * self.v_body[1]
            ay = (self.v_body[1] - v0[1]) / dtc + self.yaw_rate * self.v_body[0]
            a_f = 0.25
            self.ax = (1 - a_f) * getattr(self, "ax", 0.0) + a_f * ax
            self.ay = (1 - a_f) * getattr(self, "ay", 0.0) + a_f * ay
            self.dist += self.speed * dtc
            self._lap_logic(s0)
        return self.telemetry()

    def _lap_logic(self, s_prev):
        T = self.track
        s = self.s_now
        ds = s - s_prev
        crossed = ds < -0.5 * T.length          # wrapped past the start line going forwards
        if self.lap_t0 is None:
            if self.speed > 1.0:
                self.lap_t0 = self.t
                self._sector_t0 = self.t
                self._sector = int(np.searchsorted(self.sector_idx, self.i_c, side="right") - 1)
            return
        self.lap_time = self.t - self.lap_t0
        if not crossed and (len(self.trace) == 0 or s - self.trace[-1][0] >= 4.0):
            self.trace.append((s, self.speed, self.ctrl["throttle"], self.ctrl["brake"], self.ctrl["steer"],
                               self.ax, self.ay, self.lap_time, float(self.d.qpos[0]), float(self.d.qpos[1]),
                               self.yaw, self.soc))
        sec = int(np.searchsorted(self.sector_idx, self.i_c, side="right") - 1)
        if sec != self._sector and not crossed and sec == (self._sector + 1) % 3:
            self.sectors[self._sector] = self.t - self._sector_t0
            self._sector_t0 = self.t
            self._sector = sec
        if crossed:
            full = not self._partial
            if full:
                self.sectors[2] = self.t - self._sector_t0
                self.last_lap = self.lap_time
                self.last_lap_valid = self.lap_valid
                self.last_sectors = list(self.sectors)
                self.last_trace = self.trace
                if self.lap_valid and (self.best_lap is None or self.lap_time < self.best_lap):
                    self.best_lap = self.lap_time
                    self.best_trace = self.trace
                self.lap += 1
            self._partial = False
            self.trace = []
            self.sectors = [None, None, None]
            self.lap_t0 = self.t
            self._sector_t0 = self.t
            self._sector = 0
            self.lap_valid = True

    # ---- output ------------------------------------------------------------------------------
    def telemetry(self):
        d = self.d
        st = 0.5 * (d.qpos[self.q_steer[0]] + d.qpos[self.q_steer[1]])
        return dict(
            t=round(self.t, 3), x=float(d.qpos[0]), y=float(d.qpos[1]), yaw=self.yaw,
            v=self.speed, kph=self.speed * 3.6, ax=getattr(self, "ax", 0.0), ay=getattr(self, "ay", 0.0),
            throttle=self.ctrl["throttle"], brake=self.ctrl["brake"], steer=self.ctrl["steer"], steer_rad=float(st),
            fz=[float(v) for v in self.fz_d], slip=[float(v) for v in self.slip], mu=[float(v) for v in self.mu_eff],
            susp=[float(d.qpos[q]) for q in self.q_susp],
            downforce=getattr(self, "downforce", 0.0), drag=getattr(self, "drag", 0.0),
            power=getattr(self, "power", 0.0), soc=self.soc, ers_kw=self.ers_kw, straight=self.straight_open,
            abs=self.abs_active, tc=self.tc_active, s=self.s_now, lat=self.lat, lat_line=self.lat_line,
            station=self.i_c, lap=self.lap, lap_time=self.lap_time if self.lap_t0 is not None else 0.0,
            last_lap=self.last_lap, best_lap=self.best_lap, sectors=self.sectors, sector=self._sector,
            valid=self.lap_valid, offtrack=self.offtrack, bottoming=self.bottoming, dist=self.dist,
            v_target=float(self.qss["v"][self.i_l]) if self.qss else 0.0,
        )
