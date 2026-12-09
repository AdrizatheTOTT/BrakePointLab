"""Autopilot: follows the optimised racing line at the speeds the lap simulation planned.

Lateral  : steering = feed-forward from path curvature + Stanley-style feedback on heading and cross-track error
Longitud.: look ahead along the planned speed trace, turn the needed acceleration into throttle or brake
This is "plan with a simple model, track with feedback, verify in the full simulator" - the same loop
used for autonomous vehicles and robot arms.
"""
from __future__ import annotations
import math
import numpy as np
from .model import CAR

G = 9.81


class Autopilot:
    def __init__(self, sim, aggression: float = 1.0):
        self.sim = sim
        self.aggr = aggression
        self.steer_prev = 0.0
        self.e_int = 0.0

    def reset(self):
        self.steer_prev = 0.0
        self.e_int = 0.0

    def control(self):
        S = self.sim
        L = S.line
        n = S.track.n
        ds = S.track.ds
        i = S.i_l
        v = max(S.speed, 1.0)
        prof = S.qss["v"] * self.aggr

        # ---- lateral ----------------------------------------------------------------------
        la = int(np.clip(0.11 * v / ds, 1, 12))                    # curvature preview ~0.11 s ahead
        kappa = float(np.mean(L["kappa"][(i + np.arange(0, la + 1)) % n]))
        e_y = S.lat_line                                           # + = car is left of the line
        t = S.t_l
        j = (i + 1) % n
        dh = (L["heading"][j] - L["heading"][i] + math.pi) % (2 * math.pi) - math.pi
        path_heading = L["heading"][i] + t * dh
        e_psi = (S.yaw - path_heading + math.pi) % (2 * math.pi) - math.pi
        wb = CAR["wheelbase"]
        # understeer allowance: at high lateral g the fronts need a little extra angle
        k_us = 0.0005
        ff = math.atan(wb * kappa) + k_us * v * v * kappa
        self.e_int = float(np.clip(self.e_int + e_y * 0.005, -3.0, 3.0)) * (0.998 if abs(e_y) < 0.05 else 1.0)
        fb = -1.25 * e_psi - math.atan2(2.4 * e_y, 6.0 + 0.5 * v) - 0.02 * self.e_int
        # yaw damping keeps the tail in line at speed
        yaw_rate_ref = v * kappa
        fb += -0.03 * (S.yaw_rate - yaw_rate_ref)
        delta = ff + fb
        steer = float(np.clip(delta / CAR["steer_max"], -1, 1))
        steer = self.steer_prev + float(np.clip(steer - self.steer_prev, -0.12, 0.12))   # servo rate limit
        self.steer_prev = steer

        # ---- longitudinal -----------------------------------------------------------------
        look = max(6.0, 0.16 * v)
        k_ahead = (i + int(look / ds) + 1) % n
        v_t = float(prof[k_ahead])
        v_here = float(prof[i])
        a_des = (v_t * v_t - v * v) / (2 * look) + 1.4 * (v_here - v)
        # be gentle when far from the line or sideways
        err_scale = 1.0 / (1.0 + 0.5 * max(0.0, abs(e_y) - 1.0) + 5.0 * max(0.0, abs(e_psi) - 0.03))
        car = S.car_params()
        a_grip = car["mu"] * (G + S.downforce / S.mass) if hasattr(S, "downforce") else car["mu"] * G
        if a_des >= 0:
            from .track import ers_power
            f_avail = min(car["f_max"], (car["p_ice"] + ers_power(v, car)) / max(v, 6.0))
            a_avail = max(f_avail / S.mass - getattr(S, "drag", 0.0) / S.mass, 0.5)
            thr = float(np.clip(a_des / a_avail * 1.25, 0, 1))
            if v > v_here + 0.5 and a_des < 1.0:
                thr = min(thr, 0.4)
            brk = 0.0
            thr *= max(0.25, err_scale)
        else:
            thr = 0.0
            a_drag = getattr(S, "drag", 0.0) / S.mass
            need = -a_des - a_drag
            # pedal -> deceleration: full pedal is about the tyre limit
            brk = float(np.clip(need / max(a_grip, 1.0), 0, 1)) if need > 0.25 else 0.0
        # active aero: open on the planned straight sections, never while braking or turning hard
        straight = bool(S.setup["active_aero"] and S.straight_mask[i] and brk == 0.0
                        and abs(S.ay if hasattr(S, "ay") else 0) < 7.0 and abs(e_y) < 2.5)
        return dict(throttle=thr, brake=brk, steer=steer, straight=straight)


def run_lap(sim, laps: int = 1, aggression: float = 1.0, max_time: float = 240.0, flying: bool = True,
            on_step=None):
    """Drive `laps` timed laps with the autopilot (after a flying start). Returns a result dict."""
    ap = Autopilot(sim, aggression)
    n = sim.track.n
    if flying:
        st = (n - int(260 / sim.track.ds)) % n         # start 260 m before the line, at planned speed
        sim.reset(station=st, speed=float(sim.qss["v"][st]) * 0.9 * aggression, on_line=True)
    else:
        sim.reset(station=0, on_line=True)
    t_end = sim.t + max_time
    max_lat, v_max, v_min = 0.0, 0.0, 1e9
    target = laps
    crashed = False
    while sim.lap < target and sim.t < t_end:
        sim.ctrl.update(ap.control())
        sim.step()
        if on_step:
            on_step(sim)
        if sim.lap_t0 is not None and not sim._partial:
            max_lat = max(max_lat, abs(sim.lat_line))
            v_max, v_min = max(v_max, sim.speed), min(v_min, sim.speed)
        if abs(sim.lat) > sim.track.half_width + 25 or sim.speed < 0.3 and sim.t > 5:
            crashed = True
            break
    return dict(lap_time=sim.last_lap, best=sim.best_lap, valid=bool(getattr(sim, "last_lap_valid", False)),
                sectors=getattr(sim, "last_sectors", None), predicted=sim.qss["lap_time"] ,
                max_line_error=max_lat, v_max=v_max * 3.6, v_min=v_min * 3.6 if v_min < 1e8 else 0.0,
                crashed=crashed, laps=sim.lap, trace=sim.last_trace)
