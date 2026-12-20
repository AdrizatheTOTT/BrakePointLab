"""Gymnasium environment around the same car, for training a learned driver (PPO, SAC ...).

    pip install gymnasium stable-baselines3
    from bpl.gym_env import RacingEnv
    env = RacingEnv()

The driver gets what the rule-based autopilot gets: the planned racing line and the planned speeds ahead.
Observation (22): speed, cross-track error from the racing line, heading error from the line, yaw rate,
                  lateral g, longitudinal g, battery, offset from the track centre,
                  10 curvature samples of the racing line ahead (every 16 m),
                  planned speed minus own speed at 0, 32, 64 and 128 m ahead.
Action (2)      : steer [-1, 1] (scaled by speed so full lock is always just past the grip limit),
                  pedal [-1 brake .. +1 throttle].
Active aero     : automatic. The wings open in the planned straight zones when the car is not braking
                  or cornering hard (the same rule the autopilot uses), so it is not part of the action.
Reward          : metres of progress along the track per step, minus penalties for leaving it.
Control rate    : 20 Hz.
"""
from __future__ import annotations
import math
import numpy as np
try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError as e:  # pragma: no cover
    raise ImportError("RacingEnv needs gymnasium:  pip install gymnasium") from e
from .sim import VehicleSim

OBS_DIM = 22


def steer_limit(S):
    """Fraction of full lock that a steer action of 1 asks for at the present speed."""
    a_lim = S.setup["mu"] * (9.81 + S.downforce / S.mass)
    return min(1.0, 1.6 * math.atan(3.4 * a_lim / max(S.speed ** 2, 1.0)) / 0.34 + 0.03)


def observe(S):
    T, L, n = S.track, S.line, S.track.n
    i, j = S.i_l, (S.i_l + 1) % S.track.n
    dh = (L["heading"][j] - L["heading"][i] + math.pi) % (2 * math.pi) - math.pi
    e_psi = (S.yaw - (L["heading"][i] + S.t_l * dh) + math.pi) % (2 * math.pi) - math.pi
    v_plan = S.qss["v"][(i + np.array([0, 8, 16, 32])) % n]
    return np.concatenate([[S.speed / 90, S.lat_line / 3.0, e_psi, S.yaw_rate, getattr(S, "ay", 0.0) / 40,
                            getattr(S, "ax", 0.0) / 40, S.soc, S.lat / T.half_width],
                           L["kappa"][(i + 4 * np.arange(10)) % n] * 40,
                           (v_plan - S.speed) / 30]).astype(np.float32)


def apply_action(S, action):
    steer, pedal = float(np.clip(action[0], -1, 1)), float(np.clip(action[1], -1, 1))
    brake = max(-pedal, 0.0)
    straight = bool(S.setup["active_aero"] and S.straight_mask[S.i_l] and brake == 0.0
                    and abs(getattr(S, "ay", 0.0)) < 7.0 and abs(S.lat_line) < 2.5)
    S.ctrl.update(steer=steer * steer_limit(S), throttle=max(pedal, 0.0), brake=brake, straight=straight)


class RacingEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, control_hz: int = 20, max_seconds: float = 120.0, random_start: bool = True):
        self.sim = VehicleSim()
        self.n_sub = int(round(200 / control_hz))
        self.max_steps = int(max_seconds * control_hz)
        self.random_start = random_start
        self.action_space = spaces.Box(-1.0, 1.0, (2,), np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, (OBS_DIM,), np.float32)

    def _obs(self):
        return observe(self.sim)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        S = self.sim
        if self.random_start:
            st = int(self.np_random.integers(0, S.track.n))
            S.reset(station=st, speed=float(S.qss["v"][st]) * float(self.np_random.uniform(0.6, 0.95)), on_line=True)
        else:
            S.reset(station=0, speed=0.0)
        self.k = 0
        self._s = S.s_now
        return self._obs(), {}

    def step(self, action):
        S = self.sim
        for _ in range(self.n_sub):
            apply_action(S, action)
            S.step()
        ds = S.s_now - self._s
        L = S.track.length
        ds = ds - L * round(ds / L)
        self._s = S.s_now
        self.k += 1
        off = abs(S.lat) > S.track.half_width + 1.5
        reward = ds / 10.0 - (0.5 if off else 0.0)
        terminated = bool(abs(S.lat) > S.track.half_width + 8.0)
        if terminated:
            reward -= 10.0
        return self._obs(), float(reward), terminated, self.k >= self.max_steps, {"lap": S.lap, "last_lap": S.last_lap}
