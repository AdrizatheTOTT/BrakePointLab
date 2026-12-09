"""Gymnasium environment around the same car, for training a learned driver (PPO, SAC ...).

    pip install gymnasium stable-baselines3
    from bpl.gym_env import RacingEnv
    env = RacingEnv()

Observation (17): speed, lateral offset, heading error, yaw rate, lateral/longitudinal g, battery,
                  10 curvature samples of the centre line ahead (every 16 m).
Action (2)      : steer [-1, 1], pedal [-1 brake .. +1 throttle].
Reward          : metres of progress along the track per step, minus penalties for leaving it.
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


class RacingEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, control_hz: int = 20, max_seconds: float = 120.0, random_start: bool = True):
        self.sim = VehicleSim()
        self.n_sub = int(round(200 / control_hz))
        self.max_steps = int(max_seconds * control_hz)
        self.random_start = random_start
        self.action_space = spaces.Box(-1.0, 1.0, (2,), np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, (17,), np.float32)

    def _obs(self):
        S, T = self.sim, self.sim.track
        idx = (S.i_c + 4 * np.arange(1, 11)) % T.n
        e_psi = (S.yaw - T.heading[S.i_c] + math.pi) % (2 * math.pi) - math.pi
        return np.concatenate([[S.speed / 90, S.lat / T.half_width, e_psi, S.yaw_rate, S.ay / 40, S.ax / 40, S.soc],
                               T.kappa[idx] * 40]).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        st = int(self.np_random.integers(0, self.sim.track.n)) if self.random_start else 0
        self.sim.reset(station=st, speed=float(self.np_random.uniform(20, 40)) if self.random_start else 0.0)
        self.k = 0
        self._s = self.sim.s_now
        return self._obs(), {}

    def step(self, action):
        S = self.sim
        steer, pedal = float(np.clip(action[0], -1, 1)), float(np.clip(action[1], -1, 1))
        a_lim = S.setup["mu"] * (9.81 + S.downforce / S.mass)
        lim = min(1.0, math.atan(3.4 * a_lim / max(S.speed ** 2, 1.0)) / 0.34)
        S.ctrl.update(steer=steer * max(lim, 0.02), throttle=max(pedal, 0.0), brake=max(-pedal, 0.0), straight=False)
        S.step(self.n_sub)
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
