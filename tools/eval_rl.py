"""Time the learned driver over one flying lap and compare it with the plan and the autopilot.

    python tools/eval_rl.py                              uses runs/ppo_driver.zip
    python tools/eval_rl.py --policy runs/ppo_ckpt/ppo_1000000_steps.zip

Same start as the autopilot's timed lap: 260 m before the line, on the racing line, at 90 % of the planned speed.
Writes runs/<tag>_lap.csv and runs/<tag>_vs_autopilot.png.
"""
import argparse, csv, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from stable_baselines3 import PPO
from bpl.gym_env import RacingEnv
from bpl.autopilot import run_lap
from bpl.sim import VehicleSim
from bpl.paths import RUNS_DIR


def drive(policy_path, max_seconds=200.0):
    env = RacingEnv(random_start=False, max_seconds=max_seconds)
    model = PPO.load(policy_path, device="cpu")
    S = env.sim
    env.reset(seed=0)
    n = S.track.n
    st = (n - int(260 / S.track.ds)) % n
    S.reset(station=st, speed=float(S.qss["v"][st]) * 0.9, on_line=True)
    env._s = S.s_now
    obs = env._obs()
    max_lat, v_max, v_min, t, off = 0.0, 0.0, 1e9, 0.0, False
    while S.lap < 1 and t < max_seconds:
        act, _ = model.predict(obs, deterministic=True)
        obs, _, term, trunc, _ = env.step(act)
        t += env.n_sub * 0.005
        if S.lap_t0 is not None and not S._partial:
            max_lat = max(max_lat, abs(S.lat)); v_max = max(v_max, S.speed); v_min = min(v_min, S.speed)
        if term:
            off = True
            break
    done = S.lap >= 1
    return dict(finished=bool(done), lap_time=float(S.last_lap) if done and S.last_lap else None,
                valid=bool(getattr(S, "last_lap_valid", False)) if done else False, left_track=off,
                max_offset_from_centre=round(max_lat, 2), half_width=float(S.track.half_width),
                v_max=round(v_max * 3.6, 1), v_min=round(v_min * 3.6, 1) if v_min < 1e8 else None,
                trace=np.array(S.last_trace) if done and S.last_trace is not None else None, planned=float(S.qss["lap_time"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default=os.path.join(RUNS_DIR, "ppo_driver.zip"))
    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("--tag", default="ppo", help="name used for the output files")
    a = ap.parse_args()
    r = drive(a.policy)
    tr = r.pop("trace")
    sim = VehicleSim()
    auto = run_lap(sim, laps=1)
    r["autopilot_lap"] = auto["lap_time"]
    if tr is not None:
        r["battery_start_end"] = [round(float(tr[0, 11]), 3), round(float(tr[-1, 11]), 3)]
    print(json.dumps(r, indent=1))
    json.dump(r, open(os.path.join(RUNS_DIR, f"{a.tag}_result.json"), "w"), indent=1)
    if tr is not None and not a.no_plot:
        with open(os.path.join(RUNS_DIR, f"{a.tag}_lap.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["s_m", "v_mps", "throttle", "brake", "steer", "ax_mps2", "ay_mps2", "t_s", "x_m", "y_m", "yaw_rad", "soc"])
            w.writerows(np.round(tr, 4).tolist())
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        at = np.array(auto["trace"])
        L = sim.line
        fig, ax = plt.subplots(figsize=(11, 4))
        ax.plot(L["s"] * sim.track.length / L["length"], sim.qss["v"] * 3.6, "--", color="gray", label=f"plan {r['planned']:.2f} s")
        ax.plot(at[:, 0], at[:, 1] * 3.6, label=f"autopilot {auto['lap_time']:.2f} s")
        ax.plot(tr[:, 0], tr[:, 1] * 3.6, label=f"learned driver ({a.tag}) {r['lap_time']:.2f} s")
        ax.set_xlabel("distance, m"); ax.set_ylabel("km/h"); ax.legend(); fig.tight_layout()
        fig.savefig(os.path.join(RUNS_DIR, f"{a.tag}_vs_autopilot.png"), dpi=120)
