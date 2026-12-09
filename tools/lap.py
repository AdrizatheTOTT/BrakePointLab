"""Headless autopilot lap: prints the result, saves the telemetry CSV and (if matplotlib is installed) a plot.

    python tools/lap.py                 default setup
    python tools/lap.py --wing 8 --mu 1.5 --fuel 60
    python tools/lap.py --sweep wing    lap time against wing level, plan vs MuJoCo
"""
import argparse, csv, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from bpl.sim import VehicleSim
from bpl.autopilot import run_lap
from bpl.optimizer import sweep
from bpl.paths import RUNS_DIR

ap = argparse.ArgumentParser()
ap.add_argument("--wing", type=float, default=6)
ap.add_argument("--mu", type=float, default=1.7)
ap.add_argument("--fuel", type=float, default=30)
ap.add_argument("--no-ers", action="store_true")
ap.add_argument("--no-abs", action="store_true")
ap.add_argument("--no-tc", action="store_true")
ap.add_argument("--sweep", choices=["wing", "mu", "fuel", "brake_bias"])
a = ap.parse_args()
sim = VehicleSim(setup=dict(wing=a.wing, mu=a.mu, fuel=a.fuel, ers=not a.no_ers, abs=not a.no_abs, tc=not a.no_tc))
if a.sweep:
    vals = dict(wing=range(1, 11), mu=[1.1, 1.3, 1.5, 1.7, 1.9], fuel=[0, 25, 50, 75, 100],
                brake_bias=[0.5, 0.54, 0.58, 0.62, 0.66])[a.sweep]
    print(f"{a.sweep:>10} {'plan':>8} {'MuJoCo':>8} {'gap':>6} {'vmax':>6} {'vmin':>6}")
    rows = sweep(a.sweep, list(vals), sim=sim,
                 progress=lambda k, n, r: print(f"{r['value']:>10} {r['predicted']:8.2f} "
                                                + (f"{r['lap_time']:8.2f} {r['lap_time'] - r['predicted']:+6.2f}" if r['lap_time'] else "   lost control")
                                                + f" {r['v_max']:6.0f} {r['v_min']:6.0f}"))
    sys.exit(0)
t0 = time.time()
r = run_lap(sim, laps=1)
if not r["lap_time"]:
    print("The autopilot did not finish the lap (lost control). Try with ABS and traction control on.")
    sys.exit(1)
tr = np.array(r["trace"])
name = os.path.join(RUNS_DIR, f"autopilot_wing{a.wing:g}_{r['lap_time']:.3f}s.csv")
with open(name, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["s_m", "v_mps", "throttle", "brake", "steer", "ax_mps2", "ay_mps2", "t_s", "x_m", "y_m", "yaw_rad", "soc"])
    w.writerows(np.round(tr, 4).tolist())
print(f"plan (QSS)   {r['predicted']:.3f} s")
print(f"MuJoCo lap   {r['lap_time']:.3f} s   sectors {[round(x, 3) for x in r['sectors']]}   valid={r['valid']}")
print(f"gap          {r['lap_time'] - r['predicted']:+.3f} s ({100 * (r['lap_time'] / r['predicted'] - 1):+.2f} %)")
print(f"top speed    {r['v_max']:.0f} km/h, slowest corner {r['v_min']:.0f} km/h, max line error {r['max_line_error']:.2f} m")
print(f"ERS cut-off  {min(sim.v_cut, 100) * 3.6:.0f} km/h   computed in {time.time() - t0:.1f} s")
print("saved", name)
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    L = sim.line
    fig, ax = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    ax[0].plot(L["s"] * sim.track.length / L["length"], sim.qss["v"] * 3.6, "--", color="gray", label="plan (QSS)")
    ax[0].plot(tr[:, 0], tr[:, 1] * 3.6, label="MuJoCo")
    ax[0].set_ylabel("km/h"); ax[0].legend()
    ax[1].plot(tr[:, 0], tr[:, 2], color="g", label="throttle"); ax[1].plot(tr[:, 0], tr[:, 3], color="r", label="brake"); ax[1].legend()
    ax[2].plot(tr[:, 0], tr[:, 5] / 9.81, label="long. g"); ax[2].plot(tr[:, 0], tr[:, 6] / 9.81, label="lat. g"); ax[2].legend()
    ax[2].set_xlabel("distance, m")
    fig.suptitle(f"Autopilot lap {r['lap_time']:.3f} s (plan {r['predicted']:.3f} s)")
    fig.tight_layout(); fig.savefig(name.replace(".csv", ".png"), dpi=110)
    print("saved", name.replace(".csv", ".png"))
except ImportError:
    pass
