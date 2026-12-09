"""Setup studies: run the same lap with different settings and compare (plan vs MuJoCo)."""
from __future__ import annotations
from .sim import VehicleSim, aero_coeffs
from .autopilot import run_lap


def sweep(param: str, values, base_setup: dict | None = None, sim: VehicleSim | None = None, progress=None,
          aggression: float = 1.0):
    """Lap-time sweep over one setup parameter. Returns a list of result rows."""
    sim = sim or VehicleSim(setup=base_setup)
    if base_setup:
        sim.apply_setup(**base_setup)
    rows = []
    for k, val in enumerate(values):
        sim.apply_setup(**{param: val})
        r = run_lap(sim, laps=1, aggression=aggression)
        cla, cda = aero_coeffs(sim.setup["wing"])
        rows.append(dict(value=val, lap_time=r["lap_time"], predicted=r["predicted"], valid=r["valid"],
                         crashed=r["crashed"], v_max=r["v_max"], v_min=r["v_min"], cla=cla, cda=cda,
                         v_cut=min(sim.v_cut, 100.0) * 3.6, max_line_error=float(r["max_line_error"]),
                         sectors=r["sectors"]))
        if progress:
            progress(k + 1, len(values), rows[-1])
    return rows
