"""Builds the MuJoCo model (MJCF text) of the car and the circuit.

Read the XML this produces (model/car_scene.xml) - it is the best MJCF lesson in the project:
  chassis (free joint) -> 4 x hub (slide joint = suspension) -> [front: steer hinge] -> wheel (spin hinge)
"""
from __future__ import annotations
import json
import os
import numpy as np
from .meshes import build_car_meshes, build_track_meshes

# ---- car constants (2026-regulation sized single seater) -------------------------------------
CAR = dict(
    mass=768.0,            # kg, 2026 minimum incl. driver
    wheelbase=3.40,        # m
    track_f=1.62, track_r=1.56,
    r_wheel=0.36,          # m (720 mm tyre)
    w_front=0.28, w_rear=0.375,   # 2026 tyre widths, m
    h_cg=0.28,
    rear_static=0.55,      # 55 % of the weight on the rear axle
    m_unsprung_f=21.0, m_unsprung_r=24.0,
    k_f=210e3, k_r=190e3,  # wheel rates N/m
    c_f=8.5e3, c_r=8.5e3,  # damping N s/m
    steer_max=0.34,        # rad at the wheels
)

from .paths import MODEL_DIR, ASSET_DIR, CUSTOM_DIR
import threading
_BUILD_LOCK = threading.Lock()
_BUILT = {}


def _custom_body():
    """Optional: your own CAD. Drop body.stl or body.obj into model/custom/ (see README)."""
    for ext in ("stl", "obj", "STL", "OBJ"):
        p = os.path.join(CUSTOM_DIR, f"body.{ext}")
        if os.path.exists(p):
            cfg = dict(scale=[1, 1, 1], pos=[0, 0, 0], euler=[0, 0, 0], rgba=[0.10, 0.12, 0.15, 1],
                       keep_wings=True)
            cp = os.path.join(CUSTOM_DIR, "custom.json")
            if os.path.exists(cp):
                with open(cp) as f:
                    cfg.update(json.load(f))
            return p, cfg
    return None, None


def car_xml(track, with_track=True) -> str:
    C = CAR
    L, a_r = C["wheelbase"], C["wheelbase"] * (1 - C["rear_static"])   # CG is a_r ahead of the rear axle... (see below)
    xf, xr = L / 2, -L / 2
    x_cg = xr + L * (1 - C["rear_static"])  # 55 % rear -> CG 45 % of L ahead of the rear axle
    r = C["r_wheel"]
    m_chassis = C["mass"] - 2 * C["m_unsprung_f"] - 2 * C["m_unsprung_r"]
    g = 9.81
    fz_f = (C["mass"] * g * (1 - C["rear_static"])) / 2 - C["m_unsprung_f"] * g
    fz_r = (C["mass"] * g * C["rear_static"]) / 2 - C["m_unsprung_r"] * g

    car_files = build_car_meshes(ASSET_DIR)
    custom_path, custom = _custom_body()

    mesh_assets = "".join(f'<mesh name="{k}" file="{v}"/>' for k, v in car_files.items())
    if custom_path:
        sc = " ".join(str(v) for v in custom["scale"])
        mesh_assets += f'<mesh name="custom_body" file="{os.path.relpath(custom_path, ASSET_DIR)}" scale="{sc}"/>'

    track_geoms, track_assets = "", ""
    if with_track:
        tf = build_track_meshes(track, ASSET_DIR)
        track_assets = "".join(f'<mesh name="trk_{k}" file="{v}"/>' for k, v in tf.items())
        mats = dict(asphalt="asphalt", line_l="white", line_r="white", kerb_a="kerb_red", kerb_b="white",
                    runoff="runoff")
        for k in tf:
            track_geoms += (f'<geom name="trk_{k}" type="mesh" mesh="trk_{k}" material="{mats[k]}" '
                            f'contype="0" conaffinity="0" group="1"/>')
        # start/finish line, gantry and brake boards
        c0, t0, n0 = track.center[0], track.tan[0], track.nrm[0]
        yaw0 = np.degrees(np.arctan2(t0[1], t0[0]))
        hw = track.half_width
        track_geoms += (f'<geom type="box" pos="{c0[0]:.2f} {c0[1]:.2f} 0.007" euler="0 0 {yaw0:.2f}" '
                        f'size="0.4 {hw:.2f} 0.001" material="white" contype="0" conaffinity="0"/>')
        for sgn in (1, -1):
            p = c0 + n0 * sgn * (hw + 2.2)
            track_geoms += (f'<geom type="box" pos="{p[0]:.2f} {p[1]:.2f} 3.6" size="0.25 0.25 3.6" '
                            f'material="steel" contype="0" conaffinity="0"/>')
        track_geoms += (f'<geom type="box" pos="{c0[0]:.2f} {c0[1]:.2f} 7.0" euler="0 0 {yaw0:.2f}" '
                        f'size="0.3 {hw + 2.4:.2f} 0.35" material="steel" contype="0" conaffinity="0"/>')
        track_geoms += (f'<geom type="box" pos="{c0[0]:.2f} {c0[1]:.2f} 6.95" euler="0 0 {yaw0:.2f}" '
                        f'size="0.32 {hw:.2f} 0.22" material="accent" contype="0" conaffinity="0"/>')
        # 150 / 100 / 50 m boards before each heavy braking zone
        k = np.abs(track.kappa)
        n = track.n
        zones, i = [], 0
        while i < n:
            if k[i] > 1 / 95 and k[(i - 12) % n] < 1 / 300:
                zones.append(i)
                i += 40
            i += 1
        for z in zones:
            side = -np.sign(track.kappa[z]) or 1.0
            for dist, h in ((150, 1.5), (100, 1.5), (50, 1.5)):
                j = (z - int(dist / track.ds)) % n
                p = track.center[j] + track.nrm[j] * side * (hw + 2.6)
                yaw = np.degrees(track.heading[j])
                nb = dist // 50
                track_geoms += (f'<geom type="box" pos="{p[0]:.2f} {p[1]:.2f} 1.0" euler="0 0 {yaw:.2f}" '
                                f'size="0.06 0.75 0.5" material="board" contype="0" conaffinity="0"/>')
                for b in range(nb):
                    q = p + track.nrm[j] * (-0.5 + 0.5 * b + (3 - nb) * 0.25)
                    track_geoms += (f'<geom type="box" pos="{q[0]:.2f} {q[1]:.2f} 1.0" euler="0 0 {yaw:.2f}" '
                                    f'size="0.07 0.09 0.36" material="accent" contype="0" conaffinity="0"/>')

    def wheel(name, x, y, front):
        w = C["w_front"] if front else C["w_rear"]
        mu_ = C["m_unsprung_f"] if front else C["m_unsprung_r"]
        k_ = C["k_f"] if front else C["k_r"]
        c_ = C["c_f"] if front else C["c_r"]
        fz = fz_f if front else fz_r
        side = 1 if y > 0 else -1
        steer_open = (f'<body name="knuckle_{name}"><inertial pos="0 0 0" mass="4" diaginertia="0.05 0.05 0.05"/>'
                      f'<joint name="steer_{name}" type="hinge" axis="0 0 1" range="-26 26" damping="60" armature="0.4"/>'
                      ) if front else ""
        steer_close = "</body>" if front else ""
        iw = 0.5 * 14 * r * r
        yo = side * (w / 2 + 0.004)
        spokes = "".join(
            f'<geom type="box" pos="0 {yo:.3f} 0" euler="0 {ang} 0" size="0.215 0.004 0.018" material="rim_hi" '
            f'contype="0" conaffinity="0"/>' for ang in (0, 60, 120))
        return f'''
      <body name="hub_{name}" pos="{x:.3f} {y:.3f} {r:.3f}">
        <inertial pos="0 0 0" mass="{mu_ - 14 - (4 if front else 0):.2f}" diaginertia="0.08 0.08 0.08"/>
        <joint name="susp_{name}" type="slide" axis="0 0 1" range="-0.045 0.05" stiffness="{k_:.0f}"
               springref="{-fz / k_:.5f}" damping="{c_:.0f}"/>
        {steer_open}
        <body name="wheel_{name}">
          <inertial pos="0 0 0" mass="14" diaginertia="{iw * 0.55:.4f} {iw:.4f} {iw * 0.55:.4f}"/>
          <joint name="spin_{name}" type="hinge" axis="0 1 0" damping="0.02" armature="{0.05 if front else 0.9}"/>
          <geom name="tyre_{name}" type="sphere" size="{r:.3f}" rgba="0 0 0 0" group="3"
                friction="1.7 0.005 0.0001" condim="3" solref="0.012 1" solimp="0.9 0.98 0.004"/>
          <geom type="cylinder" euler="90 0 0" size="{r:.3f} {w / 2:.3f}" material="tyre" contype="0" conaffinity="0"/>
          <geom type="cylinder" euler="90 0 0" pos="0 {side * (w / 2 + 0.002):.3f} 0" size="0.235 0.003" material="rim"
                contype="0" conaffinity="0"/>
          <geom type="cylinder" euler="90 0 0" pos="0 {side * (w / 2 + 0.003):.3f} 0" size="0.345 0.0015" material="{'band_f' if front else 'band_r'}"
                contype="0" conaffinity="0"/>
          <geom type="cylinder" euler="90 0 0" pos="0 {side * (w / 2 + 0.0035):.3f} 0" size="0.325 0.002" material="tyre"
                contype="0" conaffinity="0"/>
          <geom type="cylinder" euler="90 0 0" pos="0 {side * (w / 2 + 0.0045):.3f} 0" size="0.235 0.002" material="rim"
                contype="0" conaffinity="0"/>
          {spokes}
        </body>
        {steer_close}
      </body>'''

    def arm(p0, p1, rad=0.012):
        return (f'<geom type="capsule" fromto="{p0[0]:.3f} {p0[1]:.3f} {p0[2]:.3f} {p1[0]:.3f} {p1[1]:.3f} {p1[2]:.3f}" '
                f'size="{rad}" material="carbon" contype="0" conaffinity="0"/>')

    arms = ""
    for x, tw, inner in ((xf, C["track_f"], 0.17), (xr, C["track_r"], 0.20)):
        for s in (1, -1):
            yo = s * (tw / 2 - 0.20)
            for dz, dx in ((0.47, 0.32), (0.47, -0.30), (0.22, 0.34), (0.22, -0.32)):
                arms += arm((x + dx, s * inner, dz - 0.03), (x, yo, dz))
            arms += arm((x + 0.05, s * inner, 0.42), (x, yo, 0.24), 0.010)   # push/pull rod

    halo = ""
    ring = [(0.92, 0.0, 0.70)] + [(0.92 - 0.95 * t, 0.29 * np.sin(np.pi * 0.5 * min(1, t * 1.6)), 0.70 + 0.03 * t)
                                  for t in np.linspace(0.12, 1, 8)]
    for sgn in (1, -1):
        for p0, p1 in zip(ring[:-1], ring[1:]):
            halo += arm((p0[0], sgn * p0[1], p0[2]), (p1[0], sgn * p1[1], p1[2]), 0.022)
    halo += arm((1.02, 0, 0.52), (0.92, 0, 0.70), 0.022)

    if custom_path:
        e = " ".join(str(v) for v in custom["euler"])
        p = " ".join(str(v) for v in custom["pos"])
        c = " ".join(str(v) for v in custom["rgba"])
        body_vis = (f'<geom type="mesh" mesh="custom_body" pos="{p}" euler="{e}" rgba="{c}" '
                    f'contype="0" conaffinity="0"/>')
        show_wings = bool(custom.get("keep_wings", True))
    else:
        body_vis = '''
        <geom type="mesh" mesh="tub" material="body" contype="0" conaffinity="0"/>
        <geom type="mesh" mesh="cover" material="body" contype="0" conaffinity="0"/>
        <geom type="mesh" mesh="pod_l" material="body" contype="0" conaffinity="0"/>
        <geom type="mesh" mesh="pod_r" material="body" contype="0" conaffinity="0"/>
        <geom type="ellipsoid" pos="0.42 0 0.565" size="0.36 0.20 0.07" material="cockpit" contype="0" conaffinity="0"/>
        <geom type="sphere" pos="0.30 0 0.70" size="0.125" material="helmet" contype="0" conaffinity="0"/>
        <geom type="box" pos="0.385 0 0.715" size="0.045 0.085 0.028" material="visor" contype="0" conaffinity="0"/>
        <geom type="box" pos="-0.30 0 0.985" size="0.07 0.012 0.06" material="carbon" contype="0" conaffinity="0"/>
        <geom type="box" pos="-0.24 0 1.055" size="0.03 0.05 0.012" material="accent" contype="0" conaffinity="0"/>
        ''' + halo
        show_wings = True

    wings = ""
    if show_wings:
        wings = f'''
        <geom type="mesh" mesh="fw_main" pos="2.78 0 0.115" material="carbon" contype="0" conaffinity="0"/>
        <geom type="mesh" mesh="fw_flap1" pos="2.50 0 0.175" material="carbon" contype="0" conaffinity="0"/>
        <geom name="fw_flap" type="mesh" mesh="fw_flap2" pos="2.36 0 0.235" material="accent" contype="0" conaffinity="0"/>
        <geom type="box" pos="2.50 0.93 0.20" size="0.26 0.008 0.12" material="carbon" contype="0" conaffinity="0"/>
        <geom type="box" pos="2.50 -0.93 0.20" size="0.26 0.008 0.12" material="carbon" contype="0" conaffinity="0"/>
        <geom type="mesh" mesh="rw_main" pos="-1.82 0 0.86" material="carbon" contype="0" conaffinity="0"/>
        <geom name="rw_flap" type="mesh" mesh="rw_flap" pos="-2.13 0 0.955" euler="0 -24 0" material="accent" contype="0" conaffinity="0"/>
        <geom type="box" pos="-2.03 0.585 0.80" size="0.27 0.008 0.22" material="carbon" contype="0" conaffinity="0"/>
        <geom type="box" pos="-2.03 -0.585 0.80" size="0.27 0.008 0.22" material="carbon" contype="0" conaffinity="0"/>
        <geom type="box" pos="-1.95 0 0.62" euler="0 -12 0" size="0.10 0.012 0.22" material="carbon" contype="0" conaffinity="0"/>
        <geom type="mesh" mesh="beam" pos="-1.95 0 0.44" material="carbon" contype="0" conaffinity="0"/>
        <geom name="rain_light" type="box" pos="-2.12 0 0.30" size="0.012 0.035 0.05" material="light_off" contype="0" conaffinity="0"/>
        '''

    return f'''<mujoco model="bpl02">
  <compiler angle="degree" meshdir="assets" autolimits="true"/>
  <option timestep="0.001" integrator="implicitfast" cone="elliptic" impratio="6" gravity="0 0 -9.81">
    <flag multiccd="disable"/>
  </option>
  <size memory="20M"/>
  <statistic extent="25" center="0 0 0.5"/>
  <visual>
    <map znear="0.012" zfar="260" shadowclip="0.75" fogstart="18" fogend="90" haze="0.25"/>
    <quality shadowsize="4096" offsamples="4"/>
    <headlight ambient="0.42 0.44 0.48" diffuse="0.30 0.30 0.30" specular="0 0 0"/>
    <rgba haze="0.60 0.66 0.73 1" fog="0.60 0.66 0.73 1"/>
    <global offwidth="1600" offheight="900" fovy="48"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.40 0.50 0.63" rgb2="0.74 0.78 0.82" width="256" height="1536"/>
    <texture name="grass" type="2d" builtin="checker" rgb1="0.22 0.31 0.20" rgb2="0.21 0.295 0.19" width="256" height="256" mark="none"/>
    <material name="grass" texture="grass" texrepeat="60 60" texuniform="true" reflectance="0" specular="0"/>
    <material name="asphalt" rgba="0.155 0.160 0.170 1" specular="0.12" shininess="0.2"/>
    <material name="runoff" rgba="0.36 0.37 0.38 1" specular="0.05"/>
    <material name="white" rgba="0.90 0.90 0.88 1" specular="0.1"/>
    <material name="kerb_red" rgba="0.72 0.16 0.13 1" specular="0.1"/>
    <material name="steel" rgba="0.30 0.32 0.35 1" specular="0.4"/>
    <material name="board" rgba="0.93 0.93 0.91 1"/>
    <material name="body" rgba="0.085 0.10 0.125 1" specular="0.85" shininess="0.9" reflectance="0.12"/>
    <material name="carbon" rgba="0.045 0.048 0.055 1" specular="0.6" shininess="0.7"/>
    <material name="accent" rgba="0.90 0.42 0.12 1" specular="0.6" shininess="0.7"/>
    <material name="cockpit" rgba="0.02 0.02 0.025 1" specular="0.2"/>
    <material name="helmet" rgba="0.88 0.88 0.86 1" specular="0.9" shininess="0.9"/>
    <material name="visor" rgba="0.05 0.06 0.08 1" specular="1" shininess="1"/>
    <material name="tyre" rgba="0.03 0.03 0.032 1" specular="0.15" shininess="0.2"/>
    <material name="rim" rgba="0.11 0.115 0.125 1" specular="0.7" shininess="0.8"/>
    <material name="rim_hi" rgba="0.42 0.44 0.47 1" specular="0.7" shininess="0.8"/>
    <material name="band_f" rgba="0.90 0.42 0.12 1"/>
    <material name="band_r" rgba="0.90 0.42 0.12 1"/>
    <material name="light_off" rgba="0.25 0.03 0.03 1"/>
    <material name="ghost" rgba="0.45 0.75 0.95 0.35"/>
    {mesh_assets}
    {track_assets}
  </asset>
  <default>
    <geom solref="0.006 1"/>
  </default>
  <worldbody>
    <light name="fill" directional="true" pos="0 0 60" dir="-0.5 -0.4 -0.6" diffuse="0.18 0.20 0.24" specular="0 0 0" castshadow="false"/>
    <geom name="ground" type="plane" size="0 0 1" rgba="0 0 0 0" group="3" friction="0.3 0.005 0.0001" condim="3"/>
    <geom name="grass" type="plane" pos="0 0 -0.09" size="0 0 1" material="grass" contype="0" conaffinity="0"/>
    {track_geoms}
    <body name="chassis" pos="0 0 0.0">
      <freejoint name="root"/>
      <inertial pos="{x_cg:.3f} 0 {C['h_cg'] + 0.01:.3f}" mass="{m_chassis:.1f}" diaginertia="115 760 820"/>
      <light name="sun" mode="trackcom" directional="true" pos="-7 -5 20" dir="0.35 0.25 -1" diffuse="0.95 0.92 0.86" specular="0.35 0.35 0.35" castshadow="true"/>
      <site name="cg" pos="{x_cg:.3f} 0 {C['h_cg']:.3f}" size="0.01"/>
      <camera name="onboard" pos="-0.22 0 1.13" xyaxes="0 -1 0 0.16 0 1" fovy="58"/>
      <camera name="nose" pos="2.30 0 0.42" xyaxes="0 -1 0 0.05 0 1" fovy="70"/>
      <camera name="rear_wing" pos="-3.6 0 1.75" xyaxes="0 -1 0 0.30 0 1" fovy="55"/>
      <geom name="blob" type="ellipsoid" pos="0.1 0 0.016" size="2.95 1.08 0.003" rgba="0 0 0 0.46" contype="0" conaffinity="0"/>
      <geom name="blob2" type="ellipsoid" pos="0.0 0 0.018" size="2.3 0.72 0.003" rgba="0 0 0 0.30" contype="0" conaffinity="0"/>
      <geom name="plank" type="box" pos="-0.05 0 0.074" size="1.55 0.25 0.008" rgba="0.30 0.22 0.14 1" friction="0.25 0.005 0.0001"/>
      <geom type="box" pos="-0.15 0 0.092" size="1.62 0.74 0.010" material="carbon" contype="0" conaffinity="0"/>
      <geom type="box" pos="-1.86 0 0.135" euler="0 -14 0" size="0.26 0.52 0.008" material="carbon" contype="0" conaffinity="0"/>
      {body_vis}
      {wings}
      {arms}
      {wheel("fl", xf, C["track_f"] / 2, True)}
      {wheel("fr", xf, -C["track_f"] / 2, True)}
      {wheel("rl", xr, C["track_r"] / 2, False)}
      {wheel("rr", xr, -C["track_r"] / 2, False)}
    </body>
  </worldbody>
  <contact>
    <exclude body1="chassis" body2="wheel_fl"/><exclude body1="chassis" body2="wheel_fr"/>
    <exclude body1="chassis" body2="wheel_rl"/><exclude body1="chassis" body2="wheel_rr"/>
  </contact>
  <actuator>
    <position name="steer_l" joint="steer_fl" kp="22000" ctrlrange="-0.5 0.5"/>
    <position name="steer_r" joint="steer_fr" kp="22000" ctrlrange="-0.5 0.5"/>
    <motor name="tq_fl" joint="spin_fl" ctrlrange="-9000 9000"/>
    <motor name="tq_fr" joint="spin_fr" ctrlrange="-9000 9000"/>
    <motor name="tq_rl" joint="spin_rl" ctrlrange="-9000 9000"/>
    <motor name="tq_rr" joint="spin_rr" ctrlrange="-9000 9000"/>
  </actuator>
  <sensor>
    <accelerometer name="acc" site="cg"/>
    <gyro name="gyro" site="cg"/>
  </sensor>
</mujoco>
'''


def build(track, write=True):
    """Return (xml_text, path). The XML is written to model/car_scene.xml so you can open it in MuJoCo too.
    Meshes are generated once per run; every simulator instance then loads the same files."""
    with _BUILD_LOCK:
        key = id(track.__class__), track.n, round(track.length, 3)
        if key not in _BUILT:
            xml = car_xml(track)
            path = os.path.join(MODEL_DIR, "car_scene.xml")
            with open(path, "w") as f:
                f.write(xml)
            _BUILT[key] = (xml, path)
        return _BUILT[key]
