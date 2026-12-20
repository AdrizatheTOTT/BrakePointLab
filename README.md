# Brake Point Lab 2 — vehicle dynamics workbench on MuJoCo

A 2026-regulation-sized single seater (the BPL-X1 concept car) simulated in MuJoCo at 1 kHz, with the layers a race team actually builds
around a multibody model: a lap-time planner, an energy strategy, a tracking controller, and the tools to check
one against the other. You can drive it, let the autopilot drive it, or run setup studies in the background.

## What it does, in plain words

There is a pretend racing car inside the computer. MuJoCo is the part that knows physics: a thousand times
every second it works out where the body, the springs and the four wheels go next.

Before the car moves, the program does three bits of homework:

1. **Finds the best path.** Not the middle of the road: wide in, tight at the middle, wide out, so every bend
   is as gentle as possible.
2. **Decides the speed everywhere.** How fast can each corner be taken, how quickly can the car speed up after
   it, and where is the last moment to brake.
3. **Budgets the battery.** The electric boost is used where it helps most (leaving slow corners) and switched
   off above a certain speed so the battery ends the lap as full as it started.

Then a robot driver (the autopilot) tries to follow that homework in the real physics. The lap it drives is
about one second slower than the homework said. That second is everything the simple sums left out, and
measuring it is the point of the project.

You can also take the wheel yourself and race the autopilot's ghost.

## Run it (Windows)

1. Install Python 3.11 or newer from python.org (tick **Add python.exe to PATH**).
2. **Extract the zip** (right-click → Extract All). Do not run files from inside the zip.
3. Double-click **`run.bat`**. The first run creates a private environment, installs MuJoCo, NumPy and Pillow,
   runs a self-test, then opens the app window.

If the window does not open, go to the address printed in the console (http://127.0.0.1:8765).
If anything fails, run `setup.bat` and send the text it prints.

From a terminal you can also run:

```
.venv\Scripts\python app.py                    the app
.venv\Scripts\python app.py --selftest         7 checks: model, physics, autopilot lap, renderer, API
.venv\Scripts\python app.py --size 1280x720    sharper video (needs a better GPU)
.venv\Scripts\python tools\lap.py --wing 8     headless lap, CSV + plot in runs\
.venv\Scripts\python tools\lap.py --sweep wing lap time against wing level, plan vs MuJoCo
```

`build_exe.bat` packages everything into `dist\BrakePointLab\BrakePointLab.exe` (about 150 MB), which runs on a
PC with no Python installed.

## Keys

| Key | Action |
|---|---|
| W / ↑, S / ↓ | throttle, brake |
| A / ←, D / → | steer (a full press asks for 92 % of the grip available at that speed) |
| Space (hold) | open the wings (straight mode: less drag, about half the downforce) |
| M | hand over to the autopilot / take back |
| R | reset to the grid |
| C | next camera |
| P | pause |
| L, G | racing line overlay, ghost car |

## What is in the app

- **Drive / Autopilot / Brake test** modes, six cameras, racing line painted on the track
  (red = brake, amber = hold, green = power, blue = wings open), ghost of the autopilot's lap.
- **Telemetry**: track map, g-g diagram with the live grip limit, tyre loads, channels, and a speed-vs-distance
  trace comparing the plan, the autopilot and you.
- **Setup**: wing level, brake bias, tyre grip, fuel, ABS, traction control, ERS and its strategy, active aero.
  "Apply and re-plan" recomputes the plan and a new autopilot reference lap. "Run study" sweeps a parameter and
  plots plan vs MuJoCo.
- **Study**: ten concepts, each with a live animated diagram and two explanations (plain words / engineering).
- **Runs**: lap table with sectors. Every lap is saved as CSV in `runs/`.

## Numbers measured with the default setup (wing 6, μ 1.7, 30 kg fuel)

| Quantity | Value |
|---|---|
| Circuit | 3.957 km, 13 m wide, 989 stations |
| Planned lap (QSS) | 64.09 s |
| Autopilot lap in MuJoCo | 65.01 s (+1.4 %), max line error 0.57 m |
| Top speed / slowest corner | 288 km/h / 108 km/h |
| Braking 300 → 0 km/h | 119 m, 4.8 g peak (the v²/2μg formula gives 208 m) |
| 0–100 / 0–200 / 0–300 km/h | 2.8 s / 5.1 s / 12.7 s (battery cuts off at 242 km/h) |
| Best wing level | 8 in MuJoCo, 7–8 in the plan |
| ERS cut-off speed for an energy-neutral lap | 242 km/h |

These come from this model, not from a real car. The model is sized from public 2026 regulation figures
(768 kg, 3.4 m wheelbase, 350 kW MGU-K, 400 kW engine, active aero). Aero coefficients, tyre grip and
suspension rates are reasonable engineering estimates, not team data.

## The car: BPL-X1

An original closed-canopy concept body with active front and rear flaps. Its geometry lives in one file,
`bpl/design.py`, and is used twice: `bpl/meshes.py` writes it as meshes for the MuJoCo model, and
`tools/drawings.py` draws the A3 drawing set from the same numbers.

```
python tools/drawings.py        writes runs/BPL-X1_drawing_set.pdf (4 sheets, first angle, 1:20)
```

The body is visual. Contact is by four tyre spheres and the floor plank, and aero forces come from the
coefficients in `bpl/sim.py`, so changing the body does not change the lap time until those are refitted.

## The learned driver, in order

```
pip install -r requirements-extra.txt
python tools/train_bc.py                          1. imitation: copy the autopilot (about 2 minutes)
python tools/train_rl.py --resume runs/bc_driver  2. PPO: improve that policy by trial and error
python tools/eval_rl.py                           3. time one flying lap against the plan and the autopilot
```

Measured on one flying lap from the same start (20 Dec 2026, Linux, CPU only):

| Driver | Lap | Top speed | Notes |
|---|---|---|---|
| Plan (quasi-steady-state) | 64.09 s | 310 km/h | the target |
| Rule-based autopilot | 65.01 s | 288 km/h | 200 Hz |
| Learned, imitation only (`runs/bc_driver.zip`) | 64.63 s | 312 km/h | valid lap, 20 Hz, same battery use |
| Learned, imitation + PPO (`runs/ppo_driver.zip`) | 64.63 s | 312 km/h | 461 440 PPO steps gave no gain beyond run-to-run noise (64.63 to 64.69 s across four checkpoints) |
| PPO from scratch, older 17-value observation | no lap | | 417 792 steps, left the track at the first fast corner |

- **Why imitation beats its teacher:** the autopilot's steering oscillates on the main straight at 200 Hz. Its
  lateral-g reading then swings past the 7 m/s2 limit of the active-aero rule, so the wings keep closing and it
  tops out at 288 km/h. The learned driver steers smoothly at 20 Hz, keeps the wings open and reaches the planned
  speed. The 0.38 s is an autopilot flaw that the learned driver exposed, not a better racing line.
- **What the learned driver sees:** the same planned line and planned speeds the autopilot uses (22 values, listed
  in `bpl/gym_env.py`). It is a learned tracking controller, not a driver that plans its own line.
- **Open:** PPO has not improved on imitation. Next tries: a longer run, a higher learning rate, or a reward on lap
  time instead of metres per step.

## How the code is organised

```
app.py               start-up, self-test
bpl/design.py        BPL-X1 geometry: body stations, wings, hard points   <- change the car here
bpl/track.py         circuit spline, minimum-curvature racing line (ADMM), QSS lap simulation
bpl/meshes.py        writes the car and circuit meshes
bpl/model.py         writes the MJCF (model/car_scene.xml): bodies, joints, actuators   <- read this first
bpl/sim.py           aero, power unit, ERS, brakes/ABS, traction control, tyre grip, lap timing
bpl/autopilot.py     path-tracking and speed-tracking controller, run_lap()
bpl/optimizer.py     setup sweeps
bpl/server.py        real-time loop, offscreen renderer, local web API
bpl/gym_env.py       Gymnasium environment for the learned driver
ui/index.html        the interface (one file, fonts bundled, works offline)
tools/               lap.py, render_video.py, drawings.py, train_bc.py, train_rl.py, eval_rl.py
```

You can open `model/car_scene.xml` in MuJoCo's own viewer too: `python -m mujoco.viewer --mjcf model/car_scene.xml`.

## Your own CAD

Export the body as `body.stl` or `body.obj` in **metres**, X forward, Y left, Z up, origin on the ground under
the mid-wheelbase, and put it in `model/custom/`. Restart. Optional `model/custom/custom.json`:

```json
{ "scale": [0.001, 0.001, 0.001], "pos": [0, 0, 0], "euler": [0, 0, 0], "rgba": [0.1, 0.12, 0.15, 1], "keep_wings": true }
```

`scale 0.001` converts a millimetre export. The custom body is visual: wheel positions, mass and the physics
stay as defined in `bpl/model.py` (`CAR`), which is where you change wheelbase, track, mass and spring rates.

## Known limits (say these before someone asks)

- Tyres are Coulomb friction with load sensitivity, not a Pacejka model: no peak-then-fall slip curve, no
  temperature or wear. Pushed past the front grip limit the contact chatters at high frequency.
- Aerodynamics are coefficients, not CFD. The centre of pressure is fixed.
- The differential is open, the gearbox is a force cap, the circuit is flat.
- The Windows `.exe` build script was verified on Linux only (same PyInstaller options).
- Real shadow maps are off by default; a soft contact shadow is drawn instead. The Shadows button turns them on.

## Where to take it next

1. Replace the friction model with a Pacejka tyre applied as external forces and re-validate against the plan.
2. Fit the aero map from your own CFD (nTop → Luminary or OpenFOAM): C_L A and C_D A against ride height and wing.
3. Fix the autopilot's steering chatter on the straights (see the learned driver section) and re-measure.
4. Build the 1/10-scale car, measure it (coast-down, step steer) and tune this model until both agree.
