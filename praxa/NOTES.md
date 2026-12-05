# Force-aware ultrasound teleoperation demo

PandaPhantom scene (Franka arm, probe, abdominal phantom) with a probe force sensor, a live
force display, auto-pressure, a pressure dial with a hard cap, a CSV log per run, and a
simulated B-mode image. All code is in `praxa/`; nothing under `third_party/` or `arena/`
was changed.

Status, 2026-12-05: build steps 1 to 5 work and pass their graded simulator runs. The
B-mode image (stretch) is in the viewer; read its section for what it assumes.

## Drive it

```bash
cd /workspace/i4h-workflows
LIVESTREAM=2 praxa/run.sh teleop
```

Open `https://<this-instance-host>/viewer/`. The scene appears after about a minute. Click
once on the floor in the 3D view so that key presses reach the simulator (a click on the
robot or the phantom selects it).

The probe moves over the phantom by itself (3 s), lowers until it touches and settles on 4 N.
From then on:

| Key | Does |
| --- | --- |
| `W` / `S` | steer away from / toward the robot base, 30 mm/s |
| `A` / `D` | steer to the robot's left / right |
| `=` / `-` (also up / down arrows, numpad `+` / `-`) | target force up / down by 0.5 N, range 0.5 to 10 N |
| `P` | auto-pressure off / on |
| `Q` / `E` | raise / lower the probe by hand while auto-pressure is off |

The display in the top-left corner shows the measured force, a bar from 0 to 16 N with the
2 to 6 N band in green, a marker at the target, the 15 N cap in red, and what the controller
is doing. At 15 N or more the probe lifts 40 mm, in every mode, and lowering stays locked
until `P` is pressed again. To trip it by hand: `P`, then hold `E`.

The ultrasound image is in the `Ultrasound` tab at the top right, beside `Stage`. The
patient lies on the back with the head toward the robot's right: `D` steers toward the
head, `A` toward the feet, `W` toward the patient's right side (the liver), `S` toward the
left. From the start, about 5 cm toward the head and 3 cm toward the patient's right gives
a view through the liver.

A session is 5 simulated minutes (`--episode-steps N` changes it, in steps of 0.02 s).
Stop with Ctrl+C, or from another shell `./stop.sh praxa_teleop`.

## Other commands

```bash
praxa/run.sh --help                                   # every option
LIVESTREAM=2 praxa/run.sh demo                        # scripted scan, nobody driving (45 s simulated)
praxa/run.sh selftest --headless --print-every 50     # scripted scan that also trips the cap; graded, 18 checks
praxa/run.sh stress --headless --print-every 50       # scripted sweeps at 8 and 10 N; graded, 9 checks
LIVESTREAM=2 praxa/run.sh selftest --via-keys         # same self-test, played by pressing the keys in the viewer
LIVESTREAM=2 praxa/run.sh sweep                       # the stock rule-based sweep with the force readout
praxa/run.sh test                                     # CPU tests (109)
praxa/run.sh check runs/praxa_selftest/<time>/force_log.csv   # grade a log again
praxa/run.sh show teleop                              # print the simulator command instead of running it
```

Useful options: `--target 3` (starting force), `--manual-start` (auto-pressure off at the
start), `--screenshots 5` (a viewer picture and the ultrasound panel every 5 simulated
seconds), `--no-bmode` (no ultrasound image), `--device cpu` (see Speed). Options the
launcher does not know are passed on to the Arena policy runner.

Each run writes to `runs/praxa_<mode>/<YYYYMMDD_HHMMSS>/`:

- `force_log.csv`: one row per control step (0.02 s): `time_s`, probe pose in the robot base
  frame (`probe_x_m` to `probe_qw`), `force_n`, `target_force_n`, then the mode, the
  in-band flag, the peak and smoothed force, friction, the commanded position and more.
- `force_log.columns.txt`: what every column holds, with units.
- `screenshots/`, when asked for, and `bmode_server.log`, the ultrasound simulator's messages.

## What each step is and how it was checked

1. **Force sensor** (`force_sensor.py`, `environments.py`). An Isaac Lab contact sensor on the
   probe's rigid body (`panda_hand`), filtered to the phantom. `force_n` is the normal part
   of the phantom's force on the probe, averaged over the 4 physics steps of a control step.
   It is printed every step: `[praxa] t= 8.00 s step 400 force= 4.01 N target= 4.0 N HOLD`
   (`--print-every 50` thins it out). It reads 0.000 N in the air.
2. **Display** (`hud_render.py`, `hud.py`). An overlay in the viewport, so it is in the
   livestream. Checked on saved viewer pictures.
3. **Auto-pressure** (`pressure_controller.py`, `teleop_core.py`, `policies.py`). The
   controller owns the probe height; the keys only steer sideways. Holds 4.00 N at rest
   (spread 0.001 N) and stays between 2.9 and 5.4 N while steered across the phantom.
4. **Dial and cap**. 0.5 N per key press; a 2 N change settles within 3 s. The cap
   tripped at 15.05 N, contact was gone 0.08 s later and the probe lifted 40 mm.
5. **CSV log** (`run_log.py`, `monitor.py`). Written row by row, so an interrupted run keeps
   its data.

Graded runs on the final code, GPU physics: self-test 18/18 headless and 18/18 played
through the keyboard path under the livestream; stress 9/9 (while steered: 6.1 to 10.4 N at
a target of 8 N, 7.5 to 12.3 N at 10 N; no trip; at most 2.2 mm off course).

The keyboard path was checked by injecting key events inside the simulator. Keys pressed in
a browser were not checked by me.

## What the demo changes in the scene

All through options of `praxa/environments.py`; `sweep` mode sets none of them and is the
stock task with the readout added (its largest force is 19.8 N).

- **Gel**: probe-phantom friction 0.1 (stock 0.5; `--no-gel`, `--gel MU`).
- **Soft tissue**: a spring contact, 200 N/m and 8 N s/m per contact point, in place of the
  rigid one (`--rigid`, `--tissue K`). The stiffness is a stand-in, not fitted to tissue data.
- **Joint rotor inertia**: 0.1 kg m² on every arm joint (`--no-armature`). Without it the
  contact solver lets the arm creep under an 8 N press, and the probe slides up to 17 mm
  off course.
- The phantom stays in place at reset (`--random-phantom`), the scene cameras are off
  (`--cameras`; they halve the step rate), the viewer looks at the phantom (`--stock-view`),
  and the episode runs to its step budget instead of ending on the stock success criteria.

The arm is stiff in its joints, not along the probe: a force on the tip also pushes it
sideways (pressing down with 8 N, about 6 mm). The policy works that out from the measured
force and the arm's Jacobian and aims the arm the other way (`arm_compliance.py`).

## Limits

- **Speed.** One simulated second takes about 4 s with the livestream on GPU physics
  (0.27x real time; 0.36x headless), so the probe moves in slow motion. `--device cpu` runs
  the physics on the CPU: 0.70x real time with the livestream, 1.3x headless. Its contact
  is rougher: the self-test still passes 18/18 (1.5 to 9.0 N while steered at 4 N), the
  stress run fails with a cap trip while steering at 10 N. Use it with the dial at 6 N or
  below.
- The probe stays vertical. It can be steered within 50 mm (along x) and 120 mm (along y)
  of the phantom's middle; beyond that the surface falls away too steeply.
- The probe trails the steering target by about 7 mm at full speed and stops within 2 mm
  of where it was when the key was released.
- `Q`, `W` and `E` are also the viewer's select / move / rotate hotkeys. The toolbar on the
  left changes; the scene does not.
- The target force tops out at 10 N so that steering leaves room under the 15 N cap.

## Open items

- Not checked: keys pressed in a browser (see above).
- Not built: turning or tilting the probe, so the image is always longitudinal.
- Not done: fitting the tissue stiffness to data; finding why GPU physics steps this
  slowly on this scene.
- The graded logs, viewer pictures and analysis scripts of 2026-12-05 are in
  `runs/praxa_dev/20261205_213000/`, which git ignores.

## Setting up from scratch

```bash
# python3 is only a shell alias in this container; give scripts a real one
clean() { env -u UV_PROJECT_ENVIRONMENT -u UV_PYTHON -u UV_PYTHON_PREFERENCE -u VIRTUAL_ENV "$@"; }
command -v uv || curl -LsSf https://astral.sh/uv/install.sh | sh
clean uv python install 3.12
mkdir -p ~/.local/bin && ln -sf "$(clean uv python find --managed-python 3.12)" ~/.local/bin/python3

cd /workspace
git clone https://github.com/isaac-for-healthcare/i4h-workflows
cd i4h-workflows
clean ./setup.sh                                      # about 10 min
./run.sh ultrasound_liver_scan --rule-based --episodes 1 --headless    # verify
```

This folder belongs at `i4h-workflows/praxa/`: it imports the checkout's `i4h_arena` and is
started from the checkout's root. It was built and checked against i4h-workflows commit
`9e09d05`. If it is kept in a repository of its own, clone that as
`/workspace/i4h-workflows/praxa`.

The container exports `UV_PROJECT_ENVIRONMENT`, `UV_PYTHON`, `UV_PYTHON_PREFERENCE` and
`VIRTUAL_ENV`; with them set, `./setup.sh` installs into the container's own environment.
`clean` removes them for one command. `./run.sh` and `praxa/run.sh` do not need it.

## B-mode image (stretch)

A second process (`bmode_server.py`) renders the image with NVIDIA's ray-traced ultrasound
simulator from `third_party/i4h-sensor-simulation`, out of the phantom's organ meshes, for
the pose the probe has in the scene. A frame takes about 4 ms and never holds up the scan;
the step rate with the image on is the same 0.26x. Without contact there is no image.

`praxa/setup_ultrasound.sh` builds the simulator into `praxa/.ultrasound/` (no sudo; it
fetches the CUDA compiler and the organ meshes, 1.7 GB, several minutes). That is done on
this machine; `praxa/setup_ultrasound.sh --check` reports what is there. Where it has not
run, the demo says so at the start and runs without the image.

What the image assumes:

- **Where the organs are.** The scene's phantom is a shell with no organs inside. The
  meshes are placed in it with the scene's own `mesh_to_organ_transform` (a quarter turn
  about x): patient on the back, head toward the robot's right. The stock liver sweep then
  runs along the liver, which is the only check of this placement there is.
- **Skin contact.** The shell and the skin of the meshes differ by up to 20 mm in height,
  so the probe is put on the mesh's skin under its position, on 2 mm of gel. Pressing
  harder therefore does not change the image.
- **Orientation.** The probe's array lies along the body, so the view is longitudinal. It
  is shown with the head on the left; the sides are labelled.
- **Tissue.** Materials as in the simulator's example: liver, fat, bone, and water for
  bowel, stomach, gallbladder and vessels, which therefore show black.
- **Probe.** 2.5 MHz curved array, 73 degree sector, 18 cm depth: the simulator's defaults,
  not matched to a particular transducer.

Checked: frames across the scan rectangle (liver toward the head and the patient's right,
bowel toward the feet, spine at 10 cm), and the self-test played through the keys under
the livestream with the image on, 18/18.
