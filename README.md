# Should I say hello?

Predicting who wants to be greeted, from a webcam. CIR-MAI project, UPC, autumn 2026.
Axel Clement, Andreas Grevle, Emre Karaoglu.

A screen face stands next to the hallway water fountain. A webcam tracks passers-by, a model
scores how likely each one is to want a greeting, and the active policy decides whom to greet.
Every greeting and every response is logged for the three-phase field study
(baseline, greet everyone, predictive).

```mermaid
flowchart LR
  cam[camera<br/>webcam frames] -->|/camera/image_raw| per[perception<br/>YOLO pose + ByteTrack]
  sim[sim_people<br/>synthetic passers-by] -.->|/people| eng
  per -->|/people| eng[engagement<br/>features + score]
  eng -->|/engagement| pol[policy<br/>baseline / everyone / predictive]
  pol -->|/greeting| face[face<br/>eyes, smile, '¡Hola!']
  eng --> face
  eng --> log[logger<br/>CSV per session]
  pol --> log
```

## Quick start

Works on macOS (Apple Silicon) and Linux. ROS 2 Jazzy comes from [RoboStack](https://robostack.github.io)
through [pixi](https://pixi.sh), so nobody installs ROS system-wide and everyone gets the same versions
from `pixi.lock`.

```bash
curl -fsSL https://pixi.sh/install.sh | bash   # once per machine, then open a new terminal
git clone https://github.com/andreasgrevle/CIR.git && cd CIR
pixi install          # first time: ~2-3 GB (ROS 2, PyTorch, OpenCV), takes a while
pixi run build        # colcon build of ros2_ws
pixi run test         # unit tests for the core logic, no ROS needed
pixi run sim          # whole pipeline with synthetic people, no camera
pixi run launch       # real webcam, policy "everyone"
```

Re-run `pixi run build` after changing messages, `setup.py`, launch or config files. Python
code under `greet_bot/` is symlinked, so edits there need only a restart.

First webcam run:
- macOS asks for camera access for the terminal app. Allow it, then restart the terminal.
- Ultralytics downloads `yolo11n-pose.pt` (6 MB) into the folder you run from.
- `perception` logs its frame rate every 10 s. Set `device: "mps"` in `config/params.yaml` if it
  runs on the CPU and is too slow.

To see what the tracker sees (for demos and calibration; nothing is saved):

```bash
pixi run launch show_window:=true
```

## Running the study

One policy per phase, same hallway, same hours every day. Each run creates one session folder.

```bash
pixi run launch policy:=baseline   note:="fountain, 10-12"
pixi run launch policy:=everyone   note:="fountain, 10-12"
pixi run launch policy:=predictive note:="fountain, 10-12" model_path:=models/engagement.joblib
```

Stop with Ctrl-C. The logger closes open tracks and writes the session summary.

| Launch argument | Default | Meaning |
|---|---|---|
| `policy` | `everyone` | `baseline` (never greets, logs shadow decisions), `everyone`, `predictive` |
| `sim` | `false` | synthetic people instead of camera and perception |
| `source` | `0` | webcam index, or a video file for testing |
| `face` | `true` | face window and speech |
| `record` | `false` | also record a rosbag (mcap) of `/people /engagement /greeting` |
| `model_path` | empty | trained classifier; empty uses the rule scorer |
| `note` | empty | free text saved in `meta.json` |
| `show_window` | `false` | OpenCV window with skeletons, IDs and distances (display only) |
| `out_dir` | `data/sessions` | where session folders go |
| `params` | package `config/params.yaml` | full parameter file |

### Data

```
data/sessions/20261130_101502_everyone/
  meta.json      policy, note, start/end, outcome parameters, totals
  states.csv     features + score per track, 5 Hz       (training data)
  greetings.csv  every decision, executed or shadow, with the features at that moment
  tracks.csv     one row per passer-by: greeted, engaged, dwell, response latency
```

`data/` is git-ignored. Share sessions through the group drive, not the repo.

### Analysis

```bash
pixi run summarize     # response rate (H1), engagements/hour, response rate per day (H2)
pixi run train         # classifier from greet-everyone sessions -> models/engagement.joblib
```

`train` labels each greeted person by whether they engaged within 10 s, and takes their features
the first time they came within 3 m, so the model sees only what happened before the greeting.
It compares logistic regression and gradient boosting with stratified k-fold CV and saves the one
with the higher AUC.

## Definitions (from the study design)

| Term | Rule | Where |
|---|---|---|
| Engagement zone | 1.5 m from the camera (Hall's social distance) | `zone_radius` |
| Greet everyone | first entry into the zone, once per person, 3 s cooldown | `core/policy.py` |
| Predictive | score ≥ 0.6 for 3 consecutive updates, within 3.5 m | `core/policy.py` |
| Engaged | within 10 s of the greeting: stops in the zone ≥ 2 s, or moves ≥ 0.5 m closer | `core/outcome.py` |
| Response rate | engaged after greeting ÷ executed greetings | `analysis/summarize.py` |

All thresholds are parameters in `ros2_ws/src/greet_bot/config/params.yaml`.

## Distance calibration

Distance comes from a single camera: `distance = f × 0.50 m / torso length in pixels`, with `f`
derived from the horizontal field of view (`hfov_deg`, default 70°). Calibrate once on the laptop
that will run the study:

1. `pixi run launch face:=false show_window:=true`.
2. Stand facing the camera at 1, 2 and 3 m (tape on the floor).
3. If the overlay reads consistently high or low, scale `hfov_deg` until 1.5 m reads 1.5 m.

Expect ±15% error per person (torso length varies). The zone rule depends on this number, so
report the calibration in the method section.

## Repository layout

```
pixi.toml, pixi.lock         environment for macOS + Linux, tasks
scripts/activate.sh          sources the colcon overlay on `pixi shell` / `pixi run`
ros2_ws/src/greet_interfaces messages: Person, People, PersonState, Engagement, Greeting
ros2_ws/src/greet_bot
  greet_bot/core/            ROS-free logic: geometry, features, scoring, policy, outcome (unit-tested)
  greet_bot/*_node.py        thin ROS 2 nodes around core/
  config/params.yaml         all tunable parameters
  launch/bringup.launch.py   the whole pipeline
  test/                      pytest for core/
analysis/                    summarize.py, train_classifier.py
models/                      trained classifiers (commit these, they contain no personal data)
```

## Working together

- `main` must always build and pass `pixi run test`. Work on branches, open a pull request,
  one reviewer.
- Logic goes in `core/` with a test. Nodes only translate between topics and `core/`.
- Changing `FEATURE_NAMES` invalidates trained models: retrain and say so in the PR.
- Message changes: edit `greet_interfaces/msg`, run `pixi run build`, update every node that
  uses the message.
- Add a dependency with `pixi add <package>` and commit the updated `pixi.lock`.

## Privacy

Frames are processed in memory and never written to disk. Logs hold track IDs that restart every
session, positions and features, no images and no identities. Put a sign next to the setup.
The optional rosbag records only derived topics, never `/camera/image_raw`.

## Known limitations

- Responses are detected from movement only (stop or approach). Speech replies are not detected yet.
- Track IDs can switch when people cross or leave the frame; a switch counts as a new person.
- Groups count person by person. The 3 s cooldown keeps the face from greeting a whole group in a burst.
- Tested on Linux (x86-64). The macOS environment resolves in `pixi.lock` but has not been run on
  a Mac yet: report problems in an issue.
