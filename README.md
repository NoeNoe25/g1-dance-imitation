# G1 Dance Imitation: one ONNX policy for the "Street" routine

A motion-tracking policy that makes a **Unitree G1 EDU (23-DoF)** humanoid imitate a 22.4-second reference dance ("Street") in MuJoCo. The same policy has to hold up under different physics conditions (friction, pushes) and start times.

Built by **Team The Mentalist** (team T06) for the **Humanoid Dance track** of the **Cloud11 Bangkok Robot Coding Competition 2026**.

**Team:** Hsu Myat Noe, Su Sandi Linn, Hein Htet Soe

> Final model: **91.21 / 100** on the official local practice evaluator, with **98.5 % joint-angle accuracy** (44.31 / 45) on completed runs.

<p align="center">
  <img src="docs/model2_mujoco.gif" alt="Unitree G1 robot model dancing the Street routine in MuJoCo, driven by Model 2" width="340">
  &nbsp;
  <img src="docs/model2_replay.gif" alt="Stick-figure evaluator replay of Model 2 performing the Street routine" width="440">
  <br><em>Left: Model 2 on the G1 23-DoF model in MuJoCo (<a href="docs/model2_mujoco.mp4">720p video</a>, rendered with <code>dance_kit/tools/render_mujoco.py</code>).
  Right: the official evaluator's replay (<a href="docs/model2_replay.mp4">video</a>). Both show the full 22.4 s routine.</em>
</p>

![Four MuJoCo snapshots of Model 2 at 2, 8, 14 and 20 seconds into the routine](docs/model2_mujoco_frames.png)

---

## Task

| | |
|---|---|
| Robot | Unitree G1 EDU, 23 actuated joints |
| Simulator | MuJoCo, physics 400 Hz, policy 40 Hz |
| Reference | "Street" robot reference, 22.4 s, including standing holds and transitions |
| Deliverable | one ONNX file (opset 18), input `obs` `[1, 80]`, output `actions` `[1, 23]` |
| Judging | several physics conditions (friction, pushes) × several start times in the routine |

### Scoring (organiser evaluator)

| Term | Points |
|---|---|
| Joint accuracy | 45 |
| Continuity | 20 |
| Torso tilt | 15 |
| Foot contact | 10 |
| Foot slip | 10 |

A fall (lost balance) ends the run.

### Policy interface

**Input `obs` [1, 80]**, in this order:

| Slice | Size | Content |
|---|---|---|
| 0-2 | 3 | pelvis angular velocity (rad/s) |
| 3-5 | 3 | gravity projected into the pelvis frame |
| 6-8 | 3 | zero command |
| 9-10 | 2 | sin / cos of the routine phase (22.4 s period) |
| 11-33 | 23 | joint positions − default pose |
| 34-56 | 23 | joint velocities |
| 57-79 | 23 | previous action |

**Output `actions` [1, 23]:** joint target = `default_pose + per_joint_scale * action`, with joints in Unitree order (left leg, right leg, waist yaw, left arm, right arm). Our layout is in [`dance_kit/interface_guess.json`](dance_kit/interface_guess.json).

---

## Method

- **Trainer:** [unitree_rl_mjlab](https://github.com/unitreerobotics/unitree_rl_mjlab) (on [mjlab](https://github.com/mujocolab/mjlab) + [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp)), PPO from [rsl_rl](https://github.com/leggedrobotics/rsl_rl).
- **Reward:** BeyondMimic-style motion-tracking reward ([whole_body_tracking](https://github.com/HybridRobotics/whole_body_tracking)).
- **Compute:** 4096 parallel environments on one NVIDIA L4 GPU, about 1.9 s per PPO iteration.
- **Custom task `Comp-G1-23DOF-Dance`** ([`dance_kit/overlay/src/tasks/competition`](dance_kit/overlay/src/tasks/competition)):
  - The actor sees only the 80 competition inputs. The critic keeps the trainer's full privileged state.
  - Competition timing: 400 Hz physics, decimation 10, so the policy runs at 40 Hz.
  - Optional extra domain randomization, set with the `COMP_ROBUST` environment variable:

    | Level | Push velocity | Push interval | Foot friction | kp / kd | Base CoM offset |
    |---|---|---|---|---|---|
    | 0 | trainer default | trainer default | trainer default | none | trainer default |
    | 1 (moderate) | ±0.8 m/s | 1-2.5 s | 0.25-1.2 | ±20 % | ±7 cm |
    | 2 (harsh) | ±1.0 m/s | 0.8-2 s | 0.2-1.2 | ±25 % | ±8 cm |

- **Reference conversion:** the organiser reference gives joint angles, base "up" direction and foot stance, but no root trajectory. [`tools/reference_to_csv.py`](dance_kit/tools/reference_to_csv.py) rebuilds one with forward kinematics on the G1 model. Root orientation comes from the up vector, the lowest foot sits on the floor, and the stance foot is kept from sliding. The result is the 30-column CSV that the trainer's `csv_to_npz.py` reads.

---

## Results

Official local practice evaluator: 3 environments × 4 start times = 12 runs.

| Model | Training | Total /100 | Baseline | Practice A | Practice B | Runs completed |
|---|---|---|---|---|---|---|
| Model 1 (entry R1-01) | 8000 iterations from scratch, default randomization | 87.60 | 93.17 | 80.21 | 89.43 | 10/12 |
| **Model 2 (entry R1-02, final)** | **+8000 iterations from Model 1, `COMP_ROBUST=1`** | **91.21** | **94.85** | **85.87** | **92.90** | **10/12** |
| Model 3 | +6000 iterations from Model 2, `COMP_ROBUST=2` (harsher) | 80.25 | 94.14 | 68.00 | 78.60 | 9/12 |
| Model 4 | +3000 iterations from Model 2, `COMP_ROBUST=1` | 87.37 | 94.25 | 79.88 | 87.98 | 9/12 |

Model 2 joint-angle accuracy on completed runs: **98.5 %** (44.31 / 45).

![Scores of the four models per environment](docs/results.png)

Where Model 2's points go, as a share of each term's maximum:

![Model 2 score breakdown by term and environment](docs/model2_breakdown.png)

### What we learned

- **Moderate domain randomization helped** (Model 1 → Model 2: +3.6 points, mostly in the perturbed environments).
- **Too much randomization hurt.** Model 3 became stiffer and scored lower in both practice environments, even though its baseline score stayed high.
- **Training longer at the same level did not help** (Model 4 < Model 2). Which runs fall also changes with the random seed.
- **Torso tilt is the main gap** while dancing (about 10-11 / 15). Joints, continuity, contact and slip are close to full marks.

### Next ideas

- A dedicated torso-tilt reward term.
- Training from scratch at a randomization level between 1 and 2.

---

## Final model

[`models/policy_model2.onnx`](models/policy_model2.onnx), opset 18, 80 → 23, about 0.84 MB.

```
SHA-256  8acb2a9e8851605bbaa97fa05aa15e8f4b3ca7a5b9517c256852df4b9a656246
```

Check it:

```bash
python dance_kit/tools/check_onnx.py models/policy_model2.onnx --interface dance_kit/interface_guess.json
sha256sum models/policy_model2.onnx
```

---

## Repository layout

```
.
├── dance_kit/
│   ├── setup_train.sh          # install unitree_rl_mjlab and copy in our task + tools
│   ├── train_r1.sh             # convert the reference and train from scratch
│   ├── train_robust.sh         # fine-tune an existing run with COMP_ROBUST randomization
│   ├── eval_latest.sh          # check an ONNX and run the organiser's practice test
│   ├── interface_guess.json    # our 80-input / 23-output layout and timing
│   ├── overlay/src/tasks/competition/   # task Comp-G1-23DOF-Dance
│   ├── tools/
│   │   ├── reference_to_csv.py # organiser reference -> trainer CSV
│   │   ├── check_onnx.py       # opset, shapes, determinism, size, SHA-256
│   │   ├── play_onnx.py        # watch a policy in the MuJoCo viewer
│   │   └── render_mujoco.py    # render a policy to an MP4 video (offscreen)
│   └── legacy_video_pipeline/  # early video -> GVHMR -> GMR path (not used for the final model)
├── models/policy_model2.onnx
└── docs/                       # result charts, replay GIF + MP4
```

---

## How to reproduce

Requirements: Linux, an NVIDIA GPU (we used one L4), git, and `uv` (the setup script installs it if missing). The scripts expect this folder at `~/dance_kit` and install the trainer into `~/dance/unitree_rl_mjlab`.

```bash
cp -r dance_kit ~/dance_kit

# 1. Install unitree_rl_mjlab and add our task + tools
bash ~/dance_kit/setup_train.sh

# 2. Train Model 1: 8000 iterations from scratch (run inside tmux)
#    REF must point to the organiser's reference JSON (not included, see below)
REF=/path/to/reference-R1.json bash ~/dance_kit/train_r1.sh 8000

# 3. Train Model 2: +8000 iterations from Model 1 at robustness level 1
LEVEL=1 CKPT=model_7999.pt bash ~/dance_kit/train_robust.sh <model-1-run-folder> 8000

# 4. Export / check / evaluate
python ~/dance_kit/tools/check_onnx.py <run>/policy.onnx --interface ~/dance_kit/interface_guess.json
bash ~/dance_kit/eval_latest.sh model2 <run-dir>     # needs the organiser's starter kit
```

To watch a policy locally:

```bash
pip install mujoco onnxruntime numpy
python dance_kit/tools/play_onnx.py models/policy_model2.onnx <interface.json> <path/to/g1_23dof.xml>
```

To record a video instead (needs `ffmpeg`):

```bash
MUJOCO_GL=egl python dance_kit/tools/render_mujoco.py models/policy_model2.onnx <interface.json> <path/to/g1_23dof.xml> model2.mp4
```

`play_onnx.py` and `render_mujoco.py` approximate the evaluator. Official scores come only from the organiser's runner.

### Organiser files (not included)

These files belong to the competition organisers and are **not** in this repository:

| File | What it is |
|---|---|
| `runner.py` | official evaluator: validates the ONNX, runs the MuJoCo rollouts and scores them |
| `test_submission.sh` | runs the local practice test (3 environments × 4 start times) |
| `export_onnx.sh` | organiser export helper |
| `interface.json` | official observation/action spec: default pose, action scales, PD gains, joint limits, reset pose |
| `reference-R1.json` | the 22.4 s robot reference: per-frame joint angles, base up vector, foot stance, fps |
| Street dance video | the 14.4 s human performance the reference is based on |

`train_r1.sh`, `eval_latest.sh` and `play_onnx.py` need these files. Competition participants get them in the official starter kit.

---

## Credits and third-party licences

This repository holds only our own code and our trained model. Third-party projects are installed from their upstream sources and remain under their own licences:

| Project | Use | Licence |
|---|---|---|
| [unitree_rl_mjlab](https://github.com/unitreerobotics/unitree_rl_mjlab) (Unitree Robotics) | tracking task base, G1 23-DoF model, training scripts | Apache-2.0 |
| [mjlab](https://github.com/mujocolab/mjlab) | GPU simulation + RL environment framework | Apache-2.0 |
| [MuJoCo](https://github.com/google-deepmind/mujoco) / [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp) (Google DeepMind) | physics | Apache-2.0 |
| [rsl_rl](https://github.com/leggedrobotics/rsl_rl) (ETH Zurich, NVIDIA) | PPO implementation | BSD-3-Clause |
| [BeyondMimic / whole_body_tracking](https://github.com/HybridRobotics/whole_body_tracking) (HybridRobotics) | motion-tracking reward design | MIT |
| PyTorch, ONNX, ONNX Runtime | training and export | BSD-3-Clause / Apache-2.0 / MIT |

The overlay in `dance_kit/overlay` is meant to be copied into a unitree_rl_mjlab checkout and imports from it. Using it there is subject to unitree_rl_mjlab's Apache-2.0 licence.

The legacy video pipeline (`dance_kit/legacy_video_pipeline`) calls [GMR](https://github.com/YanjieZe/GMR) and [GVHMR](https://github.com/zju3dv/GVHMR), which need the SMPL / SMPL-X body models. Those have their own, partly non-commercial, licences. None of them are redistributed here, and none were used for the final model.

This project is not affiliated with or endorsed by Unitree Robotics or the competition organisers.

## Licence

Our own code and the trained model are released under the [MIT License](LICENSE). Copyright © 2026 Hsu Myat Noe, Su Sandi Linn and Hein Htet Soe (Team The Mentalist).
