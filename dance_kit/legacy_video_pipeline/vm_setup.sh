#!/usr/bin/env bash
# One-time setup on the AWS RTX 4090 VM (Ubuntu). Run:  bash vm_setup.sh
# Creates ~/dance/{unitree_rl_mjlab,GMR,GVHMR}. Needs conda (Miniconda) and the NVIDIA driver.
# Manual steps it cannot do for you are printed at the end (SMPL/SMPL-X + GVHMR checkpoints).
set -euo pipefail
KIT="$(cd "$(dirname "$0")/.." && pwd)"   # dance_kit/
mkdir -p ~/dance && cd ~/dance
nvidia-smi || { echo "No NVIDIA driver visible. Ask on Discord."; exit 1; }
command -v conda >/dev/null || { echo "Install Miniconda first: https://docs.conda.io/en/latest/miniconda.html"; exit 1; }
eval "$(conda shell.bash hook)"

# 1) Tracking trainer (Apache-2.0)
[ -d unitree_rl_mjlab ] || git clone https://github.com/unitreerobotics/unitree_rl_mjlab.git
conda env list | grep -q '^mjlab ' || conda create -y -n mjlab python=3.11
conda activate mjlab
pip install -U uv
(cd unitree_rl_mjlab && uv pip install -e .)   # pins mjlab 1.6.0, torch, rsl-rl, onnx
pip install onnxruntime
cp -r "$KIT/overlay/src/tasks/competition" unitree_rl_mjlab/src/tasks/
cp "$KIT/interface_guess.json" unitree_rl_mjlab/
cp "$KIT"/tools/*.py "$KIT"/legacy_video_pipeline/gmr_to_csv23.py unitree_rl_mjlab/scripts/
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
conda deactivate

# 2) Retargeting (MIT)
[ -d GMR ] || git clone https://github.com/YanjieZe/GMR.git
conda env list | grep -q '^gmr ' || conda create -y -n gmr python=3.10
conda activate gmr; (cd GMR && pip install -e .); conda deactivate

# 3) Video -> human motion (research/non-commercial licence)
[ -d GVHMR ] || git clone https://github.com/zju3dv/GVHMR.git
conda env list | grep -q '^gvhmr ' || conda create -y -n gvhmr python=3.10
conda activate gvhmr; (cd GVHMR && pip install -r requirements.txt && pip install -e .); conda deactivate
mkdir -p GVHMR/inputs/checkpoints/body_models GVHMR/outputs GMR/assets/body_models

cat <<'MSG'

=== Setup done. Manual steps left ===
1. Register (free) and download body models:
   SMPL   https://smpl.is.tue.mpg.de/    -> GVHMR/inputs/checkpoints/body_models/smpl/SMPL_{NEUTRAL,MALE,FEMALE}.pkl
   SMPL-X https://smpl-x.is.tue.mpg.de/  -> GVHMR/inputs/checkpoints/body_models/smplx/SMPLX_{NEUTRAL,MALE,FEMALE}.npz
                                          and GMR/assets/body_models/smplx/  (same files)
2. GVHMR checkpoints (Google Drive link in GVHMR/docs/INSTALL.md) -> GVHMR/inputs/checkpoints/{gvhmr,hmr2,vitpose,yolo}/
3. Smoke test:  bash pipeline.sh --smoke
MSG
