#!/usr/bin/env bash
# Light setup on the VM: only the trainer (no GVHMR/GMR needed, organisers give the reference).
#   bash setup_train.sh
set -euo pipefail
KIT="$(cd "$(dirname "$0")" && pwd)"
nvidia-smi --query-gpu=name,memory.total --format=csv
mkdir -p ~/dance && cd ~/dance
[ -d unitree_rl_mjlab ] || git clone https://github.com/unitreerobotics/unitree_rl_mjlab.git
command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH="$HOME/.local/bin:$PATH"; }
cd unitree_rl_mjlab
[ -d .venv ] || uv venv -p 3.11 .venv
. .venv/bin/activate
uv pip install -e .
uv pip install onnxruntime
cp -r "$KIT/overlay/src/tasks/competition" src/tasks/
cp "$KIT/interface_guess.json" .
cp "$KIT"/tools/*.py scripts/
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
python -c "import src.tasks; from mjlab.tasks.registry import load_env_cfg; c=load_env_cfg('Comp-G1-23DOF-Dance'); print('task ok, decimation', c.decimation, 'dt', c.sim.mujoco.timestep)"
echo "Setup OK. Next: bash $KIT/train_r1.sh"
