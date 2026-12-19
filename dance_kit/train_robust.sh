#!/usr/bin/env bash
# Fine-tune the existing R1 policy with stronger randomisation (pushes, friction, PD gains, CoM).
#   tmux new -s robust    then    bash ~/dance_kit/train_robust.sh 2026-12-15_03-57-21 3000
set -euo pipefail
RUN=${1:?give the run folder to start from, e.g. 2026-12-15_03-57-21}
ITERS=${2:-3000}
R=~/dance/unitree_rl_mjlab; cd $R; . .venv/bin/activate
cp ~/dance_kit/overlay/src/tasks/competition/*.py src/tasks/competition/
NPZ=$(ls -t $(find -L ~/dance -name "r1.npz" 2>/dev/null) | head -1); echo "motion: $NPZ"
COMP_ROBUST=${LEVEL:-1} python scripts/train.py Comp-G1-23DOF-Dance --motion-file "$NPZ" \
  --env.scene.num-envs 4096 --agent.max-iterations $ITERS --agent.save-interval 250 \
  --agent.resume True --agent.load-run "$RUN" --agent.load-checkpoint "${CKPT:-model_7999.pt}" --agent.run-name ${NAME:-robust}
