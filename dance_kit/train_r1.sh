#!/usr/bin/env bash
# Convert the organiser reference and train. Run inside tmux so it survives disconnects:
#   tmux new -s train      then   bash ~/dance_kit/train_r1.sh [ITERATIONS]
#   detach: Ctrl-b then d       reattach: tmux attach -t train
set -euo pipefail
ITERS=${1:-8000}
REF=${REF:-$HOME/humanoid-dance-bootstrap/kit/reference-R1.json}
NAME=${NAME:-r1}
R=~/dance/unitree_rl_mjlab; cd $R; . .venv/bin/activate
MOT=src/assets/motions/g1_23dof; mkdir -p $MOT
python scripts/reference_to_csv.py "$REF" src/assets/robots/unitree_g1/xmls/g1_23dof.xml $MOT/$NAME.csv
python scripts/csv_to_npz.py --robot g1_23dof --input-file $MOT/$NAME.csv --output-name $NAME.npz --input-fps 40 --output-fps 40
NPZ=$(ls -t $(find . ~/ -name "$NAME.npz" -newer $MOT/$NAME.csv 2>/dev/null) | head -1); echo "motion: $NPZ"
python scripts/train.py Comp-G1-23DOF-Dance --motion-file "$NPZ" --env.scene.num-envs 4096 --agent.max-iterations $ITERS --agent.save-interval 500
