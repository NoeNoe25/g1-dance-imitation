#!/usr/bin/env bash
# Video -> GVHMR -> GMR -> 23-DoF CSV -> NPZ -> train -> ONNX check.
#   bash pipeline.sh path/to/dance.mp4 NAME [ITERS]
#   bash pipeline.sh --smoke          (trains 20 iterations on the bundled sample dance)
set -euo pipefail
eval "$(conda shell.bash hook)"
D=~/dance; R=$D/unitree_rl_mjlab; MOT=$R/src/assets/motions/g1_23dof
TASK=Comp-G1-23DOF-Dance

if [ "${1:-}" = "--smoke" ]; then
  conda activate mjlab; cd $R
  python scripts/csv_to_npz.py --robot g1_23dof --input-file $MOT/dance1_subject2.csv --output-name smoke.npz --input-fps 30 --output-fps 40
  python scripts/train.py $TASK --motion-file $MOT/smoke.npz --env.scene.num-envs 1024 --agent.max-iterations 20 --agent.save-interval 10
  ONNX=$(ls -t logs/rsl_rl/*/*/*.onnx | head -1); python scripts/check_onnx.py "$ONNX" --interface interface_guess.json
  exit 0
fi

VIDEO=$(realpath "$1"); NAME=$2; ITERS=${3:-6000}
# 1) video -> SMPL-X  (-s = static camera; drop it if the camera moves)
conda activate gvhmr; cd $D/GVHMR
python tools/demo/demo.py --video="$VIDEO" -s
PT=$D/GVHMR/outputs/demo/$(basename "${VIDEO%.*}")/hmr4d_results.pt
conda deactivate
# 2) SMPL-X -> G1 (29-DoF), then drop to 23-DoF CSV
conda activate gmr; cd $D/GMR
python scripts/gvhmr_to_robot.py --gvhmr_pred_file "$PT" --robot unitree_g1 --save_path $D/$NAME.pkl --record_video
conda deactivate
conda activate mjlab; cd $R
python scripts/gmr_to_csv23.py $D/$NAME.pkl $MOT/$NAME.csv --smooth 5
python scripts/csv_to_npz.py --robot g1_23dof --input-file $MOT/$NAME.csv --output-name $NAME.npz --input-fps 30 --output-fps 40
# 3) look at it before training (Ctrl-C to quit)
echo "Retarget video: $D/GMR/videos/  Check it looks like the dance and feet stay on the floor."
# 4) train (4096 envs on a 4090; checkpoints + policy.onnx every save_interval)
python scripts/train.py $TASK --motion-file $MOT/$NAME.npz --env.scene.num-envs 4096 --agent.max-iterations $ITERS
ONNX=$(ls -t logs/rsl_rl/*/*/*.onnx | head -1)
python scripts/check_onnx.py "$ONNX" --interface interface_guess.json
echo "Now run the official runner.py with this ONNX (see README)."
