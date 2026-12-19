#!/usr/bin/env bash
# Check an ONNX and run the official practice test.
#   bash ~/dance_kit/eval_latest.sh TAG [RUN_DIR]
# RUN_DIR defaults to the training run with the most iterations (largest model_*.pt), not the newest folder.
set -euo pipefail
TAG=${1:-$(date +%H%M)}
R=~/dance/unitree_rl_mjlab; K=~/humanoid-dance-bootstrap/kit
RUN=${2:-}
if [ -z "$RUN" ]; then
  RUN=$(for d in $R/logs/rsl_rl/*/*/; do n=$(ls $d/model_*.pt 2>/dev/null | sed 's/.*model_\([0-9]*\).pt/\1/' | sort -n | tail -1); echo "${n:-0} $d"; done | sort -n | tail -1 | cut -d' ' -f2)
fi
echo "run: $RUN"; ls -t $RUN | head -3
OUT=~/dance-work/practice_${TAG}_$(date +%H%M%S)
mkdir -p ~/dance-work; cp "$RUN/policy.onnx" ~/dance-work/policy_$TAG.onnx
cd $K; unset PYTHONPATH
.venv/bin/python runner.py validate --onnx ~/dance-work/policy_$TAG.onnx
bash test_submission.sh --onnx ~/dance-work/policy_$TAG.onnx --out $OUT
sha256sum ~/dance-work/policy_$TAG.onnx
echo "results in $OUT"
