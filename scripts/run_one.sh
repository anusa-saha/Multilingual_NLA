#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
MODEL=$1
shift
mkdir -p outputs/logs
python -m nla_experiments.check_data "$MODEL"
GPU_FRACTION=${GPU_FRACTION:-1.0} python -m nla_experiments.run --model "$MODEL" "$@" 2>&1 | tee -a "outputs/logs/$MODEL.out"
