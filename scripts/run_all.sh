#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
mkdir -p outputs/logs
python -m nla_experiments.check_data
GPU_FRACTION=${QWEN_FRACTION:-0.40} python -m nla_experiments.run --model qwen7b "$@" > outputs/logs/qwen7b.out 2>&1 &
QWEN=$!
GPU_FRACTION=${GEMMA_FRACTION:-0.57} python -m nla_experiments.run --model gemma12b --skip E34 "$@" > outputs/logs/gemma12b.out 2>&1 &
GEMMA=$!
wait $QWEN || echo "qwen7b process exited with an error (see outputs/logs/qwen7b.out)"
wait $GEMMA || echo "gemma12b process exited with an error (see outputs/logs/gemma12b.out)"
GPU_FRACTION=0.95 python -m nla_experiments.run --model gemma12b --only E34 >> outputs/logs/gemma12b.out 2>&1 || echo "E34 (attribution graphs) failed; see outputs/gemma12b/logs/errors.log"
python scripts/compare.py
