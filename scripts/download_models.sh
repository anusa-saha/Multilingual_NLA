#!/usr/bin/env bash
set -euo pipefail
for repo in Qwen/Qwen2.5-7B-Instruct kitft/nla-qwen2.5-7b-L20-av kitft/nla-qwen2.5-7b-L20-ar \
            google/gemma-3-12b-it kitft/nla-gemma3-12b-L32-av kitft/nla-gemma3-12b-L32-ar; do
  huggingface-cli download "$repo" --exclude "*.pth" "original/*"
done
SAE_REPO=${SAE_REPO:-google/gemma-scope-2-12b-it}
huggingface-cli download "$SAE_REPO" --include "resid_post_all/layer_32_width_16k_l0_small/*" "resid_post_all/layer_16_width_16k_l0_small/*" \
  || echo "Gemma Scope 2 SAE download failed: set SAE_REPO/SAE_PATH (see README); E10 and the SAE parts of E18/E34/E41 will be skipped"
