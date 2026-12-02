#!/usr/bin/env bash
set -euo pipefail

BIN="${1:-target/release/oxide-engine}"
PROMPT="What is the capital of France?"

echo "=== Oxide-Tech-LLM-Engine Hard Proof Benchmark ==="
date -u
lscpu | grep -E "Model name|Thread|Core" || true
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
echo ""

for MODEL in \
  "$HOME/models/qwen2.5-0.5b-instruct-q4_k_m.gguf" \
  "$HOME/models/Huihui-Qwen3-8B-abliterated-v2.Q4_K_M.gguf" \
  "$HOME/models/gemma-4-e2b-it.Q8_0.gguf"
do
  if [ -f "$MODEL" ]; then
    echo "--- CUDA: $(basename "$MODEL") ---"
    "$BIN" -m "$MODEL" -b cuda -p "$PROMPT" -n 16 --greedy || true
    echo ""
  fi
done
