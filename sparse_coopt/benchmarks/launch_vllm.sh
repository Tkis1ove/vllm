#!/usr/bin/env bash
set -euo pipefail
source /data/zzy/bishe/.venv-vllm/bin/activate
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export VLLM_TORCH_PROFILER_DIR="${VLLM_TORCH_PROFILER_DIR:-/data/zzy/bishe/results/vllm_baseline/trace}"
PORT="${PORT:-8123}"
LOG="${LOG:-/data/zzy/bishe/results/vllm_baseline/server.log}"
mkdir -p "$(dirname "$LOG")" "$VLLM_TORCH_PROFILER_DIR"

exec vllm serve /mnt/beegfs/models/DeepSeek-V4.1-Flash-1214 \
  --host 127.0.0.1 \
  --port "$PORT" \
  --tensor-parallel-size 4 \
  --tokenizer-mode deepseek_v41 \
  --language-model-only \
  --engram-config '{"cpu_offload":true}' \
  --max-model-len 131072 \
  --max-num-seqs 64 \
  --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.85 \
  --profiler-config "{\"profiler\":\"torch\",\"torch_profiler_dir\":\"$VLLM_TORCH_PROFILER_DIR\",\"torch_profiler_with_stack\":false}" \
  "$@" > "$LOG" 2>&1
