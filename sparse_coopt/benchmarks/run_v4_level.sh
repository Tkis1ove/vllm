#!/usr/bin/env bash
# Launch one ablation level (VLLM_BISHE_COOPT=0..4) under locked GPU clocks (2032 MHz)
# with --no-enable-prefix-caching, run clean 5-trial Exp A/B + Exp D accuracy/NIAH + isolated Exp C Profiler.
set -euo pipefail

LVL="$1"
TAG="$2"
SEED_BASE="${3:-10000}"
REPEATS="${REPEATS:-5}"
BENCH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_ROOT="${BISHE_OUT_ROOT:-${BENCH_DIR}/../results_v4}"
OUT_DIR="${OUT_ROOT}/${TAG}"
MODEL_PATH="${BISHE_MODEL_PATH:?Please set BISHE_MODEL_PATH=/path/to/DeepSeek-V4.1-Flash}"
VENV_DIR="${BISHE_VENV_DIR:-}"

mkdir -p "$OUT_DIR/trace"
rm -rf "$OUT_DIR/trace/"*

if [ -n "$VENV_DIR" ] && [ -f "${VENV_DIR}/bin/activate" ]; then
  source "${VENV_DIR}/bin/activate"
fi
pkill -9 -f "vllm.entrypoints.openai.api_server" 2>/dev/null || true
sleep 3

GPU_IDS="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
LOCK_CLK="${LOCK_CLK_MHZ:-2032}"
if [ "$LOCK_CLK" != "0" ]; then
  nvidia-smi -i "$GPU_IDS" -lgc "${LOCK_CLK},${LOCK_CLK}" >/dev/null 2>&1 || true
fi

PID=""
cleanup() {
  if [ -n "$PID" ]; then
    kill -TERM "$PID" 2>/dev/null || true
    sleep 2
  fi
  pkill -9 -f "vllm.entrypoints.openai.api_server" 2>/dev/null || true
  nvidia-smi -i "$GPU_IDS" -rgc >/dev/null 2>&1 || true
}
trap cleanup EXIT

export CUDA_VISIBLE_DEVICES="$GPU_IDS"
export VLLM_BISHE_COOPT="$LVL"
export VLLM_TORCH_PROFILER_DIR="$OUT_DIR/trace"
LOG="$OUT_DIR/server.log"

nohup vllm serve "$MODEL_PATH" \
  --host 127.0.0.1 \
  --port 8123 \
  --tensor-parallel-size 4 \
  --tokenizer-mode deepseek_v41 \
  --language-model-only \
  --engram-config '{"cpu_offload":true}' \
  --no-enable-prefix-caching \
  --max-model-len 131072 \
  --max-num-seqs 64 \
  --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.85 \
  --profiler-config "{\"profiler\":\"torch\",\"torch_profiler_dir\":\"$OUT_DIR/trace\",\"torch_profiler_with_stack\":false}" \
  </dev/null >"$LOG" 2>&1 &
PID=$!
echo "$PID" > "$OUT_DIR/server.pid"
echo "=== Launched vLLM 0.36.0 ($TAG, VLLM_BISHE_COOPT=$LVL, clocks=2032MHz, prefix_cache=OFF) PID=$PID ==="

READY=0
for i in $(seq 1 360); do
  if ! kill -0 "$PID" 2>/dev/null; then
    echo "SERVER EXITED! Last 60 lines:"
    tail -n 60 "$LOG"
    exit 1
  fi
  if curl -sf http://127.0.0.1:8123/health >/dev/null 2>&1; then
    echo "=== $TAG READY in $((i*2))s! ==="
    READY=1
    break
  fi
  sleep 2
done
if [ "$READY" -ne 1 ]; then
  echo "TIMEOUT waiting for $TAG"
  exit 1
fi

python3 "${BENCH_DIR}/bench_v4_rigorous.py" \
  --url http://127.0.0.1:8123 \
  --model "$MODEL_PATH" \
  --repeats "$REPEATS" \
  --seed-base "$SEED_BASE" \
  --out-dir "$OUT_DIR"

echo "=== Finished $TAG cleanly! ==="
