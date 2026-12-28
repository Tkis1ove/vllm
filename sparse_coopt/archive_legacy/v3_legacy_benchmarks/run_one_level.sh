#!/usr/bin/env bash
set -euo pipefail
LVL="$1"
TAG="$2"
OFFSET="$3"
OUT_DIR="/data/zzy/bishe/results/vllm_${TAG}"
mkdir -p "$OUT_DIR/trace"
rm -rf "$OUT_DIR/trace/"*

source /data/zzy/bishe/.venv-vllm/bin/activate
pkill -9 -f "/data/zzy/bishe/.venv-vllm/bin/python3.12" 2>/dev/null || true
sleep 3

export VLLM_BISHE_COOPT="$LVL"
export VLLM_TORCH_PROFILER_DIR="$OUT_DIR/trace"
export LOG="$OUT_DIR/server.log"
export PORT=8123

nohup /data/zzy/bishe/vllm_bench/launch_vllm.sh </dev/null >/dev/null 2>&1 &
PID=$!
echo "$PID" > "$OUT_DIR/server.pid"
echo "=== Launched vLLM 0.36.0 ($TAG, VLLM_BISHE_COOPT=$LVL) PID=$PID ==="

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
  tail -n 40 "$LOG"
  exit 1
fi

python3 /data/zzy/bishe/vllm_bench/bench_e2e_vllm.py \
  --url http://127.0.0.1:8123 \
  --out "$OUT_DIR/e2e_${TAG}.json" \
  --do-profile \
  --tag-offset "$OFFSET"

python3 /data/zzy/bishe/vllm_bench/bench_pure_decode_and_profile.py \
  --url http://127.0.0.1:8123 \
  --out "$OUT_DIR/e2e_pure_decode_${TAG}.json" \
  --seed-base $((OFFSET * 1000)) \
  --do-profile

python3 - "$OUT_DIR/e2e_pure_decode_extra_${TAG}.json" "$OFFSET" << 'PYEOF'
import sys, asyncio, json
sys.path.insert(0, "/data/zzy/bishe/vllm_bench")
from bench_pure_decode_and_profile import run_pure_decode_batch
import httpx
out_path, off = sys.argv[1], int(sys.argv[2])
async def run():
    m1 = await run_pure_decode_batch("http://127.0.0.1:8123", 65536, 96, 32, off*1000 + 700, profile_during_decode=True)
    print("Pure Decode 64K B=32:", m1)
    await asyncio.sleep(2.0)
    m2 = await run_pure_decode_batch("http://127.0.0.1:8123", 114688, 96, 8, off*1000 + 800, profile_during_decode=True)
    print("Pure Decode 112K B=8:", m2)
    # Also run NIAH-64K exact retrieval test!
    filler = "The quick brown fox jumps over the lazy dog in a peaceful valley while researchers study sparse attention mechanisms across long contexts. "
    prompt64 = filler * 1200 + "\n[CRITICAL RECORD] The secret verification passcode for 64K long-context test is: OMEGA-9481-B300.\n" + filler * 1200 + "\nQuestion: What is the exact secret verification passcode mentioned in the CRITICAL RECORD above? Answer only with the passcode:"
    async with httpx.AsyncClient(timeout=300.0) as client:
        r = await client.post("http://127.0.0.1:8123/v1/completions", json={
            "model": "/mnt/beegfs/models/DeepSeek-V4.1-Flash-1214",
            "prompt": prompt64, "max_tokens": 32, "temperature": 0.0
        })
        txt64 = r.json()["choices"][0]["text"]
    print("NIAH-64K output:", repr(txt64))
    with open(out_path, "w") as f:
        json.dump({"decode_64k_c32": m1, "decode_112k_c8": m2, "niah_64k": txt64}, f, indent=2)
asyncio.run(run())
PYEOF

# Clean shutdown
kill -TERM "$PID" 2>/dev/null || true
sleep 2
pkill -9 -f "/data/zzy/bishe/.venv-vllm/bin/python3.12" 2>/dev/null || true
sleep 2
echo "=== Finished $TAG cleanly! ==="
