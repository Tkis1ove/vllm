#!/usr/bin/env bash
# One-Click End-to-End Reproduction Script for Sparse Attention Auxiliary Pipeline Co-Optimization
# Base: Official open-source vLLM v0.36.0 (commit 770a0d5eab)
# Target: DeepSeek-V4.1-Flash (552B) on 4x NVIDIA B300 (SM103, TP=4)
#
# Usage:
#   export BISHE_MODEL_PATH=/path/to/DeepSeek-V4.1-Flash
#   export GPU_IDS=0,1,2,3          # optional (default: 0,1,2,3)
#   export LOCK_CLK_MHZ=2032        # optional SM clock lock (set 0 to skip)
#   export REPEATS=5                # optional repeat count (default: 5)
#   bash sparse_coopt/reproduce.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
COOPT_DIR="${REPO_ROOT}/sparse_coopt"
OUT_ROOT="${BISHE_OUT_ROOT:-${COOPT_DIR}/results_v4}"
GPU_IDS="${GPU_IDS:-0,1,2,3}"
LOCK_CLK_MHZ="${LOCK_CLK_MHZ:-2032}"
REPEATS="${REPEATS:-5}"
PY="${PYTHON_BIN:-python3}"

mkdir -p "${OUT_ROOT}"

echo "================================================================"
echo "[Step 1/5] Building libvllm_sparse_coopt.so (NO --use_fast_math)"
echo "================================================================"
bash "${COOPT_DIR}/build.sh"

echo "================================================================"
echo "[Step 2/5] Capturing Environment Snapshot (pip_freeze & gpu_info)"
echo "================================================================"
"${PY}" -m pip freeze > "${OUT_ROOT}/pip_freeze.txt" || true
nvidia-smi --query-gpu=index,name,driver_version,memory.total,clocks.max.sm --format=csv > "${OUT_ROOT}/gpu_info.csv" || true

echo "================================================================"
echo "[Step 3/5] Running Portable Unit Tests (incl. CUDA Graph Mutation & Mixed-Step Isolation)"
echo "================================================================"
CUDA_VISIBLE_DEVICES="${GPU_IDS%%,*}" "${PY}" "${COOPT_DIR}/tests/test_coopt_kernels.py" \
    --out "${OUT_ROOT}/unit_test_results.json"

echo "================================================================"
echo "[Step 4/5] Running 10-Trial CUDA Graph Microbenchmark (Production vs Exploratory Prototype)"
echo "================================================================"
if [ "${LOCK_CLK_MHZ}" != "0" ]; then
    nvidia-smi -i "${GPU_IDS}" -lgc "${LOCK_CLK_MHZ},${LOCK_CLK_MHZ}" >/dev/null 2>&1 || true
fi
CUDA_VISIBLE_DEVICES="${GPU_IDS%%,*}" "${PY}" "${COOPT_DIR}/tests/test_v3_cudagraph_bench.py" \
    --trials 10 --out "${OUT_ROOT}/cudagraph_microbench_v4.json"

if command -v ncu >/dev/null 2>&1; then
    echo "================================================================"
    echo "[Step 4b/5] Running NVTX-Scoped Cold-L2 Nsight Compute (ncu)"
    echo "================================================================"
    CUDA_VISIBLE_DEVICES="${GPU_IDS%%,*}" ncu \
        --nvtx --nvtx-include "coopt_target/" --csv \
        --metrics gpu__time_duration.sum,sm__throughput.avg.pct_of_peak_sustained_elapsed,dram__throughput.avg.pct_of_peak_sustained_elapsed,lts__t_sector_hit_rate.pct,l1tex__t_sector_hit_rate.pct,sm__warps_active.avg.pct_of_peak_sustained_active,launch__registers_per_thread,launch__shared_mem_per_block_allocated,launch__shared_mem_config_size \
        "${PY}" "${COOPT_DIR}/tests/bench_ncu_targets.py" > "${OUT_ROOT}/ncu_v4_coopt.csv"
else
    echo "[INFO] ncu not found in PATH; skipping Nsight Compute capture."
fi

if [ -n "${BISHE_MODEL_PATH:-}" ] && [ -d "${BISHE_MODEL_PATH}" ]; then
    echo "================================================================"
    echo "[Step 5/5] Running 4xB300 Locked-Clock 5-Tier Ablation (COOPT=0..4, ${REPEATS} repeats)"
    echo "================================================================"
    trap 'nvidia-smi -i "${GPU_IDS}" -rgc >/dev/null 2>&1 || true' EXIT
    LEVELS=("0:coopt0_vanilla" "1:coopt1_opt1" "2:coopt2_opt1_2" "3:coopt3_opt1_2_3" "4:coopt4_opt1_2_3_4")
    for item in "${LEVELS[@]}"; do
        lvl="${item%%:*}"
        name="${item##*:}"
        CUDA_VISIBLE_DEVICES="${GPU_IDS}" BISHE_MODEL_PATH="${BISHE_MODEL_PATH}" BISHE_OUT_ROOT="${OUT_ROOT}" \
            bash "${COOPT_DIR}/benchmarks/run_v4_level.sh" "${lvl}" "${name}" "${REPEATS}"
    done
    BISHE_OUT_ROOT="${OUT_ROOT}" "${PY}" "${COOPT_DIR}/benchmarks/aggregate_ablation.py"
else
    echo "[INFO] BISHE_MODEL_PATH not set or missing; completed single-GPU build, unit tests, and microbench."
    echo "       Set BISHE_MODEL_PATH=/path/to/DeepSeek-V4.1-Flash to run full 4-GPU 5-tier ablation."
fi
