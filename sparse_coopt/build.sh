#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ARCH="${ARCH:-sm_103a}"
OUT_DIR="${SCRIPT_DIR}/build"
OUT_SO="${OUT_DIR}/libvllm_sparse_coopt.so"

mkdir -p "${OUT_DIR}"

echo "[build] Compiling libvllm_sparse_coopt.so for ${ARCH} (strict IEEE/BF16, no --use_fast_math)..."
nvcc -O3 -std=c++17 -arch="${ARCH}" \
  -Xcompiler -fPIC -shared \
  "${SCRIPT_DIR}/csrc/opt1_rearrange.cu" \
  "${SCRIPT_DIR}/csrc/opt2_candidate.cu" \
  "${SCRIPT_DIR}/csrc/opt3_fused_remap_slots.cu" \
  -o "${OUT_SO}"

echo "[build] Built successfully: ${OUT_SO}"
ls -lh "${OUT_SO}"
