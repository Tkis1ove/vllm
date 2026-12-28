"""Python ctypes + CUDA-Graph-safe bindings for libvllm_sparse_coopt.so (v4 low-SMEM auxiliary kernels).
Controlled by VLLM_BISHE_COOPT env var:
  0: Vanilla official upstream vLLM 0.36.0 (baseline)
  1: +Opt-1 (Cross-layer Decode KV-slot cache 38->8 + Prefill zero-fill & cross-layer combine cache 76->8)
  2: +Opt-2 (+ L20 multi-CTA __hmax2 BF16 block-max unlocking upstream BF16 DeepSelect Top-2048; upstream expand retained)
  3: +Opt-3 (+ L24/28/32/36 Fused Remap + Direct KV-Slot output, cutting Decode slot kernels 38->4 + skip fill_(-1))
  4: +Opt-4 (+ 2 KB SMEM Ascending 512-Slot Bitonic Sort for SwapAB L2 locality study)
"""
import ctypes
import os
import torch

def _resolve_so_path() -> str:
    env_p = os.environ.get("VLLM_BISHE_COOPT_LIB")
    if env_p and os.path.exists(env_p):
        return env_p
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.normpath(os.path.join(here, "../../../../../sparse_coopt/build/libvllm_sparse_coopt.so")),
        os.path.normpath(os.path.join(here, "build/libvllm_sparse_coopt.so")),
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    return candidates[0]

_SO_PATH = _resolve_so_path()
_LIB = None

# Shared per-device static buffers for Opt-1 & Opt-3 (100% CUDA Graph safe!)
DECODE_SLOT_CACHE: dict[tuple[int, torch.device], tuple[torch.Tensor, torch.Tensor]] = {}
PREFILL_COMB_CACHE: dict[tuple[int, torch.device], list] = {}
# Active per-step decode metadata pointers for Opt-3 direct KV-slot fusion on L24/28/32/36
ACTIVE_DECODE_SLOT_CTX: dict[torch.device, tuple] = {}

def reset_coopt_caches() -> None:
    """Explicitly clear all per-device static caches and active step context (for tests/reset)."""
    DECODE_SLOT_CACHE.clear()
    PREFILL_COMB_CACHE.clear()
    ACTIVE_DECODE_SLOT_CTX.clear()

def get_coopt_level() -> int:
    try:
        return int(os.environ.get("VLLM_BISHE_COOPT", "0"))
    except ValueError:
        return 0

def _get_lib():
    global _LIB
    if _LIB is None:
        lib = ctypes.CDLL(_SO_PATH)
        lib.bishe_compute_global_topk_slots.argtypes = [
            ctypes.c_void_p, ctypes.c_int64,
            ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int64,
            ctypes.c_int32, ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_void_p,
        ]
        lib.bishe_compute_global_topk_slots.restype = None

        lib.bishe_combine_topk_swa_zero_fill.argtypes = [
            ctypes.c_void_p, ctypes.c_int64,
            ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int64,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int32, ctypes.c_int32,
            ctypes.c_int32, ctypes.c_int32,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_void_p,
        ]
        lib.bishe_combine_topk_swa_zero_fill.restype = None

        lib.bishe_block_max_bf16_split.argtypes = [
            ctypes.c_void_p, ctypes.c_int64,
            ctypes.c_void_p, ctypes.c_int64,
            ctypes.c_void_p, ctypes.c_int64,
            ctypes.c_void_p, ctypes.c_int64,
            ctypes.c_void_p,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_void_p,
        ]
        lib.bishe_block_max_bf16_split.restype = None

        lib.bishe_expand_sort_candidates_2048.argtypes = [
            ctypes.c_void_p, ctypes.c_int64,
            ctypes.c_void_p, ctypes.c_int64,
            ctypes.c_void_p, ctypes.c_int64,
            ctypes.c_void_p, ctypes.c_int64,
            ctypes.c_void_p, ctypes.c_int64,
            ctypes.c_int32, ctypes.c_int32,
            ctypes.c_void_p,
        ]
        lib.bishe_expand_sort_candidates_2048.restype = None

        lib.bishe_fused_remap_and_kv_slots.argtypes = [
            ctypes.c_void_p, ctypes.c_int64,
            ctypes.c_void_p, ctypes.c_int64,
            ctypes.c_void_p, ctypes.c_int64,
            ctypes.c_void_p, ctypes.c_int64,
            ctypes.c_void_p, ctypes.c_int64,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_void_p,
        ]
        lib.bishe_fused_remap_and_kv_slots.restype = None
        _LIB = lib
    return _LIB

def _stream_ptr(t: torch.Tensor) -> int:
    return int(torch.cuda.current_stream(t.device).cuda_stream)

def get_decode_slot_buffers(topk_indices_buffer: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    dev = topk_indices_buffer.device
    key = (id(topk_indices_buffer), dev)
    bufs = DECODE_SLOT_CACHE.get(key)
    if bufs is None or bufs[0].shape[0] < topk_indices_buffer.shape[0]:
        bufs = (
            torch.empty_like(topk_indices_buffer),
            torch.empty((topk_indices_buffer.shape[0],), dtype=torch.int32, device=dev),
        )
        DECODE_SLOT_CACHE[key] = bufs
    return bufs

def compute_global_topk_slots_cuda(
    local_topk: torch.Tensor,
    token_to_req: torch.Tensor,
    block_table: torch.Tensor,
    block_size: int,
    is_valid_token: torch.Tensor,
    out_slots: torch.Tensor,
    out_lens: torch.Tensor,
    sort_slots: bool = False,
):
    num_tokens, topk = local_topk.shape
    _get_lib().bishe_compute_global_topk_slots(
        out_slots.data_ptr(), out_slots.stride(0),
        out_lens.data_ptr(),
        local_topk.data_ptr(), local_topk.stride(0),
        num_tokens, topk,
        token_to_req.data_ptr(),
        block_table.data_ptr(), block_table.stride(0),
        block_size,
        is_valid_token.data_ptr(),
        1 if sort_slots else 0,
        _stream_ptr(local_topk),
    )

def combine_topk_swa_zero_fill_cuda(
    topk_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    gather_lens: torch.Tensor,
    window_size: int,
    compress_ratio: int,
    topk: int,
    M: int,
    N: int,
    out_indices: torch.Tensor,
    out_lens: torch.Tensor,
):
    num_tokens = topk_indices.shape[0]
    num_reqs = seq_lens.shape[0]
    combined_topk = out_indices.shape[1]
    _get_lib().bishe_combine_topk_swa_zero_fill(
        out_indices.data_ptr(), out_indices.stride(0),
        out_lens.data_ptr(),
        topk_indices.data_ptr(), topk_indices.stride(0),
        query_start_loc.data_ptr(),
        seq_lens.data_ptr(),
        gather_lens.data_ptr(),
        num_reqs, num_tokens, M, N,
        topk, compress_ratio, window_size, combined_topk,
        _stream_ptr(topk_indices),
    )

def block_max_bf16_split_cuda(
    logits_bf16: torch.Tensor,
    row_ks: torch.Tensor | None,
    row_ke: torch.Tensor,
    scores_bf16: torch.Tensor,
    valid_blocks_out: torch.Tensor,
    row_repeat: int = 1,
):
    rows, width = logits_bf16.shape
    _get_lib().bishe_block_max_bf16_split(
        logits_bf16.data_ptr(), logits_bf16.stride(0),
        row_ks.data_ptr() if row_ks is not None else 0,
        row_ks.stride(0) if row_ks is not None else 0,
        row_ke.data_ptr(), row_ke.stride(0),
        scores_bf16.data_ptr(), scores_bf16.stride(0),
        valid_blocks_out.data_ptr(),
        rows, width, row_repeat,
        _stream_ptr(logits_bf16),
    )

def expand_sort_candidates_2048_cuda(
    cand: torch.Tensor,
    row_ks: torch.Tensor,
    row_ke: torch.Tensor,
    sparse_indices: torch.Tensor,
    end_out: torch.Tensor,
    sbk: int = 8,
):
    rows = cand.shape[0]
    _get_lib().bishe_expand_sort_candidates_2048(
        cand.data_ptr(), cand.stride(0),
        row_ks.data_ptr(), row_ks.stride(0),
        row_ke.data_ptr(), row_ke.stride(0),
        sparse_indices.data_ptr(), sparse_indices.stride(0),
        end_out.data_ptr(), end_out.stride(0),
        rows, sbk,
        _stream_ptr(cand),
    )

def fused_remap_and_kv_slots_cuda(
    col_indices: torch.Tensor,
    sparse_indices: torch.Tensor,
    row_ks: torch.Tensor,
    out_local: torch.Tensor | None,
    width: int,
    sbk: int = 8,
    topk: int = 512,
    global_slots: torch.Tensor | None = None,
    topk_lens: torch.Tensor | None = None,
    token_to_req: torch.Tensor | None = None,
    block_table: torch.Tensor | None = None,
    block_size: int = 128,
    is_valid_token: torch.Tensor | None = None,
    sort_slots: bool = False,
):
    rows = col_indices.shape[0]
    _get_lib().bishe_fused_remap_and_kv_slots(
        col_indices.data_ptr(), col_indices.stride(0),
        sparse_indices.data_ptr(), sparse_indices.stride(0),
        row_ks.data_ptr(), row_ks.stride(0),
        out_local.data_ptr() if out_local is not None else 0,
        out_local.stride(0) if out_local is not None else 0,
        global_slots.data_ptr() if global_slots is not None else 0,
        global_slots.stride(0) if global_slots is not None else 0,
        topk_lens.data_ptr() if topk_lens is not None else 0,
        token_to_req.data_ptr() if token_to_req is not None else 0,
        block_table.data_ptr() if block_table is not None else 0,
        block_table.stride(0) if block_table is not None else 0,
        block_size,
        is_valid_token.data_ptr() if is_valid_token is not None else 0,
        rows, width, sbk, topk,
        1 if sort_slots else 0,
        _stream_ptr(col_indices),
    )
