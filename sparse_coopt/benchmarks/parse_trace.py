#!/usr/bin/env python3
"""Parse vLLM PyTorch Profiler Chrome trace (.json / .json.gz) into
Sparse Attention (Indexer / Top-k / Rearrangement / Attention) + MoE/GEMM/Comm breakdown."""
import gzip
import json
import glob
import os
import sys
from collections import defaultdict

def classify_kernel(name: str) -> str:
    n = name.lower()
    # 1. Indexer scoring & K-cache prep
    if any(k in n for k in [
        "mqa_logits", "indexer_k", "cp_gather_indexer", "upcast_logits",
        "candidate_paged_logits", "fused_indexer_q", "paged_mqa"
    ]):
        return "Indexer_Scoring"
    # 2. Two-level Candidate & Top-k selection
    if any(k in n for k in [
        "block_scores", "store_candidates", "candidate_flags", "mask_candidates",
        "deep_select", "top_k_per_row", "topk_per_row", "radix_topk",
        "sparse_topk_remap", "expand_candidates", "unpack_topk",
        "persistent_topk", "cooperative_topk", "topk"
    ]) and "moe" not in n and "router" not in n and "dsv4_topk" not in n:
        return "TopK_and_Candidate"
    # 3. Data & Index Rearrangement (gather, dequant, combine, global slot remap)
    if any(k in n for k in [
        "dequantize_and_gather", "dequant_gather", "combine_topk_swa",
        "compute_global_topk", "pad_interleaved_q", "fused_compress_quant",
        "fill_short_context_topk"
    ]):
        return "Data_Index_Rearrange"
    # 4. Sparse Attention core (FlashMLA / MegaAttn / SwapAB)
    if any(k in n for k in [
        "flash_mla", "flashmla", "fused_norm_rope_attn", "swapab",
        "sparse_fwd", "mla_sparse", "fmha"
    ]):
        return "Sparse_Attention"
    # 5. MoE & Dense GEMM
    if any(k in n for k in [
        "nccl", "allreduce", "all_reduce", "allgather", "reduce_scatter"
    ]):
        return "Comm_NCCL"
    if any(k in n for k in [
        "gemm", "cutlass", "cublas", "deep_gemm", "moe", "grouped_gemm", "fp8_einsum", "humming"
    ]):
        return "GEMM_and_MoE"
    return "Other_Ops"

def parse_trace_file(path: str):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        data = json.load(f)
    events = data.get("traceEvents", [])
    cat_us = defaultdict(float)
    cat_cnt = defaultdict(int)
    kern_us = defaultdict(float)
    kern_cnt = defaultdict(int)
    kern_cat = {}
    for e in events:
        if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset"):
            dur = float(e.get("dur", 0.0))
            name = e.get("name", "")
            c = classify_kernel(name)
            cat_us[c] += dur
            cat_cnt[c] += 1
            kern_us[name] += dur
            kern_cnt[name] += 1
            kern_cat[name] = c
    total_us = sum(cat_us.values()) or 1.0
    attn_cats = ["Indexer_Scoring", "TopK_and_Candidate", "Data_Index_Rearrange", "Sparse_Attention"]
    attn_total_us = sum(cat_us[c] for c in attn_cats) or 1.0

    summary = {
        "file": os.path.basename(path),
        "total_gpu_ms": round(total_us / 1000.0, 3),
        "sparse_attn_pipeline_ms": round(attn_total_us / 1000.0, 3),
        "sparse_attn_share_of_total_pct": round(100.0 * attn_total_us / total_us, 2),
        "categories": {},
        "top_sparse_kernels": [],
        "top_all_kernels": [],
    }
    for c in ["Indexer_Scoring", "TopK_and_Candidate", "Data_Index_Rearrange", "Sparse_Attention",
              "GEMM_and_MoE", "Comm_NCCL", "Other_Ops"]:
        us = cat_us[c]
        summary["categories"][c] = {
            "ms": round(us / 1000.0, 3),
            "count": cat_cnt[c],
            "pct_total": round(100.0 * us / total_us, 2),
            "pct_sparse_pipeline": round(100.0 * us / attn_total_us, 2) if c in attn_cats else 0.0,
        }
    for name, us in sorted(kern_us.items(), key=lambda kv: -kv[1])[:40]:
        entry = {
            "name": name[:140],
            "cat": kern_cat[name],
            "ms": round(us / 1000.0, 3),
            "count": kern_cnt[name],
            "avg_us": round(us / max(1, kern_cnt[name]), 2),
            "pct_total": round(100.0 * us / total_us, 2),
        }
        summary["top_all_kernels"].append(entry)
    for name, us in sorted(kern_us.items(), key=lambda kv: -kv[1]):
        if kern_cat[name] in attn_cats:
            summary["top_sparse_kernels"].append({
                "name": name[:140],
                "cat": kern_cat[name],
                "ms": round(us / 1000.0, 3),
                "count": kern_cnt[name],
                "avg_us": round(us / max(1, kern_cnt[name]), 2),
                "pct_sparse_pipeline": round(100.0 * us / attn_total_us, 2),
            })
            if len(summary["top_sparse_kernels"]) >= 30:
                break
    return summary

if __name__ == "__main__":
    target = sys.argv[1]
    files = sorted(glob.glob(target)) if os.path.isdir(target) or "*" in target else [target]
    if os.path.isdir(target):
        files = sorted(glob.glob(os.path.join(target, "*.json*")))
    # Prefer rank 0
    rank0 = [f for f in files if "rank0" in os.path.basename(f) or "worker0" in os.path.basename(f)]
    chosen = rank0[-1] if rank0 else files[-1]
    res = parse_trace_file(chosen)
    print(json.dumps(res, indent=2, ensure_ascii=False))
