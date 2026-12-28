#!/usr/bin/env python3
"""Aggregate complete 5-tier end-to-end ablation results (COOPT=0, 1, 2, 3, 4)
from open-source vLLM 0.36.0 on 4x NVIDIA B300 (DeepSeek-V4.1-Flash).
"""
import glob
import gzip
import json
import os
import sys
from collections import defaultdict

BASE_DIR = "/data/zzy/bishe/results"
LEVELS = [
    ("COOPT0_Vanilla", "vllm_baseline", "e2e_baseline.json", "e2e_pure_decode.json", "e2e_pure_decode_extra.json"),
    ("COOPT1_Opt1", "vllm_coopt1_v3", "e2e_coopt1_v3.json", "e2e_pure_decode_coopt1_v3.json", "e2e_pure_decode_extra_coopt1_v3.json"),
    ("COOPT2_Opt1_2", "vllm_coopt2_v3", "e2e_coopt2_v3.json", "e2e_pure_decode_coopt2_v3.json", "e2e_pure_decode_extra_coopt2_v3.json"),
    ("COOPT3_Opt1_2_3", "vllm_coopt3_v3", "e2e_coopt3_v3.json", "e2e_pure_decode_coopt3_v3.json", "e2e_pure_decode_extra_coopt3_v3.json"),
    ("COOPT4_Opt1_2_3_4", "vllm_coopt4_v3", "e2e_coopt4_v3.json", "e2e_pure_decode_coopt4_v3.json", "e2e_pure_decode_extra_coopt4_v3.json"),
]

TRACE_LABELS = [
    "Prefill_64K_C1",
    "Mixed_64K_C16",
    "PureDecode_64K_C16",
    "PureDecode_64K_C32",
    "PureDecode_112K_C8",
]


def classify_sparse_kernel(name: str):
    """Returns (category, sub_category) for fine-grained sparse attention pipeline analysis."""
    n = name.lower()

    # 1. Sparse Attention Core (including Blackwell CuTe-DSL SwapAB FlashMLA Decode kernel)
    if "tensorptrbf16gmemalign16o5125121_tensorptri8gmemalign16o325285281_tensorptri32" in n or "swapab" in n:
        return "Sparse_Attention", "SwapAB_Decode_Attn"
    if any(k in n for k in ["flash_mla", "flashmla", "fused_norm_rope_attn", "sparse_fwd", "mla_sparse", "fmha"]):
        return "Sparse_Attention", "SWA_or_Prefill_Attn"

    # 2. Indexer Scoring
    if any(k in n for k in [
        "mqa_logits", "indexer_k", "cp_gather_indexer", "upcast_logits",
        "candidate_paged_logits", "fused_indexer_q", "paged_mqa"
    ]):
        return "Indexer_Scoring", "Indexer_MQA_Logits"

    # 3. Index & Data Rearrangement (including our Opt-1 & Opt-3 CUDA kernels + FillFunctor<int>)
    if "bishe_fused_remap_and_kv_slots" in n:
        return "Index_Data_Rearrange", "Fused_Remap_Slots"
    if "bishe_compute_global_topk_slots" in n or "_compute_global_topk_indices_and_lens" in n or "compute_global_topk" in n:
        return "Index_Data_Rearrange", "Global_KV_Slots"
    if "bishe_combine_topk_swa" in n or "combine_topk_swa" in n:
        return "Index_Data_Rearrange", "Combine_TopK_SWA"
    if "_sparse_topk_remap" in n or "sparse_topk_remap" in n:
        return "Index_Data_Rearrange", "Sparse_TopK_Remap"
    if "fillfunctor<int>" in n:
        return "Index_Data_Rearrange", "Fill_Int_Buffer"
    if any(k in n for k in ["dequantize_and_gather", "dequant_gather", "pad_interleaved_q", "fused_compress_quant", "fill_short_context_topk"]):
        return "Index_Data_Rearrange", "Other_Rearrange"

    # 4. Top-k & Candidate Selection (including our Opt-2 CUDA kernel)
    if "bishe_block_max_bf16" in n or "_compute_block_scores" in n or "block_scores" in n:
        return "TopK_and_Candidate", "L20_BlockMax"
    if "topk_select_fp32" in n:
        return "TopK_and_Candidate", "L20_Top2048_FP32"
    if "topk_select_bf16" in n or "deep_select" in n:
        return "TopK_and_Candidate", "DeepSelect_BF16"
    if "expand_candidates" in n or "bishe_expand_sort_candidates" in n:
        return "TopK_and_Candidate", "Expand_Candidates"
    if any(k in n for k in [
        "store_candidates", "candidate_flags", "mask_candidates",
        "top_k_per_row", "topk_per_row", "radix_topk", "unpack_topk",
        "persistent_topk", "cooperative_topk", "topk"
    ]) and "moe" not in n and "router" not in n and "dsv4_topk" not in n:
        return "TopK_and_Candidate", "Other_TopK_Candidate"

    # 5. Non-sparse-pipeline model ops
    if any(k in n for k in ["nccl", "allreduce", "all_reduce", "allgather", "reduce_scatter", "cross_device_reduce", "all_to_all"]):
        return "Comm_NCCL", "NCCL"
    if any(k in n for k in ["gemm", "cutlass", "cublas", "deep_gemm", "moe", "grouped_gemm", "fp8_einsum", "humming", "nvjet"]):
        return "GEMM_and_MoE", "GEMM_MoE"
    return "Other_Ops", "Other"


def parse_rank0_trace(path: str, is_decode: bool):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        data = json.load(f)
    events = data.get("traceEvents", [])

    cat_us = defaultdict(float)
    cat_cnt = defaultdict(int)
    sub_us = defaultdict(float)
    sub_cnt = defaultdict(int)
    kern_us = defaultdict(float)
    kern_cnt = defaultdict(int)

    for e in events:
        if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset"):
            dur = float(e.get("dur", 0.0))
            name = e.get("name", "")
            c, sc = classify_sparse_kernel(name)
            cat_us[c] += dur
            cat_cnt[c] += 1
            sub_us[sc] += dur
            sub_cnt[sc] += 1
            kern_us[name] += dur
            kern_cnt[name] += 1

    # Estimate decode steps accurately: 38 SwapAB layers per decode step (plus 2 SWA layers = 40 total)
    swapab_cnt = sub_cnt["SwapAB_Decode_Attn"]
    attn_cnt = cat_cnt["Sparse_Attention"]
    if is_decode and swapab_cnt >= 38:
        steps = max(1, round(swapab_cnt / 38.0))
    elif is_decode and attn_cnt >= 40:
        steps = max(1, round(attn_cnt / 40.0))
    else:
        steps = 1

    # Note: In Prefill trace, FillFunctor<int> may include non-combine fills,
    # whereas in Pure Decode all FillFunctor<int> are topk_indices_buffer fills.
    # For Prefill combine comparison, also track exact Combine + FillFunctor<int> + generic "Kernel" (Triton combine)
    prefill_combine_us = sub_us["Combine_TopK_SWA"]
    prefill_combine_cnt = sub_cnt["Combine_TopK_SWA"]
    for name, us in kern_us.items():
        if name == "Kernel" and not is_decode:
            # In upstream Prefill 64K trace, _combine_topk_swa_kernel is compiled via Triton/FlashMLA as "Kernel"
            # Wait - let's keep it separate as triton_generic_Kernel so it's 100% transparent
            pass

    non_attn_us = cat_us["Indexer_Scoring"] + cat_us["TopK_and_Candidate"] + cat_us["Index_Data_Rearrange"]
    non_attn_cnt = cat_cnt["Indexer_Scoring"] + cat_cnt["TopK_and_Candidate"] + cat_cnt["Index_Data_Rearrange"]
    sparse_pipe_us = cat_us["Sparse_Attention"] + non_attn_us
    sparse_pipe_cnt = cat_cnt["Sparse_Attention"] + non_attn_cnt
    total_gpu_us = sum(cat_us.values())

    div = float(steps) if is_decode else 1000.0  # us/step for decode, ms total for prefill/mixed
    unit = "us_per_step" if is_decode else "ms_total"

    out = {
        "file": os.path.basename(path),
        "steps": steps,
        "unit": unit,
        "total_gpu": round(total_gpu_us / div, 3),
        "sparse_pipeline": round(sparse_pipe_us / div, 3),
        "sparse_pipeline_launches": round(sparse_pipe_cnt / (steps if is_decode else 1), 2),
        "non_attn_overhead": round(non_attn_us / div, 3),
        "non_attn_launches": round(non_attn_cnt / (steps if is_decode else 1), 2),
        "non_attn_share_pct": round(100.0 * non_attn_us / max(1.0, sparse_pipe_us), 2),
        "categories": {},
        "subcategories": {},
        "top_sparse_kernels": [],
    }
    for c in ["Sparse_Attention", "Indexer_Scoring", "TopK_and_Candidate", "Index_Data_Rearrange",
              "GEMM_and_MoE", "Comm_NCCL", "Other_Ops"]:
        out["categories"][c] = {
            "val": round(cat_us[c] / div, 3),
            "launches": round(cat_cnt[c] / (steps if is_decode else 1), 2),
        }
    for sc in sorted(sub_us.keys()):
        if sc in ("GEMM_MoE", "NCCL", "Other"):
            continue
        out["subcategories"][sc] = {
            "val": round(sub_us[sc] / div, 3),
            "launches": round(sub_cnt[sc] / (steps if is_decode else 1), 2),
        }
    # Also record generic "Kernel" for Prefill 64K combine analysis
    if "Kernel" in kern_us:
        out["subcategories"]["Triton_Generic_Kernel"] = {
            "val": round(kern_us["Kernel"] / div, 3),
            "launches": round(kern_cnt["Kernel"] / (steps if is_decode else 1), 2),
        }

    for name, us in sorted(kern_us.items(), key=lambda kv: -kv[1]):
        c, sc = classify_sparse_kernel(name)
        if c in ("Sparse_Attention", "Indexer_Scoring", "TopK_and_Candidate", "Index_Data_Rearrange") or name == "Kernel":
            out["top_sparse_kernels"].append({
                "name": name[:120],
                "cat": c,
                "sub": sc,
                "val": round(us / div, 3),
                "launches": round(kern_cnt[name] / (steps if is_decode else 1), 2),
                "avg_us": round(us / max(1, kern_cnt[name]), 2),
            })
            if len(out["top_sparse_kernels"]) >= 25:
                break
    return out


def main():
    master = {"levels": {}}
    for label, subdir, f_e2e, f_pure, f_extra in LEVELS:
        d = os.path.join(BASE_DIR, subdir)
        if not os.path.isdir(d):
            print(f"[WARN] Missing directory: {d}", file=sys.stderr)
            continue
        entry = {"dir": d}

        p_e2e = os.path.join(d, f_e2e)
        if os.path.exists(p_e2e):
            with open(p_e2e) as f:
                e2e = json.load(f)
            entry["accuracy"] = e2e.get("accuracy", {})
            entry["sweeps"] = e2e.get("sweeps", {})

        p_pure = os.path.join(d, f_pure)
        if os.path.exists(p_pure):
            with open(p_pure) as f:
                entry["pure_decode"] = json.load(f)

        p_extra = os.path.join(d, f_extra)
        if os.path.exists(p_extra):
            with open(p_extra) as f:
                entry["pure_decode_extra"] = json.load(f)

        traces = sorted(glob.glob(os.path.join(d, "trace", "*rank0*.pt.trace.json.gz")))
        entry["traces"] = {}
        for idx, tpath in enumerate(traces):
            tlabel = TRACE_LABELS[idx] if idx < len(TRACE_LABELS) else f"Trace_{idx}"
            is_dec = tlabel.startswith("PureDecode_")
            print(f"Parsing {label} / {tlabel} ({os.path.basename(tpath)})...", flush=True)
            entry["traces"][tlabel] = parse_rank0_trace(tpath, is_decode=is_dec)

        master["levels"][label] = entry

    out_path = os.path.join(BASE_DIR, "final_ablation_summary.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(master, f, indent=2, ensure_ascii=False)
    print(f"\nSaved master summary to {out_path}")

    # Print concise comparison tables
    print("\n================ 1. PURE DECODE C=1 LATENCY (ms) ================")
    hdr = f"{'Level':<20} | {'4K':>7} | {'16K':>7} | {'32K':>7} | {'64K':>7} | {'112K':>7} | {'112K TTFT':>10}"
    print(hdr)
    print("-" * len(hdr))
    for label, _, _, _, _ in LEVELS:
        lv = master["levels"].get(label)
        if not lv or "pure_decode" not in lv:
            continue
        rows = {r["input_len"]: r for r in lv["pure_decode"].get("pure_prefill_c1", [])}
        vals = [rows.get(L, {}).get("pure_decode_tpot_mean_ms", 0.0) for L in (4096, 16384, 32768, 65536, 114688)]
        ttft112 = rows.get(114688, {}).get("ttft_mean_ms", 0.0)
        print(f"{label:<20} | {vals[0]:7.3f} | {vals[1]:7.3f} | {vals[2]:7.3f} | {vals[3]:7.3f} | {vals[4]:7.3f} | {ttft112:8.2f} ms")

    print("\n================ 2. PURE DECODE MULTI-CONCURRENCY (p50 TPOT ms / mean tok/s) ================")
    configs = [(32768, 8), (32768, 16), (32768, 32), (65536, 8), (65536, 16), (65536, 32), (114688, 8)]
    hdr2 = f"{'Level':<20} | " + " | ".join(f"{L//1024}K_C{C:<2}" for L, C in configs)
    print(hdr2)
    print("-" * len(hdr2))
    for label, _, _, _, _ in LEVELS:
        lv = master["levels"].get(label)
        if not lv:
            continue
        rmap = {}
        for r in lv.get("pure_decode", {}).get("pure_decode", []):
            rmap[(r["input_len"], r["concurrency"])] = r
        ext = lv.get("pure_decode_extra", {})
        if "decode_112k_c8" in ext:
            r = ext["decode_112k_c8"]
            rmap[(r["input_len"], r["concurrency"])] = r
        cells = []
        for k in configs:
            r = rmap.get(k)
            if r:
                cells.append(f"{r['pure_decode_tpot_p50_ms']:6.3f}")
            else:
                cells.append("   N/A")
        print(f"{label:<20} | " + " | ".join(cells))

    print("\n================ 3. PROFILER BREAKDOWN: PureDecode_64K_C16 (us/step) ================")
    for tname in ("PureDecode_64K_C16", "PureDecode_64K_C32", "PureDecode_112K_C8"):
        print(f"\n--- {tname} (us/step & launches/step) ---")
        h = f"{'Level':<19} | {'SwapAB':>7} | {'AttnAll':>7} | {'Indexer':>7} | {'TopK+C':>7} | {'Rearr':>7} | {'NonAttn':>8} | {'Launches':>8} | {'PipeAll':>8}"
        print(h)
        print("-" * len(h))
        for label, _, _, _, _ in LEVELS:
            tr = master["levels"].get(label, {}).get("traces", {}).get(tname)
            if not tr:
                continue
            c = tr["categories"]
            sc = tr["subcategories"]
            sw = sc.get("SwapAB_Decode_Attn", {}).get("val", 0.0)
            print(
                f"{label:<19} | {sw:7.1f} | {c['Sparse_Attention']['val']:7.1f} | "
                f"{c['Indexer_Scoring']['val']:7.1f} | {c['TopK_and_Candidate']['val']:7.1f} | "
                f"{c['Index_Data_Rearrange']['val']:7.1f} | {tr['non_attn_overhead']:8.1f} | "
                f"{tr['non_attn_launches']:8.1f} | {tr['sparse_pipeline']:8.1f}"
            )

    print("\n================ 4. PROFILER BREAKDOWN: Prefill_64K_C1 (ms total) ================")
    h4 = f"{'Level':<19} | {'TotalGPU':>8} | {'Attn':>7} | {'Indexer':>7} | {'TopK+C':>7} | {'Combine':>7} | {'FillInt':>7} | {'TritonK':>7} | {'Comb+FillCnt':>12}"
    print(h4)
    print("-" * len(h4))
    for label, _, _, _, _ in LEVELS:
        tr = master["levels"].get(label, {}).get("traces", {}).get("Prefill_64K_C1")
        if not tr:
            continue
        c = tr["categories"]
        sc = tr["subcategories"]
        comb_ms = sc.get("Combine_TopK_SWA", {}).get("val", 0.0)
        comb_cnt = sc.get("Combine_TopK_SWA", {}).get("launches", 0)
        fill_ms = sc.get("Fill_Int_Buffer", {}).get("val", 0.0)
        fill_cnt = sc.get("Fill_Int_Buffer", {}).get("launches", 0)
        tk_ms = sc.get("Triton_Generic_Kernel", {}).get("val", 0.0)
        tk_cnt = sc.get("Triton_Generic_Kernel", {}).get("launches", 0)
        print(
            f"{label:<19} | {tr['total_gpu']:8.2f} | {c['Sparse_Attention']['val']:7.2f} | "
            f"{c['Indexer_Scoring']['val']:7.2f} | {c['TopK_and_Candidate']['val']:7.2f} | "
            f"{comb_ms:7.3f} | {fill_ms:7.3f} | {tk_ms:7.3f} | {int(comb_cnt + fill_cnt + tk_cnt):12d}"
        )

    print("\n================ 5. ACCURACY CHECK (NIAH-32K & NIAH-64K) ================")
    for label, _, _, _, _ in LEVELS:
        lv = master["levels"].get(label, {})
        acc = lv.get("accuracy", {})
        ext = lv.get("pure_decode_extra", {})
        if not acc:
            continue
        n32 = acc.get("niah_32k", {}).get("text", "").strip()
        n64 = str(ext.get("niah_64k", "")).strip()
        p32 = "ALPHA-7392-BLACKWELL" in n32
        p64 = "OMEGA-9481-B300" in n64
        print(f"{label:<20} | NIAH-32K: {'PASS' if p32 else 'FAIL'} ({n32[:30]}) | NIAH-64K: {'PASS' if p64 else 'FAIL'} ({n64[:30]})")


if __name__ == "__main__":
    main()
