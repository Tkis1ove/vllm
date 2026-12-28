#!/usr/bin/env python3
"""Master v4 Single-Source-of-Truth Aggregator for all 5 locked-clock ablation levels (COOPT=0..4).
Parses:
  - Experiment A (Standard Online E2E, 5 repeats) & Experiment B (Isolated Pure Decode, 5 repeats)
  - Experiment D (20-trial multi-depth NIAH-32K/64K + 20 Math + 10 Code Pass@1 + 5 Logic)
  - Experiment C (Isolated Rank-0 PyTorch Profiler traces with full Attention, NonAttn, SparsePipeline,
    and per-kernel Prefill 64K attribution).
Outputs a single verified JSON: results_v4/master_v4_summary.json.
"""
import glob
import gzip
import json
import os
import sys
from collections import defaultdict

ROOT = os.environ.get(
    "BISHE_OUT_ROOT",
    os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results_v4")),
)
LEVELS = [
    ("COOPT0_Vanilla", "coopt0_vanilla"),
    ("COOPT1_Opt1", "coopt1_opt1"),
    ("COOPT2_Opt1_2", "coopt2_opt1_2"),
    ("COOPT3_Opt1_2_3", "coopt3_opt1_2_3"),
    ("COOPT4_Opt1_2_3_4", "coopt4_opt1_2_3_4"),
]
TRACE_LABELS = [
    "Prefill_64K_C1",
    "PureDecode_64K_C16",
    "PureDecode_64K_C32",
    "PureDecode_112K_C8",
]


def classify_kernel(name: str):
    n = name.lower()
    if "tensorptrbf16gmemalign16o5125121_tensorptri8gmemalign16o325285281_tensorptri32" in n or "swapab" in n:
        return "Sparse_Attention", "SwapAB_Decode_Attn"
    if any(k in n for k in ["flash_mla", "flashmla", "fused_norm_rope_attn", "sparse_fwd", "mla_sparse", "fmha"]):
        return "Sparse_Attention", "SWA_or_Prefill_Attn"

    if any(k in n for k in [
        "mqa_logits", "indexer_k", "cp_gather_indexer", "upcast_logits",
        "candidate_paged_logits", "fused_indexer_q", "paged_mqa"
    ]):
        return "Indexer_Scoring", "Indexer_MQA_Logits"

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

    if "bishe_block_max_bf16" in n or "_block_scores_kernel" in n or "block_scores" in n:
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

    if any(k in n for k in ["nccl", "allreduce", "all_reduce", "allgather", "reduce_scatter", "cross_device_reduce", "all_to_all"]):
        return "Comm_NCCL", "NCCL"
    if any(k in n for k in ["gemm", "cutlass", "cublas", "deep_gemm", "moe", "grouped_gemm", "fp8_einsum", "humming", "nvjet"]):
        return "GEMM_and_MoE", "GEMM_MoE"
    return "Other_Ops", "Other"


def parse_trace(path: str, is_decode: bool):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        events = json.load(f).get("traceEvents", [])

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
            c, sc = classify_kernel(name)
            cat_us[c] += dur
            cat_cnt[c] += 1
            sub_us[sc] += dur
            sub_cnt[sc] += 1
            kern_us[name] += dur
            kern_cnt[name] += 1

    swapab_cnt = sub_cnt["SwapAB_Decode_Attn"]
    if is_decode and swapab_cnt >= 38:
        steps = max(1, round(swapab_cnt / 38.0))
        exact_step_multiple = (swapab_cnt % 38 == 0)
    else:
        steps = 1
        exact_step_multiple = True

    div = float(steps) if is_decode else 1000.0  # us/step for decode, ms total for prefill
    non_attn_us = cat_us["Indexer_Scoring"] + cat_us["TopK_and_Candidate"] + cat_us["Index_Data_Rearrange"]
    non_attn_cnt = cat_cnt["Indexer_Scoring"] + cat_cnt["TopK_and_Candidate"] + cat_cnt["Index_Data_Rearrange"]
    attn_us = cat_us["Sparse_Attention"]
    attn_cnt = cat_cnt["Sparse_Attention"]
    pipe_us = attn_us + non_attn_us
    pipe_cnt = attn_cnt + non_attn_cnt
    total_us = sum(cat_us.values())

    out = {
        "file": os.path.basename(path),
        "steps": steps,
        "swapab_launches_exact_38x": exact_step_multiple,
        "unit": "us_per_step" if is_decode else "ms_total",
        "total_gpu": round(total_us / div, 3),
        "sparse_pipeline": round(pipe_us / div, 3),
        "sparse_pipeline_launches": round(pipe_cnt / (steps if is_decode else 1), 2),
        "attn_total": round(attn_us / div, 3),
        "attn_launches": round(attn_cnt / (steps if is_decode else 1), 2),
        "non_attn_overhead": round(non_attn_us / div, 3),
        "non_attn_launches": round(non_attn_cnt / (steps if is_decode else 1), 2),
        "non_attn_share_pct": round(100.0 * non_attn_us / max(1.0, pipe_us), 2),
        "categories": {},
        "subcategories": {},
        "prefill_kernel_attribution": {},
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
    if not is_decode:
        # Detailed attribution of Prefill combine/fill/generic Triton kernels
        for kname in sorted(kern_us.keys(), key=lambda x: -kern_us[x]):
            nl = kname.lower()
            if kname == "Kernel" or "combine_topk_swa" in nl or "fillfunctor<int>" in nl or "dequantize_and_gather" in nl:
                out["prefill_kernel_attribution"][kname[:100]] = {
                    "ms": round(kern_us[kname] / 1000.0, 3),
                    "launches": kern_cnt[kname],
                    "avg_us": round(kern_us[kname] / max(1, kern_cnt[kname]), 2),
                }
    return out


def main():
    master = {"root": ROOT, "levels": {}}
    vanilla_acc = None
    for label, subdir in LEVELS:
        d = os.path.join(ROOT, subdir)
        if not os.path.isdir(d):
            print(f"[WARN] Missing {d}", file=sys.stderr)
            continue
        entry = {"dir": subdir}
        p_t = os.path.join(d, "clean_timing_5trials.json")
        if os.path.exists(p_t):
            entry["timing"] = json.load(open(p_t, encoding="utf-8"))
        p_a = os.path.join(d, "accuracy_and_niah.json")
        if os.path.exists(p_a):
            acc = json.load(open(p_a, encoding="utf-8"))
            entry["accuracy_summary"] = acc["summary"]
            if label == "COOPT0_Vanilla":
                vanilla_acc = acc
            elif vanilla_acc is not None:
                entry["accuracy_summary"]["math_exact_text_match_vs_vanilla"] = sum(
                    int(a["output"] == b["output"]) for a, b in zip(acc["math"], vanilla_acc["math"])
                )
                entry["accuracy_summary"]["code_exact_text_match_vs_vanilla"] = sum(
                    int(a["output"] == b["output"]) for a, b in zip(acc["code"], vanilla_acc["code"])
                )
                entry["accuracy_summary"]["logic_exact_text_match_vs_vanilla"] = sum(
                    int(a["output"] == b["output"]) for a, b in zip(acc["logic"], vanilla_acc["logic"])
                )
        traces = sorted(glob.glob(os.path.join(d, "trace", "*rank0*.pt.trace.json.gz")))
        entry["traces"] = {}
        for idx, tp in enumerate(traces):
            tlabel = TRACE_LABELS[idx] if idx < len(TRACE_LABELS) else f"Trace_{idx}"
            print(f"Parsing {label} / {tlabel} ({os.path.basename(tp)})...", flush=True)
            entry["traces"][tlabel] = parse_trace(tp, is_decode=tlabel.startswith("PureDecode_"))
        master["levels"][label] = entry

    out_path = os.path.join(ROOT, "master_v4_summary.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(master, f, indent=2, ensure_ascii=False)
    print(f"\nSaved master v4 summary -> {out_path}\n")

    # Print comprehensive side-by-side tables
    print("=== EXP A (Online E2E TPOT mean+/-std ms) vs EXP B (Isolated Pure Decode TPOT mean+/-std ms) ===")
    for cfg in ["L4K_C1", "L16K_C1", "L32K_C1", "L64K_C1", "L112K_C1", "L32K_C8", "L32K_C16", "L32K_C32", "L64K_C8", "L64K_C16", "L64K_C32", "L112K_C8"]:
        line = f"{cfg:<9} |"
        for label, _ in LEVELS:
            lv = master["levels"].get(label, {}).get("timing", {}).get("configs", {}).get(cfg)
            if not lv:
                line += "     N/A      |"
                continue
            ea = lv["expA_e2e_tpot_mean_ms"]
            eb = lv["expB_pure_tpot_mean_ms"]
            line += f" A:{ea['mean']:5.2f} B:{eb['mean']:5.2f} |"
        print(line)

    print("\n=== EXP C (Isolated Profiler: SwapAB | SWA | AttnAll | Idx | TopK | Rearr | NonAttn | PipeAll | Launches) ===")
    for tname in ["PureDecode_64K_C16", "PureDecode_64K_C32", "PureDecode_112K_C8"]:
        print(f"\n--- {tname} ---")
        for label, _ in LEVELS:
            tr = master["levels"].get(label, {}).get("traces", {}).get(tname)
            if not tr:
                continue
            c = tr["categories"]; sc = tr["subcategories"]
            print(
                f"{label:<18} | st={tr['steps']:2d} | SwapAB={sc.get('SwapAB_Decode_Attn',{}).get('val',0):5.1f} "
                f"| SWA={sc.get('SWA_or_Prefill_Attn',{}).get('val',0):4.1f} | Attn={tr['attn_total']:5.1f} "
                f"| Idx={c['Indexer_Scoring']['val']:5.1f} | TopK={c['TopK_and_Candidate']['val']:5.1f} "
                f"| Rearr={c['Index_Data_Rearrange']['val']:5.1f} | NonA={tr['non_attn_overhead']:5.1f} "
                f"| Pipe={tr['sparse_pipeline']:5.1f} | Lnc={tr['sparse_pipeline_launches']:5.1f} | TotGPU={tr['total_gpu']:6.1f}"
            )

    print("\n=== EXP D (Accuracy & Multi-Depth NIAH Summary) ===")
    for label, _ in LEVELS:
        s = master["levels"].get(label, {}).get("accuracy_summary")
        if s:
            print(f"{label:<18} | {s}")


if __name__ == "__main__":
    main()
