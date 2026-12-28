#!/usr/bin/env python3
"""CUDA-Graph GPU-Time Micro-Benchmark separating:
  (A) Production Integrated Paths in vLLM 0.36.0 (Opt-1a, Opt-1b, Opt-2 Production, Opt-3, Opt-4)
  (B) Exploratory Prototype Path (Opt-2b expand_sort_candidates_2048_cuda — NOT integrated in production)
Runs repeated trials (default 10) and reports mean +/- std, median, and true tie-aware recall.
"""
import argparse
import json
import os
import statistics
import torch

from vllm.model_executor.kernels.attention.dsa import bishe_coopt_ops as coopt
from vllm.model_executor.kernels.attention.dsa.candidate_blocks import select_candidate_blocks
from vllm.model_executor.kernels.attention.dsa.sparse_mqa_logits import (
    candidate_blocks_to_sparse_indices,
    sparse_topk_remap,
)
from vllm.model_executor.layers.indexer_topk import (
    deep_select_topk,
    get_deep_select_stride_requirement,
)
from vllm.models.deepseek_v41.common.ops.cache_utils import (
    combine_topk_swa_indices,
    compute_global_topk_indices_and_lens,
)
from vllm.utils.math_utils import round_up


def bench_graph_us_multi(fn, warmup=10, inner_iters=100, trials=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(inner_iters):
            fn()
    torch.cuda.synchronize()
    for _ in range(5):
        g.replay()
    torch.cuda.synchronize()

    samples = []
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    for _ in range(trials):
        s.record()
        g.replay()
        e.record()
        torch.cuda.synchronize()
        samples.append(s.elapsed_time(e) * 1000.0 / inner_iters)
    return {
        "mean_us": round(statistics.mean(samples), 3),
        "std_us": round(statistics.stdev(samples), 3) if len(samples) > 1 else 0.0,
        "median_us": round(statistics.median(samples), 3),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--out", default="", help="Optional JSON output path")
    args = ap.parse_args()

    os.environ["VLLM_BISHE_COOPT"] = "0"  # keep reference helpers on upstream path
    torch.manual_seed(42)
    res = {"trials": args.trials, "production_paths": {}, "exploratory_prototypes": {}}

    # 1. Opt-1a Decode KV-Slot Translation (38x vs 8x cross-layer shared)
    print("=== 1. [Production] Opt-1a Decode KV-Slot Translation (38x vs 8x) ===")
    res["production_paths"]["opt1a_decode_slots"] = {}
    for B in (8, 16, 32):
        topk = torch.randint(0, 65536, (B, 512), dtype=torch.int32, device="cuda")
        t2r = torch.arange(B, dtype=torch.int32, device="cuda")
        bt = torch.randint(0, 10000, (B, 1024), dtype=torch.int32, device="cuda")
        valid = torch.ones(B, dtype=torch.bool, device="cuda")
        os_ = torch.empty((B, 512), dtype=torch.int32, device="cuda")
        ol_ = torch.empty((B,), dtype=torch.int32, device="cuda")

        m_ref = bench_graph_us_multi(lambda: compute_global_topk_indices_and_lens(topk, t2r, bt, 128, valid), trials=args.trials)
        m_o1 = bench_graph_us_multi(lambda: coopt.compute_global_topk_slots_cuda(topk, t2r, bt, 128, valid.view(torch.uint8), os_, ol_, False), trials=args.trials)
        m_o4 = bench_graph_us_multi(lambda: coopt.compute_global_topk_slots_cuda(topk, t2r, bt, 128, valid.view(torch.uint8), os_, ol_, True), trials=args.trials)

        ref38 = round(m_ref["mean_us"] * 38, 2)
        o1_8 = round(m_o1["mean_us"] * 8, 2)
        sp = round(ref38 / o1_8, 2)
        res["production_paths"]["opt1a_decode_slots"][f"B{B}"] = {
            "ref_1x": m_ref, "ref_38x_us": ref38,
            "opt1_1x": m_o1, "opt1_8x_us": o1_8,
            "opt4_sort_1x": m_o4, "step_speedup_38_to_8": sp,
        }
        print(f"  B={B:2d}: Ref 1x={m_ref['mean_us']:.2f}+/-{m_ref['std_us']:.2f} (38x={ref38:.2f} us) | Opt-1a 1x={m_o1['mean_us']:.2f} (8x={o1_8:.2f} us, {sp:.2f}x) | Opt-4 1x={m_o4['mean_us']:.2f} us")

    # 2. Opt-1b Prefill Combine TopK + SWA (Single-pass zero-fill vs upstream fill(-1)+combine)
    print("\n=== 2. [Production] Opt-1b Prefill Combine TopK+SWA (Q=4096, 1x & 38->8x chunk) ===")
    Q, N, M = 4096, 65536, 67584
    qsl = torch.tensor([0, Q], dtype=torch.int32, device="cuda")
    seq_lens = torch.tensor([65536], dtype=torch.int32, device="cuda")
    gather_lens = torch.tensor([Q + 128], dtype=torch.int32, device="cuda")
    topk_p = torch.randint(0, N, (Q, 512), dtype=torch.int32, device="cuda")
    ws_idx = torch.empty((Q, 640), dtype=torch.int32, device="cuda")
    ws_len = torch.empty((Q,), dtype=torch.int32, device="cuda")
    m_p_ref = bench_graph_us_multi(lambda: combine_topk_swa_indices(topk_p, qsl, seq_lens, gather_lens, 128, 1, 512, M, N, out=(ws_idx, ws_len)), inner_iters=40, trials=args.trials)
    m_p_opt = bench_graph_us_multi(lambda: coopt.combine_topk_swa_zero_fill_cuda(topk_p, qsl, seq_lens, gather_lens, 128, 1, 512, M, N, ws_idx, ws_len), inner_iters=40, trials=args.trials)
    res["production_paths"]["opt1b_prefill_combine_Q4096"] = {
        "ref_1x": m_p_ref,
        "opt1b_1x": m_p_opt,
        "single_call_speedup": round(m_p_ref["mean_us"] / m_p_opt["mean_us"], 2),
        "chunk_38_to_8_speedup": round((m_p_ref["mean_us"] * 38) / (m_p_opt["mean_us"] * 8), 2),
    }
    print(f"  Q=4096: Ref 1x={m_p_ref['mean_us']:.2f}+/-{m_p_ref['std_us']:.2f} us | Opt-1b 1x={m_p_opt['mean_us']:.2f}+/-{m_p_opt['std_us']:.2f} us (1x: {m_p_ref['mean_us']/m_p_opt['mean_us']:.2f}x, 38->8x: {(m_p_ref['mean_us']*38)/(m_p_opt['mean_us']*8):.2f}x)")

    # 3. Opt-2 Production Path (Block-Max + Top-2048 only, AND Full L20 incl. upstream expand)
    print("\n=== 3. [Production] Opt-2 L20 Block-Max + BF16 Top-2048 (with & without upstream expand) ===")
    res["production_paths"]["opt2_l20_candidate"] = {}
    res["exploratory_prototypes"]["opt2b_expand_sort_2048_not_in_prod"] = {}
    in_align, _ = get_deep_select_stride_requirement()
    for B, L in [(16, 65536), (32, 65536), (8, 114688), (16, 114688)]:
        logits = torch.randn((B, L), dtype=torch.bfloat16, device="cuda")
        row_ks = torch.zeros(B, dtype=torch.int32, device="cuda")
        row_ke = torch.full((B,), L - 13, dtype=torch.int32, device="cuda")
        ref_cand = torch.empty((B, 2048), dtype=torch.int32, device="cuda")
        opt_cand = torch.empty((B, 2048), dtype=torch.int32, device="cuda")
        ref_si = torch.empty((B, 2048), dtype=torch.int32, device="cuda")
        ref_end = torch.empty((B,), dtype=torch.int32, device="cuda")
        opt_si = torch.empty((B, 2048), dtype=torch.int32, device="cuda")
        opt_end = torch.empty((B,), dtype=torch.int32, device="cuda")
        nblocks = (L + 7) // 8
        padded = round_up(nblocks, in_align // 2)
        scores_bf16 = torch.empty((B, padded), dtype=torch.bfloat16, device="cuda")[:, :nblocks]
        vblks = torch.empty((B,), dtype=torch.int32, device="cuda")

        def run_ref_select():
            select_candidate_blocks(logits, None, row_ke, 2048, 8, ref_cand, 1, score_dtype=torch.float32)

        def run_opt2_select():
            coopt.block_max_bf16_split_cuda(logits, None, row_ke, scores_bf16, vblks, 1)
            deep_select_topk(scores_bf16, 2048, end=vblks, output_idx=opt_cand)

        def run_ref_full():
            run_ref_select()
            candidate_blocks_to_sparse_indices(ref_cand, row_ks, row_ke, 8, 8, out=(ref_si, ref_end))

        def run_opt2_prod_full():
            run_opt2_select()
            candidate_blocks_to_sparse_indices(opt_cand, row_ks, row_ke, 8, 8, out=(opt_si, opt_end))

        # True measured overlap & tie-aware score-multiset exactness
        run_ref_full(); run_opt2_prod_full(); torch.cuda.synchronize()
        overlaps = [len(set(ref_si[r].cpu().tolist()) & set(opt_si[r].cpu().tolist())) / 2048.0 for r in range(B)]
        score_exact = sum(
            int(torch.equal(torch.sort(scores_bf16[r, ref_cand[r].long()])[0],
                            torch.sort(scores_bf16[r, opt_cand[r].long()])[0]))
            for r in range(B)
        )
        assert score_exact == B, f"Score multiset mismatch at B={B}, L={L}!"

        m_ref_sel = bench_graph_us_multi(run_ref_select, trials=args.trials)
        m_o2_sel = bench_graph_us_multi(run_opt2_select, trials=args.trials)
        m_ref_full = bench_graph_us_multi(run_ref_full, trials=args.trials)
        m_o2_full = bench_graph_us_multi(run_opt2_prod_full, trials=args.trials)

        # Prototype expand_sort (NOT integrated in production)
        m_exp_ref = bench_graph_us_multi(lambda: candidate_blocks_to_sparse_indices(ref_cand, row_ks, row_ke, 8, 8, out=(ref_si, ref_end)), trials=args.trials)
        m_exp_proto = bench_graph_us_multi(lambda: coopt.expand_sort_candidates_2048_cuda(opt_cand, row_ks, row_ke, opt_si, opt_end, 8), trials=args.trials)

        key = f"B{B}_L{L}"
        res["production_paths"]["opt2_l20_candidate"][key] = {
            "select_only_ref": m_ref_sel,
            "select_only_opt2": m_o2_sel,
            "select_only_speedup": round(m_ref_sel["mean_us"] / m_o2_sel["mean_us"], 2),
            "full_incl_upstream_expand_ref": m_ref_full,
            "full_incl_upstream_expand_opt2": m_o2_full,
            "full_speedup": round(m_ref_full["mean_us"] / m_o2_full["mean_us"], 2),
            "raw_index_overlap_mean": round(sum(overlaps) / len(overlaps), 5),
            "raw_index_overlap_min": round(min(overlaps), 5),
            "bf16_score_exact_rows": f"{score_exact}/{B}",
        }
        res["exploratory_prototypes"]["opt2b_expand_sort_2048_not_in_prod"][key] = {
            "upstream_expand_us": m_exp_ref,
            "prototype_cuda_expand_sort_us": m_exp_proto,
            "ratio_upstream_over_proto": round(m_exp_ref["mean_us"] / m_exp_proto["mean_us"], 2),
            "integrated_in_production": False,
        }
        print(f"  B={B:2d}, L={L:6d}: SelectOnly {m_ref_sel['mean_us']:.2f}->{m_o2_sel['mean_us']:.2f} us ({m_ref_sel['mean_us']/m_o2_sel['mean_us']:.2f}x) | Full(+up_expand) {m_ref_full['mean_us']:.2f}->{m_o2_full['mean_us']:.2f} us ({m_ref_full['mean_us']/m_o2_full['mean_us']:.2f}x) | overlap={min(overlaps):.4f}, score_exact={score_exact}/{B} | [Proto expand: {m_exp_ref['mean_us']:.2f} vs {m_exp_proto['mean_us']:.2f} us]")

    # 4. Opt-3 & Opt-4 L24/28/32/36 Group
    print("\n=== 4. [Production] Opt-3 & Opt-4 L24/28/32/36 Group (fill+remap+4xSlot vs Fused) ===")
    res["production_paths"]["opt3_opt4_l24_group"] = {}
    for B in (8, 16, 32):
        logits = torch.randn((B, 16384), dtype=torch.bfloat16, device="cuda")
        end_arr = torch.full((B,), 16380, dtype=torch.int32, device="cuda")
        si = torch.arange(2048, dtype=torch.int32, device="cuda").unsqueeze(0).expand(B, 2048).contiguous() * 3
        row_ks = torch.zeros(B, dtype=torch.int32, device="cuda")
        col_s = torch.empty((B, 512), dtype=torch.int32, device="cuda")
        ref_l = torch.empty((B, 512), dtype=torch.int32, device="cuda")
        t2r = torch.arange(B, dtype=torch.int32, device="cuda")
        bt = torch.randint(0, 10000, (B, 1024), dtype=torch.int32, device="cuda")
        valid = torch.ones(B, dtype=torch.bool, device="cuda")
        os_ = torch.empty((B, 512), dtype=torch.int32, device="cuda")
        ol_ = torch.empty((B,), dtype=torch.int32, device="cuda")

        def run_ref():
            ref_l.fill_(-1)
            sparse_topk_remap(logits, si, end_arr, row_ks, 8, 512, ref_l, col_indices=col_s)
            for _ in range(4):
                compute_global_topk_indices_and_lens(ref_l, t2r, bt, 128, valid)

        def run_opt3():
            deep_select_topk(logits, 512, end=end_arr, output_idx=col_s)
            coopt.fused_remap_and_kv_slots_cuda(col_s, si, row_ks, None, 16384, 8, 512, os_, ol_, t2r, bt, 128, valid.view(torch.uint8), False)

        def run_opt4():
            deep_select_topk(logits, 512, end=end_arr, output_idx=col_s)
            coopt.fused_remap_and_kv_slots_cuda(col_s, si, row_ks, None, 16384, 8, 512, os_, ol_, t2r, bt, 128, valid.view(torch.uint8), True)

        m_ref = bench_graph_us_multi(run_ref, trials=args.trials)
        m_o3 = bench_graph_us_multi(run_opt3, trials=args.trials)
        m_o4 = bench_graph_us_multi(run_opt4, trials=args.trials)
        res["production_paths"]["opt3_opt4_l24_group"][f"B{B}"] = {
            "ref_group": m_ref,
            "opt3_group": m_o3,
            "opt4_group": m_o4,
            "speedup_opt3": round(m_ref["mean_us"] / m_o3["mean_us"], 2),
            "speedup_opt4": round(m_ref["mean_us"] / m_o4["mean_us"], 2),
        }
        print(f"  B={B:2d}: Ref={m_ref['mean_us']:.2f} us | Opt-3={m_o3['mean_us']:.2f} us ({m_ref['mean_us']/m_o3['mean_us']:.2f}x) | Opt-4={m_o4['mean_us']:.2f} us ({m_ref['mean_us']/m_o4['mean_us']:.2f}x)")

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        print(f"\nSaved micro-benchmark results to {args.out}")


if __name__ == "__main__":
    main()
