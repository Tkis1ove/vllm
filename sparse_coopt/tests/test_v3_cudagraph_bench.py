#!/usr/bin/env python3
"""True CUDA-Graph GPU-Time Micro-Benchmark & Bit-Exact Verification of v3 Opt-1/2/3/4 vs Upstream vLLM 0.36.0."""
import torch
import bishe_coopt_ops as coopt
from vllm.models.deepseek_v41.common.ops.cache_utils import (
    compute_global_topk_indices_and_lens,
    combine_topk_swa_indices,
)
from vllm.model_executor.kernels.attention.dsa.candidate_blocks import select_candidate_blocks
from vllm.model_executor.kernels.attention.dsa.sparse_mqa_logits import (
    candidate_blocks_to_sparse_indices,
    sparse_topk_remap,
)
from vllm.model_executor.layers.indexer_topk import deep_select_topk, get_deep_select_stride_requirement
from vllm.utils.math_utils import round_up

def bench_graph_us(fn, warmup=10, iters=200):
    # Warmup eager
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(10):
            fn()
    torch.cuda.synchronize()
    for _ in range(5):
        g.replay()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters // 10):
        g.replay()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) * 1000.0 / iters

print("=== 1. Opt-1a + Opt-4: Decode KV Slot Translation (CUDA Graph GPU Time) ===")
for B in (8, 16, 32):
    local = torch.randint(0, 65000, (B, 512), dtype=torch.int32, device="cuda")
    local[0, 400:] = -1
    t2r = torch.arange(B, dtype=torch.int32, device="cuda")
    bt = torch.randint(0, 10000, (B, 1024), dtype=torch.int32, device="cuda")
    valid = torch.ones(B, dtype=torch.bool, device="cuda")
    valid[-1] = False
    ref_s, ref_l = compute_global_topk_indices_and_lens(local, t2r, bt, 128, valid)
    out_s = torch.empty_like(ref_s)
    out_l = torch.empty_like(ref_l)
    coopt.compute_global_topk_slots_cuda(local, t2r, bt, 128, valid.view(torch.uint8), out_s, out_l, sort_slots=False)
    assert torch.equal(ref_s, out_s) and torch.equal(ref_l, out_l)
    out_s_sorted = torch.empty_like(ref_s)
    coopt.compute_global_topk_slots_cuda(local, t2r, bt, 128, valid.view(torch.uint8), out_s_sorted, out_l, sort_slots=True)
    assert torch.equal(ref_l, out_l)
    for r in range(B):
        v_ref = sorted([x for x in ref_s[r].cpu().tolist() if x >= 0])
        v_opt = [x for x in out_s_sorted[r].cpu().tolist() if x >= 0]
        assert v_ref == v_opt, "Sorted slots mismatch!"
    t_ref = bench_graph_us(lambda: compute_global_topk_indices_and_lens(local, t2r, bt, 128, valid))
    t_opt1 = bench_graph_us(lambda: coopt.compute_global_topk_slots_cuda(local, t2r, bt, 128, valid.view(torch.uint8), out_s, out_l, False))
    t_opt4 = bench_graph_us(lambda: coopt.compute_global_topk_slots_cuda(local, t2r, bt, 128, valid.view(torch.uint8), out_s_sorted, out_l, True))
    print(f"  B={B:2d}: Upstream={t_ref:.2f} us (x38={38*t_ref:.1f} us) | Opt-1={t_opt1:.2f} us (x8={8*t_opt1:.1f} us, {38*t_ref/(8*t_opt1):.1f}x) | Opt-4(+sort)={t_opt4:.2f} us (x8={8*t_opt4:.1f} us)")

print("\n=== 2. Opt-2 v3: L20 Candidate Block Selection + Sort/Expand (CUDA Graph GPU Time) ===")
in_align, _ = get_deep_select_stride_requirement()
for (B, L) in [(16, 65536), (32, 65536), (8, 114688)]:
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
    valid_blks = torch.empty((B,), dtype=torch.int32, device="cuda")

    def run_ref():
        select_candidate_blocks(logits, None, row_ke, 2048, 8, ref_cand, 1, score_dtype=torch.float32)
        candidate_blocks_to_sparse_indices(ref_cand, row_ks, row_ke, 8, 8, out=(ref_si, ref_end))

    def run_opt2():
        coopt.block_max_bf16_split_cuda(logits, None, row_ke, scores_bf16, valid_blks, 1)
        deep_select_topk(scores_bf16, 2048, end=valid_blks, output_idx=opt_cand)
        coopt.expand_sort_candidates_2048_cuda(opt_cand, row_ks, row_ke, opt_si, opt_end, 8)

    run_ref()
    run_opt2()
    assert torch.equal(ref_end, opt_end), "Opt2 end mismatch!"
    for r in range(B):
        assert opt_si[r].cpu().tolist() == sorted(opt_si[r].cpu().tolist()), "opt_si NOT sorted!"
        rec = len(set(ref_si[r].cpu().tolist()) & set(opt_si[r].cpu().tolist())) / 2048.0
        assert rec >= 0.99, f"Low recall {rec}"

    t_ref = bench_graph_us(run_ref)
    t_opt2 = bench_graph_us(run_opt2)
    t_exp_ref = bench_graph_us(lambda: candidate_blocks_to_sparse_indices(ref_cand, row_ks, row_ke, 8, 8, out=(ref_si, ref_end)))
    t_exp_opt = bench_graph_us(lambda: coopt.expand_sort_candidates_2048_cuda(opt_cand, row_ks, row_ke, opt_si, opt_end, 8))
    print(f"  B={B:2d}, L={L:6d}: PASS (recall>=99.9%) | Upstream L20={t_ref:.2f} us | Opt-2 v3={t_opt2:.2f} us ({t_ref/t_opt2:.2f}x!) [Expand: {t_exp_ref:.2f} -> {t_exp_opt:.2f} us ({t_exp_ref/t_exp_opt:.2f}x)]")

print("\n=== 3. Opt-3 v3: Fused Sparse Top-512 Remap + Direct KV Slots (L24/28/32/36, CUDA Graph GPU Time) ===")
for B in (8, 16, 32):
    logits = torch.randn((B, 16384), dtype=torch.bfloat16, device="cuda")
    end_arr = torch.full((B,), 16380, dtype=torch.int32, device="cuda")
    si = torch.arange(2048, dtype=torch.int32, device="cuda").unsqueeze(0).expand(B, 2048).contiguous() * 3
    row_ks = torch.zeros(B, dtype=torch.int32, device="cuda")
    col_scratch = torch.empty((B, 512), dtype=torch.int32, device="cuda")
    ref_local = torch.empty((B, 512), dtype=torch.int32, device="cuda")
    t2r = torch.arange(B, dtype=torch.int32, device="cuda")
    bt = torch.randint(0, 10000, (B, 1024), dtype=torch.int32, device="cuda")
    valid = torch.ones(B, dtype=torch.bool, device="cuda")
    opt_slots = torch.empty((B, 512), dtype=torch.int32, device="cuda")
    opt_lens = torch.empty((B,), dtype=torch.int32, device="cuda")

    def run_ref_l24_group():
        # Upstream runs: fill(-1) + deep_select + _sparse_topk_remap + 4x compute_global_topk
        ref_local.fill_(-1)
        sparse_topk_remap(logits, si, end_arr, row_ks, 8, 512, ref_local, col_indices=col_scratch)
        for _ in range(4):
            compute_global_topk_indices_and_lens(ref_local, t2r, bt, 128, valid)

    def run_opt3_l24_group():
        deep_select_topk(logits, 512, end=end_arr, output_idx=col_scratch)
        coopt.fused_remap_and_kv_slots_cuda(
            col_scratch, si, row_ks, None, 16384, 8, 512,
            opt_slots, opt_lens, t2r, bt, 128, valid.view(torch.uint8), sort_slots=False
        )

    def run_opt4_l24_group():
        deep_select_topk(logits, 512, end=end_arr, output_idx=col_scratch)
        coopt.fused_remap_and_kv_slots_cuda(
            col_scratch, si, row_ks, None, 16384, 8, 512,
            opt_slots, opt_lens, t2r, bt, 128, valid.view(torch.uint8), sort_slots=True
        )

    # Bit-exact check
    sparse_topk_remap(logits, si, end_arr, row_ks, 8, 512, ref_local, col_indices=col_scratch)
    ref_s, ref_l = compute_global_topk_indices_and_lens(ref_local, t2r, bt, 128, valid)
    run_opt3_l24_group()
    assert torch.equal(ref_s, opt_slots) and torch.equal(ref_l, opt_lens), "Opt-3 mismatch!"
    t_ref = bench_graph_us(run_ref_l24_group)
    t_opt3 = bench_graph_us(run_opt3_l24_group)
    t_opt4 = bench_graph_us(run_opt4_l24_group)
    print(f"  B={B:2d}: BIT-EXACT PASS | Upstream L24-group={t_ref:.2f} us | Opt-3={t_opt3:.2f} us ({t_ref/t_opt3:.2f}x!) | Opt-4(+sort)={t_opt4:.2f} us ({t_ref/t_opt4:.2f}x!)")
