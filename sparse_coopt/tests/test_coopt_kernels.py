#!/usr/bin/env python3
"""Comprehensive correctness, edge-case, CUDA Graph replay, and mixed-step safety test suite
for sparse_coopt production kernels (Opt-1a, Opt-1b, Opt-2, Opt-3, Opt-4).
Zero hardcoded paths; outputs machine-readable JSON summary.
"""
import argparse
import json
import os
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


def test_opt1a_and_edge_cases():
    torch.manual_seed(101)
    cases = [
        ("full_B16_K512", 16, 512, 128, False, False),
        ("sparse_holes_and_padding_B16", 16, 512, 128, True, True),
        ("non_512_topk_K256", 8, 256, 128, True, True),
        ("non_aligned_K510", 8, 510, 128, True, False),
    ]
    out = {}
    for name, B, K, bs, add_holes, add_padding in cases:
        topk = torch.randint(0, 65536, (B, K), dtype=torch.int32, device="cuda")
        if add_holes:
            mask = torch.rand((B, K), device="cuda") < 0.25
            topk[mask] = -1
        t2r = torch.arange(B, dtype=torch.int32, device="cuda")
        bt = torch.randint(0, 10000, (B, 1024), dtype=torch.int32, device="cuda")
        valid = torch.ones(B, dtype=torch.bool, device="cuda")
        if add_padding:
            valid[-3:] = False
            # Set upstream-compatible -1 on invalid tokens when comparing slots,
            # AND test garbage local_topk on padding tokens for lens==0 safety
            topk[-3:] = -1

        ref_s, ref_l = compute_global_topk_indices_and_lens(topk, t2r, bt, bs, valid)
        opt_s = torch.empty_like(ref_s)
        opt_l = torch.empty_like(ref_l)
        coopt.compute_global_topk_slots_cuda(
            topk, t2r, bt, bs, valid.view(torch.uint8), opt_s, opt_l, sort_slots=False
        )
        ok_nosort = bool(torch.equal(ref_s, opt_s) and torch.equal(ref_l, opt_l))
        assert ok_nosort, f"Opt-1a mismatch in {name}"

        ok_sort = None
        if K == 512:
            opt_s4 = torch.empty_like(ref_s)
            opt_l4 = torch.empty_like(ref_l)
            coopt.compute_global_topk_slots_cuda(
                topk, t2r, bt, bs, valid.view(torch.uint8), opt_s4, opt_l4, sort_slots=True
            )
            assert torch.equal(ref_l, opt_l4), f"Opt-4 lens mismatch in {name}"
            for r in range(B):
                if not valid[r]:
                    continue
                cnt = int(opt_l4[r].item())
                got = opt_s4[r].cpu().tolist()
                exp = sorted(x for x in ref_s[r].cpu().tolist() if x >= 0)
                assert got[:cnt] == exp, f"Opt-4 sorted valid slots mismatch row {r}"
                assert all(x == -1 for x in got[cnt:]), f"Opt-4 tail -1 mismatch row {r}"
            ok_sort = True

        # Padding safety with garbage topk on invalid rows (must not crash & must yield len==0, slots==-1)
        if add_padding:
            topk_dirty = topk.clone()
            topk_dirty[-1] = 99999999  # would OOB block_table if valid_tok guard failed!
            coopt.compute_global_topk_slots_cuda(
                topk_dirty, t2r, bt, bs, valid.view(torch.uint8), opt_s, opt_l, sort_slots=False
            )
            torch.cuda.synchronize()
            assert int(opt_l[-1].item()) == 0 and bool((opt_s[-1] == -1).all()), "Padding guard failed!"

        out[name] = {"bit_exact_nosort": ok_nosort, "multiset_sorted_ok": ok_sort}
    return out


def test_opt1b_prefill_combine():
    torch.manual_seed(202)
    results = {}
    for mode, compress_ratio in [("sparse_compress1", 1), ("swa_only_compress0", 0)]:
        num_reqs = 4
        q_lens = [1024, 512, 1536, 1024]
        num_tokens = sum(q_lens)
        qsl = torch.tensor([0, 1024, 1536, 3072, 4096], dtype=torch.int32, device="cuda")
        seq_lens = torch.tensor([8192, 4096, 16384, 65536], dtype=torch.int32, device="cuda")
        gather_lens = torch.tensor([1152, 640, 1664, 1152], dtype=torch.int32, device="cuda")
        window_size, topk = 128, 512
        N = 65536
        M = N + 2048
        topk_idx = torch.randint(0, N, (num_tokens, topk), dtype=torch.int32, device="cuda")
        topk_idx[torch.rand((num_tokens, topk), device="cuda") < 0.1] = -1

        ref_idx, ref_len = combine_topk_swa_indices(
            topk_idx, qsl, seq_lens, gather_lens, window_size, compress_ratio, topk, M, N
        )
        # Pre-fill output with garbage (777) to prove zero-fill kernel overwrites tail with -1!
        opt_idx = torch.full_like(ref_idx, 777)
        opt_len = torch.full_like(ref_len, -99)
        coopt.combine_topk_swa_zero_fill_cuda(
            topk_idx, qsl, seq_lens, gather_lens, window_size, compress_ratio, topk, M, N,
            opt_idx, opt_len
        )
        ok = bool(torch.equal(ref_idx, opt_idx) and torch.equal(ref_len, opt_len))
        assert ok, f"Opt-1b mismatch in {mode}"
        results[mode] = {"bit_exact": ok, "num_tokens": num_tokens, "combined_width": int(ref_idx.shape[1])}
    return results


def test_opt2_production_path():
    torch.manual_seed(303)
    in_align, _ = get_deep_select_stride_requirement()
    results = {}
    for B, L in [(16, 65536), (8, 114688)]:
        logits = torch.randn((B, L), dtype=torch.bfloat16, device="cuda")
        row_ks = torch.zeros(B, dtype=torch.int32, device="cuda")
        row_ke = torch.full((B,), L - 13, dtype=torch.int32, device="cuda")

        ref_cand = torch.empty((B, 2048), dtype=torch.int32, device="cuda")
        opt_cand = torch.empty((B, 2048), dtype=torch.int32, device="cuda")
        ref_si = torch.empty((B, 2048), dtype=torch.int32, device="cuda")
        ref_end = torch.empty((B,), dtype=torch.int32, device="cuda")
        opt_si = torch.empty((B, 2048), dtype=torch.int32, device="cuda")
        opt_end = torch.empty((B,), dtype=torch.int32, device="cuda")

        # Upstream FP32 reference + upstream expand
        select_candidate_blocks(logits, None, row_ke, 2048, 8, ref_cand, 1, score_dtype=torch.float32)
        candidate_blocks_to_sparse_indices(ref_cand, row_ks, row_ke, 8, 8, out=(ref_si, ref_end))

        # Production Opt-2 path: multi-CTA BF16 block-max + upstream BF16 DeepSelect + upstream expand
        nblocks = (L + 7) // 8
        padded = round_up(nblocks, in_align // 2)
        scores_bf16 = torch.empty((B, padded), dtype=torch.bfloat16, device="cuda")[:, :nblocks]
        vblks = torch.empty((B,), dtype=torch.int32, device="cuda")
        coopt.block_max_bf16_split_cuda(logits, None, row_ke, scores_bf16, vblks, 1)
        deep_select_topk(scores_bf16, 2048, end=vblks, output_idx=opt_cand)
        candidate_blocks_to_sparse_indices(opt_cand, row_ks, row_ke, 8, 8, out=(opt_si, opt_end))

        assert torch.equal(ref_end, opt_end), "Opt-2 end mismatch!"

        # Compute BOTH raw index set overlap AND exact score-multiset equivalence (tie-aware!)
        overlaps = []
        score_exact_rows = 0
        for r in range(B):
            rs = set(ref_si[r].cpu().tolist())
            os_ = set(opt_si[r].cpu().tolist())
            overlaps.append(len(rs & os_) / 2048.0)
            # Check sorted BF16 block-max score multisets of ref_cand vs opt_cand
            ref_vals = torch.sort(scores_bf16[r, ref_cand[r].long()])[0]
            opt_vals = torch.sort(scores_bf16[r, opt_cand[r].long()])[0]
            if torch.equal(ref_vals, opt_vals):
                score_exact_rows += 1

        results[f"B{B}_L{L}"] = {
            "end_bit_exact": True,
            "raw_index_overlap_mean": round(sum(overlaps) / len(overlaps), 6),
            "raw_index_overlap_min": round(min(overlaps), 6),
            "bf16_score_multiset_exact_rows": f"{score_exact_rows}/{B}",
        }
        assert score_exact_rows == B, f"Opt-2 score multiset not exact ({score_exact_rows}/{B})!"
    return results


def test_opt3_and_opt4_fused_remap():
    torch.manual_seed(404)
    results = {}
    for B, K, has_holes in [(16, 512, False), (16, 512, True), (8, 256, True)]:
        logits = torch.randn((B, 16384), dtype=torch.bfloat16, device="cuda")
        end_arr = torch.full((B,), 16380, dtype=torch.int32, device="cuda")
        si = torch.arange(2048, dtype=torch.int32, device="cuda").unsqueeze(0).expand(B, 2048).contiguous() * 3
        row_ks = torch.zeros(B, dtype=torch.int32, device="cuda")
        col_s = torch.empty((B, K), dtype=torch.int32, device="cuda")
        ref_local = torch.full((B, K), -1, dtype=torch.int32, device="cuda")
        t2r = torch.arange(B, dtype=torch.int32, device="cuda")
        bt = torch.randint(0, 10000, (B, 1024), dtype=torch.int32, device="cuda")
        valid = torch.ones(B, dtype=torch.bool, device="cuda")
        if has_holes:
            valid[-2:] = False

        # Upstream reference (force VLLM_BISHE_COOPT=0 temporarily)
        old_env = os.environ.get("VLLM_BISHE_COOPT")
        os.environ["VLLM_BISHE_COOPT"] = "0"
        sparse_topk_remap(logits, si, end_arr, row_ks, 8, K, ref_local, col_indices=col_s)
        if has_holes:
            col_s[-2:] = -1
            ref_local[-2:] = -1
        ref_slots, ref_lens = compute_global_topk_indices_and_lens(ref_local, t2r, bt, 128, valid)
        if old_env is not None:
            os.environ["VLLM_BISHE_COOPT"] = old_env
        else:
            os.environ.pop("VLLM_BISHE_COOPT", None)

        opt_slots = torch.empty_like(ref_slots)
        opt_lens = torch.empty_like(ref_lens)
        coopt.fused_remap_and_kv_slots_cuda(
            col_s, si, row_ks, None, 16384, 8, K,
            opt_slots, opt_lens, t2r, bt, 128, valid.view(torch.uint8), sort_slots=False
        )
        ok_o3 = bool(torch.equal(ref_slots, opt_slots) and torch.equal(ref_lens, opt_lens))
        assert ok_o3, f"Opt-3 mismatch B={B}, K={K}"

        ok_o4 = None
        if K == 512:
            opt_s4 = torch.empty_like(ref_slots)
            opt_l4 = torch.empty_like(ref_lens)
            coopt.fused_remap_and_kv_slots_cuda(
                col_s, si, row_ks, None, 16384, 8, K,
                opt_s4, opt_l4, t2r, bt, 128, valid.view(torch.uint8), sort_slots=True
            )
            assert torch.equal(ref_lens, opt_l4)
            for r in range(B):
                if not valid[r]:
                    continue
                cnt = int(opt_l4[r].item())
                got = opt_s4[r].cpu().tolist()
                exp = sorted(x for x in ref_slots[r].cpu().tolist() if x >= 0)
                assert got[:cnt] == exp and all(x == -1 for x in got[cnt:])
            ok_o4 = True
        results[f"B{B}_K{K}_holes{int(has_holes)}"] = {"opt3_bit_exact": ok_o3, "opt4_sorted_multiset_ok": ok_o4}

    # Explicit non-16B-aligned K=510 scalar fallback test directly on fused_remap_and_kv_slots_cuda
    B, K = 8, 510
    si = torch.arange(2048, dtype=torch.int32, device="cuda").unsqueeze(0).expand(B, 2048).contiguous() * 3
    row_ks = torch.zeros(B, dtype=torch.int32, device="cuda")
    col_510 = torch.randint(0, 16380, (B, K), dtype=torch.int32, device="cuda")
    col_510[torch.rand((B, K), device="cuda") < 0.15] = -1
    t2r = torch.arange(B, dtype=torch.int32, device="cuda")
    bt = torch.randint(0, 10000, (B, 1024), dtype=torch.int32, device="cuda")
    valid = torch.ones(B, dtype=torch.bool, device="cuda")
    opt_loc = torch.empty((B, K), dtype=torch.int32, device="cuda")
    opt_s = torch.empty((B, K), dtype=torch.int32, device="cuda")
    opt_l = torch.empty((B,), dtype=torch.int32, device="cuda")
    coopt.fused_remap_and_kv_slots_cuda(
        col_510, si, row_ks, opt_loc, 16384, 8, K,
        opt_s, opt_l, t2r, bt, 128, valid.view(torch.uint8), sort_slots=False
    )
    ref_s, ref_l = compute_global_topk_indices_and_lens(opt_loc, t2r, bt, 128, valid)
    assert torch.equal(ref_s, opt_s) and torch.equal(ref_l, opt_l), "Opt-3 K=510 scalar fallback mismatch!"
    results["B8_K510_non_aligned_scalar_fallback"] = {"opt3_bit_exact": True}
    return results


def test_cudagraph_replay_mutation_and_mixed_step_safety():
    """Verify static-address CUDA Graph replay NEVER returns stale cached slots when
    topk_indices or block_table contents mutate between steps, and verify ACTIVE_DECODE_SLOT_CTX
    is safely isolated across Prefill -> Decode -> Mixed -> Reset transitions."""
    coopt.reset_coopt_caches()
    B, K, bs = 16, 512, 128
    # Static pre-allocated buffers (same addresses across all graph replays)
    topk_buf = torch.randint(0, 32768, (B, K), dtype=torch.int32, device="cuda")
    t2r = torch.arange(B, dtype=torch.int32, device="cuda")
    bt = torch.randint(0, 8000, (B, 1024), dtype=torch.int32, device="cuda")
    valid = torch.ones(B, dtype=torch.bool, device="cuda")
    out_idx, out_lens = coopt.get_decode_slot_buffers(topk_buf)

    # Warmup + capture
    coopt.compute_global_topk_slots_cuda(topk_buf, t2r, bt, bs, valid.view(torch.uint8), out_idx, out_lens, False)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        coopt.compute_global_topk_slots_cuda(topk_buf, t2r, bt, bs, valid.view(torch.uint8), out_idx, out_lens, False)
    torch.cuda.synchronize()

    # Replay across 5 mutated steps (both topk_buf AND block_table mutated in-place!)
    for step in range(5):
        topk_buf.copy_(torch.randint(0, 32768, (B, K), dtype=torch.int32, device="cuda"))
        bt.copy_(torch.randint(0, 8000, (B, 1024), dtype=torch.int32, device="cuda"))
        g.replay()
        torch.cuda.synchronize()
        ref_s, ref_l = compute_global_topk_indices_and_lens(topk_buf, t2r, bt, bs, valid)
        assert torch.equal(ref_s, out_idx) and torch.equal(ref_l, out_lens), f"Stale CUDA Graph replay at step {step}!"

    # Mixed-step / Prefill safety check: ensure is_decode=False NEVER writes to ACTIVE_DECODE_SLOT_CTX
    dev = topk_buf.device
    sentinel_slots = torch.full((B, K), -777, dtype=torch.int32, device="cuda")
    sentinel_lens = torch.full((B,), -777, dtype=torch.int32, device="cuda")
    coopt.ACTIVE_DECODE_SLOT_CTX[dev] = (sentinel_slots, sentinel_lens, t2r, bt, bs, valid.view(torch.uint8), B, id(topk_buf))

    old_env = os.environ.get("VLLM_BISHE_COOPT")
    os.environ["VLLM_BISHE_COOPT"] = "3"
    logits_p = torch.randn((B, 16384), dtype=torch.bfloat16, device="cuda")
    end_p = torch.full((B,), 16380, dtype=torch.int32, device="cuda")
    si_p = torch.arange(2048, dtype=torch.int32, device="cuda").unsqueeze(0).expand(B, 2048).contiguous()
    ks_p = torch.zeros(B, dtype=torch.int32, device="cuda")
    col_p = torch.empty((B, K), dtype=torch.int32, device="cuda")
    prefill_out = torch.full((B, K), -1, dtype=torch.int32, device="cuda")
    # Call with is_decode=False (Prefill path): MUST write prefill_out and NOT touch sentinel_slots!
    sparse_topk_remap(logits_p, si_p, end_p, ks_p, 8, K, prefill_out, col_indices=col_p, is_decode=False)
    torch.cuda.synchronize()
    assert bool((sentinel_slots == -777).all()), "Prefill path corrupted ACTIVE_DECODE_SLOT_CTX!"
    assert bool((prefill_out >= 0).any()), "Prefill path failed to write local indices!"

    # Clean reset
    coopt.reset_coopt_caches()
    assert len(coopt.ACTIVE_DECODE_SLOT_CTX) == 0 and len(coopt.DECODE_SLOT_CACHE) == 0
    if old_env is not None:
        os.environ["VLLM_BISHE_COOPT"] = old_env
    else:
        os.environ.pop("VLLM_BISHE_COOPT", None)

    return {"cudagraph_5step_mutation_bit_exact": True, "mixed_step_isolation_ok": True, "cache_reset_ok": True}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="", help="Optional JSON output path")
    args = ap.parse_args()

    summary = {
        "opt1a_and_opt4": test_opt1a_and_edge_cases(),
        "opt1b_prefill_combine": test_opt1b_prefill_combine(),
        "opt2_production_path": test_opt2_production_path(),
        "opt3_and_opt4_fused_remap": test_opt3_and_opt4_fused_remap(),
        "cudagraph_and_mixed_step_safety": test_cudagraph_replay_mutation_and_mixed_step_safety(),
        "all_passed": True,
    }
    print(json.dumps(summary, indent=2))
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(f"Saved unit test summary to {args.out}")


if __name__ == "__main__":
    main()
