#!/usr/bin/env python3
"""Minimal single-iteration target script for NVIDIA Nsight Compute (ncu) profiling on B300 (sm_103a).
Profiles exact Upstream vs Co-Opt (Opt-1a, Opt-1b, Opt-2, Opt-3, Opt-4) CUDA kernels at representative
DeepSeek-V4.1-Flash shapes (B=16, L=65536 and B=8, L=114688, Prefill Q=4096).
"""
import argparse
import sys
import torch

sys.path.insert(0, "/data/zzy/bishe/vllm_coopt")
import coopt_ops as coopt

from vllm.model_executor.kernels.attention.dsa.candidate_blocks import (
    select_candidate_blocks,
)
from vllm.model_executor.layers.indexer_topk import (
    deep_select_topk,
    get_deep_select_stride_requirement,
)
from vllm.model_executor.kernels.attention.dsa.sparse_mqa_logits import (
    sparse_topk_remap,
)
from vllm.models.deepseek_v41.common.ops.cache_utils import (
    compute_global_topk_indices_and_lens,
)
from vllm.utils.math_utils import round_up


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", required=True, choices=[
        "opt1a_ref", "opt1a_coopt", "opt1a_coopt_sort",
        "opt1b_coopt",
        "opt2_ref_64k", "opt2_coopt_64k", "opt2_ref_112k", "opt2_coopt_112k",
        "opt3_ref", "opt3_coopt", "opt4_coopt_sort",
    ])
    args = parser.parse_args()
    torch.manual_seed(42)

    if args.case.startswith("opt1a"):
        B, K = 16, 512
        topk = torch.randint(0, 65536, (B, K), dtype=torch.int32, device="cuda")
        t2r = torch.arange(B, dtype=torch.int32, device="cuda")
        bt = torch.randint(0, 10000, (B, 1024), dtype=torch.int32, device="cuda")
        valid = torch.ones(B, dtype=torch.bool, device="cuda")
        out_s = torch.empty((B, K), dtype=torch.int32, device="cuda")
        out_l = torch.empty((B,), dtype=torch.int32, device="cuda")
        if args.case == "opt1a_ref":
            compute_global_topk_indices_and_lens(topk, t2r, bt, 128, valid)
        elif args.case == "opt1a_coopt":
            coopt.compute_global_topk_slots_cuda(topk, t2r, bt, 128, valid.view(torch.uint8), out_s, out_l, False)
        else:
            coopt.compute_global_topk_slots_cuda(topk, t2r, bt, 128, valid.view(torch.uint8), out_s, out_l, True)

    elif args.case == "opt1b_coopt":
        Q, K, W = 4096, 512, 128
        topk = torch.randint(0, 65536, (Q, K), dtype=torch.int32, device="cuda")
        q_pos = torch.arange(61440, 61440 + Q, dtype=torch.int32, device="cuda")
        out_idx = torch.empty((Q, K + W), dtype=torch.int32, device="cuda")
        out_len = torch.empty((Q,), dtype=torch.int32, device="cuda")
        coopt.combine_topk_swa_zero_fill_cuda(topk, q_pos, W, 1, out_idx, out_len)

    elif args.case.startswith("opt2"):
        if args.case.endswith("64k"):
            B, L = 16, 65536
        else:
            B, L = 8, 114688
        logits = torch.randn((B, L), dtype=torch.bfloat16, device="cuda")
        row_ke = torch.full((B,), L - 13, dtype=torch.int32, device="cuda")
        out_cand = torch.empty((B, 2048), dtype=torch.int32, device="cuda")
        in_align, _ = get_deep_select_stride_requirement()
        nblocks = (L + 7) // 8
        padded = round_up(nblocks, in_align // 2)
        scores_bf16 = torch.empty((B, padded), dtype=torch.bfloat16, device="cuda")[:, :nblocks]
        valid_blks = torch.empty((B,), dtype=torch.int32, device="cuda")
        if "ref" in args.case:
            select_candidate_blocks(logits, None, row_ke, 2048, 8, out_cand, 1, score_dtype=torch.float32)
        else:
            coopt.block_max_bf16_split_cuda(logits, None, row_ke, scores_bf16, valid_blks, 1)
            deep_select_topk(scores_bf16, 2048, end=valid_blks, output_idx=out_cand)

    elif args.case in ("opt3_ref", "opt3_coopt", "opt4_coopt_sort"):
        B = 16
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
        if args.case == "opt3_ref":
            ref_local.fill_(-1)
            sparse_topk_remap(logits, si, end_arr, row_ks, 8, 512, ref_local, col_indices=col_scratch)
            compute_global_topk_indices_and_lens(ref_local, t2r, bt, 128, valid)
        else:
            deep_select_topk(logits, 512, end=end_arr, output_idx=col_scratch)
            coopt.fused_remap_and_kv_slots_cuda(
                col_scratch, si, row_ks, None, 16384, 8, 512,
                opt_slots, opt_lens, t2r, bt, 128, valid.view(torch.uint8),
                sort_slots=(args.case == "opt4_coopt_sort")
            )

    torch.cuda.synchronize()


if __name__ == "__main__":
    main()
