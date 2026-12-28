#!/usr/bin/env python3
"""Apply clean, git-tracked, env-toggleable (VLLM_BISHE_COOPT=0|1|2|3|4)
v3 zero-SMEM-carving CUDA co-optimization hooks into official upstream PyPI vllm==0.36.0."""
import os
import subprocess

VLLM = "/data/zzy/bishe/.venv-vllm/lib64/python3.12/site-packages/vllm"

def reset_clean():
    subprocess.check_call(["git", "-C", VLLM, "checkout", "--", "."])
    print("Reset vllm==0.36.0 to clean upstream commit.")

def patch_file(rel_path: str, old: str, new: str):
    full = os.path.join(VLLM, rel_path)
    txt = open(full, "r", encoding="utf-8").read()
    assert old in txt, f"Target snippet not found in {rel_path}!"
    assert txt.count(old) == 1, f"Target snippet matched multiple times in {rel_path}!"
    txt = txt.replace(old, new, 1)
    open(full, "w", encoding="utf-8").write(txt)
    print(f"Patched {rel_path}")

def main():
    reset_clean()

    # =========================================================================
    # 1. flash_mla_mega_attn.py:
    #    - Opt-1a: Cross-layer shared Decode KV-slot cache (38 -> 8 launches/step)
    #    - Opt-1b: Zero-fill Prefill combine + FIXED cross-layer cache key (76 -> 8 launches/chunk)
    #    - Opt-3: Publish L20 decode slot context for L24/28/32/36 fused remap+slots (38 -> 4!)
    #    - Opt-4: Ascending 512-slot Bitonic Sort inside slot kernel for SwapAB L2 locality
    # =========================================================================
    patch_file(
        "models/deepseek_v41/nvidia/flash_mla_mega_attn.py",
        "from vllm.v1.worker.workspace import current_workspace_manager",
        "from vllm.v1.worker.workspace import current_workspace_manager\n"
        "import bishe_coopt_ops as _bishe_coopt",
    )

    patch_file(
        "models/deepseek_v41/nvidia/flash_mla_mega_attn.py",
        "        if attn_metadata is None:\n"
        "            # Warmup dummy run: reserve the prefill workspace, produce zeros.\n"
        "            self._reserve_prefill_workspace(q)",
        "        if attn_metadata is None:\n"
        "            if _bishe_coopt.get_coopt_level() >= 1:\n"
        "                _bishe_coopt._get_lib()\n"
        "            # Warmup dummy run: reserve the prefill workspace, produce zeros.\n"
        "            self._reserve_prefill_workspace(q)",
    )

    patch_file(
        "models/deepseek_v41/nvidia/flash_mla_mega_attn.py",
        "        num_decode_tokens = swa_metadata.num_decode_tokens\n"
        "        indices, lens = compute_global_topk_indices_and_lens(\n"
        "            self.topk_indices_buffer[:num_decode_tokens],\n"
        "            swa_metadata.token_to_req_indices,\n"
        "            flashmla_metadata.block_table[: swa_metadata.num_decodes],\n"
        "            flashmla_metadata.block_size // self.compress_ratio,\n"
        "            swa_metadata.is_valid_token[:num_decode_tokens],\n"
        "        )\n"
        "        return self._compressed_kv_cache().unsqueeze(-2), indices, lens",
        "        num_decode_tokens = swa_metadata.num_decode_tokens\n"
        "        _lvl = _bishe_coopt.get_coopt_level()\n"
        "        if _lvl >= 1:\n"
        "            buf_idx, buf_lens = _bishe_coopt.get_decode_slot_buffers(self.topk_indices_buffer)\n"
        "            out_idx = buf_idx[:num_decode_tokens]\n"
        "            out_lens = buf_lens[:num_decode_tokens]\n"
        "            bt = flashmla_metadata.block_table[: swa_metadata.num_decodes]\n"
        "            bs = flashmla_metadata.block_size // self.compress_ratio\n"
        "            valid_u8 = swa_metadata.is_valid_token[:num_decode_tokens].view(torch.uint8)\n"
        "            dev = self.topk_indices_buffer.device\n"
        "            # Publish L20 decode slot context so L24/28/32/36 Opt-3 fused kernel writes slots directly!\n"
        "            if _lvl >= 3 and self.layer_id == self.candidate_source_layer:\n"
        "                _bishe_coopt.ACTIVE_DECODE_SLOT_CTX[dev] = (\n"
        "                    out_idx, out_lens, swa_metadata.token_to_req_indices, bt, bs, valid_u8, num_decode_tokens\n"
        "                )\n"
        "            # Check if Opt-3 already fused remap + KV-slot translation for this L24/28/32/36 layer!\n"
        "            _is_cand_consumer = (0 <= self.candidate_source_layer < self.layer_id and self.layer_id < 40)\n"
        "            _already_done_by_opt3 = (_lvl >= 3 and _is_cand_consumer and dev in _bishe_coopt.ACTIVE_DECODE_SLOT_CTX)\n"
        "            if (self.is_index_source or self.layer_id >= 40) and not _already_done_by_opt3:\n"
        "                _bishe_coopt.compute_global_topk_slots_cuda(\n"
        "                    self.topk_indices_buffer[:num_decode_tokens],\n"
        "                    swa_metadata.token_to_req_indices,\n"
        "                    bt,\n"
        "                    bs,\n"
        "                    valid_u8,\n"
        "                    out_idx,\n"
        "                    out_lens,\n"
        "                    sort_slots=(_lvl >= 4),\n"
        "                )\n"
        "            return self._compressed_kv_cache().unsqueeze(-2), out_idx, out_lens\n"
        "        indices, lens = compute_global_topk_indices_and_lens(\n"
        "            self.topk_indices_buffer[:num_decode_tokens],\n"
        "            swa_metadata.token_to_req_indices,\n"
        "            flashmla_metadata.block_table[: swa_metadata.num_decodes],\n"
        "            flashmla_metadata.block_size // self.compress_ratio,\n"
        "            swa_metadata.is_valid_token[:num_decode_tokens],\n"
        "        )\n"
        "        return self._compressed_kv_cache().unsqueeze(-2), indices, lens",
    )

    patch_file(
        "models/deepseek_v41/nvidia/flash_mla_mega_attn.py",
        "            combined_indices, combined_lens = combine_topk_swa_indices(\n"
        "                topk_indices[qs:qe],\n"
        "                query_start_loc[first : last + 1],\n"
        "                seq_lens[chunk_start:chunk_end],\n"
        "                gather_lens[chunk_start:chunk_end],\n"
        "                self.window_size,\n"
        "                self.compress_ratio,\n"
        "                top_k,\n"
        "                chunk_m,\n"
        "                chunk_n,\n"
        "                out=(idx_ws[: qe - qs], lens_ws[: qe - qs]),\n"
        "            )",
        "            if _bishe_coopt.get_coopt_level() >= 1:\n"
        "                n_tok = qe - qs\n"
        "                if swa_only:\n"
        "                    combined_indices = idx_ws[:n_tok]\n"
        "                    combined_lens = lens_ws[:n_tok]\n"
        "                    _bishe_coopt.combine_topk_swa_zero_fill_cuda(\n"
        "                        topk_indices[qs:qe],\n"
        "                        query_start_loc[first : last + 1],\n"
        "                        seq_lens[chunk_start:chunk_end],\n"
        "                        gather_lens[chunk_start:chunk_end],\n"
        "                        self.window_size,\n"
        "                        self.compress_ratio,\n"
        "                        top_k,\n"
        "                        chunk_m,\n"
        "                        chunk_n,\n"
        "                        combined_indices,\n"
        "                        combined_lens,\n"
        "                    )\n"
        "                else:\n"
        "                    # Opt-1b: Zero-fill CUDA combine + cross-layer reuse keyed by shared step tensor ptrs!\n"
        "                    dev = topk_indices.device\n"
        "                    p_key = (id(self.topk_indices_buffer), dev)\n"
        "                    comb_w = idx_ws.shape[1]\n"
        "                    entry = _bishe_coopt.PREFILL_COMB_CACHE.get(p_key)\n"
        "                    if entry is None or entry[1].shape[0] < self.max_num_batched_tokens or entry[1].shape[1] != comb_w:\n"
        "                        entry = [\n"
        "                            None,\n"
        "                            torch.empty((self.max_num_batched_tokens, comb_w), dtype=torch.int32, device=dev),\n"
        "                            torch.empty((self.max_num_batched_tokens,), dtype=torch.int32, device=dev),\n"
        "                        ]\n"
        "                        _bishe_coopt.PREFILL_COMB_CACHE[p_key] = entry\n"
        "                    tag = (query_start_loc.data_ptr(), seq_lens.data_ptr(), self.index_source_layer_id, chunk, self.compress_ratio)\n"
        "                    combined_indices = entry[1][:n_tok]\n"
        "                    combined_lens = entry[2][:n_tok]\n"
        "                    if self.is_index_source or entry[0] != tag:\n"
        "                        _bishe_coopt.combine_topk_swa_zero_fill_cuda(\n"
        "                            topk_indices[qs:qe],\n"
        "                            query_start_loc[first : last + 1],\n"
        "                            seq_lens[chunk_start:chunk_end],\n"
        "                            gather_lens[chunk_start:chunk_end],\n"
        "                            self.window_size,\n"
        "                            self.compress_ratio,\n"
        "                            top_k,\n"
        "                            chunk_m,\n"
        "                            chunk_n,\n"
        "                            combined_indices,\n"
        "                            combined_lens,\n"
        "                        )\n"
        "                        entry[0] = tag\n"
        "            else:\n"
        "                combined_indices, combined_lens = combine_topk_swa_indices(\n"
        "                    topk_indices[qs:qe],\n"
        "                    query_start_loc[first : last + 1],\n"
        "                    seq_lens[chunk_start:chunk_end],\n"
        "                    gather_lens[chunk_start:chunk_end],\n"
        "                    self.window_size,\n"
        "                    self.compress_ratio,\n"
        "                    top_k,\n"
        "                    chunk_m,\n"
        "                    chunk_n,\n"
        "                    out=(idx_ws[: qe - qs], lens_ws[: qe - qs]),\n"
        "                )",
    )

    # =========================================================================
    # 2. candidate_blocks.py:
    #    - Opt-2a: Multi-CTA hardware __hmax2 BF16 block-max -> unlocks 4.5x faster
    #              DeepSelect BF16 kernel instead of upstream slow FP32 Top-2048!
    # =========================================================================
    patch_file(
        "model_executor/kernels/attention/dsa/candidate_blocks.py",
        "from vllm.utils.math_utils import round_up",
        "from vllm.utils.math_utils import round_up\nimport bishe_coopt_ops as _bishe_coopt",
    )
    patch_file(
        "model_executor/kernels/attention/dsa/candidate_blocks.py",
        "    if not width:\n"
        "        out.fill_(-1)\n"
        "        return\n"
        "    nblocks = triton.cdiv(width, block_size)",
        "    if not width:\n"
        "        out.fill_(-1)\n"
        "        return\n"
        "    nblocks = triton.cdiv(width, block_size)\n"
        "    if (\n"
        "        _bishe_coopt.get_coopt_level() >= 2\n"
        "        and logits.is_cuda\n"
        "        and logits.dtype == torch.bfloat16\n"
        "        and block_size == 8\n"
        "        and has_deep_select()\n"
        "        and nblocks >= topk_blocks\n"
        "    ):\n"
        "        in_align, out_align = get_deep_select_stride_requirement()\n"
        "        padded = round_up(nblocks, in_align // 2)\n"
        "        scores = logits.new_empty((rows, padded), dtype=torch.bfloat16)[:, :nblocks]\n"
        "        if (\n"
        "            out.stride(1) == 1\n"
        "            and out.stride(0) * out.element_size() % out_align == 0\n"
        "            and is_deep_select_supported(scores, topk_blocks)\n"
        "        ):\n"
        "            valid_blocks = torch.empty(rows, dtype=torch.int32, device=logits.device)\n"
        "            _bishe_coopt.block_max_bf16_split_cuda(\n"
        "                logits, row_ks, row_ke, scores, valid_blocks, row_repeat\n"
        "            )\n"
        "            deep_select_topk(scores, topk_blocks, end=valid_blocks, output_idx=out)\n"
        "            return",
    )

    # =========================================================================
    # 3. sparse_mqa_logits.py:
    #    - Opt-3: Fused Sparse Remap + Direct Physical KV-Slot Translation
    #             (eliminates _sparse_topk_remap + 16 calls of compute_global_topk!)
    # =========================================================================
    patch_file(
        "model_executor/kernels/attention/dsa/sparse_mqa_logits.py",
        "from vllm.triton_utils import tl, triton",
        "from vllm.triton_utils import tl, triton\nimport bishe_coopt_ops as _bishe_coopt",
    )
    patch_file(
        "model_executor/kernels/attention/dsa/sparse_mqa_logits.py",
        "def sparse_topk_remap(\n"
        "    logits: torch.Tensor,\n"
        "    sparse_indices: torch.Tensor,\n"
        "    end: torch.Tensor,\n"
        "    row_ks: torch.Tensor,\n"
        "    sparse_block_kv: int,\n"
        "    topk_tokens: int,\n"
        "    topk_indices: torch.Tensor,\n"
        "    *,\n"
        "    col_indices: torch.Tensor,\n"
        ") -> None:",
        "def sparse_topk_remap(\n"
        "    logits: torch.Tensor,\n"
        "    sparse_indices: torch.Tensor,\n"
        "    end: torch.Tensor,\n"
        "    row_ks: torch.Tensor,\n"
        "    sparse_block_kv: int,\n"
        "    topk_tokens: int,\n"
        "    topk_indices: torch.Tensor,\n"
        "    *,\n"
        "    col_indices: torch.Tensor,\n"
        "    is_decode: bool = False,\n"
        ") -> None:",
    )
    patch_file(
        "model_executor/kernels/attention/dsa/sparse_mqa_logits.py",
        "    cols = col_indices[:rows]\n"
        "    deep_select_topk(logits, topk_tokens, end=end, output_idx=cols)\n"
        "    _sparse_topk_remap_kernel[(rows,)](\n"
        "        cols,\n"
        "        cols.stride(0),\n"
        "        sparse_indices,\n"
        "        sparse_indices.stride(0),\n"
        "        row_ks,\n"
        "        row_ks.stride(0),\n"
        "        topk_indices,\n"
        "        topk_indices.stride(0),\n"
        "        topk_tokens,\n"
        "        width,\n"
        "        SBK=sparse_block_kv,\n"
        "        K_POW2=triton.next_power_of_2(topk_tokens),\n"
        "    )",
        "    cols = col_indices[:rows]\n"
        "    deep_select_topk(logits, topk_tokens, end=end, output_idx=cols)\n"
        "    _lvl = _bishe_coopt.get_coopt_level()\n"
        "    if _lvl >= 3 and logits.is_cuda and sparse_block_kv == 8:\n"
        "        if is_decode:\n"
        "            ctx = _bishe_coopt.ACTIVE_DECODE_SLOT_CTX.get(logits.device)\n"
        "            if ctx is not None and ctx[6] == rows:\n"
        "                out_idx, out_lens, t2r, bt, bs, valid_u8, _ = ctx\n"
        "                _bishe_coopt.fused_remap_and_kv_slots_cuda(\n"
        "                    cols, sparse_indices, row_ks, None, width, sparse_block_kv, topk_tokens,\n"
        "                    out_idx, out_lens, t2r, bt, bs, valid_u8, sort_slots=(_lvl >= 4)\n"
        "                )\n"
        "                return\n"
        "        _bishe_coopt.fused_remap_and_kv_slots_cuda(\n"
        "            cols, sparse_indices, row_ks, topk_indices, width, sparse_block_kv, topk_tokens\n"
        "        )\n"
        "        return\n"
        "    _sparse_topk_remap_kernel[(rows,)](\n"
        "        cols,\n"
        "        cols.stride(0),\n"
        "        sparse_indices,\n"
        "        sparse_indices.stride(0),\n"
        "        row_ks,\n"
        "        row_ks.stride(0),\n"
        "        topk_indices,\n"
        "        topk_indices.stride(0),\n"
        "        topk_tokens,\n"
        "        width,\n"
        "        SBK=sparse_block_kv,\n"
        "        K_POW2=triton.next_power_of_2(topk_tokens),\n"
        "    )",
    )
    patch_file(
        "model_executor/kernels/attention/dsa/sparse_mqa_logits.py",
        "    sparse_topk_remap(\n"
        "        logits,\n"
        "        sparse_indices,\n"
        "        end,\n"
        "        row_ks,\n"
        "        sparse_block_kv,\n"
        "        topk_tokens,\n"
        "        topk_indices,\n"
        "        col_indices=col_indices,\n"
        "    )\n"
        "    return kernel_metadata\n",
        "    sparse_topk_remap(\n"
        "        logits,\n"
        "        sparse_indices,\n"
        "        end,\n"
        "        row_ks,\n"
        "        sparse_block_kv,\n"
        "        topk_tokens,\n"
        "        topk_indices,\n"
        "        col_indices=col_indices,\n"
        "        is_decode=True,\n"
        "    )\n"
        "    return kernel_metadata\n",
    )

    # =========================================================================
    # 4. sparse_mqa_indexer.py:
    #    - Clear ACTIVE_DECODE_SLOT_CTX on prefill-only steps so Prefill never sees stale decode ctx!
    #    - Opt-3: Skip redundant topk_indices_buffer = -1 on pure Decode (L24/28/32/36)!
    # =========================================================================
    patch_file(
        "model_executor/layers/sparse_mqa_indexer.py",
        "from vllm.v1.worker.workspace import current_workspace_manager",
        "from vllm.v1.worker.workspace import current_workspace_manager\nimport bishe_coopt_ops as _bishe_coopt",
    )
    patch_file(
        "model_executor/layers/sparse_mqa_indexer.py",
        "        topk_indices_buffer[: hidden_states.shape[0]] = -1",
        "        _lvl = _bishe_coopt.get_coopt_level()\n"
        "        if metadata.num_decodes == 0:\n"
        "            _bishe_coopt.ACTIVE_DECODE_SLOT_CTX.pop(hidden_states.device, None)\n"
        "        _skip_clear = (\n"
        "            _lvl >= 3\n"
        "            and metadata.num_prefills == 0\n"
        "            and metadata.num_decodes > 0\n"
        "            and metadata.sparse_decode is not None\n"
        "            and metadata.sparse_decode.row_ke.shape[0] == hidden_states.shape[0]\n"
        "        )\n"
        "        if not _skip_clear:\n"
        "            topk_indices_buffer[: hidden_states.shape[0]] = -1",
    )

    for rel in [
        "models/deepseek_v41/nvidia/flash_mla_mega_attn.py",
        "model_executor/kernels/attention/dsa/candidate_blocks.py",
        "model_executor/kernels/attention/dsa/sparse_mqa_logits.py",
        "model_executor/layers/sparse_mqa_indexer.py",
    ]:
        subprocess.check_call(["/data/zzy/bishe/.venv-vllm/bin/python3", "-m", "py_compile", os.path.join(VLLM, rel)])
    print("All 4 v3 patched upstream vLLM files compiled cleanly!")
    subprocess.check_call(["git", "-C", VLLM, "diff", "--stat"])

if __name__ == "__main__":
    main()
