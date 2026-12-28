#include <cuda_runtime.h>
#include <stdint.h>

// Shared 512-element ascending Bitonic Sort in 2 KB SMEM (256 threads)
__device__ __forceinline__ void bitonic_sort_512_o3(int32_t* smem, int tid) {
    int32_t v0 = smem[tid];
    int32_t v1 = smem[tid + 256];
    smem[tid] = (v0 < 0) ? 0x7FFFFFFF : v0;
    smem[tid + 256] = (v1 < 0) ? 0x7FFFFFFF : v1;
    __syncthreads();
    for (int k = 2; k <= 512; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            int low = tid & (j - 1);
            int i = ((tid - low) << 1) + low;
            int ixj = i ^ j;
            int32_t a = smem[i];
            int32_t b = smem[ixj];
            bool dir = ((i & k) == 0);
            if ((a > b) == dir) {
                smem[i] = b;
                smem[ixj] = a;
            }
            __syncthreads();
        }
    }
    int32_t o0 = smem[tid];
    int32_t o1 = smem[tid + 256];
    smem[tid] = (o0 == 0x7FFFFFFF) ? -1 : o0;
    smem[tid + 256] = (o1 == 0x7FFFFFFF) ? -1 : o1;
    __syncthreads();
}

// ============================================================================
// Opt-3 (v3): Fused Sparse Top-512 Remap + Direct Physical KV-Slot Translation
// + Valid Length + Optional 2 KB SMEM Ascending Sort (ZERO dynamic SMEM!)
//
// In Decode on L24/28/32/36:
//   Replaces _sparse_topk_remap_kernel + _compute_global_topk_indices_and_lens_kernel
//   + topk_indices_buffer.fill_(-1) in ONE single ~2.0 us CUDA kernel!
// In Prefill (when global_slots == nullptr):
//   Vectorized CUDA replacement for _sparse_topk_remap_kernel (faster than Triton!).
// ============================================================================
template <bool WRITE_SLOTS, bool SORT_SLOTS>
__global__ void bishe_fused_remap_and_kv_slots_kernel(
    const int32_t* __restrict__ col_indices,
    int64_t col_stride,
    const int32_t* __restrict__ sparse_indices,
    int64_t si_stride,
    const int32_t* __restrict__ row_ks,
    int64_t ks_stride,
    int32_t* __restrict__ out_local,        // nullable if WRITE_SLOTS only!
    int64_t out_local_stride,
    int32_t* __restrict__ global_slots,     // non-null when WRITE_SLOTS
    int64_t global_stride,
    int32_t* __restrict__ topk_lens,        // non-null when WRITE_SLOTS
    const int32_t* __restrict__ token_to_req,
    const int32_t* __restrict__ block_table,
    int64_t bt_stride,
    int32_t block_size,
    const uint8_t* __restrict__ is_valid_token,
    int32_t width,
    int32_t sbk,
    int32_t topk
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x; // 256 threads if SORT_SLOTS, else 128 threads

    const int32_t ks_base = __ldg(row_ks + row * ks_stride) / sbk;
    const int sbk_shift = __ffs(sbk) - 1;
    const int sbk_mask = sbk - 1;

    const int32_t* c_row = col_indices + (int64_t)row * col_stride;
    const int32_t* si_row = sparse_indices + (int64_t)row * si_stride;
    int32_t* local_dst = (out_local != nullptr) ? (out_local + (int64_t)row * out_local_stride) : nullptr;

    if constexpr (!WRITE_SLOTS) {
        // Fast vectorized Prefill remap (128 threads, 4 elems/thread = 512)
        if ((topk & 3) == 0 && (((uintptr_t)c_row & 15) == 0) && (((uintptr_t)local_dst & 15) == 0)) {
            const int4* cv = reinterpret_cast<const int4*>(c_row);
            int4* dv = reinterpret_cast<int4*>(local_dst);
            const int vec_k = topk >> 2;
            for (int vi = tid; vi < vec_k; vi += 128) {
                int4 v = cv[vi];
                int cs[4] = {v.x, v.y, v.z, v.w};
                int out[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int c = cs[j];
                    if (c >= 0 && c < width) {
                        int32_t blk = __ldg(si_row + (c >> sbk_shift));
                        out[j] = ((blk - ks_base) << sbk_shift) | (c & sbk_mask);
                    } else {
                        out[j] = -1;
                    }
                }
                dv[vi] = make_int4(out[0], out[1], out[2], out[3]);
            }
        } else {
            for (int i = tid; i < topk; i += 128) {
                int c = __ldg(c_row + i);
                if (c >= 0 && c < width) {
                    int32_t blk = __ldg(si_row + (c >> sbk_shift));
                    local_dst[i] = ((blk - ks_base) << sbk_shift) | (c & sbk_mask);
                } else {
                    local_dst[i] = -1;
                }
            }
        }
        return;
    } else {
        // Fused Decode Remap + Block-Table Physical KV-Slot Translation (+ Optional Sort)!
        const bool valid_tok = (is_valid_token[row] != 0);
        const int req_idx = token_to_req[row];
        const int32_t* bt_row = block_table + (int64_t)req_idx * bt_stride;
        int32_t* slot_dst = global_slots + (int64_t)row * global_stride;

        const bool pow2_bs = (block_size & (block_size - 1)) == 0;
        const int bs_shift = pow2_bs ? (__ffs(block_size) - 1) : 0;
        const int bs_mask = block_size - 1;

        __shared__ int32_t s_slots[SORT_SLOTS ? 512 : 1];
        __shared__ int warp_sums[8];
        int local_count = 0;

        if constexpr (SORT_SLOTS) {
            // 256 threads, 2 elements each (topk == 512)
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                int i = tid + p * 256;
                int c = valid_tok ? __ldg(c_row + i) : -1;
                int32_t pos = -1;
                int32_t slot = -1;
                if (c >= 0 && c < width) {
                    int32_t blk = __ldg(si_row + (c >> sbk_shift));
                    pos = ((blk - ks_base) << sbk_shift) | (c & sbk_mask);
                    if (pos >= 0) {
                        int bidx = pow2_bs ? (pos >> bs_shift) : (pos / block_size);
                        int boff = pow2_bs ? (pos & bs_mask) : (pos % block_size);
                        int bnum = __ldg(bt_row + bidx);
                        slot = pow2_bs ? ((bnum << bs_shift) | boff) : (bnum * block_size + boff);
                        local_count++;
                    }
                }
                if (local_dst != nullptr) local_dst[i] = pos;
                s_slots[i] = slot;
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) local_count += __shfl_down_sync(0xffffffff, local_count, off);
            if ((tid & 31) == 0) warp_sums[tid >> 5] = local_count;
            __syncthreads();
            if (tid == 0) {
                int tot = 0;
                #pragma unroll
                for (int w = 0; w < 8; ++w) tot += warp_sums[w];
                topk_lens[row] = valid_tok ? tot : 0;
            }
            bitonic_sort_512_o3(s_slots, tid);
            if (tid < 128 && (((uintptr_t)slot_dst & 15) == 0)) {
                reinterpret_cast<int4*>(slot_dst)[tid] = reinterpret_cast<int4*>(s_slots)[tid];
            } else if (((uintptr_t)slot_dst & 15) != 0) {
                slot_dst[tid] = s_slots[tid];
                slot_dst[tid + 256] = s_slots[tid + 256];
            }
        } else {
            // 128 threads: vectorized int4 when aligned & topk%4==0, else safe scalar fallback
            const bool can_vec = ((topk & 3) == 0)
                && (((uintptr_t)c_row & 15) == 0)
                && (((uintptr_t)slot_dst & 15) == 0)
                && (local_dst == nullptr || (((uintptr_t)local_dst & 15) == 0));
            if (can_vec) {
                const int vec_k = topk >> 2;
                const int4* cv = reinterpret_cast<const int4*>(c_row);
                int4* sv = reinterpret_cast<int4*>(slot_dst);
                int4* lv = (local_dst != nullptr) ? reinterpret_cast<int4*>(local_dst) : nullptr;
                for (int vi = tid; vi < vec_k; vi += 128) {
                    int4 v = cv[vi];
                    int cs[4] = {v.x, v.y, v.z, v.w};
                    int out_s[4], out_l[4];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        int c = valid_tok ? cs[j] : -1;
                        int32_t pos = -1, slot = -1;
                        if (c >= 0 && c < width) {
                            int32_t blk = __ldg(si_row + (c >> sbk_shift));
                            pos = ((blk - ks_base) << sbk_shift) | (c & sbk_mask);
                            if (pos >= 0) {
                                int bidx = pow2_bs ? (pos >> bs_shift) : (pos / block_size);
                                int boff = pow2_bs ? (pos & bs_mask) : (pos % block_size);
                                int bnum = __ldg(bt_row + bidx);
                                slot = pow2_bs ? ((bnum << bs_shift) | boff) : (bnum * block_size + boff);
                                local_count++;
                            }
                        }
                        out_l[j] = pos;
                        out_s[j] = slot;
                    }
                    if (lv != nullptr) lv[vi] = make_int4(out_l[0], out_l[1], out_l[2], out_l[3]);
                    sv[vi] = make_int4(out_s[0], out_s[1], out_s[2], out_s[3]);
                }
            } else {
                for (int i = tid; i < topk; i += 128) {
                    int c = valid_tok ? __ldg(c_row + i) : -1;
                    int32_t pos = -1, slot = -1;
                    if (c >= 0 && c < width) {
                        int32_t blk = __ldg(si_row + (c >> sbk_shift));
                        pos = ((blk - ks_base) << sbk_shift) | (c & sbk_mask);
                        if (pos >= 0) {
                            int bidx = pow2_bs ? (pos >> bs_shift) : (pos / block_size);
                            int boff = pow2_bs ? (pos & bs_mask) : (pos % block_size);
                            int bnum = __ldg(bt_row + bidx);
                            slot = pow2_bs ? ((bnum << bs_shift) | boff) : (bnum * block_size + boff);
                            local_count++;
                        }
                    }
                    if (local_dst != nullptr) local_dst[i] = pos;
                    slot_dst[i] = slot;
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) local_count += __shfl_down_sync(0xffffffff, local_count, off);
            if ((tid & 31) == 0) warp_sums[tid >> 5] = local_count;
            __syncthreads();
            if (tid == 0) {
                int tot = warp_sums[0] + warp_sums[1] + warp_sums[2] + warp_sums[3];
                topk_lens[row] = valid_tok ? tot : 0;
            }
        }
    }
}

extern "C" {

void bishe_fused_remap_and_kv_slots(
    const int32_t* col_indices, int64_t col_stride,
    const int32_t* sparse_indices, int64_t si_stride,
    const int32_t* row_ks, int64_t ks_stride,
    int32_t* out_local, int64_t out_local_stride,
    int32_t* global_slots, int64_t global_stride,
    int32_t* topk_lens,
    const int32_t* token_to_req,
    const int32_t* block_table, int64_t bt_stride,
    int32_t block_size,
    const uint8_t* is_valid_token,
    int32_t rows, int32_t width, int32_t sbk, int32_t topk,
    int32_t sort_slots,
    cudaStream_t stream
) {
    if (rows <= 0) return;
    if (global_slots != nullptr) {
        if (sort_slots && topk == 512) {
            bishe_fused_remap_and_kv_slots_kernel<true, true><<<rows, 256, 0, stream>>>(
                col_indices, col_stride, sparse_indices, si_stride, row_ks, ks_stride,
                out_local, out_local_stride, global_slots, global_stride, topk_lens,
                token_to_req, block_table, bt_stride, block_size, is_valid_token,
                width, sbk, topk
            );
        } else {
            bishe_fused_remap_and_kv_slots_kernel<true, false><<<rows, 128, 0, stream>>>(
                col_indices, col_stride, sparse_indices, si_stride, row_ks, ks_stride,
                out_local, out_local_stride, global_slots, global_stride, topk_lens,
                token_to_req, block_table, bt_stride, block_size, is_valid_token,
                width, sbk, topk
            );
        }
    } else {
        bishe_fused_remap_and_kv_slots_kernel<false, false><<<rows, 128, 0, stream>>>(
            col_indices, col_stride, sparse_indices, si_stride, row_ks, ks_stride,
            out_local, out_local_stride, nullptr, 0, nullptr,
            nullptr, nullptr, 0, 0, nullptr,
            width, sbk, topk
        );
    }
}

} // extern "C"
