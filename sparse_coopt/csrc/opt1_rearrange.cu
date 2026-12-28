#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

// Fast 512-element ascending Bitonic Sort in 2 KB Shared Memory (256 threads).
// Treats -1 sentinel as INT32_MAX during sort so valid slots pack at [0..count-1]
// in strictly ascending KV-page order and -1 sentinels pack cleanly at [count..511]!
__device__ __forceinline__ void bitonic_sort_512_slots_smem(int32_t* smem, int tid) {
    // Convert -1 -> 0x7FFFFFFF so valid ascending slots come first
    int32_t v0 = smem[tid];
    int32_t v1 = smem[tid + 256];
    smem[tid] = (v0 < 0) ? 0x7FFFFFFF : v0;
    smem[tid + 256] = (v1 < 0) ? 0x7FFFFFFF : v1;
    __syncthreads();

    for (int k = 2; k <= 512; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            // Map tid in [0..255] to unique compare-exchange pair (i, i ^ j)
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
// Opt-1a + Opt-4: Vectorized Global KV-Slot Translation + Optional 512-Slot
// Ascending L2-Locality Bitonic Sort in 2 KB SMEM!
// ============================================================================
template <bool SORT_SLOTS>
__global__ void bishe_compute_global_topk_slots_kernel(
    int32_t* __restrict__ global_slots,
    int64_t global_stride,
    int32_t* __restrict__ topk_lens,
    const int32_t* __restrict__ local_topk,
    int64_t local_stride,
    int32_t topk,
    const int32_t* __restrict__ token_to_req,
    const int32_t* __restrict__ block_table,
    int64_t block_table_stride,
    int32_t block_size,
    const uint8_t* __restrict__ is_valid_token
) {
    const int tok = blockIdx.x;
    const int tid = threadIdx.x; // 256 threads if SORT_SLOTS, else 128 threads
    const bool valid_tok = (is_valid_token[tok] != 0);
    const int req_idx = token_to_req[tok];
    const int32_t* bt_row = block_table + (int64_t)req_idx * block_table_stride;
    const int32_t* src_row = local_topk + (int64_t)tok * local_stride;
    int32_t* dst_row = global_slots + (int64_t)tok * global_stride;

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
            int idx = valid_tok ? __ldg(src_row + i) : -1;
            int32_t slot = -1;
            if (idx >= 0) {
                int bidx = pow2_bs ? (idx >> bs_shift) : (idx / block_size);
                int boff = pow2_bs ? (idx & bs_mask) : (idx % block_size);
                int bnum = __ldg(bt_row + bidx);
                slot = pow2_bs ? ((bnum << bs_shift) | boff) : (bnum * block_size + boff);
                local_count++;
            }
            s_slots[i] = slot;
        }
        // Warp + block valid count
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) local_count += __shfl_down_sync(0xffffffff, local_count, off);
        if ((tid & 31) == 0) warp_sums[tid >> 5] = local_count;
        __syncthreads();
        if (tid == 0) {
            int tot = 0;
            #pragma unroll
            for (int w = 0; w < 8; ++w) tot += warp_sums[w];
            topk_lens[tok] = valid_tok ? tot : 0;
        }
        // Sort 512 physical KV slots ascending in 2 KB SMEM for downstream L2 page locality!
        bitonic_sort_512_slots_smem(s_slots, tid);
        // Coalesced int4 write out (256 threads -> first 128 write 4 ints each)
        if (tid < 128 && (((uintptr_t)dst_row & 15) == 0)) {
            int4* dst_v = reinterpret_cast<int4*>(dst_row);
            int4* s_v = reinterpret_cast<int4*>(s_slots);
            dst_v[tid] = s_v[tid];
        } else if (((uintptr_t)dst_row & 15) != 0) {
            dst_row[tid] = s_slots[tid];
            dst_row[tid + 256] = s_slots[tid + 256];
        }
    } else {
        // 128 threads, vectorized int4 (4 elements per thread)
        if ((topk & 3) == 0 && (((uintptr_t)src_row & 15) == 0) && (((uintptr_t)dst_row & 15) == 0)) {
            const int vec_n = topk >> 2;
            const int4* src_v = reinterpret_cast<const int4*>(src_row);
            int4* dst_v = reinterpret_cast<int4*>(dst_row);
            for (int i = tid; i < vec_n; i += 128) {
                int4 v = src_v[i];
                int vals[4] = {v.x, v.y, v.z, v.w};
                int out[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int idx = valid_tok ? vals[j] : -1;
                    if (idx >= 0) {
                        int bidx = pow2_bs ? (idx >> bs_shift) : (idx / block_size);
                        int boff = pow2_bs ? (idx & bs_mask) : (idx % block_size);
                        int bnum = __ldg(bt_row + bidx);
                        out[j] = pow2_bs ? ((bnum << bs_shift) | boff) : (bnum * block_size + boff);
                        local_count++;
                    } else {
                        out[j] = -1;
                    }
                }
                dst_v[i] = make_int4(out[0], out[1], out[2], out[3]);
            }
        } else {
            for (int i = tid; i < topk; i += 128) {
                int idx = valid_tok ? src_row[i] : -1;
                if (idx >= 0) {
                    int bidx = pow2_bs ? (idx >> bs_shift) : (idx / block_size);
                    int boff = pow2_bs ? (idx & bs_mask) : (idx % block_size);
                    int bnum = __ldg(bt_row + bidx);
                    dst_row[i] = pow2_bs ? ((bnum << bs_shift) | boff) : (bnum * block_size + boff);
                    local_count++;
                } else {
                    dst_row[i] = -1;
                }
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) local_count += __shfl_down_sync(0xffffffff, local_count, off);
        if ((tid & 31) == 0) warp_sums[tid >> 5] = local_count;
        __syncthreads();
        if (tid == 0) {
            int tot = warp_sums[0] + warp_sums[1] + warp_sums[2] + warp_sums[3];
            topk_lens[tok] = valid_tok ? tot : 0;
        }
    }
}

// ============================================================================
// Opt-1b: Single-Pass Zero-Fill Prefill Combine Top-K + SWA Indices
// ============================================================================
__global__ void bishe_combine_topk_swa_zero_fill_kernel(
    int32_t* __restrict__ combined_indices,
    int64_t combined_stride,
    int32_t* __restrict__ combined_lens,
    const int32_t* __restrict__ topk_indices,
    int64_t topk_stride,
    const int32_t* __restrict__ query_start_loc,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ gather_lens,
    int32_t num_reqs,
    int32_t num_tokens,
    int32_t M,
    int32_t N,
    int32_t topk,
    int32_t compress_ratio,
    int32_t window_size,
    int32_t combined_topk
) {
    const int tok = blockIdx.x;
    if (tok >= num_tokens) return;
    const int tid = threadIdx.x;

    const int32_t base = __ldg(query_start_loc);
    int lo = 0, hi = num_reqs - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) >> 1;
        if ((__ldg(query_start_loc + mid) - base) <= tok) lo = mid;
        else hi = mid - 1;
    }
    const int batch_idx = lo;
    const int q_start = __ldg(query_start_loc + batch_idx) - base;
    const int q_end = __ldg(query_start_loc + batch_idx + 1) - base;
    const int q_len = q_end - q_start;
    const int seq_len = __ldg(seq_lens + batch_idx);
    const int gather_len = __ldg(gather_lens + batch_idx);
    const int start_pos = seq_len - q_len;
    const int gather_start = seq_len - gather_len;
    const int pos = start_pos + (tok - q_start);

    int topk_len = 0;
    if (compress_ratio > 0) {
        int tmp = (pos + 1) / compress_ratio;
        if (tmp > topk) tmp = topk;
        if (tmp < 0) tmp = 0;
        topk_len = tmp;
    }
    int swa_start = pos - (window_size - 1);
    if (swa_start < 0) swa_start = 0;
    if (swa_start < gather_start) swa_start = gather_start;
    int swa_len = pos - swa_start + 1;
    if (swa_len < 0) swa_len = 0;

    const int total_len = topk_len + swa_len;
    const int req_base = M * batch_idx;
    const int swa_buf_base = N + (swa_start - gather_start) + req_base;
    const int32_t* src_row = topk_indices + (int64_t)tok * topk_stride;
    int32_t* dst_row = combined_indices + (int64_t)tok * combined_stride;

    for (int col = tid; col < combined_topk; col += blockDim.x) {
        int32_t val;
        if (col < topk_len) {
            int32_t idx = __ldg(src_row + col);
            val = (idx >= 0 && idx < N) ? (idx + req_base) : -1;
        } else if (col < total_len) {
            val = swa_buf_base + (col - topk_len);
        } else {
            val = -1;
        }
        dst_row[col] = val;
    }
    if (tid == 0) combined_lens[tok] = total_len;
}

extern "C" {

void bishe_compute_global_topk_slots(
    int32_t* global_slots, int64_t global_stride,
    int32_t* topk_lens,
    const int32_t* local_topk, int64_t local_stride,
    int32_t num_tokens, int32_t topk,
    const int32_t* token_to_req,
    const int32_t* block_table, int64_t block_table_stride,
    int32_t block_size,
    const uint8_t* is_valid_token,
    int32_t sort_slots,
    cudaStream_t stream
) {
    if (num_tokens <= 0) return;
    if (sort_slots && topk == 512) {
        bishe_compute_global_topk_slots_kernel<true><<<num_tokens, 256, 0, stream>>>(
            global_slots, global_stride, topk_lens, local_topk, local_stride,
            topk, token_to_req, block_table, block_table_stride, block_size, is_valid_token
        );
    } else {
        bishe_compute_global_topk_slots_kernel<false><<<num_tokens, 128, 0, stream>>>(
            global_slots, global_stride, topk_lens, local_topk, local_stride,
            topk, token_to_req, block_table, block_table_stride, block_size, is_valid_token
        );
    }
}

void bishe_combine_topk_swa_zero_fill(
    int32_t* combined_indices, int64_t combined_stride,
    int32_t* combined_lens,
    const int32_t* topk_indices, int64_t topk_stride,
    const int32_t* query_start_loc,
    const int32_t* seq_lens,
    const int32_t* gather_lens,
    int32_t num_reqs, int32_t num_tokens,
    int32_t M, int32_t N,
    int32_t topk, int32_t compress_ratio, int32_t window_size, int32_t combined_topk,
    cudaStream_t stream
) {
    if (num_tokens <= 0) return;
    bishe_combine_topk_swa_zero_fill_kernel<<<num_tokens, 128, 0, stream>>>(
        combined_indices, combined_stride, combined_lens,
        topk_indices, topk_stride, query_start_loc, seq_lens, gather_lens,
        num_reqs, num_tokens, M, N, topk, compress_ratio, window_size, combined_topk
    );
}

} // extern "C"
