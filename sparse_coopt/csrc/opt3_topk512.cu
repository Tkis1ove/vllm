#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

__device__ __forceinline__ uint16_t bf16_to_key_o3(uint16_t u) {
    if ((u & 0x7FFFu) > 0x7F80u) return 0xFFFFu;
    return (u & 0x8000u) ? static_cast<uint16_t>(~u) : static_cast<uint16_t>(u | 0x8000u);
}

__device__ __forceinline__ void hist_add_coalesced_o3(uint32_t* hist_bank, uint32_t bin, int lane) {
    unsigned active = __activemask();
    unsigned match = __match_any_sync(active, bin);
    int leader = __ffs(match) - 1;
    if (lane == leader) {
        atomicAdd(&hist_bank[bin], (uint32_t)__popc(match));
    }
}

__device__ __forceinline__ void find_thresh_256_512t_o3(
    const uint32_t* hist, int target_k,
    int& out_bin, int& out_gt_cnt,
    uint32_t* smem_warp_tot, int* smem_res
) {
    const int tid = threadIdx.x;
    if (tid < 256) {
        const int lane = tid & 31;
        const int warp = tid >> 5;
        const int bin = 255 - tid;
        uint32_t val = hist[bin];
        uint32_t inc = val;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            uint32_t n = __shfl_up_sync(0xffffffff, inc, off);
            if (lane >= off) inc += n;
        }
        if (lane == 31) smem_warp_tot[warp] = inc;
    }
    __syncthreads();
    if (tid < 32) {
        uint32_t wt = (tid < 8) ? smem_warp_tot[tid] : 0;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            uint32_t n = __shfl_up_sync(0xffffffff, wt, off);
            if (tid >= off) wt += n;
        }
        if (tid < 8) smem_warp_tot[tid] = wt;
    }
    __syncthreads();
    if (tid < 256) {
        const int lane = tid & 31;
        const int warp = tid >> 5;
        const int bin = 255 - tid;
        uint32_t val = hist[bin];
        uint32_t inc = val;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            uint32_t n = __shfl_up_sync(0xffffffff, inc, off);
            if (lane >= off) inc += n;
        }
        uint32_t warp_prefix = (warp > 0) ? smem_warp_tot[warp - 1] : 0;
        uint32_t total_inc = inc + warp_prefix;
        uint32_t total_exc = total_inc - val;
        if (total_exc < (uint32_t)target_k && total_inc >= (uint32_t)target_k) {
            smem_res[0] = bin;
            smem_res[1] = (int)total_exc;
        }
    }
    __syncthreads();
    out_bin = smem_res[0];
    out_gt_cnt = smem_res[1];
}

__device__ __forceinline__ int block_excl_scan_int_512t_o3(
    int val, int& out_total, uint32_t* smem_warp_tot
) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    int inc = val;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int n = __shfl_up_sync(0xffffffff, inc, off);
        if (lane >= off) inc += n;
    }
    if (lane == 31) smem_warp_tot[warp] = (uint32_t)inc;
    __syncthreads();
    if (warp == 0) {
        int wt = (lane < 16) ? (int)smem_warp_tot[lane] : 0;
        #pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            int n = __shfl_up_sync(0xffffffff, wt, off);
            if (lane >= off) wt += n;
        }
        if (lane < 16) smem_warp_tot[lane] = (uint32_t)wt;
    }
    __syncthreads();
    int warp_prefix = (warp > 0) ? (int)smem_warp_tot[warp - 1] : 0;
    out_total = (int)smem_warp_tot[15];
    __syncthreads();
    return warp_prefix + (inc - val);
}

// ============================================================================
// Opt-3a (v2 High-Speed): 512 threads, 8-bank warp-coalesced histogram,
// 4096-elem chunked ascending emit -> Fused Sparse Top-512 + Remap!
// ============================================================================
__global__ void bishe_fused_sparse_topk512_remap_kernel(
    const __nv_bfloat16* __restrict__ logits,
    int64_t logits_stride,
    const int32_t* __restrict__ end_arr,
    const int32_t* __restrict__ sparse_indices,
    int64_t si_stride,
    const int32_t* __restrict__ row_ks,
    int64_t ks_stride,
    int32_t* __restrict__ out_local,
    int64_t out_local_stride,
    int32_t width,
    int32_t sbk,
    int32_t topk
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    int32_t n = __ldg(end_arr + row);
    if (n > width) n = width;
    if (n < 0) n = 0;

    const int32_t ks_base = __ldg(row_ks + row * ks_stride) / sbk;
    const int32_t* si_row = sparse_indices + (int64_t)row * si_stride;
    int32_t* dst = out_local + (int64_t)row * out_local_stride;
    const int sbk_shift = __ffs(sbk) - 1;
    const int sbk_mask = sbk - 1;

    if (n <= topk) {
        for (int i = tid; i < topk; i += 512) {
            if (i < n) {
                int32_t blk = __ldg(si_row + (i >> sbk_shift));
                dst[i] = ((blk - ks_base) << sbk_shift) | (i & sbk_mask);
            } else {
                dst[i] = -1;
            }
        }
        return;
    }

    extern __shared__ uint8_t dyn_smem[];
    uint32_t* hist_banks = reinterpret_cast<uint32_t*>(dyn_smem);
    uint32_t* hist_merged = hist_banks + 2048;
    uint32_t* warp_tot = hist_merged + 256;
    int* smem_res = reinterpret_cast<int*>(warp_tot + 16);
    uint16_t* smem_keys = reinterpret_cast<uint16_t*>(dyn_smem + 9344);

    #pragma unroll
    for (int i = 0; i < 4; ++i) hist_banks[tid + i * 512] = 0;
    __syncthreads();
    __syncthreads();

    uint32_t* my_bank = hist_banks + ((warp & 7) << 8);
    const __nv_bfloat16* row_ptr = logits + (int64_t)row * logits_stride;
    const int n_vec8 = n >> 3;
    const bool aligned = (((uintptr_t)row_ptr) & 15) == 0;

    if (aligned) {
        const uint4* src_v = reinterpret_cast<const uint4*>(row_ptr);
        for (int vi = tid; vi < n_vec8; vi += 512) {
            uint4 v = src_v[vi];
            uint32_t ws[4] = {v.x, v.y, v.z, v.w};
            uint16_t ks[8];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                ks[j * 2] = bf16_to_key_o3(static_cast<uint16_t>(ws[j] & 0xFFFFu));
                ks[j * 2 + 1] = bf16_to_key_o3(static_cast<uint16_t>(ws[j] >> 16));
            }
            *reinterpret_cast<uint4*>(smem_keys + (vi << 3)) = *reinterpret_cast<const uint4*>(ks);
            #pragma unroll
            for (int j = 0; j < 8; ++j) hist_add_coalesced_o3(my_bank, ks[j] >> 8, lane);
        }
        for (int c = (n_vec8 << 3) + tid; c < n; c += 512) {
            uint16_t k = bf16_to_key_o3(__bfloat16_as_ushort(row_ptr[c]));
            smem_keys[c] = k;
            hist_add_coalesced_o3(my_bank, k >> 8, lane);
        }
    } else {
        for (int c = tid; c < n; c += 512) {
            uint16_t k = bf16_to_key_o3(__bfloat16_as_ushort(row_ptr[c]));
            smem_keys[c] = k;
            hist_add_coalesced_o3(my_bank, k >> 8, lane);
        }
    }
    __syncthreads();

    if (tid < 256) {
        uint32_t s = 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) s += hist_banks[(k << 8) + tid];
        hist_merged[tid] = s;
    }
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 4; ++i) hist_banks[tid + i * 512] = 0;
    __syncthreads();

    int b_hi = 0, gt_hi = 0;
    find_thresh_256_512t_o3(hist_merged, topk, b_hi, gt_hi, warp_tot, smem_res);

    const uint4* smem_v = reinterpret_cast<const uint4*>(smem_keys);
    for (int vi = tid; vi < n_vec8; vi += 512) {
        uint4 v = smem_v[vi];
        uint32_t ws[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint16_t k0 = static_cast<uint16_t>(ws[j] & 0xFFFFu);
            uint16_t k1 = static_cast<uint16_t>(ws[j] >> 16);
            if ((k0 >> 8) == (uint16_t)b_hi) hist_add_coalesced_o3(my_bank, k0 & 0xFFu, lane);
            if ((k1 >> 8) == (uint16_t)b_hi) hist_add_coalesced_o3(my_bank, k1 & 0xFFu, lane);
        }
    }
    for (int c = (n_vec8 << 3) + tid; c < n; c += 512) {
        uint16_t k = smem_keys[c];
        if ((k >> 8) == (uint16_t)b_hi) hist_add_coalesced_o3(my_bank, k & 0xFFu, lane);
    }
    __syncthreads();

    if (tid < 256) {
        uint32_t s = 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) s += hist_banks[(k << 8) + tid];
        hist_merged[tid] = s;
    }
    __syncthreads();

    int b_lo = 0, gt_lo = 0;
    find_thresh_256_512t_o3(hist_merged, topk - gt_hi, b_lo, gt_lo, warp_tot, smem_res);

    const uint16_t thresh = static_cast<uint16_t>((b_hi << 8) | b_lo);
    const int eq_quota = topk - (gt_hi + gt_lo);

    int out_cnt = 0, eq_used = 0;
    constexpr int ITEMS = 8;
    constexpr int CHUNK = 512 * ITEMS;

    for (int base = 0; base < n; base += CHUNK) {
        int t_start = base + tid * ITEMS;
        uint16_t local_k[ITEMS];
        int local_gt = 0, local_eq = 0;
        if (t_start + ITEMS <= n) {
            *reinterpret_cast<uint4*>(local_k) = *reinterpret_cast<const uint4*>(smem_keys + t_start);
            #pragma unroll
            for (int j = 0; j < ITEMS; ++j) {
                if (local_k[j] > thresh) local_gt++;
                else if (local_k[j] == thresh) local_eq++;
            }
        } else {
            #pragma unroll
            for (int j = 0; j < ITEMS; ++j) {
                int c = t_start + j;
                if (c < n) {
                    uint16_t k = smem_keys[c];
                    local_k[j] = k;
                    if (k > thresh) local_gt++;
                    else if (k == thresh) local_eq++;
                } else local_k[j] = 0;
            }
        }

        int chunk_eq_tot = 0;
        int eq_base_rank = block_excl_scan_int_512t_o3(local_eq, chunk_eq_tot, warp_tot);
        int eq_rem_global = eq_quota - eq_used;
        int eq_allowed_for_me = eq_rem_global - eq_base_rank;
        if (eq_allowed_for_me < 0) eq_allowed_for_me = 0;
        if (eq_allowed_for_me > local_eq) eq_allowed_for_me = local_eq;

        int my_accept_cnt = local_gt + eq_allowed_for_me;
        int chunk_out_tot = 0;
        int my_out_pos = block_excl_scan_int_512t_o3(my_accept_cnt, chunk_out_tot, warp_tot);

        if (my_accept_cnt > 0) {
            int wp = out_cnt + my_out_pos;
            int eq_taken = 0;
            int32_t cached_blk = (sbk == 8) ? __ldg(si_row + (t_start >> 3)) : 0;
            int32_t blk_base_pos = (sbk == 8) ? ((cached_blk - ks_base) << 3) : 0;
            #pragma unroll
            for (int j = 0; j < ITEMS; ++j) {
                int c = t_start + j;
                if (c < n) {
                    uint16_t k = local_k[j];
                    bool take = (k > thresh) || (k == thresh && eq_taken < eq_allowed_for_me);
                    if (take) {
                        if (k == thresh) eq_taken++;
                        int32_t pos = (sbk == 8)
                            ? (blk_base_pos | j)
                            : (((__ldg(si_row + (c >> sbk_shift)) - ks_base) << sbk_shift) | (c & sbk_mask));
                        dst[wp++] = pos;
                    }
                }
            }
        }
        out_cnt += chunk_out_tot;
        eq_used += (chunk_eq_tot < eq_rem_global) ? chunk_eq_tot : eq_rem_global;
        if (out_cnt >= topk) break;
    }
    for (int i = out_cnt + tid; i < topk; i += 512) dst[i] = -1;
}

// Dense v2 (512t, 8-bank warp-coalesced, 4096-chunk)
__global__ void bishe_fused_dense_topk512_smem_kernel(
    const __nv_bfloat16* __restrict__ logits,
    int64_t logits_stride,
    const int32_t* __restrict__ row_ends,
    int32_t* __restrict__ out_local,
    int64_t out_stride,
    int32_t width,
    int32_t topk
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    int32_t n = __ldg(row_ends + row);
    if (n > width) n = width;
    if (n < 0) n = 0;

    int32_t* dst = out_local + (int64_t)row * out_stride;
    if (n <= topk) {
        for (int i = tid; i < topk; i += 512) dst[i] = (i < n) ? i : -1;
        return;
    }

    extern __shared__ uint8_t dyn_smem[];
    uint32_t* hist_banks = reinterpret_cast<uint32_t*>(dyn_smem);
    uint32_t* hist_merged = hist_banks + 2048;
    uint32_t* warp_tot = hist_merged + 256;
    int* smem_res = reinterpret_cast<int*>(warp_tot + 16);
    uint16_t* smem_keys = reinterpret_cast<uint16_t*>(dyn_smem + 9344);

    #pragma unroll
    for (int i = 0; i < 4; ++i) hist_banks[tid + i * 512] = 0;
    __syncthreads();
    __syncthreads();

    uint32_t* my_bank = hist_banks + ((warp & 7) << 8);
    const __nv_bfloat16* row_ptr = logits + (int64_t)row * logits_stride;
    const int n_vec8 = n >> 3;
    const uint4* src_v = reinterpret_cast<const uint4*>(row_ptr);
    for (int vi = tid; vi < n_vec8; vi += 512) {
        uint4 v = src_v[vi];
        uint32_t ws[4] = {v.x, v.y, v.z, v.w};
        uint16_t ks[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            ks[j * 2] = bf16_to_key_o3(static_cast<uint16_t>(ws[j] & 0xFFFFu));
            ks[j * 2 + 1] = bf16_to_key_o3(static_cast<uint16_t>(ws[j] >> 16));
        }
        *reinterpret_cast<uint4*>(smem_keys + (vi << 3)) = *reinterpret_cast<const uint4*>(ks);
        #pragma unroll
        for (int j = 0; j < 8; ++j) hist_add_coalesced_o3(my_bank, ks[j] >> 8, lane);
    }
    for (int c = (n_vec8 << 3) + tid; c < n; c += 512) {
        uint16_t k = bf16_to_key_o3(__bfloat16_as_ushort(row_ptr[c]));
        smem_keys[c] = k;
        hist_add_coalesced_o3(my_bank, k >> 8, lane);
    }
    __syncthreads();

    if (tid < 256) {
        uint32_t s = 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) s += hist_banks[(k << 8) + tid];
        hist_merged[tid] = s;
    }
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 4; ++i) hist_banks[tid + i * 512] = 0;
    __syncthreads();

    int b_hi = 0, gt_hi = 0;
    find_thresh_256_512t_o3(hist_merged, topk, b_hi, gt_hi, warp_tot, smem_res);

    const uint4* smem_v = reinterpret_cast<const uint4*>(smem_keys);
    for (int vi = tid; vi < n_vec8; vi += 512) {
        uint4 v = smem_v[vi];
        uint32_t ws[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint16_t k0 = static_cast<uint16_t>(ws[j] & 0xFFFFu);
            uint16_t k1 = static_cast<uint16_t>(ws[j] >> 16);
            if ((k0 >> 8) == (uint16_t)b_hi) hist_add_coalesced_o3(my_bank, k0 & 0xFFu, lane);
            if ((k1 >> 8) == (uint16_t)b_hi) hist_add_coalesced_o3(my_bank, k1 & 0xFFu, lane);
        }
    }
    for (int c = (n_vec8 << 3) + tid; c < n; c += 512) {
        uint16_t k = smem_keys[c];
        if ((k >> 8) == (uint16_t)b_hi) hist_add_coalesced_o3(my_bank, k & 0xFFu, lane);
    }
    __syncthreads();

    if (tid < 256) {
        uint32_t s = 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) s += hist_banks[(k << 8) + tid];
        hist_merged[tid] = s;
    }
    __syncthreads();

    int b_lo = 0, gt_lo = 0;
    find_thresh_256_512t_o3(hist_merged, topk - gt_hi, b_lo, gt_lo, warp_tot, smem_res);
    const uint16_t thresh = static_cast<uint16_t>((b_hi << 8) | b_lo);
    const int eq_quota = topk - (gt_hi + gt_lo);

    int out_cnt = 0, eq_used = 0;
    constexpr int ITEMS = 8;
    constexpr int CHUNK = 512 * ITEMS;
    for (int base = 0; base < n; base += CHUNK) {
        int t_start = base + tid * ITEMS;
        uint16_t local_k[ITEMS];
        int local_gt = 0, local_eq = 0;
        if (t_start + ITEMS <= n) {
            *reinterpret_cast<uint4*>(local_k) = *reinterpret_cast<const uint4*>(smem_keys + t_start);
            #pragma unroll
            for (int j = 0; j < ITEMS; ++j) {
                if (local_k[j] > thresh) local_gt++;
                else if (local_k[j] == thresh) local_eq++;
            }
        } else {
            #pragma unroll
            for (int j = 0; j < ITEMS; ++j) {
                int c = t_start + j;
                if (c < n) {
                    uint16_t k = smem_keys[c];
                    local_k[j] = k;
                    if (k > thresh) local_gt++;
                    else if (k == thresh) local_eq++;
                } else local_k[j] = 0;
            }
        }
        int chunk_eq_tot = 0;
        int eq_base_rank = block_excl_scan_int_512t_o3(local_eq, chunk_eq_tot, warp_tot);
        int eq_rem_global = eq_quota - eq_used;
        int eq_allowed_for_me = eq_rem_global - eq_base_rank;
        if (eq_allowed_for_me < 0) eq_allowed_for_me = 0;
        if (eq_allowed_for_me > local_eq) eq_allowed_for_me = local_eq;
        int my_accept_cnt = local_gt + eq_allowed_for_me;
        int chunk_out_tot = 0;
        int my_out_pos = block_excl_scan_int_512t_o3(my_accept_cnt, chunk_out_tot, warp_tot);
        if (my_accept_cnt > 0) {
            int wp = out_cnt + my_out_pos;
            int eq_taken = 0;
            #pragma unroll
            for (int j = 0; j < ITEMS; ++j) {
                int c = t_start + j;
                if (c < n) {
                    uint16_t k = local_k[j];
                    if (k > thresh) dst[wp++] = c;
                    else if (k == thresh && eq_taken < eq_allowed_for_me) { dst[wp++] = c; eq_taken++; }
                }
            }
        }
        out_cnt += chunk_out_tot;
        eq_used += (chunk_eq_tot < eq_rem_global) ? chunk_eq_tot : eq_rem_global;
        if (out_cnt >= topk) break;
    }
    for (int i = out_cnt + tid; i < topk; i += 512) dst[i] = -1;
}

extern "C" {

void bishe_init_opt3_smem() {
    cudaFuncSetAttribute(
        bishe_fused_sparse_topk512_remap_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        196608
    );
    cudaFuncSetAttribute(
        bishe_fused_dense_topk512_smem_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        196608
    );
}

int bishe_fused_sparse_topk512_remap(
    const void* logits_bf16, int64_t logits_stride,
    const int32_t* end_arr,
    const int32_t* sparse_indices, int64_t si_stride,
    const int32_t* row_ks, int64_t ks_stride,
    int32_t* out_local, int64_t out_local_stride,
    int32_t rows, int32_t width, int32_t sbk, int32_t topk,
    cudaStream_t stream
) {
    if (rows <= 0) return 0;
    size_t smem_bytes = 9344 + (size_t)width * sizeof(uint16_t);
    if (smem_bytes > 196608) return -1;
    bishe_fused_sparse_topk512_remap_kernel<<<rows, 512, smem_bytes, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(logits_bf16), logits_stride,
        end_arr, sparse_indices, si_stride, row_ks, ks_stride,
        out_local, out_local_stride, width, sbk, topk
    );
    return 0;
}

int bishe_fused_dense_topk512(
    const void* logits_bf16, int64_t logits_stride,
    const int32_t* row_ends,
    int32_t* out_local, int64_t out_stride,
    int32_t rows, int32_t width, int32_t topk,
    cudaStream_t stream
) {
    if (rows <= 0) return 0;
    size_t smem_bytes = 9344 + (size_t)width * sizeof(uint16_t);
    if (smem_bytes > 196608) return -1;
    bishe_fused_dense_topk512_smem_kernel<<<rows, 512, smem_bytes, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(logits_bf16), logits_stride,
        row_ends, out_local, out_stride, width, topk
    );
    return 0;
}

} // extern "C"
