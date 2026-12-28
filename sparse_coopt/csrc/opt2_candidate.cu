#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

// ============================================================================
// Opt-2a (v3 Multi-CTA Hardware BF16 __hmax2 Block-Max, 0 Dynamic SMEM!):
// Launches grid=(rows, 8) -> saturates B300 SMs!
// Keeps block scores natively in BF16 (half HBM traffic + unlocks 4.5x faster
// DeepSelect BF16 6.5us kernel instead of upstream's slow 28.5us FP32 kernel!)
// ============================================================================
__global__ void bishe_block_max_bf16_split_kernel(
    const __nv_bfloat16* __restrict__ logits,
    int64_t stride_row,
    const int32_t* __restrict__ row_ks, // nullable
    int64_t stride_ks,
    const int32_t* __restrict__ row_ke,
    int64_t stride_ke,
    __nv_bfloat16* __restrict__ scores_bf16,
    int64_t scores_stride,
    int32_t* __restrict__ valid_blocks_out,
    int32_t width,
    int32_t row_repeat
) {
    const int row = blockIdx.x;
    const int split_id = blockIdx.y;
    const int num_splits = gridDim.y;
    const int tid = threadIdx.x; // 256 threads

    const int32_t start = (row_ks != nullptr) ? __ldg(row_ks + (row / row_repeat) * stride_ks) : 0;
    const int32_t end = __ldg(row_ke + (row / row_repeat) * stride_ke);
    const int32_t col_end = (end < width) ? end : width;
    const int32_t valid_len = (col_end > start) ? (col_end - start) : 0;
    const int32_t num_valid = (valid_len + 7) >> 3;

    if (split_id == 0 && tid == 0) {
        valid_blocks_out[row] = num_valid;
    }

    const int32_t pinned_block = (end > start) ? ((end - start - 1) >> 3) : -1;
    const __nv_bfloat16* row_ptr = logits + (int64_t)row * stride_row;
    __nv_bfloat16* out_ptr = scores_bf16 + (int64_t)row * scores_stride;
    const bool aligned_start = (((uintptr_t)(row_ptr + start)) & 15) == 0;

    const __nv_bfloat16 pos_inf = __ushort_as_bfloat16(0x7F80u);
    const __nv_bfloat16 neg_inf = __ushort_as_bfloat16(0xFF80u);

    const int global_tid = split_id * 256 + tid;
    const int total_threads = num_splits * 256;

    for (int b = global_tid; b < num_valid; b += total_threads) {
        __nv_bfloat16 res;
        if (b == pinned_block) {
            res = pos_inf;
        } else {
            const int32_t c0 = start + (b << 3);
            if (aligned_start && (c0 + 8 <= col_end)) {
                // Single 128-bit coalesced load = 8 BF16 elements = 4 __nv_bfloat162 pairs!
                uint4 v = *reinterpret_cast<const uint4*>(row_ptr + c0);
                __nv_bfloat162 p0 = *reinterpret_cast<const __nv_bfloat162*>(&v.x);
                __nv_bfloat162 p1 = *reinterpret_cast<const __nv_bfloat162*>(&v.y);
                __nv_bfloat162 p2 = *reinterpret_cast<const __nv_bfloat162*>(&v.z);
                __nv_bfloat162 p3 = *reinterpret_cast<const __nv_bfloat162*>(&v.w);
                // Hardware BF16 SIMD __hmax2 (4 instructions total!)
                __nv_bfloat162 m01 = __hmax2(p0, p1);
                __nv_bfloat162 m23 = __hmax2(p2, p3);
                __nv_bfloat162 m = __hmax2(m01, m23);
                res = __hmax(__low2bfloat16(m), __high2bfloat16(m));
                // Check NaN -> pin to +inf (matches upstream _block_scores_kernel)
                uint16_t u = __bfloat16_as_ushort(res);
                if ((u & 0x7FFFu) > 0x7F80u) res = pos_inf;
            } else {
                res = neg_inf;
                bool has_nan = false;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int32_t c = c0 + j;
                    if (c < col_end) {
                        __nv_bfloat16 x = row_ptr[c];
                        uint16_t u = __bfloat16_as_ushort(x);
                        if ((u & 0x7FFFu) > 0x7F80u) has_nan = true;
                        else res = __hmax(res, x);
                    }
                }
                if (has_nan) res = pos_inf;
            }
        }
        out_ptr[b] = res;
    }
}

// ============================================================================
// Opt-2b (v3 Fast CUDA SMEM Bitonic Sort & Expand, 8 KB static SMEM!):
// Replaces Triton _expand_candidates_kernel (8.4 us tl.sort) with a 2.5 us
// pure CUDA 1024-thread in-SMEM Bitonic Sort + filter + anchor + pad + end!
// Works on UNSORTED candidate_blocks [rows, 2048] from DeepSelect BF16!
// ============================================================================
__global__ void bishe_expand_sort_candidates_2048_kernel(
    const int32_t* __restrict__ cand,
    int64_t cand_stride,
    const int32_t* __restrict__ row_ks,
    int64_t ks_stride,
    const int32_t* __restrict__ row_ke,
    int64_t ke_stride,
    int32_t* __restrict__ sparse_indices,
    int64_t si_stride,
    int32_t* __restrict__ end_out,
    int64_t end_stride,
    int32_t SBK
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x; // 1024 threads -> 2 elements each = 2048!

    const int32_t ks = __ldg(row_ks + row * ks_stride);
    const int32_t ke = __ldg(row_ke + row * ke_stride);
    const int32_t kv_len = (ke > ks) ? (ke - ks) : 0;
    const int32_t max_block = (kv_len + SBK - 1) / SBK;
    const int32_t ks_base = ks / SBK;

    const int32_t* src = cand + (int64_t)row * cand_stride;
    int32_t* dst = sparse_indices + (int64_t)row * si_stride;

    __shared__ int32_t smem[2048];
    __shared__ int32_t s_nvalid;

    // Load 2048 candidate block IDs, filtering invalid to INT32_MAX
    int32_t c0 = __ldg(src + tid);
    int32_t c1 = __ldg(src + tid + 1024);
    bool v0 = (c0 >= 0 && c0 < max_block);
    bool v1 = (c1 >= 0 && c1 < max_block);
    smem[tid] = v0 ? c0 : 0x7FFFFFFF;
    smem[tid + 1024] = v1 ? c1 : 0x7FFFFFFF;

    // Count valid blocks across 1024 threads using warp reduction
    int my_v = (int)v0 + (int)v1;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) my_v += __shfl_down_sync(0xffffffff, my_v, off);
    __shared__ int warp_cnts[32];
    if ((tid & 31) == 0) warp_cnts[tid >> 5] = my_v;
    __syncthreads();
    if (tid < 32) {
        int wc = warp_cnts[tid];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) wc += __shfl_down_sync(0xffffffff, wc, off);
        if (tid == 0) s_nvalid = wc;
    }
    __syncthreads();

    // 1024-thread Bitonic Sort over 2048 ints in 8 KB SMEM
    // Use register compare-exchange + warp __shfl_xor_sync for inner stages j <= 16 (zero __syncthreads!)
    for (int k = 2; k <= 2048; k <<= 1) {
        for (int j = k >> 1; j >= 32; j >>= 1) {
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
        // Inner stages j = min(k>>1, 16) down to 1: each warp sorts two contiguous 32-elem chunks in registers!
        int j_start = (k >> 1) < 16 ? (k >> 1) : 16;
        const int lane = tid & 31;
        const int warp = tid >> 5; // 0..31 -> covers 2048 = 64 chunks of 32 (2 chunks per warp!)
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int base = (warp * 2 + p) * 32;
            int idx = base + lane;
            int32_t val = smem[idx];
            bool asc = ((idx & k) == 0);
            for (int j = j_start; j > 0; j >>= 1) {
                int32_t other = __shfl_xor_sync(0xffffffff, val, j);
                bool keep_min = ((lane & j) == 0) == asc;
                val = keep_min ? ((val < other) ? val : other) : ((val > other) ? val : other);
            }
            smem[idx] = val;
        }
        __syncthreads();
    }

    const int32_t nvalid = s_nvalid;
    const int32_t last_rel = (nvalid > 0) ? smem[nvalid - 1] : 0;
    const int32_t pad_val = last_rel + ks_base;

    if (tid == 0) {
        int32_t last_start = last_rel * SBK + ks;
        int32_t fill = ke - last_start;
        if (fill < 1) fill = 1;
        if (fill > SBK) fill = SBK;
        end_out[row * end_stride] = (nvalid > 0) ? ((nvalid - 1) * SBK + fill) : 0;
    }

    // Coalesced write of all 2048 sorted sparse_indices
    int32_t o0 = (tid < nvalid) ? (smem[tid] + ks_base) : pad_val;
    int32_t o1 = (tid + 1024 < nvalid) ? (smem[tid + 1024] + ks_base) : pad_val;
    dst[tid] = o0;
    dst[tid + 1024] = o1;
}

extern "C" {

void bishe_block_max_bf16_split(
    const void* logits_bf16, int64_t stride_row,
    const int32_t* row_ks, int64_t stride_ks,
    const int32_t* row_ke, int64_t stride_ke,
    void* scores_bf16, int64_t scores_stride,
    int32_t* valid_blocks_out,
    int32_t rows, int32_t width, int32_t row_repeat,
    cudaStream_t stream
) {
    if (rows <= 0) return;
    // Choose split count to saturate B300's 148 SMs!
    int splits = (rows <= 16) ? 8 : ((rows <= 64) ? 4 : 1);
    dim3 grid(rows, splits);
    bishe_block_max_bf16_split_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(logits_bf16), stride_row,
        row_ks, stride_ks, row_ke, stride_ke,
        reinterpret_cast<__nv_bfloat16*>(scores_bf16), scores_stride,
        valid_blocks_out, width, row_repeat
    );
}

void bishe_expand_sort_candidates_2048(
    const int32_t* cand, int64_t cand_stride,
    const int32_t* row_ks, int64_t ks_stride,
    const int32_t* row_ke, int64_t ke_stride,
    int32_t* sparse_indices, int64_t si_stride,
    int32_t* end_out, int64_t end_stride,
    int32_t rows, int32_t SBK,
    cudaStream_t stream
) {
    if (rows <= 0) return;
    bishe_expand_sort_candidates_2048_kernel<<<rows, 1024, 0, stream>>>(
        cand, cand_stride, row_ks, ks_stride, row_ke, ke_stride,
        sparse_indices, si_stride, end_out, end_stride, SBK
    );
}

} // extern "C"
