# Sparse Attention Auxiliary Pipeline Co-Optimization for Open-Source vLLM (v0.36.0)

> **100% Single-Source Auto-Generated from Verified Locked-Clock `results_v4/` Artifacts**
>
> Target model: **DeepSeek-V4.1-Flash (552B + 196B Engram CPU offload, CSA2 / Hierarchical Sparse Indexer)**
> Base framework: Official PyPI **`vllm==0.36.0`** (base commit `770a0d5eab`, modified **4 existing files `+162/-13` LOC** + added **1 built-in 259-LOC bridge module** `vllm/model_executor/kernels/attention/dsa/bishe_coopt_ops.py`)
> Hardware: **4× NVIDIA B300 (`sm_103a`, 267.69 GiB HBM3e/GPU, TP=4, SM clock locked at 2032 MHz, `--no-enable-prefix-caching`)**
> CUDA compilation: `nvcc -O3 -std=c++17 -arch=sm_103a -Xcompiler -fPIC -shared` (**NO `--use_fast_math`**)

## 1. Scope & Method Overview

All custom auxiliary CUDA kernels use a **low-SMEM design** (`1.0–1.1 KiB` for Opt-1/2/3, `3.1 KiB` for Opt-4 sorting). Note that in Opt-2, our low-SMEM predecessor unlocks upstream multi-CTA `topk_select_bf16_normal` which itself allocates `217,088 B` (`212 KiB`, `cfg=228 KiB`, vs `181 KiB` for FP32) and retains upstream `_expand_candidates_kernel`. Our custom `bishe_expand_sort_candidates_2048_kernel` (`~8 KiB` SMEM) is slower than upstream (`0.78×`) and is kept strictly as an **unintegrated exploratory prototype**.

| Level | `VLLM_BISHE_COOPT` | Active Production Components | Numerical Semantics | Production Status |
|---|---:|---|---|---|
| Vanilla | `0` | Pure upstream `vllm==0.36.0` | Baseline reference | Baseline |
| Opt-1 | `1` | **Opt-1a**: Cross-layer Decode KV-slot cache (`38→8` launches/step) + `int4` kernel (`1.1 KiB`)<br>**Opt-1b**: Target-layer Prefill zero-fill combine + 5-tuple cache (`640→80` target launches) | Bit-exact (`torch.equal`) | Integrated |
| Opt-1+2 | `2` | + **Opt-2**: L20 multi-CTA `uint4`/`__hmax2` BF16 block-max (`1.0 KiB`) unlocking upstream BF16 DeepSelect Top-2048 (`212 KiB`); upstream `_expand_candidates` retained | Exact BF16 score multiset (`16/16`, `8/8`; boundary ties only) | Integrated |
| **Opt-1~3** | **`3`** | + **Opt-3**: L24/28/32/36 fused remap + direct paged KV-slot output (`8→4` standalone slot launches) + skip `4× fill_(-1)` with `is_decode` guard | Bit-exact (`torch.equal`) | **Integrated (candidate full-aux config; Opt-1 alone gets most E2E gain)** |
| Opt-1~4 | `4` | + **Opt-4**: 256-thread `3.1 KiB` SMEM 512-slot ascending Bitonic Sort | Exact multiset, ascending | Optional switch (micro-level net negative; 5-trial E2E indistinguishable from C3) |

## 2. Reproducible Verification & One-Click Build

```bash
# 1. Build libvllm_sparse_coopt.so (NO --use_fast_math)
bash sparse_coopt/build.sh

# 2. Run portable unit tests (all_passed=True, incl. 5-step CUDA Graph mutation & mixed-step isolation)
python3 sparse_coopt/tests/test_coopt_kernels.py --out sparse_coopt/results_v4/unit_test_results.json

# 3. Run 10-trial locked-clock CUDA Graph microbenchmark (Production vs Exploratory Prototype)
python3 sparse_coopt/tests/test_v3_cudagraph_bench.py --trials 10 --out sparse_coopt/results_v4/cudagraph_microbench_v4.json

# 4. Run full one-click reproduction (set BISHE_MODEL_PATH for 4-GPU 5-tier ablation)
export BISHE_MODEL_PATH=/path/to/DeepSeek-V4.1-Flash
bash sparse_coopt/reproduce.sh

# 5. Recompute per-layer PDL timestamp forensics (JSON + CSV) from Chrome traces
python3 sparse_coopt/benchmarks/analyze_pdl_overlap.py --results-dir sparse_coopt/results_v4
```

## 3. Single-GPU B300 10-Trial Locked-Clock CUDA Graph Microbenchmark

| Benchmark Case | Path / Scope | Upstream (us) | Co-Opt (us) | Speedup | Verified Correctness |
|---|---|---:|---:|---:|---|
| Opt-1a Decode Slots (B=16, 38×→8×) | Production / step (1× in parens) | 49.59 (1.30/call) | 16.30 (2.04/call) | 3.04× | Bit-exact (wins by cutting 38→8 launches) |
| Opt-1b Prefill Combine (Q=4096, 1×) | Production / single call | 7.62±0.02 | 5.55±0.02 | 1.37× | Bit-exact (`6.52×` per 38→8 chunk) |
| Opt-2 L20 (B=16, 64K) Block+Top2048 | Production / select-only | 8.97 | 7.16 | 1.25× | overlap=1.000, score-exact 16/16 |
| Opt-2 L20 (B=8, 112K) Block+Top2048 | Production / select-only | 17.21 | 8.38 | 2.05× | overlap=0.9937 (min 0.9893), score-exact 8/8 |
| Opt-2 L20 (B=16, 112K) Block+Top2048 | Production / select-only | 17.70 | 8.47 | 2.09× | overlap=0.9935 (min 0.9868), score-exact 16/16 |
| Opt-2 L20 (B=16, 112K) +Upstream Expand | Production / full stage | 26.18 | 16.32 | 1.60× | Retains upstream `_expand_candidates` |
| Opt-3 L24 Group (B=16) | Production / group | 12.01 | 7.88 | 1.52× | Bit-exact |
| Opt-4 L24 Group +Sort (B=16) | Optional / group | 12.01 | 9.55 | 1.26× | Exact multiset, sorted |
| **[Prototype, NOT in prod]** `expand_sort_2048` (112K B=16) | Exploratory only | 7.75 | 9.93 | **0.78× (slower)** | Not integrated in production |

## 4. 4×B300 (TP=4) 552B 5-Repeat Unprofiled End-to-End Results (Complete 12-Config Matrix: Exp A & Exp B)

All **12 tested configurations** for both **Exp A (Standard Online E2E)** and **Exp B (Isolated Simultaneous Pure-Decode Window)** are reported in full (`mean ± std`, locked at 2032 MHz, `--no-enable-prefix-caching`, ZERO profiler during timing). Tags (`CI-SEP` vs `BND`) indicate whether independent C0 and C3 95% Student-t CIs are fully separated (non-overlapping, not a paired test). Note that **Opt-1 (`COOPT=1`) alone captures most E2E gain**, and differences among `C1/C2/C3/C4` on many configs lie within 5-trial noise; `C3` vs `C0` is directionally positive on all 12 configs, with 95% CIs separated on C=1 Exp A 32K/64K, C=1 Exp B 32K/64K/112K, Exp B 112K/C8, and multi-C Exp A 32K/64K (while Exp A 112K/C1 and several high-C Exp B points are at boundary).

| Protocol & Config | Vanilla (C0) | Opt-1 (C1) | Opt-1+2 (C2) | Opt-1~3 (C3) | Opt-1~4 (C4) | C3 vs C0 (95% CI) |
|---|---:|---:|---:|---:|---:|---:|
| Exp A 4K C=1 TPOT (ms) | 3.810±0.042 (p50:3.795) | 3.732±0.025 (p50:3.718) | 3.765±0.032 (p50:3.763) | 3.795±0.077 (p50:3.797) | 3.790±0.041 (p50:3.789) | **-0.39%** (BND) |
| Exp B 4K C=1 TPOT (ms) | 3.795±0.024 (256 tok/s) | 3.743±0.036 (261 tok/s) | 3.751±0.027 (260 tok/s) | 3.751±0.072 (259 tok/s) | 3.795±0.070 (256 tok/s) | **-1.17%** (BND) |
| Exp A 16K C=1 TPOT (ms) | 3.823±0.007 (p50:3.823) | 3.777±0.024 (p50:3.772) | 3.768±0.019 (p50:3.763) | 3.774±0.038 (p50:3.759) | 3.769±0.006 (p50:3.766) | **-1.28%** (BND) |
| Exp B 16K C=1 TPOT (ms) | 3.817±0.006 (253 tok/s) | 3.761±0.016 (259 tok/s) | 3.744±0.016 (258 tok/s) | 3.773±0.055 (257 tok/s) | 3.758±0.004 (257 tok/s) | **-1.16%** (BND) |
| Exp A 32K C=1 TPOT (ms) | 3.856±0.031 (p50:3.845) | 3.778±0.010 (p50:3.780) | 3.787±0.012 (p50:3.787) | 3.781±0.010 (p50:3.778) | 3.790±0.006 (p50:3.788) | **-1.93%** (CI-SEP) |
| Exp B 32K C=1 TPOT (ms) | 3.849±0.041 (254 tok/s) | 3.768±0.011 (256 tok/s) | 3.775±0.008 (255 tok/s) | 3.770±0.011 (256 tok/s) | 3.783±0.013 (255 tok/s) | **-2.06%** (CI-SEP) |
| Exp A 64K C=1 TPOT (ms) | 3.871±0.007 (p50:3.875) | 3.831±0.007 (p50:3.831) | 3.794±0.006 (p50:3.794) | 3.794±0.007 (p50:3.791) | 3.812±0.009 (p50:3.815) | **-1.99%** (CI-SEP) |
| Exp B 64K C=1 TPOT (ms) | 3.858±0.007 (253 tok/s) | 3.811±0.011 (256 tok/s) | 3.782±0.008 (256 tok/s) | 3.780±0.010 (257 tok/s) | 3.794±0.008 (256 tok/s) | **-2.04%** (CI-SEP) |
| Exp A 112K C=1 TPOT (ms) | 3.959±0.173 (p50:3.878) | 3.936±0.216 (p50:3.844) | 3.949±0.294 (p50:3.822) | 3.885±0.174 (p50:3.814) | 3.902±0.183 (p50:3.817) | **-1.86%** (BND) |
| Exp B 112K C=1 TPOT (ms) | 3.863±0.005 (250 tok/s) | 3.824±0.006 (254 tok/s) | 3.801±0.013 (254 tok/s) | 3.794±0.008 (253 tok/s) | 3.805±0.006 (252 tok/s) | **-1.78%** (CI-SEP) |
| Exp A 32K C=8 TPOT (ms) | 14.453±0.048 (p50:14.432) | 14.259±0.071 (p50:14.265) | 14.246±0.061 (p50:14.237) | 14.242±0.119 (p50:14.227) | 14.260±0.092 (p50:14.240) | **-1.46%** (CI-SEP) |
| Exp B 32K C=8 TPOT (ms) | 5.175±0.059 (1531 tok/s) | 5.044±0.085 (1567 tok/s) | 5.018±0.095 (1571 tok/s) | 5.039±0.143 (1555 tok/s) | 5.028±0.100 (1568 tok/s) | **-2.62%** (BND) |
| Exp A 32K C=16 TPOT (ms) | 26.040±0.056 (p50:26.045) | 25.791±0.104 (p50:25.793) | 25.787±0.050 (p50:25.783) | 25.778±0.068 (p50:25.752) | 25.811±0.090 (p50:25.850) | **-1.01%** (CI-SEP) |
| Exp B 32K C=16 TPOT (ms) | 5.614±0.086 (2736 tok/s) | 5.537±0.179 (2750 tok/s) | 5.565±0.083 (2748 tok/s) | 5.548±0.091 (2758 tok/s) | 5.561±0.148 (2767 tok/s) | **-1.18%** (BND) |
| Exp A 32K C=32* TPOT (ms) | 46.648±0.031 (p50:46.661) | 46.237±0.059 (p50:46.224) | 46.213±0.031 (p50:46.216) | 46.200±0.049 (p50:46.196) | 46.214±0.047 (p50:46.233) | **-0.96%** (CI-SEP) |
| Exp B 32K C=32* TPOT (ms) | 7.685±0.116 (4133 tok/s) | 7.502±0.122 (4236 tok/s) | 7.464±0.130 (4265 tok/s) | 7.542±0.138 (4217 tok/s) | 7.507±0.103 (4238 tok/s) | **-1.86%** (BND) |
| Exp A 64K C=8 TPOT (ms) | 24.606±0.071 (p50:24.610) | 24.354±0.088 (p50:24.378) | 24.339±0.051 (p50:24.327) | 24.342±0.025 (p50:24.337) | 24.320±0.052 (p50:24.344) | **-1.07%** (CI-SEP) |
| Exp B 64K C=8 TPOT (ms) | 5.203±0.091 (1497 tok/s) | 5.074±0.101 (1534 tok/s) | 5.090±0.036 (1549 tok/s) | 5.063±0.056 (1553 tok/s) | 5.031±0.045 (1559 tok/s) | **-2.68%** (BND) |
| Exp A 64K C=16* TPOT (ms) | 45.483±0.020 (p50:45.489) | 45.075±0.044 (p50:45.097) | 45.025±0.045 (p50:45.012) | 45.011±0.043 (p50:45.024) | 45.032±0.030 (p50:45.019) | **-1.04%** (CI-SEP) |
| Exp B 64K C=16* TPOT (ms) | 5.867±0.111 (2695 tok/s) | 5.562±0.071 (2850 tok/s) | 5.703±0.073 (2778 tok/s) | 5.642±0.087 (2809 tok/s) | 5.580±0.132 (2832 tok/s) | **-3.82%** (BND) |
| Exp A 64K C=32* TPOT (ms) | 59.460±0.041 (p50:59.445) | 58.951±0.063 (p50:58.975) | 58.919±0.069 (p50:58.908) | 58.943±0.040 (p50:58.944) | 58.940±0.052 (p50:58.957) | **-0.87%** (CI-SEP) |
| Exp B 64K C=32* TPOT (ms) | 7.685±0.070 (4126 tok/s) | 7.509±0.098 (4233 tok/s) | 7.535±0.107 (4217 tok/s) | 7.444±0.169 (4268 tok/s) | 7.421±0.190 (4289 tok/s) | **-3.13%** (BND) |
| Exp A 112K C=8* TPOT (ms) | 41.496±2.913 (p50:40.210) | 41.123±2.885 (p50:39.863) | 41.088±2.873 (p50:39.831) | 41.134±3.046 (p50:39.798) | 41.069±2.864 (p50:39.805) | **-0.87%** (BND) |
| Exp B 112K C=8* TPOT (ms) | 5.344±0.094 (1482 tok/s) | 5.182±0.102 (1530 tok/s) | 5.176±0.103 (1536 tok/s) | 5.155±0.043 (1541 tok/s) | 5.231±0.093 (1520 tok/s) | **-3.53%** (CI-SEP) |

> `*` marks the four high-concurrency configurations (32K/C32, 64K/C16, 64K/C32, 112K/C8). For these, Exp B rows use extended-output pure-decode captures (`highc_pure_decode_5trials.json`, 6,800–13,440 simultaneous ITL samples/config), while Exp A rows remain from the standard online scan. Exp A `112K C=1` (`std=0.173 ms`) and `112K C=8` (`std=2.913 ms`) reflect a single-trial long-prefill scheduling tail spike present across all 5 levels (while medians and Exp B stay tight: `std=0.005–0.013 ms` across C0..C4 at `112K C=1`).

## 5. Isolated PyTorch Profiler Breakdown & Blackwell SM103 PDL Overlap Forensics

| Workload & Level | SwapAB (us) | SWA (us) | AttnAll (us) | Indexer (us) | TopK (us) | Rearr (us) | NonAttn (us) | SparsePipe (us) | Launches (Tot/NonA) | 30-Cons PDL Wall (us) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64K C16 Vanilla (COOPT=0) | 352.6 | 20.7 | 373.3 | 127.8 | 99.1 | 111.7 | 338.6 | 711.9 | 122/82 | 361.8 |
| 64K C16 Opt-1 (COOPT=1) | 376.0 | 20.5 | 396.5 | 128.7 | 101.8 | 50.7 | 281.2 | 677.7 | 92/52 | 260.8 |
| 64K C16 Opt-1+2 (COOPT=2) | 376.4 | 20.5 | 396.9 | 129.6 | 83.3 | 50.3 | 263.2 | 660.1 | 92/52 | 260.8 |
| 64K C16 Opt-1~3 (COOPT=3) | 377.0 | 20.5 | 397.5 | 128.8 | 82.0 | 46.5 | 257.3 | 654.8 | 84/44 | 261.3 |
| 64K C16 Opt-1~4 (COOPT=4) | 374.4 | 20.5 | 394.8 | 131.4 | 81.7 | 59.0 | 272.1 | 666.9 | 84/44 | 259.5 |
| 64K C32 Vanilla (COOPT=0) | 352.8 | 20.7 | 373.5 | 129.3 | 99.2 | 111.8 | 340.4 | 713.9 | 122/82 | 362.0 |
| 64K C32 Opt-1 (COOPT=1) | 376.3 | 20.6 | 396.9 | 129.2 | 102.2 | 50.7 | 282.1 | 679.0 | 92/52 | 260.8 |
| 64K C32 Opt-1+2 (COOPT=2) | 376.2 | 20.6 | 396.8 | 130.0 | 83.2 | 50.8 | 264.0 | 660.8 | 92/52 | 260.9 |
| 64K C32 Opt-1~3 (COOPT=3) | 377.1 | 20.6 | 397.7 | 129.0 | 82.1 | 46.8 | 257.8 | 655.5 | 84/44 | 261.5 |
| 64K C32 Opt-1~4 (COOPT=4) | 373.7 | 20.6 | 394.2 | 128.2 | 82.0 | 59.1 | 269.4 | 663.6 | 84/44 | 258.8 |
| 112K C8 Vanilla (COOPT=0) | 348.5 | 21.0 | 369.5 | 125.0 | 104.4 | 110.4 | 339.9 | 709.4 | 122/82 | 357.4 |
| 112K C8 Opt-1 (COOPT=1) | 372.6 | 20.7 | 393.3 | 126.8 | 107.8 | 53.2 | 287.8 | 681.1 | 92/52 | 257.7 |
| 112K C8 Opt-1+2 (COOPT=2) | 372.4 | 20.8 | 393.1 | 127.2 | 87.6 | 52.8 | 267.6 | 660.8 | 92/52 | 257.4 |
| 112K C8 Opt-1~3 (COOPT=3) | 372.4 | 20.7 | 393.1 | 126.2 | 86.5 | 49.3 | 262.0 | 655.1 | 84/44 | 257.8 |
| 112K C8 Opt-1~4 (COOPT=4) | 370.5 | 20.7 | 391.2 | 126.6 | 86.5 | 58.7 | 271.8 | 663.1 | 84/44 | 256.3 |

> **Key Micro-Architecture Finding (Why Apparent `SwapAB` Rises `+24 us`):** Per-layer Chrome Trace timestamp forensics (`benchmarks/analyze_pdl_overlap.py` → `results_v4/pdl_overlap_forensics.json` & `.csv`) show that on the 8 index-source layers, `SwapAB` is virtually unchanged (`9.20 → 9.25 us`, `gap≈+0.04 us`). On the **30 consumer layers** where Opt-1a removes `_compute_global_topk`, `SwapAB` directly follows `QNormRope` with a negative timestamp gap (`gap ≈ -1.39 us`), which is **highly consistent with Blackwell Programmatic Dependent Launch (PDL) overlap**: apparent `SwapAB` self-duration rises by `+24 us`, while critical-path wall time `QNormRope.end → SwapAB.end` drops from `361.8 → 261.3 us` (`-100.5 us/step`). Note: this is timing-level forensic evidence (not CUPTI/PTX PDL event attributes); raw compressed `.pt.trace.json.gz` files are excluded from Git due to size, so `pdl_overlap_forensics.csv` contains per-trace summaries and full recomputation requires re-capturing 4-GPU traces via `reproduce.sh`.

## 6. NVTX-Scoped Cold-L2 Nsight Compute (`ncu 13.0`) Hardware Counters

| Case | Kernel | Dur (us) | L2 Hit | L1/TEX Hit | Warp Occ | Regs | SMEM Alloc / Cfg |
|---|---|---:|---:|---:|---:|---:|---:|
| Opt-1a Ref | `_compute_global_topk_indices_and_l` | 6.88 | 15.2% | 64.1% | 6.0% | 31 | 1,152 B / 32 KiB |
| Opt-1a CoOpt | `void bishe_compute_global_topk_slo` | 9.34 | 27.7% | 64.1% | 5.8% | 32 | 1,152 B / 32 KiB |
| Opt-1b Ref Fill | `vectorized_elementwise_kernel` | 6.94 | 0.2% | 0.0% | 57.8% | 16 | 1,024 B / 32 KiB |
| Opt-1b Ref Triton | `kernel` | 16.61 | 0.7% | 0.8% | 10.8% | 32 | 1,024 B / 32 KiB |
| Opt-1b CoOpt ZeroFill | `bishe_combine_topk_swa_zero_fill_k` | 14.46 | 0.7% | 9.9% | 75.2% | 22 | 1,024 B / 32 KiB |
| Opt-2 Ref Block (112K) | `_block_scores_kernel` | 8.64 | 1.1% | 84.8% | 8.8% | 24 | 1,024 B / 32 KiB |
| Opt-2 CoOpt Block (112K) | `bishe_block_max_bf16_split_kernel` | 10.59 | 5.9% | 3.6% | 12.3% | 22 | 1,024 B / 32 KiB |
| Opt-2 Ref FP32 Top2048 | `topk_kernel` | 43.30 | 42.2% | 2.6% | 12.6% | 72 | 185,344 B / 196 KiB |
| Opt-2 Upstream BF16 Top2048 | `topk_kernel` | 14.66 | 47.5% | 5.5% | 24.1% | 63 | 217,088 B / 228 KiB |
| Opt-3 Ref Fill | `vectorized_elementwise_kernel` | 4.86 | 24.0% | 0.0% | 6.3% | 16 | 1,024 B / 32 KiB |
| Opt-3 Ref Remap | `_sparse_topk_remap_kernel` | 6.78 | 12.0% | 43.9% | 5.4% | 24 | 1,024 B / 32 KiB |
| Opt-3 Ref Slots | `_compute_global_topk_indices_and_l` | 5.76 | 17.1% | 46.9% | 6.0% | 31 | 1,152 B / 32 KiB |
| Opt-3 CoOpt Fused | `void bishe_fused_remap_and_kv_slot` | 9.44 | 28.0% | 51.8% | 6.2% | 32 | 1,152 B / 32 KiB |
| Opt-4 CoOpt Fused+Sort | `void bishe_fused_remap_and_kv_slot` | 13.47 | 19.4% | 9.6% | 12.0% | 31 | 3,200 B / 64 KiB |

## 7. Chat-Template Accuracy & Multi-Depth NIAH (`/v1/chat/completions`, `T=0`)

| Level | NIAH-32K (2 seeds × 5 depths) | NIAH-64K (2 seeds × 5 depths) | Math (20) | Code Pass@1 (10) | Logic (5) |
|---|---:|---:|---:|---:|---:|
| Vanilla (COOPT=0) | 10/10 | 10/10 | 20/20 | 8/10 | 5/5 |
| Opt-1 (COOPT=1) | 10/10 | 10/10 | 20/20 | 8/10 | 5/5 |
| Opt-1+2 (COOPT=2) | 10/10 | 10/10 | 20/20 | 8/10 | 5/5 |
| Opt-1~3 (COOPT=3) | 10/10 | 10/10 | 20/20 | 8/10 | 5/5 |
| Opt-1~4 (COOPT=4) | 10/10 | 10/10 | 20/20 | 8/10 | 5/5 |

## 8. Negative Findings & Known Limitations

1. **Single-CTA high-SMEM radix Top-512 prototype (`archive_legacy/opt3_topk512.cu`)**: Underperformed upstream multi-CTA BF16 DeepSelect under CUDA Graph (`25.5 us` vs `~6.5 us`); archived and excluded from build.
2. **Exploratory `expand_sort_candidates_2048_cuda` prototype**: Slower than upstream `_expand_candidates_kernel` (`9.93 us` vs `7.76 us`, `0.78×`); not integrated into production.
3. **Opt-4 512-slot Bitonic Sort**: At the profiler/micro-architecture level, it saves `1.9–3.4 us/step` on 38-layer `SwapAB` at a `+9.4–12.5 us/step` sorting cost (net negative); in 5-trial E2E timing, differences between `COOPT=4` and `COOPT=3` are tiny, mixed-direction, and statistically indistinguishable. Combining micro-level net cost and added complexity, it is kept off by default.
4. **Modest Full-Model E2E Gain on 552B MoE**: Auxiliary sparse-pipeline stages account for ~5%–9% of full 552B step wall time, so auxiliary-only E2E mean latency reductions across our 12 configs span `~0.4%–3.8%` (mostly `1%–3%`), with Opt-1 alone capturing most of the E2E gain.

## 9. Verified Artifacts Included (`sparse_coopt/results_v4/`)

- `unit_test_results.json`, `cudagraph_microbench_v4.json`, `ncu_v4_coopt.csv`, `ncu_v4_parsed.json`, `pdl_overlap_forensics.json`, `pdl_overlap_forensics.csv`, `master_v4_summary.json`, per-level `clean_timing_5trials.json`, `highc_pure_decode_5trials.json`, `accuracy_chat_v4.json`, `pip_freeze.txt`, `gpu_info.csv`.
