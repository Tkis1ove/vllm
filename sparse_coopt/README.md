# Sparse Attention Co-Optimization in Open-Source vLLM (`v0.36.0`)

**《稀疏注意力中 Indexer、Top-k 与 Attention 的协同优化》** — 西南石油大学计算机与软件学院本科毕业设计（论文）完整工程实现。

本分支 (`feat/sparse-attention-coopt`) 基于官方纯开源 **`vllm-project/vllm` `v0.36.0`** (`770a0d5eab`)，面向 552B 参数的 **DeepSeek-V4.1-Flash** 动态稀疏注意力大模型与 **4× NVIDIA B300 (`sm_103a`, TP=4)**，采用原生 **CUDA C++17** 实现了“零共享内存抢占（Zero-SMEM-Carving）”的四级跨阶段协同优化（`Opt-1`–`Opt-4`），并以仅 **4 个上游文件（`+148 / -13` 行）** 的最小侵入式补丁无缝集成，100% 兼容 `FULL_AND_PIECEWISE` CUDA Graph。

![四级协同优化总体架构](figures/fig3_coopt_architecture.png)

---

## 1. 核心优化架构（`VLLM_BISHE_COOPT = 0 | 1 | 2 | 3 | 4`）

| 消融档位 | 环境变量 | 启用模块 | 核心优化机制 |
| :---: | :---: | :--- | :--- |
| **Vanilla** | `VLLM_BISHE_COOPT=0` | 上游开源 `vllm==0.36.0` | 官方默认 `FLASHMLA_MEGA_ATTN_DSV41` + `nvfp4_ds_mla` + FP8 Indexer + DeepSelect |
| **Opt-1** | `VLLM_BISHE_COOPT=1` | 跨层 KV 槽位缓存 + Prefill 零填充融合 | Decode 槽位翻译 `38 → 8` 次/步 (`int4` 向量化)；Prefill 单趟零填充 + 跨层缓存 (`76 → 8` 次/块，**4.01×** 加速) |
| **Opt-2** | `VLLM_BISHE_COOPT=2` | + L20 多 CTA 硬件 BF16 块极值降维 | `grid=(rows, 8)` + `uint4` 128-bit + `__hmax2` SIMD，输出 1024B 对齐 BF16 直通高速 BF16 DeepSelect (**2.70×–2.87×**) |
| **Opt-3 (推荐)** | **`VLLM_BISHE_COOPT=3`** | + L24–36 融合重映射直出物理 KV 槽位 | 单核融合坐标重映射与分页槽位翻译，配合 `is_decode` 守卫免除 `fill_(-1)`，Decode 槽位核降至 `4` 次/步 |
| **Opt-4** | `VLLM_BISHE_COOPT=4` | + 2 KB SMEM 512 物理槽位双调升序排序 | 仅占 2 KB SMEM（零 L1 挤压），实证评估有序槽位对下游 `SwapAB` 注意力 L2 局部性权衡 |

---

## 2. 仓库改动与目录结构

- **上游 vLLM 最小侵入集成（4 文件修改 + 1 个内置零拷贝 ABI 模块）**：
  - `vllm/models/deepseek_v41/nvidia/flash_mla_mega_attn.py`：Opt-1a/1b 跨层槽位与 Prefill 合并缓存、Opt-3 槽位上下文发布、Opt-4 排序开关转发
  - `vllm/model_executor/kernels/attention/dsa/candidate_blocks.py`：Opt-2 L20 1024B 对齐 BF16 块极值与原生 BF16 Top-2048 路径
  - `vllm/model_executor/kernels/attention/dsa/sparse_mqa_logits.py`：Opt-3 `is_decode` 混合步安全守卫与融合直出物理槽位
  - `vllm/model_executor/layers/sparse_mqa_indexer.py`：Opt-3 纯解码深层跳过冗余 `topk_indices_buffer.fill_(-1)`
  - `vllm/model_executor/kernels/attention/dsa/bishe_coopt_ops.py`：零拷贝 `ctypes` ABI 桥接与静态 CUDA Graph 缓冲管理
- **独立 CUDA C++ 源码、评测与实验数据 (`sparse_coopt/`)**：
  - `sparse_coopt/csrc/`：`opt1_rearrange.cu`、`opt2_candidate.cu`、`opt3_fused_remap_slots.cu`（含历史原型参考 `opt3_topk512.cu`）
  - `sparse_coopt/build.sh`：一键编译 `libvllm_sparse_coopt.so`（默认 `ARCH=sm_103a`）
  - `sparse_coopt/tests/`：逐位等价性校验 (`test_coopt_kernels.py`)、CUDA Graph 算子微基准 (`test_v3_cudagraph_bench.py`)、Nsight Compute 入口 (`bench_ncu_targets.py`)
  - `sparse_coopt/benchmarks/`：4×B300 端到端服务启动、4K–112K 纯稳态解码压测、NIAH-32K/64K 精度测试与 PyTorch Profiler 聚合脚本
  - `sparse_coopt/results/`：五档消融汇总 JSON (`final_ablation_summary.json`)、微基准 JSON (`cudagraph_microbench_v3.json`)、`ncu` 硬件计数器 CSV (`ncu_v3_coopt.csv`)
  - `sparse_coopt/figures/`：全部 9 幅 300-DPI 论文级高清图表

---

## 3. 快速编译与复现

```bash
# 1. 编译 SM103 CUDA C++ 动态共享库 (支持通过 ARCH=sm_100a 等覆盖架构)
bash sparse_coopt/build.sh

# 2. 启动 4xB300 (TP=4) 开源 vLLM 服务并选择消融档位 (0=Vanilla, 3=推荐最优)
export VLLM_BISHE_COOPT=3
bash sparse_coopt/benchmarks/launch_vllm.sh coopt3_v3

# 3. 运行单卡 CUDA Graph 算子微基准与逐位正确性测试
python3 sparse_coopt/tests/test_v3_cudagraph_bench.py

# 4. 一键运行单档完整 4K-112K 端到端评测 + NIAH-32K/64K + PyTorch Profiler
bash sparse_coopt/benchmarks/run_one_level.sh 3 coopt3_v3 41
```

---

## 4. 核心实测结果（4× NVIDIA B300, DeepSeek-V4.1-Flash 552B）

| 评估指标 | Vanilla (`COOPT=0`) | Opt-1~3 推荐 (`COOPT=3`) | Opt-1~4 (`COOPT=4`) | 净提升 (`C3 vs C0`) |
| :--- | :---: | :---: | :---: | :---: |
| **C=1 稳态 Decode TPOT (`4K–112K`)** | `4.349–4.460 ms` | **`3.773–3.877 ms`** (`258–265 tok/s`) | `4.192–4.495 ms` | **`-11.7% ~ -15.4%`** |
| **64K C=32 稳态总吞吐 / p50 TPOT** | `5,907.7 tok/s` (`5.504 ms`) | **`6,198.6 tok/s` (`5.241 ms`)** | `6,092.9 tok/s` (`5.325 ms`) | **`+4.9%` 吞吐 / `-4.8%` 延迟** |
| **112K C=8 中位 TPOT (p50)** | `5.474 ms` | **`5.163 ms`** (`1,533.7 tok/s`) | `5.256 ms` | **`-5.7%`** |
| **Decode 64K C=16 重排 / 非 Attn** | `111.8 / 344.7 us` (`82` 启动) | **`47.5 / 261.8 us` (`44` 启动)** | `58.4 / 273.8 us` (`44` 启动) | **`-57.5%` 重排 / `-24.1%` 非Attn** |
| **Decode 112K C=8 重排 / 非 Attn** | `106.6 / 328.2 us` (`82` 启动) | **`50.7 / 268.1 us` (`44` 启动)** | `58.5 / 276.6 us` (`44` 启动) | **`-52.4%` 重排 / `-18.3%` 非Attn** |
| **Prefill 64K 索引合并 + 清零** | `4.92 ms` (`915` 启动) | **`1.23 ms` (`343` 启动)** | `1.23 ms` (`343` 启动) | **`4.01×` 加速 (`-75.0%` 耗时)** |
| **NIAH-32K / NIAH-64K 精确召回** | `32K: 100% PASS` | **`32K & 64K: 100% PASS`** | **`32K & 64K: 100% PASS`** | **逐词元数值 100% 无损** |

![端到端 552B 解码性能](figures/fig5_e2e_decode_scaling.png)
![PyTorch Profiler 五档消融与 Opt-4 权衡](figures/fig6_ablation_profiler_pipeline.png)
![B300 Nsight Compute 硬件微架构对比](figures/fig8_ncu_microarch.png)
