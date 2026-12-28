# Archived Legacy Prototypes & Superseded v3 Artifacts

This directory retains historical prototypes and superseded v3 scripts/data for full research transparency. **None of these files are compiled by `sparse_coopt/build.sh` or used in the final v4 thesis/README results:**

- `opt3_topk512.cu`: Early single-CTA high-SMEM (42–192 KiB) BF16 radix Top-512 prototype. Measured at 25.5 us/call under vLLM CUDA Graph (vs ~6.5 us for upstream multi-CTA BF16 DeepSelect), proving why high-SMEM single-CTA radix selection underperforms under CUDA Graph on B300 (148 SMs).
- `v3_legacy_benchmarks/` & `v3_legacy_results/`: Early unlocked-clock / mixed-profiler v3 scripts and summaries that exposed the profiler-contamination and dynamic-clock drift artifacts resolved in the clock-locked (2032 MHz), unprofiled 5-repeat `results_v4/` suite.
