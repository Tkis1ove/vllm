#!/usr/bin/env python3
"""Apply sparse_coopt/vllm_0.36.0_sparse_coopt.patch cleanly onto an installed
or checked-out upstream vLLM v0.36.0 tree (zero hardcoded paths).

Usage:
    python3 sparse_coopt/apply_vllm_patch.py [--target /path/to/vllm_repo_or_site_packages]
"""
import argparse
import os
import subprocess
import sys


def resolve_target_root(explicit: str | None) -> str:
    if explicit:
        return os.path.abspath(explicit)
    env_p = os.environ.get("VLLM_TARGET_ROOT")
    if env_p:
        return os.path.abspath(env_p)
    import vllm
    # parent of vllm/__init__.py (matches patch paths vllm/...)
    return os.path.dirname(os.path.dirname(os.path.abspath(vllm.__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default=None, help="Parent directory containing `vllm/` package")
    ap.add_argument("--check", action="store_true", help="Dry-run check only")
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    patch_file = os.path.join(here, "vllm_0.36.0_sparse_coopt.patch")
    assert os.path.exists(patch_file), f"Patch file not found: {patch_file}"

    target = resolve_target_root(args.target)
    cmd = ["git", "apply", "--directory=."]
    if args.check:
        cmd.append("--check")
    cmd.append(patch_file)
    print(f"Applying {os.path.basename(patch_file)} in {target} ...")
    subprocess.check_call(cmd, cwd=target)

    if not args.check:
        for rel in [
            "vllm/model_executor/kernels/attention/dsa/bishe_coopt_ops.py",
            "vllm/model_executor/kernels/attention/dsa/candidate_blocks.py",
            "vllm/model_executor/kernels/attention/dsa/sparse_mqa_logits.py",
            "vllm/model_executor/layers/sparse_mqa_indexer.py",
            "vllm/models/deepseek_v41/nvidia/flash_mla_mega_attn.py",
        ]:
            subprocess.check_call([sys.executable, "-m", "py_compile", os.path.join(target, rel)])
        print("All 5 patched/added vLLM Python files compiled cleanly!")


if __name__ == "__main__":
    main()
