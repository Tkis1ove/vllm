#!/usr/bin/env python3
"""End-to-End Open-Source vLLM Benchmark & Profiler for DeepSeek-V4.1-Flash.
Measures TTFT, TPOT/ITL, Throughput, Peak VRAM, Greedy Correctness (incl. NIAH),
and captures separated Prefill & Decode PyTorch Profiler traces via /start_profile."""
import argparse
import asyncio
import json
import os
import statistics
import subprocess
import time
import httpx

MODEL = "/mnt/beegfs/models/DeepSeek-V4.1-Flash-1214"

def get_gpu_mem_gib():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
        text=True
    )
    vals = []
    for line in out.strip().splitlines():
        idx, mb = [x.strip() for x in line.split(",")]
        if int(idx) in (0, 1, 2, 3):
            vals.append(round(float(mb) / 1024.0, 2))
    return vals

def make_token_prompt(length: int, seed_id: int = 0) -> list[int]:
    # Deterministic non-repeating pseudo-random token IDs in safe vocab range [1000, 30000)
    # Unique prefix per seed_id disables prefix caching so real prefill & indexer compute runs!
    x = 1234567 + seed_id * 99991
    toks = []
    for i in range(length):
        x = (1103515245 * x + 12345) & 0x7FFFFFFF
        toks.append(1000 + (x % 28000))
    return toks

async def send_one(client: httpx.AsyncClient, url: str, prompt, max_tokens: int, ignore_eos: bool = True):
    payload = {
        "model": MODEL,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "ignore_eos": ignore_eos,
    }
    t0 = time.perf_counter()
    first_t = None
    token_times = []
    chunks_text = []
    async with client.stream("POST", f"{url}/v1/completions", json=payload, timeout=600.0) as resp:
        resp.raise_for_status()
        async for line in resp.aiter_lines():
            if not line.startswith("data: "):
                continue
            body = line[6:].strip()
            if body == "[DONE]":
                break
            obj = json.loads(body)
            ch = obj.get("choices", [])
            if not ch:
                continue
            txt = ch[0].get("text", "")
            if txt != "" or first_t is None:
                now = time.perf_counter()
                if first_t is None:
                    first_t = now
                token_times.append(now)
                chunks_text.append(txt)
    t_end = time.perf_counter()
    ttft_ms = ((first_t or t_end) - t0) * 1000.0
    n_tok = max(1, len(token_times))
    tpot_ms = ((t_end - (first_t or t0)) * 1000.0 / max(1, n_tok - 1)) if n_tok > 1 else 0.0
    return {
        "ttft_ms": ttft_ms,
        "tpot_ms": tpot_ms,
        "e2e_ms": (t_end - t0) * 1000.0,
        "n_tokens": n_tok,
        "text": "".join(chunks_text),
    }

async def run_batch(url: str, input_len: int, output_len: int, concurrency: int, run_tag: int):
    limits = httpx.Limits(max_connections=max(64, concurrency * 2), max_keepalive_connections=64)
    async with httpx.AsyncClient(limits=limits) as client:
        prompts = [make_token_prompt(input_len, seed_id=run_tag * 1000 + i) for i in range(concurrency)]
        t_wall0 = time.perf_counter()
        results = await asyncio.gather(*[
            send_one(client, url, p, output_len, ignore_eos=True) for p in prompts
        ])
        t_wall = time.perf_counter() - t_wall0
    ttfts = [r["ttft_ms"] for r in results]
    tpots = [r["tpot_ms"] for r in results]
    total_out = sum(r["n_tokens"] for r in results)
    total_in = input_len * concurrency
    return {
        "input_len": input_len,
        "output_len": output_len,
        "concurrency": concurrency,
        "wall_s": round(t_wall, 4),
        "ttft_mean_ms": round(statistics.mean(ttfts), 2),
        "ttft_p50_ms": round(statistics.median(ttfts), 2),
        "ttft_p95_ms": round(sorted(ttfts)[min(len(ttfts)-1, int(0.95*len(ttfts)))], 2),
        "tpot_mean_ms": round(statistics.mean(tpots), 3),
        "tpot_p50_ms": round(statistics.median(tpots), 3),
        "tpot_p95_ms": round(sorted(tpots)[min(len(tpots)-1, int(0.95*len(tpots)))], 3),
        "prefill_tok_s": round(total_in / max(1e-6, statistics.mean(ttfts) / 1000.0), 1),
        "decode_agg_tok_s": round(total_out / max(1e-6, t_wall), 1),
        "decode_steady_tok_s": round(concurrency * 1000.0 / max(1e-6, statistics.mean(tpots)), 1),
        "vram_gib_per_gpu": get_gpu_mem_gib(),
    }

async def run_accuracy_suite(url: str):
    prompts = [
        ("math_1", "Solve step by step and give the final integer answer: If a train travels at 85 km/h for 2.4 hours and then 110 km/h for 1.5 hours, what is the total distance in kilometers? Answer:"),
        ("code_1", "Write a concise Python function `top_k_indices(scores, k)` that returns the sorted indices of the k largest elements without mutating the input.\n```python\n"),
        ("logic_1", "Three boxes are labeled Apples, Oranges, and Mixed. Every label is wrong. You pick one fruit from the Mixed box and it is an apple. What is in each box? Answer concisely:"),
    ]
    # Add 32K Needle-in-a-Haystack test
    filler = "The quick brown fox jumps over the lazy dog in a peaceful valley while researchers study sparse attention mechanisms across long contexts. "
    haystack_a = filler * 600
    needle = "\n[CRITICAL RECORD] The secret verification passcode for Southwest Petroleum University thesis project #2026-DSA is: ALPHA-7392-BLACKWELL.\n"
    haystack_b = filler * 600
    niah_prompt = haystack_a + needle + haystack_b + "\nQuestion: What is the exact secret verification passcode mentioned in the CRITICAL RECORD above? Answer only with the passcode:"
    prompts.append(("niah_32k", niah_prompt))

    out = {}
    async with httpx.AsyncClient() as client:
        for name, p in prompts:
            r = await send_one(client, url, p, 64, ignore_eos=False)
            out[name] = {
                "ttft_ms": round(r["ttft_ms"], 2),
                "tpot_ms": round(r["tpot_ms"], 3),
                "text": r["text"],
            }
    return out

async def profile_workload(url: str, label: str, input_len: int, output_len: int, concurrency: int, run_tag: int):
    async with httpx.AsyncClient(timeout=120.0) as client:
        r1 = await client.post(f"{url}/start_profile")
        print(f"[Profile {label}] start_profile -> {r1.status_code}")
    res = await run_batch(url, input_len, output_len, concurrency, run_tag)
    async with httpx.AsyncClient(timeout=120.0) as client:
        r2 = await client.post(f"{url}/stop_profile")
        print(f"[Profile {label}] stop_profile -> {r2.status_code}")
    return res

async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8123")
    ap.add_argument("--out", required=True)
    ap.add_argument("--do-profile", action="store_true")
    ap.add_argument("--tag-offset", type=int, default=1)
    args = ap.parse_args()

    # Warmup
    print("Warming up server...")
    await run_batch(args.url, 1024, 16, 2, run_tag=900 + args.tag_offset)

    results = {"url": args.url, "sweeps": {}, "accuracy": {}, "profiled": {}}

    # 1. Context-length sweep (C=1, output=64) -> TTFT & single-stream TPOT scaling
    print("=== Sweep 1: Context Length Scaling (C=1, out=64) ===")
    ctx_list = [4096, 16384, 32768, 65536, 114688]
    results["sweeps"]["context_scaling_c1"] = []
    for idx, L in enumerate(ctx_list):
        m = await run_batch(args.url, L, 64, 1, run_tag=args.tag_offset * 100 + idx)
        print(f"  L={L:6d} C=1 | TTFT={m['ttft_mean_ms']:8.1f} ms | TPOT={m['tpot_mean_ms']:6.2f} ms | Prefill={m['prefill_tok_s']:8.1f} tok/s | DecSteady={m['decode_steady_tok_s']:6.1f} tok/s")
        results["sweeps"]["context_scaling_c1"].append(m)

    # 2. Concurrency sweep at 32K (C=1, 8, 16, 32, out=64)
    print("=== Sweep 2: Concurrency Scaling at 32K (out=64) ===")
    results["sweeps"]["concurrency_32k"] = []
    for idx, C in enumerate([1, 8, 16, 32]):
        m = await run_batch(args.url, 32768, 64, C, run_tag=args.tag_offset * 100 + 20 + idx)
        print(f"  L=32768 C={C:2d} | TTFT_p50={m['ttft_p50_ms']:8.1f} ms | TPOT_mean={m['tpot_mean_ms']:6.2f} ms | DecSteady={m['decode_steady_tok_s']:7.1f} tok/s")
        results["sweeps"]["concurrency_32k"].append(m)

    # 3. Concurrency sweep at 64K (C=1, 8, 16, out=64)
    print("=== Sweep 3: Concurrency Scaling at 64K (out=64) ===")
    results["sweeps"]["concurrency_64k"] = []
    for idx, C in enumerate([1, 8, 16]):
        m = await run_batch(args.url, 65536, 64, C, run_tag=args.tag_offset * 100 + 40 + idx)
        print(f"  L=65536 C={C:2d} | TTFT_p50={m['ttft_p50_ms']:8.1f} ms | TPOT_mean={m['tpot_mean_ms']:6.2f} ms | DecSteady={m['decode_steady_tok_s']:7.1f} tok/s")
        results["sweeps"]["concurrency_64k"].append(m)

    # 4. Accuracy & NIAH check
    print("=== Accuracy & NIAH-32K Check ===")
    results["accuracy"] = await run_accuracy_suite(args.url)
    for k, v in results["accuracy"].items():
        print(f"  [{k}] {v['text'].strip()[:100]}")

    # 5. Optional profiling
    if args.do_profile:
        print("=== Capturing Torch Profiler Trace (Prefill 64K + Decode B=16@64K) ===")
        results["profiled"]["prefill_64k_c1"] = await profile_workload(args.url, "prefill_64k", 65536, 4, 1, run_tag=args.tag_offset * 100 + 80)
        await asyncio.sleep(2.0)
        results["profiled"]["decode_64k_c16"] = await profile_workload(args.url, "decode_64k_c16", 65536, 20, 16, run_tag=args.tag_offset * 100 + 85)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print("Saved results to", args.out)

if __name__ == "__main__":
    asyncio.run(main())
