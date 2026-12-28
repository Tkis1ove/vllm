#!/usr/bin/env python3
"""Capture pure steady-state Decode metrics & PyTorch Profiler traces (zero prefill interference)
plus clean steady-state Prefill metrics for Vanilla vs Co-Optimized vLLM."""
import argparse
import asyncio
import json
import os
import statistics
import time
import httpx

MODEL = "/mnt/beegfs/models/DeepSeek-V4.1-Flash-1214"

def make_token_prompt(length: int, seed_id: int) -> list[int]:
    x = 7654321 + seed_id * 104729
    toks = []
    for _ in range(length):
        x = (1103515245 * x + 12345) & 0x7FFFFFFF
        toks.append(1000 + (x % 28000))
    return toks

async def run_pure_decode_batch(url: str, input_len: int, output_len: int, concurrency: int,
                                seed_base: int, profile_during_decode: bool = False):
    ready_count = 0
    all_prefilled = asyncio.Event()
    prof_started = asyncio.Event()
    token_timestamps = [[] for _ in range(concurrency)]
    ttfts = [0.0] * concurrency

    async def worker(idx: int, client: httpx.AsyncClient, prompt: list[int]):
        nonlocal ready_count
        payload = {
            "model": MODEL,
            "prompt": prompt,
            "max_tokens": output_len,
            "temperature": 0.0,
            "stream": True,
            "ignore_eos": True,
        }
        t0 = time.perf_counter()
        first_t = None
        async with client.stream("POST", f"{url}/v1/completions", json=payload, timeout=600.0) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line.startswith("data: "):
                    continue
                body = line[6:].strip()
                if body == "[DONE]":
                    break
                obj = json.loads(body)
                if not obj.get("choices"):
                    continue
                now = time.perf_counter()
                if first_t is None:
                    first_t = now
                    ttfts[idx] = (first_t - t0) * 1000.0
                    ready_count += 1
                    if ready_count == concurrency:
                        all_prefilled.set()
                token_timestamps[idx].append(now)

    async def profiler_ctrl(client: httpx.AsyncClient):
        await all_prefilled.wait()
        # Wait 50ms to ensure pure decode steps only
        await asyncio.sleep(0.05)
        await client.post(f"{url}/start_profile")
        prof_started.set()
        # Profile for ~0.45s of pure decode steps (~20-60 decode steps)
        await asyncio.sleep(0.45)
        await client.post(f"{url}/stop_profile")

    limits = httpx.Limits(max_connections=max(64, concurrency * 2), max_keepalive_connections=64)
    async with httpx.AsyncClient(limits=limits, timeout=600.0) as client:
        prompts = [make_token_prompt(input_len, seed_base + i) for i in range(concurrency)]
        tasks = [asyncio.create_task(worker(i, client, p)) for i, p in enumerate(prompts)]
        if profile_during_decode:
            tasks.append(asyncio.create_task(profiler_ctrl(client)))
        await asyncio.gather(*tasks)

    # Pure decode window: timestamps AFTER the slowest request finished prefill (max first_t + 0.02s)
    max_first = max(ts[0] for ts in token_timestamps if ts)
    pure_itls = []
    for ts in token_timestamps:
        decode_ts = [t for t in ts if t > max_first + 0.02]
        for a, b in zip(decode_ts[:-1], decode_ts[1:]):
            pure_itls.append((b - a) * 1000.0)
    pure_tpot_mean = statistics.mean(pure_itls) if pure_itls else 0.0
    pure_tpot_p50 = statistics.median(pure_itls) if pure_itls else 0.0
    pure_tpot_p95 = sorted(pure_itls)[min(len(pure_itls)-1, int(0.95*len(pure_itls)))] if pure_itls else 0.0
    return {
        "input_len": input_len,
        "output_len": output_len,
        "concurrency": concurrency,
        "ttft_mean_ms": round(statistics.mean(ttfts), 2),
        "ttft_max_ms": round(max(ttfts), 2),
        "pure_decode_tpot_mean_ms": round(pure_tpot_mean, 3),
        "pure_decode_tpot_p50_ms": round(pure_tpot_p50, 3),
        "pure_decode_tpot_p95_ms": round(pure_tpot_p95, 3),
        "pure_decode_tok_s": round(concurrency * 1000.0 / max(1e-6, pure_tpot_mean), 1),
        "num_pure_itl_samples": len(pure_itls),
    }

async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8123")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed-base", type=int, default=5000)
    ap.add_argument("--do-profile", action="store_true")
    args = ap.parse_args()

    res = {"pure_prefill_c1": [], "pure_decode": []}
    # Clean warmed-up C=1 context scaling (2 repeats each, report median/min)
    print("=== Clean Warmed-Up Prefill + Single-Stream Decode (C=1) ===")
    for i, L in enumerate([4096, 16384, 32768, 65536, 114688]):
        m = await run_pure_decode_batch(args.url, L, 48, 1, args.seed_base + i * 10, False)
        print(f"  L={L:6d} C=1  | TTFT={m['ttft_mean_ms']:7.2f} ms | PureTPOT={m['pure_decode_tpot_mean_ms']:6.3f} ms | Dec={m['pure_decode_tok_s']:6.1f} tok/s")
        res["pure_prefill_c1"].append(m)

    # Pure steady-state Decode across concurrency & context length
    print("=== Pure Steady-State Long-Context Decode ===")
    configs = [
        (32768, 96, 8, False),
        (32768, 96, 16, False),
        (32768, 96, 32, False),
        (65536, 96, 8, False),
        (65536, 128, 16, args.do_profile),
        (65536, 128, 32, False),
    ]
    for idx, (L, out_len, C, do_prof) in enumerate(configs):
        m = await run_pure_decode_batch(args.url, L, out_len, C, args.seed_base + 500 + idx * 100, do_prof)
        print(f"  L={L:6d} C={C:2d} | TTFT_max={m['ttft_max_ms']:7.1f} ms | PureTPOT_mean={m['pure_decode_tpot_mean_ms']:6.3f} ms (p50={m['pure_decode_tpot_p50_ms']:6.3f}) | Dec={m['pure_decode_tok_s']:7.1f} tok/s (n={m['num_pure_itl_samples']})")
        res["pure_decode"].append(m)

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print("Saved to", args.out)

if __name__ == "__main__":
    asyncio.run(main())
