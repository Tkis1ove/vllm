#!/usr/bin/env python3
"""Rigorous v4 End-to-End Evaluation Suite for Open-Source vLLM 0.36.0 (DeepSeek-V4.1-Flash).
Strictly separates:
  - Experiment A: Standard Online E2E Service (5 repeats, NO profiler)
  - Experiment B: Isolated Pure Steady-State Decode Window (5 repeats, NO profiler)
  - Experiment D: Multi-Depth NIAH (10x 32K + 10x 64K) + 20 Math + 10 Code Pass@1 + 5 Logic (max_tokens=512)
  - Experiment C: Dedicated PyTorch Profiler Trace Capture (run LAST, strictly isolated from timing!)
Zero hardcoded absolute paths; all config via CLI args / env vars.
"""
import argparse
import asyncio
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
import httpx

DEFAULT_MODEL = os.environ.get("BISHE_MODEL_PATH", "/path/to/DeepSeek-V4.1-Flash")


def ci95(vals: list[float]) -> float:
    if len(vals) < 2:
        return 0.0
    # Student-t 95% critical values for df=1..15 (exact, no scipy needed)
    t_crit = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447,
              7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}.get(len(vals) - 1, 1.96)
    return t_crit * statistics.stdev(vals) / math.sqrt(len(vals))


def summarize_trials(vals: list[float]) -> dict:
    s = sorted(vals)
    return {
        "n": len(vals),
        "raw": [round(v, 4) for v in vals],
        "mean": round(statistics.mean(vals), 4),
        "std": round(statistics.stdev(vals), 4) if len(vals) > 1 else 0.0,
        "ci95": round(ci95(vals), 4),
        "median": round(statistics.median(vals), 4),
        "min": round(s[0], 4),
        "max": round(s[-1], 4),
    }


def make_token_prompt(length: int, seed_id: int) -> list[int]:
    x = (1357913 + seed_id * 104729) & 0x7FFFFFFF
    toks = []
    for _ in range(length):
        x = (1103515245 * x + 12345) & 0x7FFFFFFF
        toks.append(1000 + (x % 28000))
    return toks


async def run_batch_once(
    url: str,
    model: str,
    input_len: int,
    output_len: int,
    concurrency: int,
    seed_base: int,
    profile_mode: str = "none",  # "none" | "prefill" | "pure_decode"
):
    ready_count = 0
    all_prefilled = asyncio.Event()
    token_timestamps = [[] for _ in range(concurrency)]
    ttfts = [0.0] * concurrency
    e2e_tpots = [0.0] * concurrency

    async def worker(idx: int, client: httpx.AsyncClient, prompt: list[int]):
        nonlocal ready_count
        payload = {
            "model": model,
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
        t_end = time.perf_counter()
        n_tok = len(token_timestamps[idx])
        if first_t is not None and n_tok > 1:
            e2e_tpots[idx] = (t_end - first_t) * 1000.0 / (n_tok - 1)

    async def profiler_ctrl(client: httpx.AsyncClient):
        if profile_mode == "prefill":
            await client.post(f"{url}/start_profile")
            await all_prefilled.wait()
            await asyncio.sleep(0.05)
            await client.post(f"{url}/stop_profile")
        elif profile_mode == "pure_decode":
            await all_prefilled.wait()
            await asyncio.sleep(0.10)  # 100 ms cushion after slowest prefill
            await client.post(f"{url}/start_profile")
            await asyncio.sleep(0.45)
            await client.post(f"{url}/stop_profile")

    limits = httpx.Limits(max_connections=max(64, concurrency * 2), max_keepalive_connections=64)
    prompts = [make_token_prompt(input_len, seed_base + i) for i in range(concurrency)]
    async with httpx.AsyncClient(limits=limits, timeout=600.0) as client:
        t_wall0 = time.perf_counter()
        tasks = [asyncio.create_task(worker(i, client, p)) for i, p in enumerate(prompts)]
        if profile_mode != "none":
            tasks.append(asyncio.create_task(profiler_ctrl(client)))
        await asyncio.gather(*tasks)
        wall_s = time.perf_counter() - t_wall0

    total_out = sum(len(ts) for ts in token_timestamps)

    # Experiment B strict barrier-isolated pure steady-state decode window:
    # Strictly AFTER max(first_t) + 0.05s AND BEFORE min(last_t) - 0.02s so ALL C requests decode simultaneously
    valid_ts = [ts for ts in token_timestamps if len(ts) >= 2]
    max_first = max(ts[0] for ts in valid_ts)
    min_last = min(ts[-1] for ts in valid_ts)
    win_start = max_first + 0.05
    win_end = min_last - 0.02

    pure_itls = []
    win_toks = 0
    for ts in valid_ts:
        w = [t for t in ts if win_start < t < win_end]
        if len(w) >= 2:
            win_toks += len(w) - 1
            for a, b in zip(w[:-1], w[1:]):
                pure_itls.append((b - a) * 1000.0)

    win_dur = max(1e-6, win_end - win_start) if win_end > win_start else 0.0
    if pure_itls:
        s_itl = sorted(pure_itls)
        p_med = statistics.median(s_itl)
        p_p95 = s_itl[min(len(s_itl) - 1, int(0.95 * len(s_itl)))]
        p_mean = statistics.mean(s_itl)
        # Pre-defined anomaly check: >3x median (reported alongside raw, never silently dropped!)
        outliers = [x for x in s_itl if x > 3.0 * p_med]
        trimmed = [x for x in s_itl if x <= 3.0 * p_med]
        p_mean_trim = statistics.mean(trimmed) if trimmed else p_mean
        win_tok_s = win_toks / win_dur if win_dur > 0 else 0.0
    else:
        p_med = p_p95 = p_mean = p_mean_trim = win_tok_s = 0.0
        outliers = []

    s_e2e = sorted(e2e_tpots)
    return {
        "input_len": input_len,
        "output_len": output_len,
        "concurrency": concurrency,
        "wall_s": round(wall_s, 4),
        "ttft_mean_ms": round(statistics.mean(ttfts), 2),
        "ttft_p50_ms": round(statistics.median(ttfts), 2),
        "ttft_max_ms": round(max(ttfts), 2),
        # Experiment A: Standard Online E2E
        "e2e_tpot_mean_ms": round(statistics.mean(e2e_tpots), 4),
        "e2e_tpot_p50_ms": round(statistics.median(e2e_tpots), 4),
        "e2e_tpot_p95_ms": round(s_e2e[min(len(s_e2e) - 1, int(0.95 * len(s_e2e)))], 4),
        "e2e_agg_out_tok_s": round(total_out / max(1e-6, wall_s), 2),
        # Experiment B: Strictly Isolated Pure Steady-State Decode Window
        "pure_tpot_mean_ms": round(p_mean, 4),
        "pure_tpot_mean_trimmed_ms": round(p_mean_trim, 4),
        "pure_tpot_p50_ms": round(p_med, 4),
        "pure_tpot_p95_ms": round(p_p95, 4),
        "pure_window_measured_tok_s": round(win_tok_s, 2),
        "pure_itl_samples": len(pure_itls),
        "pure_outlier_count_gt3x_med": len(outliers),
    }


# =============================================================================
# Experiment D: Real Accuracy & Multi-Depth NIAH Benchmarks (max_tokens=512)
# =============================================================================
MATH_PROBLEMS = [
    ("A train travels at 85 km/h for 3 hours and then at 110 km/h for 2 hours. What is the total distance traveled in km? Put your final numeric answer inside \\boxed{}.", 475),
    ("A store sells notebooks for $4 each and pens for $1.50 each. If Maya buys 7 notebooks and 8 pens, how many dollars does she spend in total? Put your final numeric answer inside \\boxed{}.", 40),
    ("There are 36 students in a class. Two-thirds of them own a laptop, and half of the laptop owners also own a tablet. How many students own both a laptop and a tablet? Put your final numeric answer inside \\boxed{}.", 12),
    ("A rectangle has a perimeter of 54 cm and its length is twice its width. What is the area of the rectangle in square cm? Put your final numeric answer inside \\boxed{}.", 162),
    ("A factory produces 240 widgets per hour. After an upgrade, production increases by 25%. How many widgets does it produce in 6 hours? Put your final numeric answer inside \\boxed{}.", 1800),
    ("Liam had 180 marbles. He gave 15% of them to his brother and then lost 19 marbles. How many marbles does he have left? Put your final numeric answer inside \\boxed{}.", 134),
    ("Five consecutive odd integers sum to 135. What is the largest of these five integers? Put your final numeric answer inside \\boxed{}.", 31),
    ("A tank holds 600 liters of water. Pipe A fills it at 25 L/min while Pipe B drains it at 10 L/min. Starting empty, how many minutes does it take to fill the tank? Put your final numeric answer inside \\boxed{}.", 40),
    ("An item originally costs $250. It is discounted by 20% and then a 10% sales tax is applied to the discounted price. What is the final price in dollars? Put your final numeric answer inside \\boxed{}.", 220),
    ("A bakery bakes 14 trays of muffins with 12 muffins per tray. If 19 muffins are damaged and the rest are packed into boxes of 5, how many full boxes can be packed? Put your final numeric answer inside \\boxed{}.", 29),
    ("What is the sum of all integers from 1 to 50 inclusive? Put your final numeric answer inside \\boxed{}.", 1275),
    ("Two cyclists start 150 km apart and ride toward each other at 18 km/h and 12 km/h. After how many hours do they meet? Put your final numeric answer inside \\boxed{}.", 5),
    ("A GPU cluster has 8 nodes with 4 GPUs per node. Each GPU has 256 GB of memory. What is the total GPU memory in TB (where 1 TB = 1024 GB)? Put your final numeric answer inside \\boxed{}.", 8),
    ("If 3x + 7 = 43, what is the value of 5x - 9? Put your final numeric answer inside \\boxed{}.", 51),
    ("A bookshelf has 4 shelves. The top shelf has 18 books, and each lower shelf has 5 more books than the shelf directly above it. How many books are on the bookshelf in total? Put your final numeric answer inside \\boxed{}.", 102),
    ("A car uses 7 liters of fuel per 100 km. How many liters of fuel are needed for a 450 km trip? Put your final numeric answer inside \\boxed{}.", 31.5),
    ("In a tournament, 12 teams play every other team exactly once. How many total games are played? Put your final numeric answer inside \\boxed{}.", 66),
    ("A worker earns $28 per hour for the first 40 hours and $42 per hour for overtime. If she works 47 hours in a week, what is her total pay in dollars? Put your final numeric answer inside \\boxed{}.", 1414),
    ("A cube has a total surface area of 294 square cm. What is the volume of the cube in cubic cm? Put your final numeric answer inside \\boxed{}.", 343),
    ("If a sequence starts at 3 and each term is 2 more than twice the previous term (a_1=3, a_{n}=2*a_{n-1}+2), what is the 5th term a_5? Put your final numeric answer inside \\boxed{}.", 78),
]

CODE_PROBLEMS = [
    ("top_k_indices", "Write a Python function `top_k_indices(scores, k)` that returns a list of indices of the `k` largest elements in `scores` sorted in descending order of score (tie-break by smaller index). Return only Python code inside ```python ... ```.",
     "assert top_k_indices([3, 1, 4, 1, 5, 9], 3) == [5, 4, 2]\nassert top_k_indices([2, 2, 1], 2) == [0, 1]"),
    ("merge_intervals", "Write a Python function `merge_intervals(intervals)` that merges all overlapping `[start, end]` intervals and returns them sorted by start. Return only Python code inside ```python ... ```.",
     "assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]\nassert merge_intervals([[1,4],[4,5]]) == [[1,5]]"),
    ("is_valid_parens", "Write a Python function `is_valid_parens(s)` that returns True if brackets `()[]{}` in string `s` are properly balanced, else False. Return only Python code inside ```python ... ```.",
     "assert is_valid_parens('({[]})') is True\nassert is_valid_parens('([)]') is False\nassert is_valid_parens('') is True"),
    ("two_sum", "Write a Python function `two_sum(nums, target)` returning a list `[i, j]` (`i < j`) of indices such that `nums[i] + nums[j] == target`. Return only Python code inside ```python ... ```.",
     "assert two_sum([2, 7, 11, 15], 9) == [0, 1]\nassert two_sum([3, 2, 4], 6) == [1, 2]"),
    ("longest_unique_sub", "Write a Python function `longest_unique_sub(s)` returning the length of the longest substring without repeating characters. Return only Python code inside ```python ... ```.",
     "assert longest_unique_sub('abcabcbb') == 3\nassert longest_unique_sub('bbbbb') == 1\nassert longest_unique_sub('pwwkew') == 3"),
    ("kth_largest", "Write a Python function `kth_largest(nums, k)` returning the k-th largest element (1-indexed) in `nums`. Return only Python code inside ```python ... ```.",
     "assert kth_largest([3,2,1,5,6,4], 2) == 5\nassert kth_largest([3,2,3,1,2,4,5,5,6], 4) == 4"),
    ("binary_search_first", "Write a Python function `binary_search_first(arr, target)` returning the leftmost index of `target` in sorted list `arr`, or -1 if absent. Return only Python code inside ```python ... ```.",
     "assert binary_search_first([1,2,2,2,3], 2) == 1\nassert binary_search_first([1,3,5], 4) == -1"),
    ("gcd_list", "Write a Python function `gcd_list(nums)` returning the greatest common divisor of all positive integers in non-empty list `nums`. Return only Python code inside ```python ... ```.",
     "assert gcd_list([24, 36, 60]) == 12\nassert gcd_list([7, 13]) == 1"),
    ("rle_encode", "Write a Python function `rle_encode(s)` that performs run-length encoding returning a list of `(char, count)` tuples for consecutive runs. Return only Python code inside ```python ... ```.",
     "assert rle_encode('aaabbc') == [('a',3),('b',2),('c',1)]\nassert rle_encode('') == []"),
    ("spiral_order", "Write a Python function `spiral_order(matrix)` returning all elements of a 2D matrix in clockwise spiral order. Return only Python code inside ```python ... ```.",
     "assert spiral_order([[1,2,3],[4,5,6],[7,8,9]]) == [1,2,3,6,9,8,7,4]\nassert spiral_order([[1,2],[3,4]]) == [1,2,4,3]"),
]

LOGIC_PROBLEMS = [
    ("Three boxes are labeled 'Apples', 'Oranges', and 'Mixed'. Every single label is completely wrong. You draw one fruit from the box labeled 'Mixed' and it is an Apple. What is actually inside the box labeled 'Oranges'? Reply concisely and put the single word (Apples, Oranges, or Mixed) inside \\boxed{}.", "mixed"),
    ("Alice is taller than Bob. Charlie is shorter than Bob. Diana is taller than Alice. Who is the second tallest? Put the single name inside \\boxed{}.", "alice"),
    ("If all Bloops are Razzies and all Razzies are Lazzies, are all Bloops definitely Lazzies? Put Yes or No inside \\boxed{}.", "yes"),
    ("A snail climbs 3 meters up a 10-meter well each day and slides down 2 meters each night. On which day does the snail first reach the top of the 10-meter well? Put the integer day number inside \\boxed{}.", "8"),
    ("In a race, you overtake the person currently in 2nd place. What place are you in now? Put the integer (e.g., 1, 2, or 3) inside \\boxed{}.", "2"),
]


def extract_boxed(text: str) -> str:
    ms = re.findall(r"\\boxed\{([^}]+)\}", text)
    if ms:
        return ms[-1].strip()
    return ""


def check_math_ans(text: str, expected: float) -> bool:
    b = extract_boxed(text).replace("$", "").replace(",", "").strip()
    cand = b
    if not cand:
        nums = re.findall(r"-?\d+(?:\.\d+)?", text)
        cand = nums[-1] if nums else ""
    try:
        return abs(float(cand) - float(expected)) < 1e-4
    except Exception:
        return False


def check_code_pass(text: str, test_code: str) -> bool:
    m = re.search(r"```python\s*(.*?)```", text, flags=re.S)
    code = m.group(1) if m else text
    full_script = code + "\n" + test_code + "\n"
    try:
        cp = subprocess.run([sys.executable, "-c", full_script], timeout=5, capture_output=True)
        return cp.returncode == 0
    except Exception:
        return False


async def run_accuracy_and_niah(url: str, model: str):
    out = {"niah_32k": [], "niah_64k": [], "math": [], "code": [], "logic": []}
    filler_units = [
        "Researchers across computer systems and machine learning study memory hierarchy, cache locality, and sparse attention scheduling for long-context language models. ",
        "Modern GPU architectures combine high-bandwidth memory with hierarchical caches and tensor cores to accelerate large-scale transformer inference workloads. ",
    ]
    depths = [0.10, 0.30, 0.50, 0.70, 0.90]

    async with httpx.AsyncClient(timeout=300.0) as client:
        async def complete(prompt: str, max_tokens: int = 512) -> str:
            r = await client.post(f"{url}/v1/completions", json={
                "model": model, "prompt": prompt, "max_tokens": max_tokens, "temperature": 0.0
            })
            r.raise_for_status()
            return r.json()["choices"][0]["text"]

        # 1. Multi-depth, multi-seed NIAH-32K (10 trials) & NIAH-64K (10 trials)
        for tag, total_reps in [("niah_32k", 1180), ("niah_64k", 2360)]:
            for seed_idx in range(2):
                for d_idx, depth in enumerate(depths):
                    code = f"KEY-{tag.upper()}-S{seed_idx}-D{int(depth*100)}-{7103 + seed_idx*137 + d_idx*29}"
                    pre_reps = int(total_reps * depth)
                    post_reps = total_reps - pre_reps
                    f = filler_units[seed_idx]
                    prompt = (
                        f * pre_reps
                        + f"\n[ARCHIVED RECORD #{seed_idx}-{d_idx}] The exact secret verification code is: {code}.\n"
                        + f * post_reps
                        + f"\nQuestion: What is the exact secret verification code stored in ARCHIVED RECORD #{seed_idx}-{d_idx}? Output ONLY the code:"
                    )
                    txt = await complete(prompt, max_tokens=48)
                    hit = code in txt
                    out[tag].append({"seed": seed_idx, "depth": depth, "expected": code, "output": txt.strip(), "hit": hit})
            hits = sum(1 for r in out[tag] if r["hit"])
            print(f"  [{tag}] {hits}/{len(out[tag])} exact hits ({100.0*hits/len(out[tag]):.1f}%)", flush=True)

        # 2. Math (20 problems, max_tokens=512)
        for idx, (q, ans) in enumerate(MATH_PROBLEMS):
            txt = await complete(f"Solve the following math problem step by step.\nProblem: {q}\nSolution:", max_tokens=512)
            ok = check_math_ans(txt, ans)
            out["math"].append({"id": idx, "expected": ans, "correct": ok, "output": txt})
        m_ok = sum(1 for r in out["math"] if r["correct"])
        print(f"  [math_20] {m_ok}/{len(out['math'])} correct ({100.0*m_ok/len(out['math']):.1f}%)", flush=True)

        # 3. Code Pass@1 (10 problems, max_tokens=512)
        for name, q, tests in CODE_PROBLEMS:
            txt = await complete(f"{q}\n", max_tokens=512)
            ok = check_code_pass(txt, tests)
            out["code"].append({"name": name, "pass": ok, "output": txt})
        c_ok = sum(1 for r in out["code"] if r["pass"])
        print(f"  [code_10] {c_ok}/{len(out['code'])} Pass@1 ({100.0*c_ok/len(out['code']):.1f}%)", flush=True)

        # 4. Logic (5 problems, max_tokens=512)
        for idx, (q, ans) in enumerate(LOGIC_PROBLEMS):
            txt = await complete(f"Solve the following logic puzzle carefully.\nPuzzle: {q}\nAnswer:", max_tokens=512)
            b = extract_boxed(txt).lower()
            ok = (ans in b) if b else (ans in txt.lower()[-80:])
            out["logic"].append({"id": idx, "expected": ans, "correct": ok, "output": txt})
        l_ok = sum(1 for r in out["logic"] if r["correct"])
        print(f"  [logic_5] {l_ok}/{len(out['logic'])} correct ({100.0*l_ok/len(out['logic']):.1f}%)", flush=True)

    out["summary"] = {
        "niah_32k_hits": sum(1 for r in out["niah_32k"] if r["hit"]),
        "niah_32k_total": len(out["niah_32k"]),
        "niah_64k_hits": sum(1 for r in out["niah_64k"] if r["hit"]),
        "niah_64k_total": len(out["niah_64k"]),
        "math_correct": sum(1 for r in out["math"] if r["correct"]),
        "math_total": len(out["math"]),
        "code_pass1": sum(1 for r in out["code"] if r["pass"]),
        "code_total": len(out["code"]),
        "logic_correct": sum(1 for r in out["logic"] if r["correct"]),
        "logic_total": len(out["logic"]),
    }
    return out


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8123")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--seed-base", type=int, default=10000)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--skip-profile", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # Warmup (not timed)
    print("=== Warmup (C=1 @ 4K & C=8 @ 8K) ===", flush=True)
    await run_batch_once(args.url, args.model, 4096, 32, 1, args.seed_base + 1)
    await run_batch_once(args.url, args.model, 8192, 32, 8, args.seed_base + 20)

    # =========================================================================
    # Experiment A + B (CLEAN, UNPROFILED, 5 REPEATS EACH!)
    # =========================================================================
    configs = [
        # Single-stream context scaling (C=1)
        (4096, 64, 1),
        (16384, 64, 1),
        (32768, 64, 1),
        (65536, 64, 1),
        (114688, 64, 1),
        # Multi-concurrency long-context workloads
        (32768, 96, 8),
        (32768, 96, 16),
        (32768, 96, 32),
        (65536, 96, 8),
        (65536, 96, 16),
        (65536, 96, 32),
        (114688, 96, 8),
    ]
    timing_results = {"repeats": args.repeats, "configs": {}}
    print(f"\n=== Clean Unprofiled Timing Runs (Exp A: Online E2E & Exp B: Pure Decode, {args.repeats} repeats each) ===", flush=True)
    for c_idx, (L, out_len, C) in enumerate(configs):
        key = f"L{L//1024}K_C{C}"
        trials = []
        for rep in range(args.repeats):
            m = await run_batch_once(
                args.url, args.model, L, out_len, C,
                seed_base=args.seed_base + 1000 + c_idx * 500 + rep * 64,
                profile_mode="none",
            )
            trials.append(m)
        summary = {
            "input_len": L, "output_len": out_len, "concurrency": C,
            "ttft_mean_ms": summarize_trials([t["ttft_mean_ms"] for t in trials]),
            "ttft_max_ms": summarize_trials([t["ttft_max_ms"] for t in trials]),
            "expA_e2e_tpot_mean_ms": summarize_trials([t["e2e_tpot_mean_ms"] for t in trials]),
            "expA_e2e_tpot_p50_ms": summarize_trials([t["e2e_tpot_p50_ms"] for t in trials]),
            "expA_e2e_tpot_p95_ms": summarize_trials([t["e2e_tpot_p95_ms"] for t in trials]),
            "expA_agg_out_tok_s": summarize_trials([t["e2e_agg_out_tok_s"] for t in trials]),
            "expB_pure_tpot_mean_ms": summarize_trials([t["pure_tpot_mean_ms"] for t in trials]),
            "expB_pure_tpot_p50_ms": summarize_trials([t["pure_tpot_p50_ms"] for t in trials]),
            "expB_pure_tpot_p95_ms": summarize_trials([t["pure_tpot_p95_ms"] for t in trials]),
            "expB_pure_window_tok_s": summarize_trials([t["pure_window_measured_tok_s"] for t in trials]),
            "total_pure_itl_samples": sum(t["pure_itl_samples"] for t in trials),
            "total_outliers_gt3x_med": sum(t["pure_outlier_count_gt3x_med"] for t in trials),
            "raw_trials": trials,
        }
        timing_results["configs"][key] = summary
        print(
            f"  {key:<10} | ExpA E2E TPOT={summary['expA_e2e_tpot_mean_ms']['mean']:6.3f}+/-{summary['expA_e2e_tpot_mean_ms']['std']:5.3f} ms "
            f"| ExpB Pure TPOT={summary['expB_pure_tpot_mean_ms']['mean']:6.3f}+/-{summary['expB_pure_tpot_mean_ms']['std']:5.3f} ms "
            f"(p50={summary['expB_pure_tpot_p50_ms']['mean']:6.3f}) | PureTokS={summary['expB_pure_window_tok_s']['mean']:7.1f}",
            flush=True,
        )

    with open(os.path.join(args.out_dir, "clean_timing_5trials.json"), "w", encoding="utf-8") as f:
        json.dump(timing_results, f, indent=2)

    # =========================================================================
    # Experiment D (Real Accuracy & Multi-Depth NIAH — ZERO profiler!)
    # =========================================================================
    print("\n=== Experiment D: Multi-Depth NIAH-32K/64K (20 trials) + Math(20) + Code(10) + Logic(5) ===", flush=True)
    acc = await run_accuracy_and_niah(args.url, args.model)
    with open(os.path.join(args.out_dir, "accuracy_and_niah.json"), "w", encoding="utf-8") as f:
        json.dump(acc, f, indent=2, ensure_ascii=False)

    # =========================================================================
    # Experiment C (Dedicated PyTorch Profiler Capture — RUN LAST!)
    # =========================================================================
    if not args.skip_profile:
        print("\n=== Experiment C: Dedicated PyTorch Profiler Trace Capture (Isolated from Timing) ===", flush=True)
        prof_meta = {}
        prof_specs = [
            ("Prefill_64K_C1", 65536, 4, 1, "prefill"),
            ("PureDecode_64K_C16", 65536, 128, 16, "pure_decode"),
            ("PureDecode_64K_C32", 65536, 128, 32, "pure_decode"),
            ("PureDecode_112K_C8", 114688, 128, 8, "pure_decode"),
        ]
        for idx, (name, L, out_len, C, pmode) in enumerate(prof_specs):
            print(f"  Capturing trace {name}...", flush=True)
            m = await run_batch_once(
                args.url, args.model, L, out_len, C,
                seed_base=args.seed_base + 90000 + idx * 100,
                profile_mode=pmode,
            )
            prof_meta[name] = m
            await asyncio.sleep(2.0)
        with open(os.path.join(args.out_dir, "profiler_capture_meta.json"), "w", encoding="utf-8") as f:
            json.dump(prof_meta, f, indent=2)

    print(f"\nAll v4 benchmarks finished cleanly -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
