"""
serve/benchmark_concurrent.py — Validate concurrent client performance.

Fires N concurrent requests at a vLLM endpoint and reports per-request
latency, throughput, and whether performance degrades under load.

Usage:
    python serve/benchmark_concurrent.py
    python serve/benchmark_concurrent.py --url http://localhost:9000 --clients 10

Output includes:
  • Per-request latency
  • P50 / P95 / P99 latency
  • Total throughput (requests/sec, tokens/sec)
  • Comparison: 1-client vs N-client median latency
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import statistics
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from client import generate_async, DecodingParams


# ── Test prompts (rotated across clients) ────────────────────────────────────

PROMPTS = [
    "What is photosynthesis?",
    "Explain gravity to a five-year-old.",
    "Write a haiku about the ocean.",
    "List three uses of machine learning in healthcare.",
    "Describe the water cycle in simple terms.",
    "What causes a rainbow?",
    "Summarize the plot of Romeo and Juliet in two sentences.",
    "Why is the sky blue?",
    "What are the main layers of the Earth?",
    "Explain what an API is in plain English.",
]


async def run_single_request(
    prompt: str,
    params: DecodingParams,
    base_url: str,
) -> dict:
    """Execute one generation and return the result with latency."""
    t0 = time.perf_counter()
    result = await generate_async(prompt, params=params, base_url=base_url)
    latency = time.perf_counter() - t0
    result["latency_s"] = latency
    result["prompt"] = prompt
    return result


async def benchmark(
    base_url: str,
    num_clients: int,
    max_tokens: int,
    temperature: float,
    runs: int,
):
    params = DecodingParams(max_tokens=max_tokens, temperature=temperature)

    print(f"\n{'═' * 70}")
    print(f"  vLLM Concurrency Benchmark")
    print(f"  Endpoint   : {base_url}")
    print(f"  Clients    : {num_clients}")
    print(f"  Runs       : {runs}")
    print(f"  max_tokens : {max_tokens}")
    print(f"  temperature: {temperature}")
    print(f"{'═' * 70}\n")

    # ── Baseline: single-client latency ──────────────────────────────
    print("  ▸ Running baseline (1 client) …")
    baseline_latencies: list[float] = []
    for i in range(runs):
        prompt = PROMPTS[i % len(PROMPTS)]
        result = await run_single_request(prompt, params, base_url)
        baseline_latencies.append(result["latency_s"])

    baseline_median = statistics.median(baseline_latencies)
    print(f"    Baseline median latency: {baseline_median:.3f}s\n")

    # ── Concurrent run ───────────────────────────────────────────────
    print(f"  ▸ Running {num_clients} concurrent clients × {runs} prompts …")
    all_results: list[dict] = []
    wall_start = time.perf_counter()

    for run_idx in range(runs):
        tasks = []
        for cid in range(num_clients):
            prompt = PROMPTS[(run_idx * num_clients + cid) % len(PROMPTS)]
            tasks.append(run_single_request(prompt, params, base_url))
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for r in results:
            if isinstance(r, Exception):
                print(f"    ✗ Error: {r}")
            else:
                all_results.append(r)

    wall_elapsed = time.perf_counter() - wall_start

    # ── Report ───────────────────────────────────────────────────────
    if not all_results:
        print("\n  ⚠  No successful results. Check your endpoint.")
        return

    latencies = sorted(r["latency_s"] for r in all_results)
    total_tokens = sum(r.get("usage", {}).get("completion_tokens", 0) for r in all_results)
    total_requests = len(all_results)

    p50 = latencies[int(len(latencies) * 0.50)]
    p95 = latencies[int(min(len(latencies) - 1, len(latencies) * 0.95))]
    p99 = latencies[int(min(len(latencies) - 1, len(latencies) * 0.99))]

    concurrent_median = statistics.median(latencies)
    degradation = ((concurrent_median - baseline_median) / baseline_median) * 100

    print(f"\n{'─' * 70}")
    print(f"  RESULTS")
    print(f"{'─' * 70}")
    print(f"  Total requests    : {total_requests}")
    print(f"  Total wall time   : {wall_elapsed:.2f}s")
    print(f"  Throughput (req/s): {total_requests / wall_elapsed:.2f}")
    print(f"  Throughput (tok/s): {total_tokens / wall_elapsed:.2f}")
    print()
    print(f"  Latency (min)     : {latencies[0]:.3f}s")
    print(f"  Latency (P50)     : {p50:.3f}s")
    print(f"  Latency (P95)     : {p95:.3f}s")
    print(f"  Latency (P99)     : {p99:.3f}s")
    print(f"  Latency (max)     : {latencies[-1]:.3f}s")
    print()
    print(f"  Baseline (1 client) median : {baseline_median:.3f}s")
    print(f"  Concurrent median          : {concurrent_median:.3f}s")
    print(f"  Degradation                : {degradation:+.1f}%")
    print()

    if degradation < 20:
        print("  ✅ PASS — Concurrent performance is within acceptable range (<20% degradation).")
    elif degradation < 50:
        print("  ⚠️  WARN — Moderate degradation detected (20-50%). Consider tuning vLLM batch settings.")
    else:
        print("  ❌ FAIL — Significant performance degradation (>50%). Check server capacity.")

    print(f"{'─' * 70}\n")

    # ── Per-request breakdown ─────────────────────────────────────────
    print("  Per-request breakdown:")
    print(f"  {'#':>4}  {'Latency':>9}  {'Finish':>10}  Prompt (truncated)")
    print(f"  {'─'*4}  {'─'*9}  {'─'*10}  {'─'*30}")
    for i, r in enumerate(all_results[:20]):
        prompt_short = r.get("prompt", "")[:30].replace("\n", " ")
        finish = r.get("finish_reason", "")
        print(
            f"  {i+1:>4}  {r['latency_s']:>8.3f}s  "
            f"{finish:>10}  {prompt_short}…"
        )
    if len(all_results) > 20:
        print(f"  … and {len(all_results) - 20} more requests")

    print()


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark concurrent vLLM client performance"
    )
    parser.add_argument("--url", default="http://localhost:9000", help="vLLM base URL")
    parser.add_argument("--clients", type=int, default=5, help="Number of concurrent clients")
    parser.add_argument("--runs", type=int, default=3, help="Number of rounds per benchmark")
    parser.add_argument("--max-tokens", type=int, default=128, help="Max tokens per request")
    parser.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature")
    args = parser.parse_args()

    asyncio.run(
        benchmark(
            base_url=args.url,
            num_clients=args.clients,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            runs=args.runs,
        )
    )


if __name__ == "__main__":
    main()
