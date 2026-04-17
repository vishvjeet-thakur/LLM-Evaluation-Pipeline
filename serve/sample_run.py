# serve/sample_run.py — Sample prompt generations using the serve proxy.
#
# Usage:
#   python serve/sample_run.py
#   (or from within serve/: python sample_run.py)

import asyncio
import sys
import os
import time

# Ensure serve package is importable
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from client import (
    generate, generate_stream, generate_concurrent,
    DecodingParams,
)


def separator(title: str):
    print(f"\n{'━' * 60}")
    print(f"  {title}")
    print(f"{'━' * 60}")


def main():
    # ── 1. Batch: different decoding configs ────────────────────────────
    examples = [
        ("Creative (high temp)", "Write a haiku about AI.", DecodingParams(max_tokens=60, temperature=0.9)),
        ("Factual (low temp)",   "What is gravity?",       DecodingParams(max_tokens=100, temperature=0.1)),
        ("Code (temp=0)",        "Write a Python fibonacci function.\n```python\n", DecodingParams(max_tokens=150, temperature=0.0, stop=["```"])),
    ]

    for label, prompt, params in examples:
        separator(f"Batch: {label}")
        print(f"  Prompt: {prompt[:60]}")
        print(f"  Params: temp={params.temperature}, max_tokens={params.max_tokens}")
        result = generate(prompt, params)
        print(f"\n  Output: {result['output'][:200]}")
        print(f"  Latency: {result['latency_s']}s | Finish: {result['finish_reason']}")

    # ── 2. Streaming ────────────────────────────────────────────────────
    separator("Streaming Demo")
    print("  Prompt: Explain entropy in two sentences.\n")
    for chunk in generate_stream("Explain entropy in two sentences.", DecodingParams(max_tokens=100)):
        if isinstance(chunk, dict):
            print(f"\n\n  [Done] tokens={chunk['tokens']}, latency={chunk['latency_s']}s, ttft={chunk['ttft_s']}s")
        else:
            print(chunk, end="", flush=True)

    # ── 3. Concurrent clients ──────────────────────────────────────────
    separator("Concurrent Clients (5 prompts)")
    prompts = [
        "What is photosynthesis?",
        "Explain gravity simply.",
        "Write a haiku about the ocean.",
        "What causes rainbows?",
        "Why is the sky blue?",
    ]
    t0 = time.perf_counter()
    results = asyncio.run(generate_concurrent(prompts, DecodingParams(max_tokens=60)))
    elapsed = time.perf_counter() - t0

    for i, r in enumerate(results):
        if isinstance(r, Exception):
            print(f"  [{i+1}] ERROR: {r}")
        else:
            print(f"  [{i+1}] {r['output'][:80]}…  ({r['latency_s']}s)")
    print(f"\n  Total wall time for 5 concurrent: {elapsed:.2f}s")

    separator("Done ✓")


if __name__ == "__main__":
    main()
