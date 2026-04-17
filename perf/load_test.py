"""
perf/load_test.py — Performance load generator for the LLM evaluation pipeline.

Sends concurrent requests (short vs long prompts) and collects:
  • Time-to-first-token (TTFT)
  • Tokens per second (TPOT / throughput)
  • P50 / P95 / P99 latency
  • GPU utilization (if available via nvidia-smi)

Sweeps across batch sizes, caching, and stop-sequence settings,
and writes all metrics to perf/metrics.csv.

Usage:
    cd "<project root>"
    uv run python perf/load_test.py --url http://localhost:9000
    uv run python perf/load_test.py --url http://localhost:9000 --concurrency 1,2,4,8 --runs 3
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

import aiohttp

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
METRICS_CSV = SCRIPT_DIR / "metrics.csv"

SHORT_PROMPTS = [
    "What is 2+2?",
    "Name a color.",
    "Say hello.",
    "What is AI?",
    "Define gravity.",
]

LONG_PROMPTS = [
    (
        "You are a world-class technical writer. Write a detailed, step-by-step "
        "tutorial on how to build a REST API using Python and FastAPI. Cover project "
        "setup, routing, request validation with Pydantic, dependency injection, "
        "middleware, error handling, database integration with SQLAlchemy, and "
        "deployment with Docker. Include code examples for each section."
    ),
    (
        "Explain the complete theory of general relativity starting from the "
        "equivalence principle. Derive the Einstein field equations, discuss the "
        "Schwarzschild solution, gravitational time dilation, frame dragging, "
        "gravitational waves, and the current experimental evidence supporting "
        "the theory. Use mathematical notation where appropriate."
    ),
    (
        "Write a comprehensive comparison of transformer architectures: the original "
        "Transformer, GPT, BERT, T5, LLaMA, and Mistral. For each, describe the "
        "architecture, training objective, positional encoding scheme, attention "
        "mechanism variant, and real-world applications. Include a summary table."
    ),
    (
        "Describe the complete lifecycle of a machine learning project from "
        "problem formulation through data collection, feature engineering, model "
        "selection, hyperparameter tuning, evaluation metrics, deployment to "
        "production, monitoring, and retraining strategies. Give concrete examples "
        "for a recommendation system use case."
    ),
    (
        "Write a detailed essay on the history of computing from Charles Babbage's "
        "Analytical Engine through vacuum tubes, transistors, integrated circuits, "
        "microprocessors, the internet, cloud computing, and modern AI accelerators. "
        "Discuss the key figures, breakthroughs, and societal impacts at each stage."
    ),
]

# Test matrix dimensions
STOP_SEQUENCE_CONFIGS = {
    "no_stop": None,
    "stop_period": ["."],
    "stop_newline": ["\n"],
}


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class RequestMetrics:
    """Metrics for a single request."""
    scenario: str = ""
    prompt_type: str = ""          # "short" or "long"
    concurrency: int = 1
    batch_size: int = 1
    stop_config: str = "no_stop"
    use_cache: bool = False
    run_id: int = 0
    request_id: int = 0

    # Timing
    ttft_s: Optional[float] = None        # time-to-first-token (streaming)
    total_latency_s: float = 0.0          # end-to-end latency
    tokens_generated: int = 0
    tokens_per_second: float = 0.0        # tpot
    finish_reason: str = ""

    # GPU
    gpu_util_pct: Optional[float] = None
    gpu_mem_used_mb: Optional[float] = None
    gpu_mem_total_mb: Optional[float] = None


@dataclass
class AggregateMetrics:
    """Aggregate metrics for a test scenario."""
    scenario: str
    prompt_type: str
    concurrency: int
    stop_config: str
    use_cache: bool
    num_requests: int = 0

    latency_p50: float = 0.0
    latency_p95: float = 0.0
    latency_p99: float = 0.0
    latency_min: float = 0.0
    latency_max: float = 0.0
    latency_mean: float = 0.0

    ttft_p50: Optional[float] = None
    ttft_p95: Optional[float] = None
    ttft_p99: Optional[float] = None

    avg_tokens_per_second: float = 0.0
    total_throughput_tok_s: float = 0.0
    total_throughput_req_s: float = 0.0
    wall_time_s: float = 0.0

    gpu_util_pct: Optional[float] = None


# ---------------------------------------------------------------------------
# GPU monitoring
# ---------------------------------------------------------------------------

def get_gpu_stats() -> dict | None:
    """Query nvidia-smi for GPU utilization. Returns None if unavailable."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,memory.total",
                "--format=csv,nounits,noheader",
            ],
            timeout=5,
            text=True,
        )
        parts = out.strip().split(", ")
        if len(parts) >= 3:
            return {
                "gpu_util_pct": float(parts[0]),
                "gpu_mem_used_mb": float(parts[1]),
                "gpu_mem_total_mb": float(parts[2]),
            }
    except (FileNotFoundError, subprocess.TimeoutExpired, subprocess.CalledProcessError, ValueError):
        pass
    return None


# ---------------------------------------------------------------------------
# Request helpers
# ---------------------------------------------------------------------------

async def send_streaming_request(
    session: aiohttp.ClientSession,
    base_url: str,
    prompt: str,
    max_tokens: int,
    temperature: float,
    stop: list[str] | None,
) -> dict:
    """Send a streaming request and measure TTFT + total latency."""
    payload = {
        "prompt": prompt,
        "stream": True,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 0.9,
    }
    if stop:
        payload["stop"] = stop

    t0 = time.perf_counter()
    ttft = None
    token_count = 0
    finish_reason = ""

    async with session.post(f"{base_url}/generate", json=payload) as resp:
        resp.raise_for_status()
        async for raw_line in resp.content:
            line = raw_line.decode("utf-8", errors="ignore").strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[len("data:"):].strip()
            try:
                data = json.loads(data_str)
            except json.JSONDecodeError:
                continue

            if data.get("done"):
                finish_reason = "done"
                token_count = data.get("tokens", token_count)
                break

            tok = data.get("token", "")
            if tok:
                if ttft is None:
                    ttft = time.perf_counter() - t0
                token_count += 1

    total = time.perf_counter() - t0
    tps = token_count / total if total > 0 else 0.0

    return {
        "ttft_s": round(ttft, 6) if ttft else None,
        "total_latency_s": round(total, 6),
        "tokens_generated": token_count,
        "tokens_per_second": round(tps, 2),
        "finish_reason": finish_reason,
    }


async def send_batch_request(
    session: aiohttp.ClientSession,
    base_url: str,
    prompt: str,
    max_tokens: int,
    temperature: float,
    stop: list[str] | None,
) -> dict:
    """Send a non-streaming request and measure total latency."""
    payload = {
        "prompt": prompt,
        "stream": False,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 0.9,
    }
    if stop:
        payload["stop"] = stop

    t0 = time.perf_counter()
    async with session.post(f"{base_url}/generate", json=payload) as resp:
        resp.raise_for_status()
        body = await resp.json()

    total = time.perf_counter() - t0
    usage = body.get("usage", {})
    tokens = usage.get("completion_tokens", 0)
    tps = tokens / total if total > 0 else 0.0

    return {
        "ttft_s": None,  # not available in batch mode
        "total_latency_s": round(total, 6),
        "tokens_generated": tokens,
        "tokens_per_second": round(tps, 2),
        "finish_reason": body.get("finish_reason", ""),
    }


# ---------------------------------------------------------------------------
# Scenario runner
# ---------------------------------------------------------------------------

async def run_scenario(
    base_url: str,
    prompts: list[str],
    prompt_type: str,
    concurrency: int,
    stop_config_name: str,
    stop_sequences: list[str] | None,
    use_cache: bool,
    max_tokens: int,
    temperature: float,
    runs: int,
    use_streaming: bool,
) -> tuple[list[RequestMetrics], AggregateMetrics]:
    """Run a full scenario: fire <concurrency> concurrent requests for <runs> rounds."""
    scenario_name = f"{prompt_type}_c{concurrency}_{stop_config_name}_cache{'ON' if use_cache else 'OFF'}"
    all_metrics: list[RequestMetrics] = []

    timeout = aiohttp.ClientTimeout(total=180)
    connector = aiohttp.TCPConnector(limit=concurrency + 2)

    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        wall_start = time.perf_counter()

        for run_id in range(runs):
            tasks = []
            for req_id in range(concurrency):
                prompt = prompts[(run_id * concurrency + req_id) % len(prompts)]

                # For cache testing: repeat the same prompt
                if use_cache:
                    prompt = prompts[0]

                if use_streaming:
                    task = send_streaming_request(
                        session, base_url, prompt, max_tokens, temperature, stop_sequences
                    )
                else:
                    task = send_batch_request(
                        session, base_url, prompt, max_tokens, temperature, stop_sequences
                    )
                tasks.append((req_id, prompt, task))

            results = await asyncio.gather(
                *[t[2] for t in tasks], return_exceptions=True
            )

            gpu = get_gpu_stats()

            for (req_id, prompt, _), result in zip(tasks, results):
                m = RequestMetrics(
                    scenario=scenario_name,
                    prompt_type=prompt_type,
                    concurrency=concurrency,
                    batch_size=concurrency,
                    stop_config=stop_config_name,
                    use_cache=use_cache,
                    run_id=run_id,
                    request_id=req_id,
                )
                if isinstance(result, Exception):
                    m.total_latency_s = -1
                    m.finish_reason = f"ERROR: {result}"
                else:
                    m.ttft_s = result["ttft_s"]
                    m.total_latency_s = result["total_latency_s"]
                    m.tokens_generated = result["tokens_generated"]
                    m.tokens_per_second = result["tokens_per_second"]
                    m.finish_reason = result["finish_reason"]

                if gpu:
                    m.gpu_util_pct = gpu["gpu_util_pct"]
                    m.gpu_mem_used_mb = gpu["gpu_mem_used_mb"]
                    m.gpu_mem_total_mb = gpu["gpu_mem_total_mb"]

                all_metrics.append(m)

        wall_time = time.perf_counter() - wall_start

    # ── Compute aggregates ────────────────────────────────────────────────
    ok_metrics = [m for m in all_metrics if m.total_latency_s > 0]
    if not ok_metrics:
        agg = AggregateMetrics(
            scenario=scenario_name,
            prompt_type=prompt_type,
            concurrency=concurrency,
            stop_config=stop_config_name,
            use_cache=use_cache,
            wall_time_s=wall_time,
        )
        return all_metrics, agg

    latencies = sorted(m.total_latency_s for m in ok_metrics)
    n = len(latencies)

    def percentile(data, p):
        """Linear interpolation percentile (matches numpy.percentile)."""
        k = (p / 100.0) * (len(data) - 1)
        f = int(k)
        c = min(f + 1, len(data) - 1)
        if f == c:
            return data[f]
        return data[f] + (k - f) * (data[c] - data[f])

    ttfts = [m.ttft_s for m in ok_metrics if m.ttft_s is not None]
    ttfts_sorted = sorted(ttfts) if ttfts else []

    total_tokens = sum(m.tokens_generated for m in ok_metrics)
    gpu_utils = [m.gpu_util_pct for m in ok_metrics if m.gpu_util_pct is not None]

    agg = AggregateMetrics(
        scenario=scenario_name,
        prompt_type=prompt_type,
        concurrency=concurrency,
        stop_config=stop_config_name,
        use_cache=use_cache,
        num_requests=n,
        latency_p50=round(percentile(latencies, 50), 4),
        latency_p95=round(percentile(latencies, 95), 4),
        latency_p99=round(percentile(latencies, 99), 4),
        latency_min=round(latencies[0], 4),
        latency_max=round(latencies[-1], 4),
        latency_mean=round(statistics.mean(latencies), 4),
        ttft_p50=round(percentile(ttfts_sorted, 50), 4) if ttfts_sorted else None,
        ttft_p95=round(percentile(ttfts_sorted, 95), 4) if ttfts_sorted else None,
        ttft_p99=round(percentile(ttfts_sorted, 99), 4) if ttfts_sorted else None,
        avg_tokens_per_second=round(statistics.mean(m.tokens_per_second for m in ok_metrics), 2),
        total_throughput_tok_s=round(total_tokens / wall_time, 2) if wall_time > 0 else 0,
        total_throughput_req_s=round(n / wall_time, 2) if wall_time > 0 else 0,
        wall_time_s=round(wall_time, 4),
        gpu_util_pct=round(statistics.mean(gpu_utils), 1) if gpu_utils else None,
    )

    return all_metrics, agg


# ---------------------------------------------------------------------------
# CSV writer
# ---------------------------------------------------------------------------

REQUEST_CSV_FIELDS = [
    "scenario", "prompt_type", "concurrency", "batch_size", "stop_config",
    "use_cache", "run_id", "request_id", "ttft_s", "total_latency_s",
    "tokens_generated", "tokens_per_second", "finish_reason",
    "gpu_util_pct", "gpu_mem_used_mb", "gpu_mem_total_mb",
]

AGGREGATE_CSV_FIELDS = [
    "scenario", "prompt_type", "concurrency", "stop_config", "use_cache",
    "num_requests", "latency_p50", "latency_p95", "latency_p99",
    "latency_min", "latency_max", "latency_mean",
    "ttft_p50", "ttft_p95", "ttft_p99",
    "avg_tokens_per_second", "total_throughput_tok_s", "total_throughput_req_s",
    "wall_time_s", "gpu_util_pct",
]


def write_metrics_csv(
    all_request_metrics: list[RequestMetrics],
    all_aggregates: list[AggregateMetrics],
    output_dir: Path,
):
    """Write per-request and aggregate metrics to CSV files."""
    # Per-request
    req_path = output_dir / "metrics.csv"
    with open(req_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=REQUEST_CSV_FIELDS)
        writer.writeheader()
        for m in all_request_metrics:
            row = asdict(m)
            writer.writerow({k: row[k] for k in REQUEST_CSV_FIELDS})
    print(f"  ✓ Per-request metrics → {req_path}")

    # Aggregates
    agg_path = output_dir / "metrics_aggregate.csv"
    with open(agg_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=AGGREGATE_CSV_FIELDS)
        writer.writeheader()
        for a in all_aggregates:
            row = asdict(a)
            writer.writerow({k: row[k] for k in AGGREGATE_CSV_FIELDS})
    print(f"  ✓ Aggregate metrics   → {agg_path}")


# ---------------------------------------------------------------------------
# Pretty print
# ---------------------------------------------------------------------------

def print_scenario_result(agg: AggregateMetrics):
    """Print a formatted summary of a scenario."""
    print(f"\n  ┌─{'─'*60}─┐")
    print(f"  │ {'Scenario:':<15} {agg.scenario:<44} │")
    print(f"  │ {'Requests:':<15} {agg.num_requests:<44} │")
    print(f"  │ {'Wall time:':<15} {agg.wall_time_s:<44.3f} │")
    print(f"  ├─{'─'*60}─┤")
    print(f"  │ {'Latency P50:':<15} {agg.latency_p50:<10.4f}s  "
          f"{'P95:':<6} {agg.latency_p95:<10.4f}s  "
          f"{'P99:':<6} {agg.latency_p99:<8.4f}s │")
    print(f"  │ {'Latency min:':<15} {agg.latency_min:<10.4f}s  "
          f"{'max:':<6} {agg.latency_max:<10.4f}s  "
          f"{'mean:':<6} {agg.latency_mean:<8.4f}s │")

    if agg.ttft_p50 is not None:
        print(f"  │ {'TTFT P50:':<15} {agg.ttft_p50:<10.4f}s  "
              f"{'P95:':<6} {(agg.ttft_p95 or 0):<10.4f}s  "
              f"{'P99:':<6} {(agg.ttft_p99 or 0):<8.4f}s │")

    print(f"  │ {'Tok/s (avg):':<15} {agg.avg_tokens_per_second:<10.2f}   "
          f"{'Throughput:':<12} {agg.total_throughput_tok_s:<8.2f} tok/s   │")
    print(f"  │ {'Req/s:':<15} {agg.total_throughput_req_s:<44.2f} │")

    if agg.gpu_util_pct is not None:
        print(f"  │ {'GPU util:':<15} {agg.gpu_util_pct:<44.1f} │")

    print(f"  └─{'─'*60}─┘")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

async def run_all(args):
    concurrency_levels = [int(c.strip()) for c in args.concurrency.split(",")]
    max_tokens_short = args.max_tokens_short
    max_tokens_long = args.max_tokens_long
    runs = args.runs
    temperature = args.temperature
    use_streaming = args.streaming

    print(f"\n{'═' * 70}")
    print(f"  LLM Performance Load Test")
    print(f"{'═' * 70}")
    print(f"  Endpoint        : {args.url}")
    print(f"  Concurrency     : {concurrency_levels}")
    print(f"  Runs/scenario   : {runs}")
    print(f"  Max tokens      : short={max_tokens_short}, long={max_tokens_long}")
    print(f"  Temperature     : {temperature}")
    print(f"  Streaming       : {use_streaming}")
    print(f"  Stop configs    : {list(STOP_SEQUENCE_CONFIGS.keys())}")
    print(f"  Output          : {METRICS_CSV}")
    print(f"{'═' * 70}\n")

    all_request_metrics: list[RequestMetrics] = []
    all_aggregates: list[AggregateMetrics] = []
    scenario_count = 0

    # Build test matrix
    test_configs = []

    for conc in concurrency_levels:
        for prompt_type, prompts, mt in [
            ("short", SHORT_PROMPTS, max_tokens_short),
            ("long", LONG_PROMPTS, max_tokens_long),
        ]:
            for stop_name, stop_seqs in STOP_SEQUENCE_CONFIGS.items():
                for use_cache in [False, True]:
                    test_configs.append({
                        "prompts": prompts,
                        "prompt_type": prompt_type,
                        "concurrency": conc,
                        "stop_config_name": stop_name,
                        "stop_sequences": stop_seqs,
                        "use_cache": use_cache,
                        "max_tokens": mt,
                    })

    total_scenarios = len(test_configs)

    for cfg in test_configs:
        scenario_count += 1
        tag = (
            f"{cfg['prompt_type']}_c{cfg['concurrency']}_"
            f"{cfg['stop_config_name']}_cache{'ON' if cfg['use_cache'] else 'OFF'}"
        )
        print(f"  [{scenario_count}/{total_scenarios}] Running: {tag} …")

        req_metrics, agg = await run_scenario(
            base_url=args.url,
            prompts=cfg["prompts"],
            prompt_type=cfg["prompt_type"],
            concurrency=cfg["concurrency"],
            stop_config_name=cfg["stop_config_name"],
            stop_sequences=cfg["stop_sequences"],
            use_cache=cfg["use_cache"],
            max_tokens=cfg["max_tokens"],
            temperature=temperature,
            runs=runs,
            use_streaming=use_streaming,
        )

        all_request_metrics.extend(req_metrics)
        all_aggregates.append(agg)
        print_scenario_result(agg)

    # Write CSVs
    print(f"\n{'─' * 70}")
    print("  Writing results …")
    write_metrics_csv(all_request_metrics, all_aggregates, SCRIPT_DIR)

    # Print summary table
    print(f"\n{'═' * 70}")
    print("  SUMMARY TABLE")
    print(f"{'═' * 70}")
    header = (
        f"  {'Scenario':<45} {'P50':>8} {'P95':>8} {'P99':>8} "
        f"{'TTFT':>8} {'Tok/s':>8} {'Req/s':>8}"
    )
    print(header)
    print(f"  {'─'*45} {'─'*8} {'─'*8} {'─'*8} {'─'*8} {'─'*8} {'─'*8}")

    for a in all_aggregates:
        ttft_str = f"{a.ttft_p50:.4f}" if a.ttft_p50 is not None else "N/A"
        print(
            f"  {a.scenario:<45} {a.latency_p50:>8.4f} {a.latency_p95:>8.4f} "
            f"{a.latency_p99:>8.4f} {ttft_str:>8} {a.avg_tokens_per_second:>8.2f} "
            f"{a.total_throughput_req_s:>8.2f}"
        )

    print(f"\n{'═' * 70}")
    print(f"  ✅ Load test complete. {len(all_request_metrics)} requests across {total_scenarios} scenarios.")
    print(f"  📁 Results: {SCRIPT_DIR}")
    print(f"{'═' * 70}\n")


def main():
    parser = argparse.ArgumentParser(
        description="LLM Performance Load Test — sweep concurrency, caching, and stop sequences"
    )
    parser.add_argument("--url", default="http://localhost:9000",
                        help="Base URL of the serve proxy (default: http://localhost:9000)")
    parser.add_argument("--concurrency", default="1,2,4",
                        help="Comma-separated concurrency levels (default: 1,2,4)")
    parser.add_argument("--runs", type=int, default=2,
                        help="Number of rounds per scenario (default: 2)")
    parser.add_argument("--max-tokens-short", type=int, default=50,
                        help="Max tokens for short prompts (default: 50)")
    parser.add_argument("--max-tokens-long", type=int, default=200,
                        help="Max tokens for long prompts (default: 200)")
    parser.add_argument("--temperature", type=float, default=0.7,
                        help="Sampling temperature (default: 0.7)")
    parser.add_argument("--streaming", action="store_true", default=True,
                        help="Use streaming mode to measure TTFT (default: True)")
    parser.add_argument("--no-streaming", dest="streaming", action="store_false",
                        help="Use batch mode (no TTFT measurement)")
    args = parser.parse_args()

    asyncio.run(run_all(args))


if __name__ == "__main__":
    main()
