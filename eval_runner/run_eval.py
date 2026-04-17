"""
run_eval.py - Orchestrates lm-evaluation-harness runs against a vLLM endpoint.

Evaluates on:
  1. MMLU (official, 5-shot multiple-choice)
  2. HellaSwag (official, 0-shot sentence completion)
  3. custom_mcq_bench (10-question custom JSON benchmark)

Produces results/ with per-task JSON outputs and a Markdown summary table.

Usage:
  python eval_runner/run_eval.py                   # run all tasks
  python eval_runner/run_eval.py --tasks mmlu       # run only MMLU
  python eval_runner/run_eval.py --base-url http://localhost:9000
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from textwrap import dedent

# Ensure the project root is importable so `eval_runner.vllm_model` registers
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Import the wrapper module so the @register_model decorator fires
import eval_runner.vllm_model  # noqa: F401

import lm_eval
from lm_eval import evaluator
from lm_eval.tasks import TaskManager


# ---------------------------------------------------------------------------
#  Constants
# ---------------------------------------------------------------------------

RESULTS_DIR = Path(__file__).parent / "results"
CUSTOM_BENCH_DIR = Path(__file__).parent / "custom_benchmark"

AVAILABLE_TASKS = {
    "mmlu": {
        "harness_name": "mmlu",
        "num_fewshot": 5,
        "description": "Massive Multitask Language Understanding (57 subjects)",
    },
    "hellaswag": {
        "harness_name": "hellaswag",
        "num_fewshot": 0,
        "description": "HellaSwag commonsense sentence completion",
    },
    "custom_mcq_bench": {
        "harness_name": "custom_mcq_bench",
        "num_fewshot": 0,
        "description": "Custom 10-question MCQ benchmark (programming, tech, math, science, geo)",
    },
}


# ---------------------------------------------------------------------------
#  Helpers
# ---------------------------------------------------------------------------

def setup_custom_task():
    """Register the custom benchmark with the task manager."""
    task_dir = str(CUSTOM_BENCH_DIR)
    os.environ.setdefault("LM_EVAL_CUSTOM_TASK_DIR", task_dir)
    return task_dir


def run_single_task(task_key: str, model_args: str, limit: int | None = None):
    """Run a single evaluation task and return the results dict."""
    task_info = AVAILABLE_TASKS[task_key]

    print(f"\n{'='*70}")
    print(f"  Running: {task_key}  ({task_info['description']})")
    print(f"{'='*70}\n")

    task_manager_kwargs = {}
    original_cwd = os.getcwd()

    if task_key == "custom_mcq_bench":
        custom_dir = setup_custom_task()
        task_manager_kwargs["include_path"] = custom_dir
        # Change to the custom benchmark directory so relative data_files resolve
        os.chdir(str(CUSTOM_BENCH_DIR.resolve()))

    try:
        task_manager = TaskManager(**task_manager_kwargs)

        eval_kwargs = {
            "model": "vllm_endpoint",
            "model_args": model_args,
            "tasks": [task_info["harness_name"]],
            "num_fewshot": task_info["num_fewshot"],
            "batch_size": 1,
            "task_manager": task_manager,
        }

        if limit is not None:
            eval_kwargs["limit"] = limit

        t0 = time.perf_counter()
        results = evaluator.simple_evaluate(**eval_kwargs)
        elapsed = time.perf_counter() - t0

        results["_meta"] = {
            "task_key": task_key,
            "elapsed_s": round(elapsed, 2),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

        # Save per-task JSON
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        out_path = RESULTS_DIR / f"{task_key}_results.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, default=str)
        print(f"\n  Saved -> {out_path}")

        return results
    finally:
        os.chdir(original_cwd)


def extract_metrics(results: dict, task_key: str) -> dict:
    """Pull the key metrics from a results dict for the summary table."""
    task_results = results.get("results", {})

    metrics = {"task": task_key, "elapsed_s": results.get("_meta", {}).get("elapsed_s", 0)}

    # Different tasks report metrics under different sub-keys
    for name, data in task_results.items():
        if isinstance(data, dict):
            # Look for common metric keys
            for key in ["acc", "acc_norm", "exact_match", "acc,none", "acc_norm,none", "exact_match,none"]:
                if key in data:
                    clean_key = key.replace(",none", "")
                    val = data[key]
                    if isinstance(val, (int, float)):
                        metrics[clean_key] = round(val * 100 if val <= 1.0 else val, 2)

    return metrics


def build_summary_table(all_metrics: list[dict]) -> str:
    """Build a Markdown summary table from collected metrics."""
    lines = []
    lines.append("# Evaluation Results Summary")
    lines.append("")
    lines.append(f"**Date:** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}")
    lines.append(f"**Model:** mistralai/Mistral-7B-Instruct-v0.1")
    lines.append("")
    lines.append("| Task | Accuracy (%) | Acc Norm (%) | Exact Match (%) | Time (s) |")
    lines.append("|------|-------------|-------------|-----------------|----------|")

    for m in all_metrics:
        task = m.get("task", "?")
        acc = m.get("acc", "-")
        acc_norm = m.get("acc_norm", "-")
        exact = m.get("exact_match", "-")
        elapsed = m.get("elapsed_s", "-")

        lines.append(f"| {task} | {acc} | {acc_norm} | {exact} | {elapsed} |")

    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## Notes")
    lines.append("- MMLU: 5-shot, accuracy across 57 subjects")
    lines.append("- HellaSwag: 0-shot, log-likelihood approximation via chat API")
    lines.append("- custom_mcq_bench: 0-shot, exact letter match on 10 custom questions")
    lines.append("- All results cached via SHA-256 prompt cache for deterministic re-runs")
    lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
#  Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Run LM Evaluation Harness against vLLM endpoint")
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=list(AVAILABLE_TASKS.keys()),
        choices=list(AVAILABLE_TASKS.keys()),
        help="Tasks to evaluate (default: all)",
    )
    parser.add_argument(
        "--base-url",
        default="http://localhost:9000",
        help="Base URL of the vLLM / proxy endpoint (default: http://localhost:9000)",
    )
    parser.add_argument(
        "--model-id",
        default="mistralai/Mistral-7B-Instruct-v0.1",
        help="Model identifier",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit number of examples per task (useful for quick tests)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=512,
        help="Max generation tokens (default: 512)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature (default: 0.0 for deterministic)",
    )

    args = parser.parse_args()

    model_args = (
        f"base_url={args.base_url},"
        f"model_id={args.model_id},"
        f"max_tokens={args.max_tokens},"
        f"temperature={args.temperature}"
    )

    print(dedent(f"""
    ╔══════════════════════════════════════════════════════════╗
    ║       LLM Evaluation Pipeline — Run Eval                ║
    ╠══════════════════════════════════════════════════════════╣
    ║  Endpoint : {args.base_url:<43}║
    ║  Model    : {args.model_id:<43}║
    ║  Tasks    : {', '.join(args.tasks):<43}║
    ║  Limit    : {str(args.limit):<43}║
    ╚══════════════════════════════════════════════════════════╝
    """))

    all_metrics = []

    for task_key in args.tasks:
        try:
            results = run_single_task(task_key, model_args, limit=args.limit)
            metrics = extract_metrics(results, task_key)
            all_metrics.append(metrics)
            print(f"\n  {task_key} metrics: {metrics}")
        except Exception as e:
            print(f"\n  ERROR running {task_key}: {e}")
            import traceback
            traceback.print_exc()
            all_metrics.append({"task": task_key, "error": str(e)})

    # Build and save summary
    summary_md = build_summary_table(all_metrics)
    summary_path = RESULTS_DIR / "summary.md"
    summary_path.write_text(summary_md, encoding="utf-8")
    print(f"\n{'='*70}")
    print(f"  Summary saved -> {summary_path}")
    print(f"{'='*70}")
    print(summary_md)

    # Also save raw metrics as JSON
    metrics_path = RESULTS_DIR / "all_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=2)


if __name__ == "__main__":
    main()
