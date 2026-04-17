"""
improve/infer.py — ARC-Challenge inference pipeline with baseline, ablation,
and statistical significance testing.

Runs four configurations:
  1. Baseline:  0-shot, T=0.0 (greedy)
  2. + 3-shot:  3-shot semantic selection, T=0.0
  3. + CoT:     3-shot CoT prompting, T=0.0
  4. + SC:      3-shot CoT + self-consistency (k=3, T=0.6)

Outputs: baseline_results.json, optimized_results.json, ablation_results.json

Usage:
    cd improve && python infer.py
    python improve/infer.py --endpoint http://localhost:9000/generate --samples 50
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import os
import re
import sys
import time
from pathlib import Path

import requests
from datasets import load_dataset

# Fix imports - ensure improve/ is on the path
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from optimize_prompt import construct_baseline_prompt, construct_few_shot_prompt


# ── Model querying ──────────────────────────────────────────────────────────

def query_model(endpoint: str, prompt: str, temperature: float = 0.0,
                max_tokens: int = 150, n: int = 1) -> list[str]:
    """Send n requests to the endpoint and return list of response strings."""
    payload = {
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 0.9,
    }
    responses = []
    for _ in range(n):
        try:
            resp = requests.post(endpoint, json=payload, timeout=120)
            if resp.status_code == 200:
                responses.append(resp.json()["output"])
        except Exception as e:
            print(f"  [warn] Request failed: {e}")
    return responses


def extract_answer(text: str) -> str | None:
    """Regex-based answer extraction: looks for 'Answer: [A-E]' pattern."""
    match = re.search(r"Answer:\s*([A-E])", text, re.IGNORECASE)
    if match:
        return match.group(1).upper()
    # Fallback: look for a standalone letter at the end
    match = re.search(r"\b([A-E])\s*$", text.strip())
    if match:
        return match.group(1).upper()
    return None


def majority_vote(answers: list[str | None]) -> str:
    """Return the most common non-None answer, fallback to 'A'."""
    valid = [a for a in answers if a]
    if not valid:
        return "A"
    return collections.Counter(valid).most_common(1)[0][0]


# ── Confidence interval ────────────────────────────────────────────────────

def wilson_ci(correct: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a proportion (better than normal approx for small n)."""
    if total == 0:
        return (0.0, 0.0)
    p = correct / total
    denom = 1 + z**2 / total
    centre = (p + z**2 / (2 * total)) / denom
    spread = z * math.sqrt((p * (1 - p) + z**2 / (4 * total)) / total) / denom
    return (round((centre - spread) * 100, 2), round((centre + spread) * 100, 2))


# ── McNemar's test ─────────────────────────────────────────────────────────

def mcnemar_test(baseline_correct: list[bool], improved_correct: list[bool]) -> dict:
    """
    McNemar's test for paired nominal data.
    Returns chi2 statistic, p-value, and significance at 0.05.
    """
    # Count discordant pairs
    b = sum(1 for bl, im in zip(baseline_correct, improved_correct) if not bl and im)  # baseline wrong, improved right
    c = sum(1 for bl, im in zip(baseline_correct, improved_correct) if bl and not im)  # baseline right, improved wrong

    if b + c == 0:
        return {"chi2": 0.0, "p_value": 1.0, "significant": False, "b": b, "c": c}

    # McNemar's chi-squared (with continuity correction)
    chi2 = (abs(b - c) - 1) ** 2 / (b + c) if (b + c) > 0 else 0
    # Approximate p-value from chi2 with 1 df using survival function approximation
    # For simplicity, use a lookup: chi2 > 3.841 => p < 0.05
    p_approx = math.exp(-chi2 / 2)  # rough approximation
    significant = chi2 > 3.841  # critical value for p < 0.05, df=1

    return {"chi2": round(chi2, 4), "p_value": round(p_approx, 4),
            "significant": significant, "b": b, "c": c}


# ── Run a single configuration ─────────────────────────────────────────────

def run_config(
    name: str,
    dataset,
    endpoint: str,
    prompt_fn,
    temperature: float = 0.0,
    n_samples: int = 1,
    few_shot_pool: list | None = None,
) -> dict:
    """Run a single ablation configuration and return results."""
    print(f"\n{'─' * 60}")
    print(f"  Running: {name}")
    print(f"  temperature={temperature}, n_samples={n_samples}")
    print(f"{'─' * 60}")

    correct = 0
    total = len(dataset)
    results = []
    t0 = time.perf_counter()

    for i, item in enumerate(dataset):
        # Build prompt based on configuration
        if few_shot_pool is not None:
            prompt = prompt_fn(item["question"], item["choices"], few_shot_pool)
        else:
            prompt = prompt_fn(item["question"], item["choices"])

        # Query model
        responses = query_model(endpoint, prompt, temperature=temperature, n=n_samples)
        candidates = [extract_answer(r) for r in responses]

        if n_samples > 1:
            final_answer = majority_vote(candidates)
        else:
            final_answer = candidates[0] if candidates else "A"

        is_correct = (final_answer == item["answerKey"])
        if is_correct:
            correct += 1

        results.append({
            "question": item["question"],
            "expected": item["answerKey"],
            "predicted": final_answer,
            "is_correct": is_correct,
            "responses": responses,
            "candidates": candidates,
        })

        if (i + 1) % 10 == 0:
            print(f"    [{i+1}/{total}] accuracy so far: {correct/(i+1)*100:.1f}%")

    elapsed = time.perf_counter() - t0
    accuracy = correct / total * 100
    ci_low, ci_high = wilson_ci(correct, total)

    print(f"  ✓ {name}: {accuracy:.1f}% ({correct}/{total})  CI: [{ci_low}, {ci_high}]  time: {elapsed:.1f}s")

    return {
        "name": name,
        "accuracy_pct": round(accuracy, 2),
        "correct": correct,
        "total": total,
        "ci_95": [ci_low, ci_high],
        "elapsed_s": round(elapsed, 1),
        "temperature": temperature,
        "n_samples": n_samples,
        "results": results,
        "correct_flags": [r["is_correct"] for r in results],
    }


# ── Main pipeline ──────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="ARC-Challenge inference pipeline")
    parser.add_argument("--endpoint", default="http://localhost:9000/generate",
                        help="vLLM generate endpoint (default: http://localhost:9000/generate)")
    parser.add_argument("--samples", type=int, default=100,
                        help="Number of validation samples to evaluate (default: 100)")
    parser.add_argument("--output-dir", default=str(SCRIPT_DIR),
                        help="Output directory for results JSON files")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(SCRIPT_DIR / "data", exist_ok=True)

    # ── Load data ──────────────────────────────────────────────────────
    print("Loading ARC-Challenge dataset...")
    val_dataset = load_dataset("ai2_arc", "ARC-Challenge", split=f"validation[:{args.samples}]")

    fewshot_path = SCRIPT_DIR / "data" / "arc_fewshot_pool.json"
    if not fewshot_path.exists():
        print("Few-shot pool not found, running prepare_data.py first...")
        from prepare_data import prepare_arc_challenge
        prepare_arc_challenge()

    with open(fewshot_path, "r") as f:
        few_shot_pool = json.load(f)

    print(f"Loaded {len(val_dataset)} validation samples, {len(few_shot_pool)} few-shot examples\n")

    # ── Ablation runs ──────────────────────────────────────────────────
    ablation = []

    # 1. Baseline: 0-shot, T=0.0
    baseline = run_config(
        "baseline_0shot_T0",
        val_dataset, args.endpoint,
        prompt_fn=construct_baseline_prompt,
        temperature=0.0, n_samples=1,
    )
    ablation.append(baseline)

    # 2. + 3-shot (no CoT): use few-shot but baseline-style prompt
    def fewshot_no_cot(question, choices, pool):
        """3-shot without chain-of-thought reasoning."""
        prompt = "Answer the following multiple-choice question. Reply with ONLY the letter of the correct answer.\n\n"
        for item in pool[:3]:
            prompt += f"Question: {item['question']}\n"
            ct = [f"{l}. {t}" for l, t in zip(item['choices']['label'], item['choices']['text'])]
            prompt += f"Choices: {', '.join(ct)}\n"
            prompt += f"Answer: {item['answerKey']}\n\n"
        prompt += f"Question: {question}\n"
        ct = [f"{l}. {t}" for l, t in zip(choices['label'], choices['text'])]
        prompt += f"Choices: {', '.join(ct)}\n"
        prompt += "Answer: "
        return prompt

    fewshot_only = run_config(
        "3shot_noCoT_T0",
        val_dataset, args.endpoint,
        prompt_fn=fewshot_no_cot,
        temperature=0.0, n_samples=1,
        few_shot_pool=few_shot_pool,
    )
    ablation.append(fewshot_only)

    # 3. + CoT: 3-shot with chain-of-thought, T=0.0
    cot = run_config(
        "3shot_CoT_T0",
        val_dataset, args.endpoint,
        prompt_fn=construct_few_shot_prompt,
        temperature=0.0, n_samples=1,
        few_shot_pool=few_shot_pool,
    )
    ablation.append(cot)

    # 4. + Self-Consistency: 3-shot CoT, T=0.6, k=3 majority voting
    sc = run_config(
        "3shot_CoT_SC_k3_T06",
        val_dataset, args.endpoint,
        prompt_fn=construct_few_shot_prompt,
        temperature=0.6, n_samples=3,
        few_shot_pool=few_shot_pool,
    )
    ablation.append(sc)

    # ── Statistical test: baseline vs best ─────────────────────────────
    mcnemar = mcnemar_test(baseline["correct_flags"], sc["correct_flags"])

    # ── Find before/after examples ─────────────────────────────────────
    examples = []
    for bl_r, opt_r in zip(baseline["results"], sc["results"]):
        if not bl_r["is_correct"] and opt_r["is_correct"]:
            examples.append({
                "question": bl_r["question"],
                "expected": bl_r["expected"],
                "baseline_predicted": bl_r["predicted"],
                "baseline_response": bl_r["responses"][0][:200] if bl_r["responses"] else "",
                "optimized_predicted": opt_r["predicted"],
                "optimized_response": opt_r["responses"][0][:200] if opt_r["responses"] else "",
            })
    # Cap at 15 examples
    examples = examples[:15]

    # ── Save results ───────────────────────────────────────────────────
    out_dir = Path(args.output_dir)

    # Save baseline results
    with open(out_dir / "baseline_results.json", "w") as f:
        json.dump({k: v for k, v in baseline.items() if k != "correct_flags"}, f, indent=2, default=str)

    # Save optimized results
    with open(out_dir / "optimized_results.json", "w") as f:
        json.dump({k: v for k, v in sc.items() if k != "correct_flags"}, f, indent=2, default=str)

    # Save ablation summary
    ablation_summary = {
        "ablation": [
            {
                "name": a["name"],
                "accuracy_pct": a["accuracy_pct"],
                "ci_95": a["ci_95"],
                "correct": a["correct"],
                "total": a["total"],
                "elapsed_s": a["elapsed_s"],
                "temperature": a["temperature"],
                "n_samples": a["n_samples"],
                "delta_vs_baseline": round(a["accuracy_pct"] - baseline["accuracy_pct"], 2),
            }
            for a in ablation
        ],
        "mcnemar_test": mcnemar,
        "before_after_examples": examples,
    }

    with open(out_dir / "ablation_results.json", "w") as f:
        json.dump(ablation_summary, f, indent=2)

    # ── Print summary ──────────────────────────────────────────────────
    print(f"\n{'═' * 60}")
    print("  ABLATION SUMMARY")
    print(f"{'═' * 60}")
    print(f"  {'Config':<30} {'Acc':>6} {'Δ':>6}  {'95% CI':>16}  {'Time':>6}")
    print(f"  {'─'*30} {'─'*6} {'─'*6}  {'─'*16}  {'─'*6}")
    for a in ablation_summary["ablation"]:
        delta = f"+{a['delta_vs_baseline']:.1f}" if a["delta_vs_baseline"] > 0 else f"{a['delta_vs_baseline']:.1f}"
        ci = f"[{a['ci_95'][0]}, {a['ci_95'][1]}]"
        print(f"  {a['name']:<30} {a['accuracy_pct']:>5.1f}% {delta:>6}  {ci:>16}  {a['elapsed_s']:>5.1f}s")

    print(f"\n  McNemar's test (baseline vs optimized):")
    print(f"    χ² = {mcnemar['chi2']}, p ≈ {mcnemar['p_value']}, significant = {mcnemar['significant']}")
    print(f"    Discordant: {mcnemar['b']} improved, {mcnemar['c']} degraded")
    print(f"\n  Before/after examples found: {len(examples)}")
    print(f"\n  Results saved to {out_dir}/")
    print(f"{'═' * 60}\n")


if __name__ == "__main__":
    main()
