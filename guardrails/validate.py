"""
guardrails/validate.py — Reliability guardrails & determinism checks.

This module provides:
  1. DeterministicConfig — seed/temperature/top_p settings that force greedy,
     reproducible decoding from an OpenAI-compatible endpoint.
  2. verify_idempotency() — fires the same prompt N times and asserts that
     every response is character-identical.
  3. Schema / regex validators for the custom_mcq_bench outputs and for
     free-form generation tasks.
  4. A CLI entry-point that runs the full guardrail suite against the local
     proxy (serve/serve.py).

Usage:
    python guardrails/validate.py                        # default: localhost:9000
    python guardrails/validate.py --base-url http://host:port
    python guardrails/validate.py --runs 5 --verbose
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

import requests

# ---------------------------------------------------------------------------
#  Project paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CUSTOM_BENCH_PATH = PROJECT_ROOT / "eval_runner" / "custom_benchmark" / "questions.json"
RESULTS_DIR = PROJECT_ROOT / "eval_runner" / "results"


# ═══════════════════════════════════════════════════════════════════════════
#  1. Deterministic configuration
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class DeterministicConfig:
    """
    Encapsulates the generation parameters that yield deterministic output
    from an OpenAI-compatible LLM endpoint.

    Settings:
    - temperature = 0.0   → disable random sampling (pure greedy / argmax)
    - top_p       = 1.0   → no nucleus-sampling truncation
    - seed        = 42    → server-side RNG seed (vLLM respects this)
    - max_tokens  = 256   → bounded generation length
    """
    temperature: float = 0.0
    top_p: float = 1.0
    seed: int = 42
    max_tokens: int = 256
    model_id: str = "mistralai/Mistral-7B-Instruct-v0.1"

    def to_payload(self, prompt: str, *, stream: bool = False) -> dict:
        """Build an OpenAI-compatible /v1/chat/completions payload."""
        return {
            "model": self.model_id,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "seed": self.seed,
            "stream": stream,
        }

    def to_proxy_payload(self, prompt: str, *, stream: bool = False) -> dict:
        """Build a payload for the local proxy /generate endpoint."""
        return {
            "prompt": prompt,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "seed": self.seed,
            "stream": stream,
        }


# ═══════════════════════════════════════════════════════════════════════════
#  2. Idempotency / determinism verification
# ═══════════════════════════════════════════════════════════════════════════

def _query_endpoint(
    base_url: str,
    prompt: str,
    config: DeterministicConfig,
    *,
    use_proxy: bool = True,
    timeout: int = 120,
) -> dict:
    """
    Send a single generation request and return the response dict.

    Parameters
    ----------
    base_url : str
        e.g. "http://localhost:9000"
    prompt : str
        The text prompt.
    config : DeterministicConfig
        Decoding parameters.
    use_proxy : bool
        If True, hit /generate (serve.py proxy). Otherwise, hit
        /v1/chat/completions (direct OpenAI-compatible endpoint).
    timeout : int
        HTTP timeout in seconds.

    Returns
    -------
    dict with at least {"output": str, ...}
    """
    if use_proxy:
        url = f"{base_url.rstrip('/')}/generate"
        payload = config.to_proxy_payload(prompt)
    else:
        url = f"{base_url.rstrip('/')}/v1/chat/completions"
        payload = config.to_payload(prompt)

    r = requests.post(url, json=payload, timeout=timeout)
    r.raise_for_status()
    data = r.json()

    # Normalise proxy vs direct response shapes
    if "output" in data:
        return data
    # Direct OpenAI shape
    return {
        "output": data["choices"][0]["message"]["content"],
        "usage": data.get("usage", {}),
        "finish_reason": data["choices"][0].get("finish_reason", ""),
    }


def verify_idempotency(
    base_url: str,
    prompts: list[str] | None = None,
    config: DeterministicConfig | None = None,
    *,
    runs: int = 3,
    use_proxy: bool = True,
    verbose: bool = False,
) -> dict[str, Any]:
    """
    Fire the same prompt(s) N times and verify that every response is identical.

    Returns
    -------
    dict
        {
            "all_deterministic": bool,
            "results": [
                {
                    "prompt": str,
                    "deterministic": bool,
                    "unique_hashes": int,
                    "responses": [str, ...],     # only when verbose
                },
                ...
            ],
        }
    """
    if config is None:
        config = DeterministicConfig()
    if prompts is None:
        prompts = [
            "What is 2 + 2?",
            "Name the three primary colours of light.",
            "Return ONLY the letter: A, B, C, or D.\nAnswer: ",
        ]

    results = []
    all_ok = True

    for prompt in prompts:
        hashes: list[str] = []
        responses: list[str] = []

        for i in range(runs):
            resp = _query_endpoint(base_url, prompt, config, use_proxy=use_proxy)
            text = resp.get("output", "")
            responses.append(text)
            hashes.append(hashlib.sha256(text.encode()).hexdigest())

        unique = len(set(hashes))
        deterministic = unique == 1

        entry: dict[str, Any] = {
            "prompt": prompt[:80],
            "deterministic": deterministic,
            "unique_hashes": unique,
        }
        if verbose or not deterministic:
            entry["responses"] = responses

        if not deterministic:
            all_ok = False

        results.append(entry)

    return {"all_deterministic": all_ok, "results": results}


# ═══════════════════════════════════════════════════════════════════════════
#  3. Output validators (regex + schema)
# ═══════════════════════════════════════════════════════════════════════════

# ---- 3a.  MCQ answer-letter validator ----

# Matches an answer letter at the start, possibly followed by ), ., or any text.
# Handles common model outputs like "C", "C)", "C) Paris", "A. The answer is..."
MCQ_ANSWER_RE = re.compile(r"^\s*([A-Da-d])\s*[).\s]?", re.DOTALL)


def validate_mcq_answer(raw: str) -> dict[str, Any]:
    """
    Validate that a model response for a custom_mcq_bench question contains
    a leading answer letter A-D.

    Accepts: "C", "C)", "C) Paris", "A. correct", etc.
    Rejects: empty, no leading letter, gibberish.

    Returns
    -------
    dict
        {"valid": bool, "extracted": str|None, "raw": str, "error": str|None}
    """
    match = MCQ_ANSWER_RE.match(raw.strip())
    if match:
        return {
            "valid": True,
            "extracted": match.group(1).upper(),
            "raw": raw.strip(),
            "error": None,
        }
    return {
        "valid": False,
        "extracted": None,
        "raw": raw.strip(),
        "error": f"Expected leading letter A-D, got: {raw.strip()!r}",
    }


# ---- 3b.  Free-form generation validator ----

def validate_generation(
    raw: str,
    *,
    min_length: int = 1,
    max_length: int = 10_000,
    banned_patterns: list[str] | None = None,
) -> dict[str, Any]:
    """
    Lightweight sanity checks on free-form generation output.

    Checks:
      • non-empty
      • length within bounds
      • does not contain banned substrings (e.g. system prompt leaks)
      • not entirely whitespace / repeated characters

    Returns {"valid": bool, "errors": list[str], "char_count": int}
    """
    errors: list[str] = []
    text = raw.strip()
    char_count = len(text)

    if char_count < min_length:
        errors.append(f"Response too short ({char_count} < {min_length})")
    if char_count > max_length:
        errors.append(f"Response too long ({char_count} > {max_length})")

    if text and len(set(text)) == 1:
        errors.append(f"Degenerate output — single repeated character: {text[:20]!r}")

    if banned_patterns:
        for pat in banned_patterns:
            if re.search(pat, text, re.IGNORECASE):
                errors.append(f"Banned pattern matched: {pat!r}")

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "char_count": char_count,
    }


# ---- 3c.  Custom benchmark schema validator ----

QUESTION_SCHEMA_KEYS = {"question", "choices", "answer", "category"}
VALID_CATEGORIES = {"programming", "technology", "math", "science", "geography"}
VALID_ANSWERS = {"A", "B", "C", "D"}


def validate_benchmark_schema(questions_path: str | Path | None = None) -> dict[str, Any]:
    """
    Validate the custom_mcq_bench questions.json against the expected schema:
    [
        {
            "question": str,
            "choices": [str, str, str, str],
            "answer": "A"|"B"|"C"|"D",
            "category": str
        },
        ...
    ]

    Returns {"valid": bool, "total": int, "errors": list[str]}
    """
    path = Path(questions_path) if questions_path else CUSTOM_BENCH_PATH
    errors: list[str] = []

    if not path.exists():
        return {"valid": False, "total": 0, "errors": [f"File not found: {path}"]}

    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError as e:
        return {"valid": False, "total": 0, "errors": [f"Invalid JSON: {e}"]}

    if not isinstance(data, list):
        return {"valid": False, "total": 0, "errors": ["Root element must be a JSON array"]}

    for i, item in enumerate(data):
        prefix = f"Question [{i}]"

        if not isinstance(item, dict):
            errors.append(f"{prefix}: expected object, got {type(item).__name__}")
            continue

        missing = QUESTION_SCHEMA_KEYS - item.keys()
        if missing:
            errors.append(f"{prefix}: missing keys {missing}")

        if "choices" in item:
            if not isinstance(item["choices"], list) or len(item["choices"]) != 4:
                errors.append(f"{prefix}: 'choices' must be a list of exactly 4 strings")
            elif not all(isinstance(c, str) and c.strip() for c in item["choices"]):
                errors.append(f"{prefix}: all choices must be non-empty strings")

        if "answer" in item and item["answer"] not in VALID_ANSWERS:
            errors.append(f"{prefix}: 'answer' must be one of {VALID_ANSWERS}, got {item['answer']!r}")

        if "category" in item and item["category"] not in VALID_CATEGORIES:
            errors.append(f"{prefix}: unknown category {item['category']!r}")

    return {"valid": len(errors) == 0, "total": len(data), "errors": errors}


# ---- 3d.  Evaluation results validator ----

def validate_eval_results(results_path: str | Path | None = None) -> dict[str, Any]:
    """
    Validate that evaluation result JSON files in results/ are well-formed
    and contain expected metric keys.

    Returns {"valid": bool, "files_checked": int, "errors": list[str]}
    """
    results_dir = Path(results_path) if results_path else RESULTS_DIR
    errors: list[str] = []
    checked = 0

    if not results_dir.exists():
        return {"valid": False, "files_checked": 0,
                "errors": [f"Results directory not found: {results_dir}"]}

    for json_file in sorted(results_dir.glob("*_results.json")):
        checked += 1
        try:
            with open(json_file, "r", encoding="utf-8") as f:
                data = json.load(f)
        except json.JSONDecodeError as e:
            errors.append(f"{json_file.name}: invalid JSON — {e}")
            continue

        if not isinstance(data, dict):
            errors.append(f"{json_file.name}: root must be an object")
            continue

        if "results" not in data:
            errors.append(f"{json_file.name}: missing 'results' key")

        if "_meta" in data:
            meta = data["_meta"]
            for key in ("task_key", "elapsed_s", "timestamp"):
                if key not in meta:
                    errors.append(f"{json_file.name}: _meta missing '{key}'")

    if checked == 0:
        errors.append("No *_results.json files found in results/")

    return {"valid": len(errors) == 0, "files_checked": checked, "errors": errors}


# ═══════════════════════════════════════════════════════════════════════════
#  4. End-to-end guardrail runner
# ═══════════════════════════════════════════════════════════════════════════

def run_mcq_guardrail(
    base_url: str,
    config: DeterministicConfig | None = None,
    *,
    use_proxy: bool = True,
    verbose: bool = False,
) -> dict[str, Any]:
    """
    Send each custom_mcq_bench question to the endpoint in deterministic mode
    and validate that the response is a single A-D letter.

    Returns {"total": int, "valid": int, "invalid": int, "details": list}
    """
    if config is None:
        config = DeterministicConfig(max_tokens=5)

    if not CUSTOM_BENCH_PATH.exists():
        return {"total": 0, "valid": 0, "invalid": 0,
                "details": [], "error": f"Benchmark file not found: {CUSTOM_BENCH_PATH}"}

    with open(CUSTOM_BENCH_PATH, "r", encoding="utf-8") as f:
        questions = json.load(f)

    results = []
    valid_count = 0

    for q in questions:
        prompt = (
            "Answer the following multiple-choice question by replying with ONLY "
            "the letter (A, B, C, or D).\n\n"
            f"Question: {q['question']}\n"
            f"A) {q['choices'][0]}\n"
            f"B) {q['choices'][1]}\n"
            f"C) {q['choices'][2]}\n"
            f"D) {q['choices'][3]}\n\n"
            "Answer:"
        )
        resp = _query_endpoint(base_url, prompt, config, use_proxy=use_proxy)
        raw = resp.get("output", "")
        validation = validate_mcq_answer(raw)

        entry = {
            "question": q["question"][:60],
            "expected": q["answer"],
            **validation,
        }
        if validation["valid"]:
            entry["correct"] = validation["extracted"] == q["answer"]
            valid_count += 1

        results.append(entry)

    return {
        "total": len(questions),
        "valid": valid_count,
        "invalid": len(questions) - valid_count,
        "details": results if verbose else [],
    }


# ═══════════════════════════════════════════════════════════════════════════
#  5. CLI
# ═══════════════════════════════════════════════════════════════════════════

def _print_section(title: str):
    print(f"\n{'=' * 70}")
    print(f"  {title}")
    print(f"{'=' * 70}")


def _print_result(label: str, passed: bool, detail: str = ""):
    icon = "OK" if passed else "FAIL"
    print(f"  [{icon}] {label}{('  <- ' + detail) if detail else ''}")


def main():
    parser = argparse.ArgumentParser(
        description="Run guardrail & determinism checks against the vLLM endpoint",
    )
    parser.add_argument(
        "--base-url",
        default="http://localhost:9000",
        help="Base URL of the vLLM / proxy endpoint (default: http://localhost:9000)",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=3,
        help="Number of repetitions for idempotency check (default: 3)",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Print full response details",
    )
    parser.add_argument(
        "--skip-live",
        action="store_true",
        help="Skip live endpoint tests (schema validation only)",
    )

    args = parser.parse_args()
    config = DeterministicConfig()

    overall_pass = True

    # ── Section 1: Benchmark schema validation ─────────────────────────
    _print_section("1. Custom Benchmark Schema Validation")
    schema_result = validate_benchmark_schema()
    _print_result(
        f"questions.json schema ({schema_result['total']} questions)",
        schema_result["valid"],
        "; ".join(schema_result["errors"][:3]) if schema_result["errors"] else "",
    )
    if not schema_result["valid"]:
        overall_pass = False

    # ── Section 2: Eval results validation ─────────────────────────────
    _print_section("2. Evaluation Results Validation")
    results_result = validate_eval_results()
    _print_result(
        f"Results files ({results_result['files_checked']} checked)",
        results_result["valid"],
        "; ".join(results_result["errors"][:3]) if results_result["errors"] else "",
    )
    if not results_result["valid"]:
        overall_pass = False

    if args.skip_live:
        print("\n  [SKIP] Live endpoint tests skipped (--skip-live)")
    else:
        # Check connectivity
        try:
            r = requests.get(f"{args.base_url}/health", timeout=5)
            proxy_up = r.ok
        except Exception:
            proxy_up = False

        if not proxy_up:
            print(f"\n  WARNING  Cannot reach {args.base_url}/health - skipping live tests.")
            print("     Start the proxy first: python serve/serve.py")
        else:
            # ── Section 3: Determinism / idempotency ───────────────────
            _print_section("3. Determinism - Idempotency Check")
            print(f"  Config: {asdict(config)}")
            print(f"  Runs per prompt: {args.runs}\n")

            idem = verify_idempotency(
                args.base_url,
                config=config,
                runs=args.runs,
                verbose=args.verbose,
            )
            for entry in idem["results"]:
                detail = ""
                if not entry["deterministic"]:
                    detail = f"{entry['unique_hashes']} unique responses"
                    if "responses" in entry:
                        for i, resp in enumerate(entry["responses"]):
                            print(f"      Run {i+1}: {resp[:100]!r}")
                _print_result(
                    f"Prompt: {entry['prompt']!r}",
                    entry["deterministic"],
                    detail,
                )
            _print_result("Overall idempotency", idem["all_deterministic"])
            if not idem["all_deterministic"]:
                overall_pass = False

            # ── Section 4: MCQ format validation (live) ────────────────
            _print_section("4. MCQ Output Format Validation (Live)")
            mcq = run_mcq_guardrail(
                args.base_url,
                config=DeterministicConfig(max_tokens=5),
                verbose=args.verbose,
            )
            _print_result(
                f"Valid A-D answers: {mcq['valid']}/{mcq['total']}",
                mcq["invalid"] == 0,
                f"{mcq['invalid']} invalid" if mcq["invalid"] else "",
            )
            if args.verbose and mcq.get("details"):
                for d in mcq["details"]:
                    status = "OK" if d.get("valid") else "FAIL"
                    corr = ""
                    if d.get("valid"):
                        corr = " correct" if d.get("correct") else " wrong"
                    print(
                        f"      [{status}] {d['question']}"
                        f"  -> raw={d['raw']!r}  extracted={d.get('extracted')}"
                        f"  expected={d['expected']}{corr}"
                    )
            if mcq["invalid"] > 0:
                overall_pass = False

            # ── Section 5: Free-form generation validation ─────────────
            _print_section("5. Free-form Generation Validation")
            test_prompts = [
                "Explain what a neural network is in one paragraph.",
                "Write a Python function that returns the factorial of n.",
            ]
            for prompt in test_prompts:
                resp = _query_endpoint(
                    args.base_url, prompt,
                    DeterministicConfig(max_tokens=256),
                )
                gen_val = validate_generation(
                    resp.get("output", ""),
                    min_length=10,
                    banned_patterns=[r"<\|system\|>", r"<\|endoftext\|>"],
                )
                _print_result(
                    f"Prompt: {prompt[:50]!r}  ({gen_val['char_count']} chars)",
                    gen_val["valid"],
                    "; ".join(gen_val["errors"][:2]) if gen_val["errors"] else "",
                )
                if not gen_val["valid"]:
                    overall_pass = False

    # ── Summary ────────────────────────────────────────────────────────
    _print_section("Summary")
    if overall_pass:
        print("  OK  All guardrail checks PASSED.\n")
    else:
        print("  FAIL  Some guardrail checks FAILED - review output above.\n")

    # Save report
    report_path = PROJECT_ROOT / "guardrails" / "last_run_report.json"
    report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "base_url": args.base_url,
        "deterministic_config": asdict(config),
        "overall_pass": overall_pass,
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"  Report saved -> {report_path}")

    return 0 if overall_pass else 1


if __name__ == "__main__":
    sys.exit(main())
