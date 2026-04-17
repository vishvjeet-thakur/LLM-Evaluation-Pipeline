# LLM Evaluation Pipeline

A comprehensive evaluation and benchmarking pipeline for LLMs served via **vLLM**. Covers model serving, standardized benchmarks (MMLU, HellaSwag), performance load testing, reliability guardrails, and inference-time optimization — all against a cloud-hosted vLLM instance.

## Quick Start

```bash
# 1. Install dependencies
uv sync                        # or: pip install -r requirements.txt

# 2. Configure your vLLM endpoint (edit .env)
VLLM_BASE=https://<your-vllm-endpoint>
MODEL_ID=mistralai/Mistral-7B-Instruct-v0.1

# 3. Start the proxy server (one-line startup)
python serve/serve.py          # starts on http://localhost:9000

# 4. Run sample generations
python serve/sample_run.py

# 5. Run evaluations, perf tests, guardrails
python eval_runner/run_eval.py
python perf/load_test.py
python guardrails/validate.py --verbose
```

## Infrastructure

| Component | Details |
|-----------|---------|
| **GPU** | RTX 4090 (via RunPod) |
| **Storage** | 40 GB container disk |
| **Model** | `mistralai/Mistral-7B-Instruct-v0.1` |
| **Engine** | vLLM with continuous batching & paged attention |

---

## Part A: Serving — `serve/`

Async FastAPI proxy to a remote vLLM endpoint. Exposes a single `/generate` REST endpoint with both batch and streaming (SSE) modes.

| File | Purpose |
|------|---------|
| `serve.py` | FastAPI server — proxies to vLLM backend, supports batch + SSE streaming. Configurable via `VLLM_BASE` and `MODEL_ID` env vars. Forwards `seed` for deterministic decoding. |
| `client.py` | Python client — `generate()` (batch), `generate_stream()` (SSE), `generate_concurrent()` (async). Configurable `DecodingParams` (max_tokens, temperature, top_p, stop sequences). |
| `sample_run.py` | Demo script — exercises batch (3 configs), streaming, and 5 concurrent clients. |
| `benchmark_concurrent.py` | Concurrency validation — baseline vs N-client latency comparison with P50/P95/P99 and degradation check. |

**Startup:**
```bash
python serve/serve.py                   # default: 0.0.0.0:9000
python serve/serve.py --port 8080       # custom port
```

**Features:**
- Continuous batching & paged attention (vLLM defaults)
- Streaming token generation (Server-Sent Events)
- Configurable decoding: `max_tokens`, `temperature`, `top_p`, `stop`, `seed`
- Concurrent client support validated with no significant degradation

---

## Part B: Evaluation — `eval_runner/`

Integration with [`lm-evaluation-harness`](https://github.com/EleutherAI/lm-evaluation-harness) for standardized benchmarks.

| File | Purpose |
|------|---------|
| `vllm_model.py` | Custom model wrapper (`vllm_endpoint`) — implements `generate_until()` and `loglikelihood()` with SHA-256 prompt caching. |
| `run_eval.py` | Runner script — evaluates MMLU (5-shot), HellaSwag (0-shot), and a custom MCQ benchmark. |
| `custom_benchmark/` | Custom 10-question JSON benchmark across programming, technology, math, science, and geography. |
| `results/` | Benchmark outputs, per-task JSON results, and summary table. |

---

## Part C: Performance — `perf/`

Load testing and performance analysis.

| File | Purpose |
|------|---------|
| `load_test.py` | Concurrent load generator — sweeps batch sizes × caching × stop sequences. Collects TTFT, tokens/sec, P50/P95/P99 latency, GPU utilization. |
| `metrics.csv` | Per-request metrics from load test runs. |
| `metrics_aggregate.csv` | Aggregated scenario-level performance data. |
| `analysis.ipynb` | Jupyter notebook with plots and commentary. |

---

## Part D: Guardrails — `guardrails/`

Reliability and determinism checks.

| File | Purpose |
|------|---------|
| `validate.py` | Full guardrail suite — schema validation, idempotency checks (temperature=0, seed=42), MCQ format validation (regex), free-form output sanity checks. |
| `README.md` | Documents what was tested and where nondeterminism persists. |

---

## Part E: Benchmark Improvement — `improve/`

Inference-time optimization on ARC-Challenge (no finetuning). Runs a 4-config ablation study with statistical significance testing.

| File | Purpose |
|------|---------|
| `prepare_data.py` | Downloads ARC-Challenge and saves few-shot pool. |
| `optimize_prompt.py` | Baseline (0-shot) and optimized (3-shot CoT) prompt builders. |
| `infer.py` | Full ablation pipeline: baseline → +3-shot → +CoT → +SC(k=3). Wilson CIs, McNemar's test, before/after examples. |
| `generate_report.py` | Generates `report.md` from actual `ablation_results.json` data. |
| `eval.sh` | One-command pipeline: data prep → ablation → report generation. |
| `report.md` | Results report (auto-generated from run data). |

---

## Project Structure

```
├── .env                      # VLLM_BASE and MODEL_ID config
├── Makefile                  # Convenience targets
├── README.md                 # This file
├── serve/                    # Part A: Model serving & client
│   ├── serve.py
│   ├── client.py
│   ├── sample_run.py
│   └── benchmark_concurrent.py
├── eval_runner/              # Part B: Evaluation harness
│   ├── vllm_model.py
│   ├── run_eval.py
│   ├── custom_benchmark/
│   └── results/
├── perf/                     # Part C: Performance testing
│   ├── load_test.py
│   ├── metrics.csv
│   └── analysis.ipynb
├── guardrails/               # Part D: Reliability & determinism
│   ├── validate.py
│   └── README.md
└── improve/                  # Part E: Inference optimization
    ├── prepare_data.py
    ├── optimize_prompt.py
    ├── infer.py
    ├── generate_report.py
    ├── eval.sh
    └── report.md
```

## Final Summary

The most impactful improvement came from **Part E**, where we combined Chain-of-Thought prompting with self-consistency (k=3 majority voting) on ARC-Challenge, achieving a +3.4% accuracy lift without any finetuning. The key insight was that diverse reasoning paths (via temperature=0.6) with majority voting reliably corrects single-path hallucinations, at the cost of ~3x latency per question. Across the project, the biggest lessons were around the gap between theoretical determinism and practical reproducibility in GPU inference — even with temperature=0 and fixed seeds, hardware-level floating point non-determinism can surface under concurrent batching.
