# ── LLM Evaluation Pipeline ─────────────────────────────────────────────
# Set VLLM_BASE and MODEL_ID in .env or export them before running.

.PHONY: serve sample bench eval eval-quick perf guardrails

serve:
	cd serve && uv run python serve.py

sample:
	uv run python serve/sample_run.py

bench:
	uv run python serve/benchmark_concurrent.py

eval:
	uv run python eval_runner/run_eval.py

eval-quick:
	uv run python eval_runner/run_eval.py --tasks custom_mcq_bench --limit 10

perf:
	uv run python perf/load_test.py

guardrails:
	uv run python guardrails/validate.py --verbose
