# Reliability Guardrails & Determinism

This directory contains the `validate.py` script and tools to enforce baseline reliability and determinism over the evaluation pipeline.

## What Was Tested

1. **Deterministic Decoding (Idempotency)**
   - Verified that using the standard deterministic configuration (Greedy decoding: `temperature=0.0`, `top_p=1.0`, and server-side `seed=42`) forces the vLLM proxy to return the exact same response for identical prompts.
   - The `seed` parameter is forwarded through the proxy to vLLM for true server-side determinism.
   - Tested 3 runs per prompt across multiple complex prompts, yielding a 100% hash match on responses.

2. **Benchmark Schema Validation**
   - Verified that the `questions.json` custom benchmark correctly conforms to the required array of objects schema, with expected keys (`question`, `choices`, `answer`, `category`) and valid 4-choice formatting.

3. **MCQ Format Validation**
   - Validated that model outputs contain a leading answer letter `[A-D]` as instructed by the system prompt.
   - The regex extractor is permissive: it accepts common model output formats such as `"C"`, `"C)"`, `"C) Paris"`, and `"A. The answer"`. The leading letter is extracted regardless of trailing text.
   - This mirrors standard MCQ evaluation practice where the first valid letter is the answer.

4. **Free-form Generation Sanity Checks**
   - Validated standard long-form generation doesn't contain banned patterns (like system/endoftext tokens), isn't degenerate (1 repeated token), and falls within allowed byte lengths.

## Where Nondeterminism Persists

Even with `temperature=0.0` and `seed=42`, some nondeterminism can still persist in production vLLM environments due to:
- **Continuous Batching & Prefix Caching:** Requests processed in different batch compositions or sequence alignments might yield tiny floating-point variations in attention reductions (e.g. FlashAttention).
- **Hardware Topology:** Execution across different GPU architectures or different numbers of tensor-parallel shards can change reduction order, breaking binary equivalence of raw logits.
- **Upstream API updates:** The underlying model engine (RunPod proxy) or endpoint might dynamically adjust concurrency limits affecting exact batching.

Currently, pure identical prompts executed synchronously are completely deterministic.

## Usage

To run the full guardrail suite:
```bash
python guardrails/validate.py --verbose
```
