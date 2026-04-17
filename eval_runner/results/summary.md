# Evaluation Results Summary

**Date:** 2026-04-17 18:41 UTC
**Model:** mistralai/Mistral-7B-Instruct-v0.1

| Task | Accuracy (%) | Acc Norm (%) | Exact Match (%) | Time (s) |
|------|-------------|-------------|-----------------|----------|
| custom_mcq_bench | - | - | 0.0 | 21.14 |

---

## Notes
- MMLU: 5-shot, accuracy across 57 subjects
- HellaSwag: 0-shot, log-likelihood approximation via chat API
- custom_mcq_bench: 0-shot, exact letter match on 10 custom questions
- All results cached via SHA-256 prompt cache for deterministic re-runs
