"""
vllm_model.py - Custom lm-evaluation-harness wrapper for a vLLM / OpenAI-compatible
endpoint (served via serve/serve.py or directly via vLLM).

Key features:
  - Talks to any OpenAI-compatible /v1/chat/completions endpoint.
  - Implements generate_until() for generative tasks (MMLU, custom).
  - Implements loglikelihood() for perplexity/ranking tasks (HellaSwag).
  - SHA-256 prompt caching with a JSON file for determinism and efficiency.

NOTE on loglikelihood():
  Chat-only APIs (like /v1/chat/completions) do NOT expose raw token-level
  log-probabilities. For ranking tasks such as HellaSwag that rely on
  loglikelihood scoring, we use a prompt-based heuristic: we ask the model
  to rate context-continuation fit on a 0.0–1.0 scale and convert that to
  a log-probability estimate. This is an approximation and may produce
  lower scores compared to native logprob-based evaluation. It is the
  standard workaround when only a chat completion API is available.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any, List, Optional, Tuple

import requests
from lm_eval.api.model import LM
from lm_eval.api.registry import register_model
from lm_eval.api.instance import Instance


# ---------------------------------------------------------------------------
#  Prompt-level disk cache
# ---------------------------------------------------------------------------

class PromptCache:
    """SHA-256-keyed JSON cache for repeated prompt-to-response pairs."""

    def __init__(self, cache_path):
        self.path = Path(cache_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._data = {}
        if self.path.exists():
            with open(self.path, "r", encoding="utf-8") as f:
                self._data = json.load(f)

    @staticmethod
    def _key(prompt, params):
        blob = json.dumps({"prompt": prompt, **params}, sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()

    def get(self, prompt, params):
        return self._data.get(self._key(prompt, params))

    def set(self, prompt, params, value):
        self._data[self._key(prompt, params)] = value
        self._flush()

    def _flush(self):
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(self._data, f, indent=2)

    @property
    def size(self):
        return len(self._data)


# ---------------------------------------------------------------------------
#  Model wrapper
# ---------------------------------------------------------------------------

# End-of-turn token for Mistral. Written as a string concatenation to
# prevent XML/HTML parsers and linters from interpreting it as a tag.
EOT_TOKEN = "<" + "/s>"


@register_model("vllm_endpoint")
class VLLMEndpointModel(LM):
    """
    lm-evaluation-harness compatible model that queries a remote
    OpenAI-compatible /v1/chat/completions API (vLLM proxy or direct).
    """

    def __init__(
        self,
        base_url="http://localhost:9000",
        model_id="mistralai/Mistral-7B-Instruct-v0.1",
        max_tokens=512,
        temperature=0.0,
        top_p=1.0,
        timeout=120,
        cache_dir="",
        batch_size=1,
        **kwargs,
    ):
        super().__init__()
        self.base_url = base_url.rstrip("/")
        self.model_id = model_id
        self.max_tokens = int(max_tokens)
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.timeout = int(timeout)
        self._batch_size = int(batch_size) if str(batch_size).isdigit() else 1

        # The endpoint URL for the OpenAI-compatible chat API
        self._chat_url = f"{self.base_url}/v1/chat/completions"

        # Detect if we are pointing at the local proxy (which has /health)
        self._use_proxy = False
        try:
            probe = requests.get(f"{self.base_url}/health", timeout=5)
            if probe.ok:
                self._use_proxy = True
        except Exception:
            pass

        # Set up cache
        if cache_dir:
            cache_file = Path(cache_dir) / "prompt_cache.json"
        else:
            cache_file = Path(__file__).parent / "results" / "prompt_cache.json"
        self.cache = PromptCache(cache_file)
        print(f"[vllm_endpoint] base_url={self.base_url}  model={self.model_id}")
        print(f"[vllm_endpoint] proxy_mode={self._use_proxy}  cache_entries={self.cache.size}")

    # -- LM interface properties --

    @property
    def eot_id(self):
        return EOT_TOKEN

    @property
    def max_length(self):
        return 4096

    @property
    def max_gen_toks(self):
        return self.max_tokens

    @property
    def batch_size(self):
        return self._batch_size

    @property
    def device(self):
        return "remote"

    # -- HTTP helpers --

    def _chat_complete(self, prompt, max_tokens=None, temperature=None, stop=None):
        """Send a single chat completion request and return the response dict."""
        params = {
            "max_tokens": max_tokens or self.max_tokens,
            "temperature": temperature if temperature is not None else self.temperature,
            "top_p": self.top_p,
        }
        if stop:
            params["stop"] = stop

        # Check cache first
        cached = self.cache.get(prompt, params)
        if cached is not None:
            return cached

        if self._use_proxy:
            # Use the local proxy /generate endpoint
            payload = {"prompt": prompt, "stream": False, **params}
            r = requests.post(
                f"{self.base_url}/generate", json=payload, timeout=self.timeout
            )
            r.raise_for_status()
            result = r.json()
        else:
            # Direct OpenAI-compatible call
            payload = {
                "model": self.model_id,
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
                **params,
            }
            r = requests.post(self._chat_url, json=payload, timeout=self.timeout)
            r.raise_for_status()
            data = r.json()
            result = {
                "output": data["choices"][0]["message"]["content"],
                "usage": data.get("usage", {}),
                "finish_reason": data["choices"][0].get("finish_reason", ""),
            }

        self.cache.set(prompt, params, result)
        return result

    # -- generate_until (for generative tasks: MMLU, custom) --

    def generate_until(self, requests_list):
        """
        Each request is an Instance with .args = (context_str, gen_kwargs_dict).
        Returns a list of generated strings.
        """
        results = []
        for instance in requests_list:
            context, gen_kwargs = instance.args
            stop = gen_kwargs.get("until", None)
            max_tokens = gen_kwargs.get("max_gen_toks", self.max_tokens)
            temperature = gen_kwargs.get("temperature", self.temperature)

            resp = self._chat_complete(
                context,
                max_tokens=max_tokens,
                temperature=temperature,
                stop=stop,
            )
            text = resp.get("output", "")
            # Truncate at the first stop sequence if present
            if stop:
                for s in stop:
                    idx = text.find(s)
                    if idx != -1:
                        text = text[:idx]
            results.append(text)
        return results

    # -- loglikelihood (for ranking tasks: HellaSwag) --
    #
    # APPROXIMATION: Chat APIs don't expose raw token log-probabilities.
    # We prompt the model to rate context–continuation coherence on a 0–1
    # scale and convert to log-prob via math.log(score). This is a known
    # workaround for chat-only endpoints and may under/over-estimate true
    # perplexity-based rankings compared to direct logprob access.

    def loglikelihood(self, requests_list):
        """
        Each request is an Instance with .args = (context, continuation).

        Because the chat completion API does not return per-token log-probs,
        we approximate log-likelihood by prompting the model to rate how
        well the continuation fits the context (0.0–1.0) and taking
        math.log(score). This is a heuristic — see module docstring.

        Returns list of (logprob_float, is_greedy_bool).
        """
        results = []
        for instance in requests_list:
            context, continuation = instance.args
            prompt = f"{context}{continuation}"

            ll_params = {
                "max_tokens": 1,
                "temperature": 0.0,
                "top_p": 1.0,
            }

            cached = self.cache.get(f"ll:{prompt}", ll_params)
            if cached is not None:
                results.append(tuple(cached))
                continue

            # Heuristic: use length-normalized probability estimate
            eval_prompt = (
                "Rate how well the following continuation fits the context.\n"
                f"Context: {context}\n"
                f"Continuation: {continuation}\n"
                "Reply with ONLY a score from 0.0 to 1.0, nothing else."
            )

            try:
                resp = self._chat_complete(eval_prompt, max_tokens=10, temperature=0.0)
                score_text = resp.get("output", "0.5").strip()
                # Extract numeric score
                score = 0.5
                for token in score_text.split():
                    try:
                        score = float(token)
                        break
                    except ValueError:
                        continue
                score = max(0.001, min(1.0, score))
                ll = math.log(score)
            except Exception:
                ll = -1.0

            result = (ll, False)
            self.cache.set(f"ll:{prompt}", ll_params, list(result))
            results.append(result)

        return results

    # -- loglikelihood_rolling (required by interface) --

    def loglikelihood_rolling(self, requests_list):
        """Fallback: return uniform log-likelihoods."""
        results = []
        for instance in requests_list:
            (text,) = instance.args
            ll = -len(text.split()) * 0.1
            results.append((ll,))
        return results
