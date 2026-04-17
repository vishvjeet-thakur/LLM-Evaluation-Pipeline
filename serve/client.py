# serve/client.py
#
# Python client for the serve.py proxy.
# Supports: batch, streaming (SSE), configurable decoding, concurrent requests.

import requests
import json
import asyncio
import aiohttp
import time
from dataclasses import dataclass
from typing import Optional, List, Iterator

BASE_URL = "http://localhost:9000"


@dataclass
class DecodingParams:
    max_tokens: int = 100
    temperature: float = 0.7
    top_p: float = 0.9
    stop: Optional[List[str]] = None

    def to_dict(self) -> dict:
        d = {"max_tokens": self.max_tokens, "temperature": self.temperature, "top_p": self.top_p}
        if self.stop:
            d["stop"] = self.stop
        return d


# ── Batch (non-streaming) ──────────────────────────────────────────────────

def generate(prompt: str, params: DecodingParams = None, base_url: str = BASE_URL) -> dict:
    params = params or DecodingParams()
    payload = {"prompt": prompt, "stream": False, **params.to_dict()}
    r = requests.post(f"{base_url}/generate", json=payload, timeout=120)
    r.raise_for_status()
    return r.json()


# ── Streaming (SSE) ────────────────────────────────────────────────────────

def generate_stream(prompt: str, params: DecodingParams = None, base_url: str = BASE_URL) -> Iterator[str]:
    """Yields tokens one-by-one. Final yield is a summary dict."""
    params = params or DecodingParams()
    payload = {"prompt": prompt, "stream": True, **params.to_dict()}
    with requests.post(f"{base_url}/generate", json=payload, stream=True, timeout=120) as r:
        r.raise_for_status()
        for line in r.iter_lines(decode_unicode=True):
            if not line or not line.startswith("data:"):
                continue
            data = json.loads(line[len("data:"):].strip())
            if data.get("done"):
                yield data
                break
            yield data.get("token", "")


# ── Async (for concurrent requests) ────────────────────────────────────────

async def generate_async(prompt: str, params: DecodingParams = None, base_url: str = BASE_URL) -> dict:
    params = params or DecodingParams()
    payload = {"prompt": prompt, "stream": False, **params.to_dict()}
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=120)) as session:
        async with session.post(f"{base_url}/generate", json=payload) as resp:
            resp.raise_for_status()
            return await resp.json()


async def generate_concurrent(prompts: list[str], params: DecodingParams = None, base_url: str = BASE_URL) -> list[dict]:
    tasks = [generate_async(p, params, base_url) for p in prompts]
    return await asyncio.gather(*tasks, return_exceptions=True)


# ── Quick test ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=== Batch ===")
    result = generate("Explain transformers in one sentence.", DecodingParams(temperature=0.7))
    print(f"Output: {result['output']}\nLatency: {result['latency_s']}s\n")

    print("=== Streaming ===")
    for chunk in generate_stream("What is attention?", DecodingParams(max_tokens=80)):
        if isinstance(chunk, dict):
            print(f"\n[Done] {chunk}")
        else:
            print(chunk, end="", flush=True)
    print()