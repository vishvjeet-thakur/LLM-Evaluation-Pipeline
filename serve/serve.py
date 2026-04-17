# serve/serve.py
#
# Async FastAPI proxy to a remote vLLM endpoint (running on RunPod).
# Single /generate endpoint — set "stream": true for SSE streaming.
# Non-blocking: uses httpx.AsyncClient so concurrent requests run in parallel.
#
# Startup:
#   cd serve && uvicorn serve:app --host 0.0.0.0 --port 9000

from fastapi import FastAPI
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel
from typing import Optional, List
import httpx
import json
import time

app = FastAPI(title="LLM Evaluation Pipeline — Serve Proxy")

# ── Remote vLLM config ──────────────────────────────────────────────────────
VLLM_BASE = "https://bzqdk5vb8wewyx-8888.proxy.runpod.net"
VLLM_CHAT = f"{VLLM_BASE}/v1/chat/completions"
MODEL_ID  = "mistralai/Mistral-7B-Instruct-v0.1"

# Shared async HTTP client — connection pooling across requests
http_client = httpx.AsyncClient(timeout=httpx.Timeout(120.0))


class GenerateRequest(BaseModel):
    prompt: str
    max_tokens: int = 100
    temperature: float = 0.7
    top_p: float = 0.9
    stop: Optional[List[str]] = None
    stream: bool = False


def _build_vllm_payload(req: GenerateRequest) -> dict:
    payload = {
        "model": MODEL_ID,
        "messages": [{"role": "user", "content": req.prompt}],
        "max_tokens": req.max_tokens,
        "temperature": req.temperature,
        "top_p": req.top_p,
        "stream": req.stream,
    }
    if req.stop:
        payload["stop"] = req.stop
    return payload


@app.on_event("shutdown")
async def shutdown():
    await http_client.aclose()


@app.get("/health")
async def health():
    try:
        r = await http_client.get(f"{VLLM_BASE}/v1/models")
        models = r.json().get("data", [])
        return {"status": "ok", "models": [m["id"] for m in models]}
    except Exception as e:
        return {"status": "error", "detail": str(e)}


@app.post("/generate")
async def generate(req: GenerateRequest):
    """
    Single generation endpoint.
    - stream=false (default): returns full JSON response.
    - stream=true: returns Server-Sent Events, token by token.
    """
    payload = _build_vllm_payload(req)

    if not req.stream:
        # ── Batch mode (async, non-blocking) ────────────────────────────
        t0 = time.perf_counter()
        r = await http_client.post(VLLM_CHAT, json=payload)
        r.raise_for_status()
        data = r.json()
        elapsed = time.perf_counter() - t0
        choice = data["choices"][0]
        return JSONResponse({
            "output": choice["message"]["content"],
            "model": data.get("model", MODEL_ID),
            "finish_reason": choice.get("finish_reason", ""),
            "usage": data.get("usage", {}),
            "latency_s": round(elapsed, 3),
        })

    # ── Streaming mode (SSE, async) ─────────────────────────────────────
    async def _sse_generator():
        t0 = time.perf_counter()
        ttft = None
        token_count = 0

        async with http_client.stream("POST", VLLM_CHAT, json=payload) as r:
            r.raise_for_status()
            async for line in r.aiter_lines():
                if not line or not line.startswith("data:"):
                    continue
                raw = line[len("data:"):].strip()
                if raw == "[DONE]":
                    break
                try:
                    chunk = json.loads(raw)
                    delta = chunk["choices"][0].get("delta", {}).get("content", "")
                    if delta:
                        if ttft is None:
                            ttft = round(time.perf_counter() - t0, 3)
                        token_count += 1
                        yield f"data: {json.dumps({'token': delta, 'index': token_count})}\n\n"
                except (json.JSONDecodeError, KeyError, IndexError):
                    continue

        summary = {
            "done": True,
            "tokens": token_count,
            "latency_s": round(time.perf_counter() - t0, 3),
            "ttft_s": ttft,
        }
        yield f"data: {json.dumps(summary)}\n\n"

    return StreamingResponse(_sse_generator(), media_type="text/event-stream")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("serve:app", host="0.0.0.0", port=9000, reload=True)