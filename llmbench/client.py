"""Streams one chat completion from an OpenAI-compatible server (vLLM, NVIDIA NIM, TGI, Ollama...)
and records time-to-first-token and inter-token gaps."""
import json
import time
import httpx
from .stats import RequestResult


async def one_request(client: httpx.AsyncClient, url: str, model: str, prompt: str,
                      max_tokens: int, api_key: str = "") -> RequestResult:
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    body = {"model": model, "stream": True, "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}]}
    start = time.perf_counter()
    last = None
    res = RequestResult(ok=False)
    try:
        async with client.stream("POST", url.rstrip("/") + "/chat/completions", json=body, headers=headers) as r:
            if r.status_code != 200:
                res.error = f"HTTP {r.status_code}"
                return res
            async for line in r.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    delta = json.loads(data)["choices"][0].get("delta", {})
                except (json.JSONDecodeError, KeyError, IndexError):
                    continue
                if not delta.get("content"):
                    continue
                now = time.perf_counter()
                if last is None:
                    res.ttft = now - start
                else:
                    res.gaps.append(now - last)
                last = now
                res.tokens += 1
        if res.tokens == 0:
            res.error = "no tokens"
            return res
        res.total = time.perf_counter() - start
        res.ok = True
    except (httpx.HTTPError, OSError) as e:
        res.error = type(e).__name__
    return res
