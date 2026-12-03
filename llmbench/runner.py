import asyncio
import time
import httpx
from .client import one_request
from .gpu import GpuSampler
from .stats import summarize

DEFAULT_PROMPT = "Explain how dynamic batching improves GPU utilisation for LLM inference."


async def run_level(url, model, concurrency, num_requests, max_tokens, prompt=DEFAULT_PROMPT, api_key=""):
    """Closed-loop load: keep `concurrency` requests in flight until num_requests are done."""
    sem = asyncio.Semaphore(concurrency)
    limits = httpx.Limits(max_connections=concurrency + 4)
    sampler = GpuSampler()
    async with httpx.AsyncClient(timeout=120, limits=limits) as client:
        async def task():
            async with sem:
                return await one_request(client, url, model, prompt, max_tokens, api_key)
        sampler.start()
        t0 = time.perf_counter()
        results = await asyncio.gather(*(task() for _ in range(num_requests)))
        wall = time.perf_counter() - t0
    out = summarize(list(results), wall)
    out["concurrency"] = concurrency
    gpu = await sampler.stop()
    if gpu:
        out["gpu"] = gpu
    errs = sorted({r.error for r in results if r.error})
    if errs:
        out["error_types"] = errs
    return out


async def sweep(url, model, levels, requests_per_level, max_tokens, api_key=""):
    return [await run_level(url, model, c, max(requests_per_level, c * 2), max_tokens, api_key=api_key)
            for c in levels]
