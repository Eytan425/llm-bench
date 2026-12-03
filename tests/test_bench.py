import asyncio
import httpx
import pytest
import uvicorn
from llmbench.gpu import parse_line
from llmbench.mock_server import create_mock
from llmbench.report import markdown
from llmbench.runner import run_level
from llmbench.stats import RequestResult, percentile, summarize


def test_percentile_interpolates():
    assert percentile([1, 2, 3, 4, 5], .5) == 3
    assert percentile([10, 20], .5) == 15
    assert percentile([], .9) == 0.0


def test_summarize_counts_errors_and_throughput():
    ok = RequestResult(ok=True, ttft=.1, total=1.0, tokens=10, gaps=[.1] * 9)
    bad = RequestResult(ok=False, error="HTTP 500")
    s = summarize([ok, ok, bad], wall_seconds=2.0)
    assert s["errors"] == 1 and s["output_tokens_per_s"] == 10.0 and s["ttft_ms"]["p50"] == 100.0


def test_parse_nvidia_smi_line():
    assert parse_line("87, 20480, 312.45") == {"util_pct": 87.0, "mem_mib": 20480.0, "power_w": 312.45}
    assert parse_line("garbage") is None


@pytest.fixture
async def server():
    cfg = uvicorn.Config(create_mock(prefill_ms=10, token_ms=3, slots=4), port=18765, log_level="error")
    srv = uvicorn.Server(cfg)
    task = asyncio.create_task(srv.serve())
    for _ in range(50):
        try:
            async with httpx.AsyncClient() as c:
                await c.get("http://127.0.0.1:18765/openapi.json")
            break
        except httpx.HTTPError:
            await asyncio.sleep(0.1)
    yield "http://127.0.0.1:18765/v1"
    srv.should_exit = True
    await task


async def test_end_to_end_measures_streaming(server):
    r = await run_level(server, "m", concurrency=2, num_requests=6, max_tokens=8)
    assert r["errors"] == 0 and r["requests"] == 6
    assert r["ttft_ms"]["p50"] >= 10          # at least the prefill time
    assert r["inter_token_ms"]["p50"] > 0
    assert r["output_tokens_per_s"] > 0


async def test_queueing_raises_ttft_at_high_concurrency(server):
    lo = await run_level(server, "m", concurrency=2, num_requests=8, max_tokens=8)
    hi = await run_level(server, "m", concurrency=16, num_requests=32, max_tokens=8)
    assert hi["ttft_ms"]["p99"] > lo["ttft_ms"]["p99"]


async def test_errors_reported_when_server_down():
    r = await run_level("http://127.0.0.1:1/v1", "m", concurrency=2, num_requests=4, max_tokens=4)
    assert r["errors"] == 4 and r["req_per_s"] == 0


def test_report_markdown_has_table_and_peak():
    row = lambda c, t: {"concurrency": c, "req_per_s": 1, "output_tokens_per_s": t, "errors": 0,
                        "ttft_ms": {"p50": 1, "p99": 1}, "inter_token_ms": {"p50": 1, "p99": 1}}
    md = markdown([row(1, 100), row(8, 400)], "m", "u")
    assert "| 8 |" in md and "Peak throughput: **400" in md
