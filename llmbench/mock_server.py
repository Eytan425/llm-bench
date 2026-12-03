"""A fake OpenAI-compatible streaming server that behaves like a GPU: fixed prefill, and per-token
decode time that grows with the number of in-flight requests. Lets you test the tool with no GPU."""
import asyncio
import json
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse


def create_mock(prefill_ms=40.0, token_ms=8.0, slots=8, slowdown=0.15) -> FastAPI:
    app = FastAPI()
    state = {"active": 0}
    gate = asyncio.Semaphore(slots)  # only `slots` requests decode at once; others wait (queueing)

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        body = await request.json()
        n = min(int(body.get("max_tokens", 32)), 512)

        async def gen():
            async with gate:
                state["active"] += 1
                try:
                    await asyncio.sleep(prefill_ms / 1000)
                    for i in range(n):
                        await asyncio.sleep(token_ms * (1 + slowdown * (state["active"] - 1)) / 1000)
                        chunk = {"choices": [{"delta": {"content": f"tok{i} "}}]}
                        yield f"data: {json.dumps(chunk)}\n\n"
                    yield "data: [DONE]\n\n"
                finally:
                    state["active"] -= 1
        return StreamingResponse(gen(), media_type="text/event-stream")

    return app
