import argparse
import asyncio
import json
import os
from .report import markdown
from .runner import sweep


def main():
    ap = argparse.ArgumentParser(prog="llmbench", description="Benchmark an OpenAI-compatible LLM server.")
    ap.add_argument("--url", default="http://localhost:8000/v1", help="base URL incl. /v1 (vLLM, NIM, Ollama...)")
    ap.add_argument("--model", default="default")
    ap.add_argument("--concurrency", default="1,2,4,8,16,32", help="comma-separated levels")
    ap.add_argument("--requests", type=int, default=32, help="min requests per level")
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--out", default="results", help="directory for report.md / results.json")
    a = ap.parse_args()
    levels = [int(x) for x in a.concurrency.split(",")]
    rows = asyncio.run(sweep(a.url, a.model, levels, a.requests, a.max_tokens, os.getenv("OPENAI_API_KEY", "")))
    os.makedirs(a.out, exist_ok=True)
    json.dump(rows, open(f"{a.out}/results.json", "w"), indent=2)
    md = markdown(rows, a.model, a.url)
    open(f"{a.out}/report.md", "w").write(md)
    print(md)


if __name__ == "__main__":
    main()
