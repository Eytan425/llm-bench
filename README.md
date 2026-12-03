# llm-bench

A load-testing and benchmarking tool for LLM inference servers. It talks to any **OpenAI-compatible streaming API**, which includes **vLLM, NVIDIA NIM, TGI and Ollama**, and answers the questions you face when deploying a model on GPUs:

- How many output tokens/s can this deployment sustain?
- How does **time-to-first-token (TTFT)** and **inter-token latency** degrade as concurrency rises?
- Where is the saturation point, where adding load only adds queueing?
- How busy is the GPU while doing it?

> **Note:** built with AI assistance (Claude) as a vibe-coding exercise; I reviewed and run the code and tests. It has been validated against a simulated server only, not yet against a real GPU deployment.

## What it measures
Streams each response and timestamps every token chunk, so it reports per concurrency level: requests/s, aggregate output tokens/s, TTFT p50/p95/p99, inter-token latency p50/p99, end-to-end latency, and error counts. A concurrency sweep produces a markdown table plus `results.json`, and flags the point where p99 TTFT doubles.

If `nvidia-smi` is present on the machine running the benchmark, it also samples GPU utilisation, memory and power during each level.

## Usage
```bash
pip install -r requirements.txt

# against a real server (vLLM, NIM, Ollama...)
python -m llmbench --url http://localhost:8000/v1 --model meta-llama/Llama-3.1-8B-Instruct \
    --concurrency 1,2,4,8,16,32 --max-tokens 128

# no GPU? try it on the built-in simulated server
python -c "import uvicorn; from llmbench.mock_server import create_mock; uvicorn.run(create_mock(), port=8000)"
python -m llmbench --model mock
```
Set `OPENAI_API_KEY` for servers that need auth (NIM hosted endpoints, OpenRouter).

## Example output (simulated server: 8 decode slots, 40 ms prefill, 8 ms/token)
| concurrency | req/s | out tok/s | TTFT p50 | TTFT p99 | inter-token p50 |
|---|---|---|---|---|---|
| 1 | 3.22 | 103 | 51 ms | 75 ms | 8.3 ms |
| 4 | 9.0 | 288 | 57 ms | 58 ms | 12.4 ms |
| 8 | 13.2 | 422 | 63 ms | 65 ms | 17.5 ms |
| 16 | 13.3 | 426 | 656 ms | 665 ms | 17.5 ms |
| 32 | 13.3 | 424 | 1858 ms | 1878 ms | 17.5 ms |

Throughput plateaus once the 8 slots are full and extra concurrency turns into TTFT, the same shape you see when a real GPU server hits its batch / KV-cache limit.

## Tests
`pytest` covers percentile math, stats aggregation, `nvidia-smi` parsing, end-to-end streaming measurement against the mock server, queueing behaviour, and error handling.

## Ideas / next steps
Run against a real vLLM/NIM deployment and publish results; add prompt-length sweeps (prefill cost); open-loop (fixed arrival rate) load; Prometheus/DCGM metrics scraping.
