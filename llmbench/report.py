def markdown(rows: list[dict], model: str, url: str) -> str:
    lines = [f"# LLM inference benchmark\n", f"Target: `{url}`  Model: `{model}`\n",
             "| concurrency | req/s | out tok/s | TTFT p50 | TTFT p99 | inter-token p50 | inter-token p99 | errors |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['concurrency']} | {r['req_per_s']} | {r['output_tokens_per_s']} | "
                     f"{r['ttft_ms']['p50']} ms | {r['ttft_ms']['p99']} ms | "
                     f"{r['inter_token_ms']['p50']} ms | {r['inter_token_ms']['p99']} ms | {r['errors']} |")
    best = max(rows, key=lambda r: r["output_tokens_per_s"])
    lines.append(f"\nPeak throughput: **{best['output_tokens_per_s']} tok/s** at concurrency {best['concurrency']}.")
    knee = next((r for r in rows if r["ttft_ms"]["p99"] > 2 * rows[0]["ttft_ms"]["p99"]), None)
    if knee:
        lines.append(f"p99 TTFT doubled versus the lowest load by concurrency {knee['concurrency']} (queueing starts to dominate).")
    gpu = [r["gpu"] for r in rows if "gpu" in r]
    if gpu:
        lines.append(f"GPU (client-side nvidia-smi): peak avg util {max(g['avg_util_pct'] for g in gpu)}%.")
    return "\n".join(lines) + "\n"
