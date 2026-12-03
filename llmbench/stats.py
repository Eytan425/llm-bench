from dataclasses import dataclass, field


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * p
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


@dataclass
class RequestResult:
    ok: bool
    ttft: float = 0.0           # seconds to first token
    total: float = 0.0          # seconds, whole request
    tokens: int = 0             # streamed content chunks (≈ tokens)
    gaps: list[float] = field(default_factory=list)  # inter-token gaps (s)
    error: str = ""


def summarize(results: list[RequestResult], wall_seconds: float) -> dict:
    good = [r for r in results if r.ok]
    gaps = [g for r in good for g in r.gaps]
    total_tokens = sum(r.tokens for r in good)
    ms = lambda v: round(v * 1000, 2)
    return {
        "requests": len(results),
        "errors": len(results) - len(good),
        "wall_s": round(wall_seconds, 3),
        "req_per_s": round(len(good) / wall_seconds, 2) if wall_seconds else 0,
        "output_tokens_per_s": round(total_tokens / wall_seconds, 1) if wall_seconds else 0,
        "ttft_ms": {"p50": ms(percentile([r.ttft for r in good], .5)),
                    "p95": ms(percentile([r.ttft for r in good], .95)),
                    "p99": ms(percentile([r.ttft for r in good], .99))},
        "inter_token_ms": {"p50": ms(percentile(gaps, .5)), "p99": ms(percentile(gaps, .99))},
        "latency_ms": {"p50": ms(percentile([r.total for r in good], .5)),
                       "p99": ms(percentile([r.total for r in good], .99))},
    }
