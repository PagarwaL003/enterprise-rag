"""Prometheus metrics, scraped from GET /metrics.

Labels are small fixed sets (stage names, outcomes) - never user names or questions, which
would explode the number of time series.
"""

from prometheus_client import Counter, Histogram

QUERIES = Counter("rag_queries_total", "Questions answered, by outcome", ["outcome"])
STAGE_SECONDS = Histogram("rag_stage_seconds", "Latency of each pipeline stage", ["stage"],
                          buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 15, 30, 60, 120))
GUARDRAIL_ACTIONS = Counter("rag_guardrail_actions_total", "Guardrail actions", ["stage", "action", "reason"])
RATE_LIMITED = Counter("rag_rate_limited_total", "Requests rejected by the rate limiter")
AUTH_FAILURES = Counter("rag_auth_failures_total", "Requests with a missing or invalid token")

KNOWN_STAGES = {"cache_lookup", "rewrite", "hybrid_search", "rerank", "injection_classifier",
                "time_to_first_token", "generation", "total"}


def outcome(done: dict) -> str:
    if done.get("cache"):
        return "cached"
    if any(g["stage"] == "input" for g in done.get("guardrails", [])):
        return "blocked"
    return "answered" if done.get("grounded") else "refused"


def observe_turn(done: dict) -> None:
    QUERIES.labels(outcome(done)).inc()
    for stage, ms in done.get("timings_ms", {}).items():
        if stage in KNOWN_STAGES:
            STAGE_SECONDS.labels(stage).observe(ms / 1000)
    for g in done.get("guardrails", []):
        reason = g.get("reason") or ",".join(g.get("kinds", []))
        GUARDRAIL_ACTIONS.labels(g["stage"], g["action"], reason).inc()
