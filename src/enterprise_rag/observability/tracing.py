"""OpenTelemetry tracing: one trace per question, one span per pipeline stage.

Vendor-neutral OTLP, so the same spans go to Jaeger (docker compose --profile tracing),
Langfuse, Grafana Tempo, Honeycomb... Without RAG_OTEL_ENDPOINT the OpenTelemetry API is a
no-op and costs nothing.

Spans are started with an explicit parent instead of being made "current": the pipeline is a
generator that yields between stages, and attaching/detaching context across yields breaks.

Questions and answers are NOT put on spans unless RAG_OTEL_CAPTURE_CONTENT=true, and then
only after PII redaction - traces usually have wider access than the audit log.
"""

from contextlib import contextmanager

from opentelemetry import trace
from opentelemetry.trace import Span, Status, StatusCode

_tracer = trace.get_tracer("enterprise_rag")


def setup_tracing(endpoint: str | None, service_name: str) -> bool:
    if not endpoint:
        return False
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint.rstrip("/") + "/v1/traces")))
    trace.set_tracer_provider(provider)
    return True


def start_root(name: str, **attrs) -> Span:
    return _tracer.start_span(name, attributes=attrs)


@contextmanager
def child(parent: Span, name: str, **attrs):
    span = _tracer.start_span(name, context=trace.set_span_in_context(parent), attributes=attrs)
    try:
        yield span
    except BaseException as exc:
        if not isinstance(exc, GeneratorExit):
            span.record_exception(exc)
            span.set_status(Status(StatusCode.ERROR))
        raise
    finally:
        span.end()


def annotate_root(span: Span, done: dict, model: str, redact=None, capture_content: bool = False) -> None:
    cache = done.get("cache") or {}
    span.set_attributes({
        "gen_ai.system": "ollama",
        "gen_ai.request.model": model,
        "rag.grounded": bool(done.get("grounded")),
        "rag.citations": len(done.get("citations", [])),
        "rag.retrieved_docs": len(done.get("retrieved_docs", [])),
        "rag.cache": cache.get("kind", "miss"),
        "rag.guardrails": [f'{g["stage"]}:{g["action"]}' for g in done.get("guardrails", [])],
        **{f"rag.ms.{k}": round(v, 1) for k, v in done.get("timings_ms", {}).items()},
    })
    if capture_content and redact:
        span.set_attribute("rag.question", redact(done.get("question", ""))[:500])
        span.set_attribute("rag.answer", redact(done.get("answer", ""))[:2000])
