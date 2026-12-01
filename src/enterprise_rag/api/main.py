"""HTTP API + chat UI.

    uvicorn enterprise_rag.api.main:app --port 8000
    open http://localhost:8000
"""

import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

from ..config import settings
from ..generation.cache import IndexVersion, LLMEquivalence, SemanticCache
from ..generation.conversations import ConversationNotFound, InMemoryConversationStore, RedisConversationStore
from ..generation.llm import LLMError, OllamaClient
from ..generation.prompts import SYSTEM_PROMPT
from ..generation.rag import RAGPipeline
from ..generation.rewrite import QueryRewriter
from ..observability import metrics
from ..observability.tracing import setup_tracing
from ..retrieval.index import VectorIndex
from ..retrieval.models import Models
from ..retrieval.retriever import Retriever
from ..security.access import AccessPolicy, User
from ..security.audit import AuditLog
from ..security.auth import Authenticator
from ..security.ratelimit import RateLimiter

STATIC = Path(__file__).parent / "static"
log = logging.getLogger("enterprise_rag")
state: dict = {}


def make_cache(index: VectorIndex, models: Models, llm: OllamaClient) -> SemanticCache | None:
    if not settings.cache_enabled:
        return None
    # Anything that changes what a fresh answer would be goes into the cache partition key.
    version = IndexVersion(settings.manifest_path, settings.llm_model, SYSTEM_PROMPT, settings.dense_model,
                           settings.rerank_model, settings.candidates_k, settings.rerank_top_n,
                           settings.min_rerank_score, settings.rerank_margin)
    cache = SemanticCache(
        index.client, lambda q: next(iter(models.dense.query_embed(q))).tolist(), models.dense_dim,
        settings.cache_collection, settings.cache_candidate_threshold,
        LLMEquivalence(llm) if settings.cache_verify_with_llm else None,
        settings.cache_ttl_s, version, create_payload_indexes=bool(settings.qdrant_url))
    cache.ensure_collection()
    cache.purge_expired()
    return cache


@asynccontextmanager
async def lifespan(_: FastAPI):
    tracing_on = setup_tracing(settings.otel_endpoint, settings.service_name)
    models = Models(settings)
    _ = models.dense, models.sparse, models.reranker   # load once at startup, not on first request
    index = VectorIndex(settings, models)
    llm = OllamaClient(settings.ollama_url, settings.llm_model, settings.llm_temperature,
                       settings.llm_num_ctx, settings.llm_timeout_s)
    guardrails = settings.make_guardrails(llm)
    redact = guardrails.redact_for_log if guardrails else (lambda s: s)
    policy = AccessPolicy(settings.access_policy_path)

    redis = None
    if settings.redis_url:
        import redis as redis_lib
        redis = redis_lib.Redis.from_url(settings.redis_url, socket_timeout=2, socket_connect_timeout=2)
        conversations = RedisConversationStore(redis, settings.conversation_max_turns, settings.conversation_ttl_s)
    else:
        conversations = InMemoryConversationStore(settings.conversation_max_turns, settings.conversation_ttl_s)

    state.update(
        policy=policy, auth=Authenticator(settings, policy), index=index, llm=llm, redis=redis,
        audit=AuditLog(settings.audit_log_path, redact), conversations=conversations,
        limiter=RateLimiter(settings.rate_limit_per_minute, 60, redis),
        pipeline=RAGPipeline(settings, Retriever(settings, index), llm, QueryRewriter(llm), guardrails,
                             make_cache(index, models, llm)),
    )
    log.info("ready: redis=%s tracing=%s cache=%s demo_tokens=%s jwt=%s", bool(redis), tracing_on,
             settings.cache_enabled, settings.auth_demo_tokens, state["auth"].jwt_enabled)
    yield
    index.client.close()


app = FastAPI(title="Enterprise RAG Copilot", version="0.2.0", lifespan=lifespan)


class QueryRequest(BaseModel):
    question: str = Field(min_length=2, max_length=1000)
    conversation_id: str | None = Field(default=None, description="omit to start a new conversation")


def current_user(authorization: str = Header(default="")) -> User:
    scheme, _, token = authorization.partition(" ")
    user = state["auth"].authenticate(token) if scheme.lower() == "bearer" else None
    if user is None:
        metrics.AUTH_FAILURES.inc()
        state["audit"].write("auth_failed", None, has_token=bool(token))   # never log the token itself
        raise HTTPException(401, "Invalid or missing bearer token", headers={"WWW-Authenticate": "Bearer"})
    return user


def rate_limited_user(user: User = Depends(current_user)) -> User:
    allowed, retry_after = state["limiter"].hit(user.name)
    if not allowed:
        metrics.RATE_LIMITED.inc()
        state["audit"].write("rate_limited", user.name)
        raise HTTPException(429, "Too many questions - try again shortly",
                            headers={"Retry-After": str(retry_after)})
    return user


def record_turn(conv_id: str, user: User, question: str, done: dict) -> None:
    """Persist the turn to history (unless blocked), write the audit record, update metrics."""
    blocked = any(g["stage"] == "input" for g in done.get("guardrails", []))
    if not blocked:   # an injection attempt must not become history the rewriter reads next turn
        state["conversations"].append(conv_id, user.name, question, done["answer"])
    metrics.observe_turn(done)
    state["audit"].write(
        "query", user.name, conversation_id=conv_id, question=question,
        standalone_question=done.get("standalone_question", ""),
        grounded=done["grounded"], blocked=blocked, cache=(done.get("cache") or {}).get("kind"),
        cited_docs=[c["doc_id"] if isinstance(c, dict) else c.doc_id for c in done["citations"]],
        guardrails=done.get("guardrails", []), total_ms=round(done["timings_ms"].get("total", 0)),
    )


@app.get("/", include_in_schema=False)
def ui():
    return FileResponse(STATIC / "index.html")


@app.get("/health")
def health():
    """Liveness: the process is up. Cheap and dependency-free, for container restarts."""
    return {"status": "ok"}


@app.get("/ready")
def ready():
    """Readiness: dependencies reachable. Load balancers stop routing here while it is 503."""
    checks: dict[str, bool] = {}
    try:
        checks["qdrant"] = state["index"].count() > 0
    except Exception:
        checks["qdrant"] = False
    checks["llm"] = state["llm"].is_ready()
    if state["redis"] is not None:
        try:
            checks["redis"] = bool(state["redis"].ping())
        except Exception:
            checks["redis"] = False
    ok = all(checks.values())
    return JSONResponse({"status": "ready" if ok else "degraded", "checks": checks,
                         "llm_model": settings.llm_model}, status_code=200 if ok else 503)


@app.get("/metrics", include_in_schema=False)
def prometheus_metrics():
    # Holds no user data, but block it at the ingress/reverse proxy so only Prometheus scrapes it.
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/v1/me")
def me(user: User = Depends(current_user)):
    return {"user": user.name, "groups": sorted(user.groups)}


def open_conversation(conversation_id: str | None, user: User) -> tuple[str, list]:
    """Existing conversation (must belong to this user) or a new one."""
    store = state["conversations"]
    if conversation_id is None:
        return store.create(user.name).id, []
    try:
        return conversation_id, store.history(conversation_id, user.name)
    except ConversationNotFound:
        raise HTTPException(404, "Conversation not found") from None


@app.post("/v1/conversations", status_code=201)
def create_conversation(user: User = Depends(current_user)):
    return {"conversation_id": state["conversations"].create(user.name).id}


@app.get("/v1/conversations/{conversation_id}")
def get_conversation(conversation_id: str, user: User = Depends(current_user)):
    _, turns = open_conversation(conversation_id, user)
    return {"conversation_id": conversation_id, "turns": [t.__dict__ for t in turns]}


@app.delete("/v1/conversations/{conversation_id}", status_code=204)
def delete_conversation(conversation_id: str, user: User = Depends(current_user)):
    try:
        state["conversations"].delete(conversation_id, user.name)
    except ConversationNotFound:
        raise HTTPException(404, "Conversation not found") from None


@app.post("/v1/query")
def query(req: QueryRequest, user: User = Depends(rate_limited_user)):
    conv_id, history = open_conversation(req.conversation_id, user)
    try:
        ans = state["pipeline"].answer(req.question, user, history=history)
    except LLMError as exc:
        raise HTTPException(503, str(exc)) from exc
    result = ans.to_dict()
    record_turn(conv_id, user, req.question, result)
    return {"conversation_id": conv_id, **result}


@app.post("/v1/query/stream")
def query_stream(req: QueryRequest, user: User = Depends(rate_limited_user)):
    """Server-Sent Events: conversation, [rewrite], sources, tokens..., done."""
    conv_id, history = open_conversation(req.conversation_id, user)   # 404 before streaming starts

    def events():
        yield f"data: {json.dumps({'type': 'conversation', 'conversation_id': conv_id})}\n\n"
        try:
            for event in state["pipeline"].stream(req.question, user, history=history):
                if event["type"] == "done":   # only completed turns become history
                    record_turn(conv_id, user, req.question, event)
                yield f"data: {json.dumps(event)}\n\n"
        except LLMError as exc:
            yield f"data: {json.dumps({'type': 'error', 'message': str(exc)})}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
