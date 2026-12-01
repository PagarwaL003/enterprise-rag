"""Phase 7: JWT auth, rate limiting, Redis conversations, semantic cache, metrics, API wiring."""

import base64
import hashlib
import hmac
import json
import time

import fakeredis
import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient
from test_guardrails import FakeLLM, FakeRetriever, chunk

from enterprise_rag.config import ROOT, Settings
from enterprise_rag.generation.cache import SemanticCache, normalize, numbers_match
from enterprise_rag.generation.conversations import ConversationNotFound, RedisConversationStore
from enterprise_rag.generation.rag import RAGPipeline
from enterprise_rag.observability.metrics import outcome
from enterprise_rag.security.access import AccessPolicy, User
from enterprise_rag.security.auth import AuthConfigError, Authenticator
from enterprise_rag.security.ratelimit import RateLimiter

POLICY = AccessPolicy(ROOT / "config/access_policy.yaml")
SECRET = "s" * 40


def token(claims=None, key=SECRET, alg="HS256", **overrides):
    now = int(time.time())
    body = {"sub": "u123", "groups": ["gitlab-team-members", "finance-team"], "exp": now + 300, "iat": now,
            **(claims or {}), **overrides}
    return jwt.encode({k: v for k, v in body.items() if v is not None}, key, algorithm=alg)


def auth(**kw):
    return Authenticator(Settings(**{"jwt_secret": SECRET, **kw}), POLICY)


# ---- JWT -------------------------------------------------------------------------------
def test_valid_jwt_maps_idp_groups_and_drops_unknown_ones():
    user = auth().authenticate(token(groups=["gitlab-team-members", "finance-team", "superadmins", 7]))
    assert user == User("sso:u123", frozenset({"all-employees", "finance"}))


@pytest.mark.parametrize("bad", [
    token(exp=int(time.time()) - 120),                       # expired (beyond 30 s leeway)
    token(key="x" * 40),                                     # wrong signature
    token(sub=None),                                         # no subject
    token(groups="finance"),                                 # groups must be a list
    jwt.encode({"sub": "u", "exp": int(time.time()) + 60}, None, algorithm="none"),   # unsigned
    "not.a.jwt",
])
def test_invalid_jwts_rejected(bad):
    assert auth().authenticate(bad) is None


def test_issuer_and_audience_enforced_when_configured():
    a = auth(jwt_issuer="https://idp.example", jwt_audience="rag-api")
    assert a.authenticate(token(iss="https://idp.example", aud="rag-api")) is not None
    assert a.authenticate(token(iss="https://evil.example", aud="rag-api")) is None
    assert a.authenticate(token(iss="https://idp.example")) is None   # aud missing


class FakeJWKS:
    def __init__(self, public_key):
        self.public_key = public_key

    def get_signing_key_from_jwt(self, _token):
        return type("K", (), {"key": self.public_key})()


def test_oidc_mode_accepts_rs256_and_blocks_algorithm_confusion():
    private = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public = private.public_key()
    pem = public.public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo)
    a = Authenticator(Settings(jwt_issuer="https://idp", jwt_audience="rag"), POLICY, jwks_client=FakeJWKS(public))
    claims = {"iss": "https://idp", "aud": "rag"}
    assert a.authenticate(token(claims, key=private, alg="RS256")).name == "sso:u123"
    # Algorithm confusion: the attacker signs HS256 using the PUBLIC key as the HMAC secret.
    # (Built by hand - PyJWT itself refuses to use a PEM key as an HMAC secret.)
    def b64(b: bytes) -> bytes:
        return base64.urlsafe_b64encode(b).rstrip(b"=")
    head = b64(json.dumps({"alg": "HS256", "typ": "JWT"}).encode())
    body = b64(json.dumps({"sub": "x", "exp": int(time.time()) + 60, "iss": "https://idp", "aud": "rag",
                           "groups": ["e-group"]}).encode())
    forged = head + b"." + body + b"." + b64(hmac.new(pem, head + b"." + body, hashlib.sha256).digest())
    assert a.authenticate(forged.decode()) is None


def test_demo_tokens_can_be_disabled():
    assert auth().authenticate("demo-bob-token").name == "bob"
    assert auth(auth_demo_tokens=False).authenticate("demo-bob-token") is None


def test_unsafe_auth_configs_refused():
    with pytest.raises(AuthConfigError):
        Authenticator(Settings(jwt_secret="short"), POLICY)
    with pytest.raises(AuthConfigError):
        Authenticator(Settings(jwt_jwks_url="https://idp/jwks"), POLICY)   # no iss/aud
    with pytest.raises(AuthConfigError):
        Authenticator(Settings(auth_demo_tokens=False), POLICY)            # nothing enabled


# ---- rate limiting -----------------------------------------------------------------------
@pytest.mark.parametrize("redis", [None, fakeredis.FakeRedis()])
def test_rate_limiter_windows(redis):
    now = [1000.0]
    rl = RateLimiter(2, 60, redis, clock=lambda: now[0])
    assert [rl.hit("bob")[0] for _ in range(3)] == [True, True, False]
    assert rl.hit("alice")[0]                       # per user
    assert 1 <= rl.hit("bob")[1] <= 60              # retry-after
    now[0] += 60
    assert rl.hit("bob")[0]                         # next window


# ---- Redis conversations -------------------------------------------------------------------
def test_redis_conversation_store_matches_in_memory_contract():
    r = fakeredis.FakeRedis()
    store = RedisConversationStore(r, max_turns=4, ttl_s=600)
    cid = store.create("alice").id
    for i in range(3):
        store.append(cid, "alice", f"q{i}", f"a{i}")
    assert [t.content for t in store.history(cid, "alice")] == ["q1", "a1", "q2", "a2"]
    assert 0 < r.ttl(f"conv:{cid}:turns") <= 600
    with pytest.raises(ConversationNotFound):
        store.history(cid, "bob")
    with pytest.raises(ConversationNotFound):
        store.append(cid, "bob", "x", "y")
    store.delete(cid, "alice")
    with pytest.raises(ConversationNotFound):
        store.history(cid, "alice")


# ---- semantic cache ---------------------------------------------------------------------------
VECS = {
    "how much pto can i take?": [1.0, 0.0, 0.0, 0.0],
    "how many vacation days do i get?": [0.95, 0.31, 0.0, 0.0],
    "how much unpaid time off can i take?": [0.93, 0.0, 0.37, 0.0],
    "who approves expenses over $5000?": [0.0, 0.0, 0.0, 1.0],
    "who approves expenses over $500?": [0.0, 0.0, 0.1, 0.99],
}


class Verifier:
    def __init__(self, same):
        self.same, self.calls = same, 0

    def same_answer(self, a, b):
        self.calls += 1
        return frozenset({normalize(a), normalize(b)}) in self.same


def make_cache(verifier=None, version="v1", clock=time.time):
    c = SemanticCache(QdrantClient(":memory:"), lambda q: VECS[q.lower()], 4, verifier=verifier,
                      version=lambda: version, clock=clock)
    c.ensure_collection()
    return c


ANSWER = {"answer": "25 days [1].", "citations": [], "grounded": True, "retrieved_docs": ["pto.md"], "sources": []}
FIN = frozenset({"all-employees", "finance"})


def test_cache_exact_hit_is_partitioned_by_groups_and_version():
    c = make_cache()
    c.store("How much PTO can I take?", FIN, ANSWER)
    hit, _ = c.lookup("how much  PTO can i take", FIN)
    assert hit.kind == "exact" and hit.payload["answer"] == "25 days [1]."
    assert c.lookup("How much PTO can I take?", frozenset({"all-employees"}))[0] is None   # other ACL
    c.version = lambda: "v2"                                                                # re-ingested
    assert c.lookup("How much PTO can I take?", FIN)[0] is None


def test_semantic_hit_needs_llm_verification_and_matching_numbers():
    same = {frozenset({"how much pto can i take", "how many vacation days do i get"}),
            frozenset({"who approves expenses over $5000", "who approves expenses over $500"})}
    v = Verifier(same)
    c = make_cache(v)
    c.store("How much PTO can I take?", FIN, ANSWER)
    c.store("Who approves expenses over $5000?", FIN, ANSWER)
    hit, _ = c.lookup("How many vacation days do I get?", FIN)
    assert hit.kind == "semantic" and hit.cached_question == "How much PTO can I take?"
    assert c.lookup("How much unpaid time off can I take?", FIN)[0] is None      # verifier says no
    calls = v.calls
    assert c.lookup("Who approves expenses over $500?", FIN)[0] is None          # numbers differ
    assert v.calls == calls                                                      # ...so no LLM call
    assert make_cache(None).lookup("How many vacation days do I get?", FIN)[0] is None   # no verifier


def test_cache_entries_expire():
    now = [1000.0]
    c = make_cache(clock=lambda: now[0])
    c.store("How much PTO can I take?", FIN, ANSWER)
    now[0] += c.ttl_s + 1
    assert c.lookup("How much PTO can I take?", FIN)[0] is None
    c.purge_expired()
    assert c.client.count(c.name).count == 0


def test_pipeline_serves_cache_hits_without_retrieval_or_llm():
    cache = make_cache()
    retriever, llm = FakeRetriever([chunk("Flexible PTO: up to 25 days.")]), FakeLLM("Up to 25 days [1].")
    p = RAGPipeline(Settings(min_rerank_score=0.0), retriever, llm, cache=cache)
    user = User("bob", FIN)
    first = list(p.stream("How much PTO can I take?", user))[-1]
    assert first["cache"] is None and llm.calls == 1
    second = list(p.stream("how much pto can I take", User("other-finance-person", FIN)))[-1]
    assert second["cache"]["kind"] == "exact" and second["answer"] == first["answer"]
    assert second["citations"] == first["citations"] and (retriever.calls, llm.calls) == (1, 1)
    # follow-ups are never served from (or written to) the cache
    from enterprise_rag.generation.rewrite import Turn
    list(p.stream("How much PTO can I take?", user, history=[Turn("user", "hi"), Turn("assistant", "hello")]))
    assert llm.calls == 2


@pytest.mark.parametrize("reply", ["No citation here.", "The PTO limit is not explicitly stated in the passages [1]."])
def test_ungrounded_or_soft_refusal_answers_are_not_cached(reply):
    cache = make_cache()
    p = RAGPipeline(Settings(min_rerank_score=0.0), FakeRetriever([chunk("x")]), FakeLLM(reply), cache=cache)
    list(p.stream("How much PTO can I take?", User("bob", FIN)))
    assert cache.client.count(cache.name).count == 0


def test_numbers_match():
    assert numbers_match("severity 1 response?", "response time for severity 1")
    assert not numbers_match("over $5,000", "over $500")


def test_metrics_outcome():
    assert outcome({"cache": {"kind": "exact"}}) == "cached"
    assert outcome({"guardrails": [{"stage": "input", "action": "blocked"}]}) == "blocked"
    assert outcome({"grounded": True, "guardrails": []}) == "answered"
    assert outcome({"grounded": False, "guardrails": []}) == "refused"


# ---- API wiring (no models: state is filled with fakes) ----------------------------------------
@pytest.fixture
def client(tmp_path):
    from enterprise_rag.api import main
    from enterprise_rag.generation.conversations import InMemoryConversationStore
    from enterprise_rag.security.audit import AuditLog

    class Index:
        def count(self):
            return 10

    class LLM:
        def is_ready(self):
            return False

    main.state.clear()
    main.state.update(
        auth=Authenticator(Settings(jwt_secret=SECRET), POLICY), index=Index(), llm=LLM(), redis=None,
        audit=AuditLog(tmp_path / "audit.log", lambda s: s), conversations=InMemoryConversationStore(),
        limiter=RateLimiter(1, 60),
        pipeline=RAGPipeline(Settings(min_rerank_score=0.0), FakeRetriever([chunk("PTO text")]),
                             FakeLLM("Answer [1].")))
    yield TestClient(main.app)   # not used as a context manager -> lifespan (model loading) skipped
    main.state.clear()


def test_api_auth_rate_limit_readiness_and_metrics(client):
    assert client.get("/health").json() == {"status": "ok"}
    r = client.get("/ready")
    assert r.status_code == 503 and r.json()["checks"] == {"qdrant": True, "llm": False}
    assert client.get("/v1/me").status_code == 401
    me = client.get("/v1/me", headers={"Authorization": "Bearer " + token()}).json()
    assert me == {"user": "sso:u123", "groups": ["all-employees", "finance"]}
    h = {"Authorization": "Bearer demo-bob-token"}
    assert client.post("/v1/query", json={"question": "PTO?"}, headers=h).status_code == 200
    r = client.post("/v1/query", json={"question": "PTO again?"}, headers=h)
    assert r.status_code == 429 and int(r.headers["Retry-After"]) >= 1
    body = client.get("/metrics").text
    assert 'rag_queries_total{outcome="answered"}' in body and "rag_rate_limited_total" in body
