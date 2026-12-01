"""Central settings. Every value can be overridden with an env var prefixed RAG_ (or .env)."""

from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RAG_", env_file=ROOT / ".env", extra="ignore")

    # Corpus
    corpus_dir: Path = ROOT / "data/raw/handbook/content/handbook"
    corpus_base_url: str = "https://handbook.gitlab.com/handbook/"
    access_policy_path: Path = ROOT / "config/access_policy.yaml"
    manifest_path: Path = ROOT / "data/manifest.json"

    # Vector store: embedded on-disk Qdrant by default, or a server via qdrant_url
    qdrant_path: Path = ROOT / "data/qdrant"
    qdrant_url: str | None = None
    collection: str = "handbook"

    # Models (all run locally on CPU via ONNX; the GPU is left for the LLM)
    dense_model: str = "BAAI/bge-small-en-v1.5"
    sparse_model: str = "Qdrant/bm25"
    rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    model_cache_dir: Path | None = None   # Docker bakes models in here at build time

    # Chunking
    chunk_max_words: int = 300
    chunk_overlap_words: int = 50
    chunk_min_words: int = 40

    # Retrieval
    retrieval_mode: str = "hybrid"   # dense | bm25 | hybrid
    use_reranker: bool = True
    candidates_k: int = 15       # candidates per retriever; eval: 15 == 30 on quality, 30% faster
    rerank_top_n: int = 5         # passages handed to the LLM
    # Gate values calibrated on eval/golden.jsonl (scripts/calibrate_gate.py):
    #   answerable top scores >= -5.7; out-of-scope top scores <= -8.6  -> threshold in the gap
    #   relevant chunk sits up to 4.55 below the top chunk               -> margin above that
    min_rerank_score: float = -7.0  # below this, refuse instead of guessing
    rerank_margin: float = 5.0      # drop passages scoring this far below the best one

    # Generation
    ollama_url: str = "http://127.0.0.1:11434"
    llm_model: str = "llama3.2:3b"
    llm_temperature: float = 0.1
    llm_num_ctx: int = 4096   # 5 passages x <=300 words fit easily; bigger spills a 4 GB GPU to CPU
    llm_timeout_s: float = 300.0

    # Conversations
    conversation_max_turns: int = 20     # messages kept per conversation (10 exchanges)
    conversation_ttl_s: float = 3600.0   # idle conversations expire after an hour
    multi_query_followups: bool = True   # follow-ups search with BOTH the rewrite and the raw text
    multi_query_k: int = 10              # candidates per phrasing in multi-query mode

    # Guardrails & audit
    guardrails_enabled: bool = True
    guardrails_llm_classifier: bool = True   # 2nd injection layer by meaning; runs parallel to retrieval
    allowed_email_domains: list[str] = ["gitlab.com"]   # company addresses are never redacted
    audit_log_path: Path = ROOT / "data/audit.log"

    # Authentication. Demo tokens (access_policy.yaml) are for local use only - turn them off
    # in production and let an identity provider issue JWTs.
    auth_demo_tokens: bool = True
    jwt_jwks_url: str | None = None          # OIDC: the IdP's JWKS endpoint (RS256 / ES256)
    jwt_secret: SecretStr | None = None      # dev only: shared HS256 secret (scripts/mint_token.py)
    jwt_issuer: str | None = None
    jwt_audience: str | None = None
    jwt_groups_claim: str = "groups"
    jwt_username_claim: str = "sub"
    jwt_default_groups: list[str] = []       # granted to every valid token (e.g. all-employees)

    # Shared state. Without redis_url everything is in-process (fine for one replica).
    redis_url: str | None = None
    rate_limit_per_minute: int = 20          # questions per user per minute; 0 disables

    # Semantic answer cache (Qdrant collection, partitioned by ACL fingerprint + index version)
    cache_enabled: bool = True
    cache_collection: str = "answer_cache"
    # scripts/calibrate_cache.py: no cosine threshold alone was safe on held-out near-misses
    # ("paid" vs "unpaid" PTO = 0.93). Candidates >= this cosine must also have the same
    # numbers AND pass an LLM "same answer?" check; without the LLM only exact repeats hit.
    cache_candidate_threshold: float = 0.85
    cache_verify_with_llm: bool = True
    cache_ttl_s: float = 24 * 3600.0         # backstop; index changes invalidate immediately

    # Observability
    otel_endpoint: str | None = None         # OTLP/HTTP collector, e.g. http://jaeger:4318
    otel_capture_content: bool = False       # put (redacted) questions/answers on spans
    service_name: str = "enterprise-rag"

    def make_guardrails(self, llm=None):
        from .guardrails.classifier import InjectionClassifier
        from .guardrails.engine import Guardrails
        if not self.guardrails_enabled:
            return None
        classifier = InjectionClassifier(llm) if (llm is not None and self.guardrails_llm_classifier) else None
        return Guardrails(tuple(self.allowed_email_domains), classifier)


settings = Settings()
