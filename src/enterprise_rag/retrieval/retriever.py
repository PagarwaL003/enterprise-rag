"""Two-stage retrieval: cheap hybrid recall (top ~30) -> precise cross-encoder rerank (top 5).

Bi-encoders (embeddings) score query and passage independently: fast, approximate.
A cross-encoder reads query+passage TOGETHER: slow, but much more accurate. So we
use it only on the small candidate set.
"""

import time
from dataclasses import dataclass, field

from ..config import Settings
from ..security.access import User
from .index import VectorIndex


@dataclass
class RetrievedChunk:
    doc_id: str
    title: str
    url: str
    department: str
    heading_path: list[str]
    text: str
    embed_text: str
    fusion_score: float
    rerank_score: float = float("-inf")

    @property
    def section(self) -> str:
        return " > ".join(self.heading_path)


@dataclass
class RetrievalResult:
    chunks: list[RetrievedChunk]
    timings_ms: dict[str, float] = field(default_factory=dict)
    candidates: int = 0
    reranked: bool = True


class Retriever:
    def __init__(self, settings: Settings, index: VectorIndex):
        self.settings = settings
        self.index = index

    def retrieve(self, query: str, user: User, top_n: int | None = None,
                 mode: str | None = None, rerank: bool | None = None) -> RetrievalResult:
        """mode / rerank default to settings; overriding them is how the eval runs ablations."""
        top_n = top_n or self.settings.rerank_top_n
        mode = mode or self.settings.retrieval_mode
        rerank = self.settings.use_reranker if rerank is None else rerank
        t0 = time.perf_counter()
        points = self.index.search(query, sorted(user.groups), self.settings.candidates_k, mode)
        t1 = time.perf_counter()

        candidates = [
            RetrievedChunk(
                doc_id=p.payload["doc_id"], title=p.payload["title"], url=p.payload["url"],
                department=p.payload["department"], heading_path=p.payload["heading_path"],
                text=p.payload["text"], embed_text=p.payload["embed_text"], fusion_score=p.score,
            )
            for p in points
        ]
        if candidates and rerank:
            scores = list(self.index.models.reranker.rerank(query, [c.embed_text for c in candidates]))
            for c, s in zip(candidates, scores, strict=True):
                c.rerank_score = float(s)
            candidates.sort(key=lambda c: c.rerank_score, reverse=True)
        t2 = time.perf_counter()

        return RetrievalResult(
            chunks=candidates[:top_n],
            candidates=len(candidates),
            reranked=rerank,
            timings_ms={"hybrid_search": (t1 - t0) * 1000, "rerank": (t2 - t1) * 1000},
        )

    def retrieve_multi(self, queries: list[str], user: User, top_n: int | None = None) -> RetrievalResult:
        """Multi-query retrieval: union the candidates of several phrasings, rerank each
        candidate against every phrasing and keep its BEST score.

        Used for follow-ups with [rewritten, original]: if the rewrite drifts (adds a
        wrong topic), the original phrasing can still surface the right passage, and
        vice versa. Costs one extra search + rerank pass.
        """
        queries = list(dict.fromkeys(q for q in queries if q))   # dedupe, keep order
        if len(queries) == 1:
            return self.retrieve(queries[0], user, top_n)
        top_n = top_n or self.settings.rerank_top_n
        t0 = time.perf_counter()
        pool: dict[tuple[str, str], RetrievedChunk] = {}
        for q in queries:   # fewer candidates per phrasing keeps the rerank pool (and latency) bounded
            for p in self.index.search(q, sorted(user.groups), self.settings.multi_query_k,
                                       self.settings.retrieval_mode):
                key = (p.payload["doc_id"], p.payload["text"])
                if key not in pool:
                    pool[key] = RetrievedChunk(
                        doc_id=p.payload["doc_id"], title=p.payload["title"], url=p.payload["url"],
                        department=p.payload["department"], heading_path=p.payload["heading_path"],
                        text=p.payload["text"], embed_text=p.payload["embed_text"], fusion_score=p.score,
                    )
        t1 = time.perf_counter()
        candidates = list(pool.values())
        if candidates:
            texts = [c.embed_text for c in candidates]
            per_query = [list(self.index.models.reranker.rerank(q, texts)) for q in queries]
            for i, c in enumerate(candidates):
                c.rerank_score = float(max(scores[i] for scores in per_query))
            candidates.sort(key=lambda c: c.rerank_score, reverse=True)
        t2 = time.perf_counter()
        return RetrievalResult(chunks=candidates[:top_n], candidates=len(candidates), reranked=True,
                               timings_ms={"hybrid_search": (t1 - t0) * 1000, "rerank": (t2 - t1) * 1000})
