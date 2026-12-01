"""Qdrant collection holding BOTH a dense vector and a sparse BM25 vector per chunk.

Storing both in one point lets Qdrant run hybrid search in a single call:
two candidate lists (semantic + keyword) fused with Reciprocal Rank Fusion.
"""

import uuid
from collections.abc import Sequence
from dataclasses import dataclass

from qdrant_client import QdrantClient, models

from ..config import Settings
from .models import Models

DENSE, SPARSE = "dense", "bm25"


@dataclass
class IndexedChunk:
    """Everything stored for one chunk. `embed_text` includes the heading path."""
    doc_id: str
    chunk_index: int
    title: str
    url: str
    department: str
    acl: list[str]
    heading_path: list[str]
    text: str
    embed_text: str

    @property
    def point_id(self) -> str:
        # deterministic id => re-ingesting the same chunk overwrites instead of duplicating
        return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{self.doc_id}#{self.chunk_index}"))


def make_client(settings: Settings) -> QdrantClient:
    if settings.qdrant_url:
        return QdrantClient(url=settings.qdrant_url)
    settings.qdrant_path.mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=str(settings.qdrant_path))


class VectorIndex:
    def __init__(self, settings: Settings, models_: Models, client: QdrantClient | None = None):
        self.settings = settings
        self.models = models_
        self.client = client or make_client(settings)
        self.name = settings.collection

    # ---- collection lifecycle -------------------------------------------------
    def ensure_collection(self, recreate: bool = False) -> None:
        exists = self.client.collection_exists(self.name)
        if exists and recreate:
            self.client.delete_collection(self.name)
            exists = False
        if exists:
            return
        self.client.create_collection(
            self.name,
            vectors_config={DENSE: models.VectorParams(size=self.models.dense_dim,
                                                       distance=models.Distance.COSINE)},
            # IDF modifier: Qdrant computes BM25's IDF term over the live collection
            sparse_vectors_config={SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)},
        )
        if self.settings.qdrant_url:  # payload indexes make filtered search fast; local mode ignores them
            for field in ("acl", "doc_id", "department"):
                self.client.create_payload_index(self.name, field, models.PayloadSchemaType.KEYWORD)

    def count(self) -> int:
        if not self.client.collection_exists(self.name):
            return 0
        return self.client.count(self.name, exact=True).count

    # ---- writes ---------------------------------------------------------------
    def upsert(self, chunks: Sequence[IndexedChunk], batch_size: int = 64) -> None:
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start:start + batch_size]
            texts = [c.embed_text for c in batch]
            dense = list(self.models.dense.passage_embed(texts))
            sparse = list(self.models.sparse.passage_embed(texts))
            points = [
                models.PointStruct(
                    id=c.point_id,
                    vector={
                        DENSE: d.tolist(),
                        SPARSE: models.SparseVector(indices=s.indices.tolist(), values=s.values.tolist()),
                    },
                    payload={k: v for k, v in c.__dict__.items()},
                )
                for c, d, s in zip(batch, dense, sparse, strict=True)
            ]
            self.client.upsert(self.name, points=points, wait=True)

    def delete_doc(self, doc_id: str) -> None:
        self.client.delete(
            self.name,
            points_selector=models.FilterSelector(filter=models.Filter(must=[
                models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))
            ])),
            wait=True,
        )

    # ---- reads ----------------------------------------------------------------
    @staticmethod
    def acl_filter(groups: Sequence[str]) -> models.Filter:
        return models.Filter(must=[models.FieldCondition(key="acl", match=models.MatchAny(any=list(groups)))])

    def _dense_vec(self, query: str) -> list[float]:
        return next(iter(self.models.dense.query_embed(query))).tolist()

    def _sparse_vec(self, query: str) -> models.SparseVector:
        sp = next(iter(self.models.sparse.query_embed(query)))
        return models.SparseVector(indices=sp.indices.tolist(), values=sp.values.tolist())

    def search(self, query: str, groups: Sequence[str], limit: int,
               mode: str = "hybrid") -> list[models.ScoredPoint]:
        """mode: 'dense' (semantic), 'bm25' (keyword) or 'hybrid' (both, RRF-fused). Always ACL-filtered."""
        if mode == "hybrid":
            return self.hybrid_search(query, groups, limit)
        if mode not in ("dense", "bm25"):
            raise ValueError(f"unknown retrieval mode {mode!r}")
        if not groups:
            return []
        vec = self._dense_vec(query) if mode == "dense" else self._sparse_vec(query)
        return self.client.query_points(
            self.name, query=vec, using=DENSE if mode == "dense" else SPARSE,
            query_filter=self.acl_filter(groups), limit=limit, with_payload=True,
        ).points

    def hybrid_search(self, query: str, groups: Sequence[str], limit: int) -> list[models.ScoredPoint]:
        """Dense + BM25 candidates, each pre-filtered by ACL, fused with RRF."""
        if not groups:
            return []
        flt = self.acl_filter(groups)
        dense_vec = self._dense_vec(query)
        sparse_vec = self._sparse_vec(query)
        result = self.client.query_points(
            self.name,
            prefetch=[
                models.Prefetch(query=dense_vec, using=DENSE, limit=limit, filter=flt),
                models.Prefetch(query=sparse_vec, using=SPARSE, limit=limit, filter=flt),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            query_filter=flt,   # defence in depth: filter the fused result too
            limit=limit,
            with_payload=True,
        )
        return result.points
