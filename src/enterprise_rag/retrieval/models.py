"""Lazy-loaded local ONNX models (downloaded from Hugging Face on first use, then cached)."""

from functools import cached_property

from fastembed import SparseTextEmbedding, TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder

from ..config import Settings


class Models:
    """Dense embedder (semantic), sparse BM25 (keywords) and cross-encoder reranker."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self._cache = str(settings.model_cache_dir) if settings.model_cache_dir else None

    @cached_property
    def dense(self) -> TextEmbedding:
        return TextEmbedding(self.settings.dense_model, cache_dir=self._cache)

    @cached_property
    def sparse(self) -> SparseTextEmbedding:
        return SparseTextEmbedding(self.settings.sparse_model, cache_dir=self._cache)

    @cached_property
    def reranker(self) -> TextCrossEncoder:
        return TextCrossEncoder(self.settings.rerank_model, cache_dir=self._cache)

    @cached_property
    def dense_dim(self) -> int:
        return len(next(iter(self.dense.query_embed("dimension probe"))))
