"""Semantic answer cache: reuse an answer when a new question means the same thing.

A cached answer skips retrieval and the LLM (~10 s -> ~20 ms). It is only safe if a hit can
never show someone an answer they couldn't have gotten themselves, or a stale one:

  - Partitioned by ACL fingerprint. The key includes the user's sorted groups, so an answer
    built from finance documents is only reused for users with exactly the same groups.
    (Per-user would also be safe, but would rarely hit.)
  - Partitioned by index version. The manifest hash, LLM model, prompt and retrieval settings
    are in the key: re-ingesting a changed page or editing the prompt starts a new partition.
    A TTL cleans up old partitions.
  - Two lookups. Exact: the same normalised text (deterministic point id, no embedding).
    Semantic: cached questions with cosine >= candidate threshold, accepted only if they
    contain the same numbers AND an LLM confirms one answer serves both. Calibration
    (scripts/calibrate_cache.py) showed embeddings alone can't tell "paid" from "unpaid" time
    off (cosine 0.93) - every cosine-only threshold that caught paraphrases also served wrong
    answers on held-out near-misses.
  - Only first-turn, grounded answers with no guardrail action are stored. Follow-ups depend on
    the conversation; refusals are already cheap.

Storage is a Qdrant collection (filtered vector search), so the cache needs no extra service.
"""

import hashlib
import json
import logging
import re
import time
import uuid
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

from qdrant_client import QdrantClient, models

log = logging.getLogger(__name__)
_TRAILING = re.compile(r"[\s?!.,;:\"']+$")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")


def normalize(question: str) -> str:
    return _TRAILING.sub("", " ".join(question.lower().split()))


def numbers_match(a: str, b: str) -> bool:
    """'expenses over $5,000' vs 'under $500', 'severity 1' vs 'severity 3' -> different answers."""
    return set(_NUMBER.findall(a)) == set(_NUMBER.findall(b))


EQUIVALENCE_PROMPT = """You check whether two questions to a company-policy assistant can share ONE answer.
Reply YES only if a single correct answer fully answers both: same topic, same people or role,
same amounts, same place, same action (e.g. request vs return), same condition.
Any difference that could change the answer means NO. Reply with exactly YES or NO."""

# Generic examples, deliberately NOT taken from eval/cache_pairs*.jsonl.
EQUIVALENCE_SHOTS = [
    ("How do I reset my VPN password?", "What are the steps to reset the VPN password?", "YES"),
    ("When are Q1 taxes due?", "When are Q2 taxes due?", "NO"),
    ("Can contractors use the gym?", "Can employees use the gym?", "NO"),
    ("Is there free parking at the office?", "Does the office offer free parking?", "YES"),
    ("How do I subscribe to the newsletter?", "How do I unsubscribe from the newsletter?", "NO"),
]


class LLMEquivalence:
    """Second opinion on a semantic-cache candidate. Embeddings score 'paid vs unpaid time off'
    as 0.93 similar; a language model can see that the answers differ."""

    def __init__(self, llm):
        self.llm = llm

    def same_answer(self, a: str, b: str) -> bool | None:
        messages = [{"role": "system", "content": EQUIVALENCE_PROMPT}]
        for qa, qb, verdict in EQUIVALENCE_SHOTS:
            messages += [{"role": "user", "content": f"Q1: {qa}\nQ2: {qb}"},
                         {"role": "assistant", "content": verdict}]
        messages.append({"role": "user", "content": f"Q1: {a}\nQ2: {b}"})
        try:
            reply = self.llm.chat(messages, temperature=0, num_predict=3).strip().upper()
        except Exception:
            return None
        return True if reply.startswith("YES") else False if reply.startswith("NO") else None


@dataclass
class CacheHit:
    kind: str              # "exact" | "semantic"
    similarity: float
    cached_question: str
    payload: dict          # answer, citations, sources, grounded, retrieved_docs


class IndexVersion:
    """Hash of everything that changes what a fresh answer would be.

    The manifest is re-hashed only when its mtime/size changes, so ingestion that runs while
    the API is up is picked up on the next request.
    """

    def __init__(self, manifest_path: Path, *parts: object):
        self.path, self.parts = Path(manifest_path), parts
        self._stat, self._value = None, ""

    def __call__(self) -> str:
        try:
            st = self.path.stat()
            stat = (st.st_mtime_ns, st.st_size)
        except OSError:
            stat = None
        if stat != self._stat or not self._value:
            body = self.path.read_bytes() if stat else b"no-manifest"
            h = hashlib.sha256(body)
            for p in self.parts:
                h.update(repr(p).encode())
            self._stat, self._value = stat, h.hexdigest()[:16]
        return self._value


class SemanticCache:
    def __init__(self, client: QdrantClient, embed: Callable[[str], list[float]], dim: int,
                 collection: str = "answer_cache", candidate_threshold: float = 0.85,
                 verifier: LLMEquivalence | None = None, ttl_s: float = 86400.0,
                 version: Callable[[], str] = lambda: "v0", create_payload_indexes: bool = False,
                 clock: Callable[[], float] = time.time):
        self.client, self.embed, self.dim, self.name = client, embed, dim, collection
        self.threshold, self.verifier = candidate_threshold, verifier
        self.ttl_s, self.version, self.clock = ttl_s, version, clock
        self._indexes = create_payload_indexes

    def ensure_collection(self) -> None:
        if self.client.collection_exists(self.name):
            return
        self.client.create_collection(
            self.name, vectors_config=models.VectorParams(size=self.dim, distance=models.Distance.COSINE))
        if self._indexes:   # server mode only; embedded Qdrant ignores payload indexes
            self.client.create_payload_index(self.name, "partition", models.PayloadSchemaType.KEYWORD)
            self.client.create_payload_index(self.name, "created_at", models.PayloadSchemaType.FLOAT)

    def partition(self, groups: Iterable[str]) -> str:
        key = self.version() + "|" + ",".join(sorted(groups))
        return hashlib.sha256(key.encode()).hexdigest()[:24]

    @staticmethod
    def _point_id(partition: str, qnorm: str) -> str:
        return str(uuid.uuid5(uuid.NAMESPACE_OID, f"{partition}|{qnorm}"))

    def _fresh(self, payload: dict) -> bool:
        return self.clock() - payload.get("created_at", 0) <= self.ttl_s

    def lookup(self, question: str, groups: Iterable[str]) -> tuple[CacheHit | None, list[float] | None]:
        """Returns (hit or None, the question's embedding if one was computed)."""
        part, qnorm = self.partition(groups), normalize(question)
        found = self.client.retrieve(self.name, [self._point_id(part, qnorm)], with_payload=True)
        if found and self._fresh(found[0].payload):
            return self._hit("exact", 1.0, found[0].payload), None

        vec = list(self.embed(question))
        if self.verifier is None:   # no safe semantic rule without the second opinion
            return None, vec
        flt = models.Filter(must=[
            models.FieldCondition(key="partition", match=models.MatchValue(value=part)),
            models.FieldCondition(key="created_at", range=models.Range(gte=self.clock() - self.ttl_s)),
        ])
        res = self.client.query_points(self.name, query=vec, query_filter=flt, limit=2,
                                       score_threshold=self.threshold, with_payload=True)
        for p in res.points:
            cached = p.payload["question"]
            if numbers_match(question, cached) and self.verifier.same_answer(question, cached) is True:
                return self._hit("semantic", round(float(p.score), 4), p.payload), vec
        return None, vec

    @staticmethod
    def _hit(kind: str, sim: float, payload: dict) -> CacheHit:
        return CacheHit(kind, sim, payload["question"], json.loads(payload["answer"]))

    def store(self, question: str, groups: Iterable[str], answer: dict, vec: list[float] | None = None) -> None:
        part, qnorm = self.partition(groups), normalize(question)
        vec = vec if vec is not None else list(self.embed(question))
        self.client.upsert(self.name, [models.PointStruct(
            id=self._point_id(part, qnorm), vector=vec,
            payload={"partition": part, "question": question, "created_at": self.clock(),
                     "answer": json.dumps(answer)})])

    def purge_expired(self) -> None:
        self.client.delete(self.name, models.FilterSelector(filter=models.Filter(must=[
            models.FieldCondition(key="created_at", range=models.Range(lt=self.clock() - self.ttl_s))])))

    def clear(self) -> None:
        if self.client.collection_exists(self.name):
            self.client.delete_collection(self.name)
        self.ensure_collection()
