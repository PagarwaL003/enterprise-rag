"""The orchestrator: retrieve (ACL-filtered) -> rerank -> gate -> generate -> cite.

`stream()` yields events so the API can push tokens to the UI as they arrive:
  {"type": "sources", ...}  passages being used (sent before the answer starts)
  {"type": "token", ...}    a piece of the answer
  {"type": "done", ...}     final answer, the citations actually used, timings
"""

import logging
import re
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field

from ..config import Settings
from ..evaluation.metrics import is_refusal
from ..guardrails.engine import BLOCKED_MESSAGE, Guardrails
from ..observability import tracing
from ..retrieval.retriever import RetrievedChunk, Retriever
from ..security.access import User
from .cache import CacheHit, SemanticCache
from .llm import OllamaClient
from .prompts import NOT_FOUND, build_messages
from .rewrite import QueryRewriter, Turn

CITATION = re.compile(r"\[(\d+)\]")
_POOL = ThreadPoolExecutor(max_workers=8, thread_name_prefix="guardrail")
log = logging.getLogger(__name__)


@dataclass
class Citation:
    number: int
    title: str
    section: str
    url: str
    snippet: str
    rerank_score: float
    doc_id: str = ""


@dataclass
class Answer:
    question: str
    answer: str
    citations: list[Citation]
    grounded: bool                      # True only if the answer cites at least one retrieved passage
    timings_ms: dict[str, float] = field(default_factory=dict)
    retrieved_docs: list[str] = field(default_factory=list)   # doc_ids handed to the LLM, in rank order
    contexts: list[str] = field(default_factory=list)         # full passage texts (only for evaluation)
    standalone_question: str = ""                             # rewritten query when there was history
    guardrails: list[dict] = field(default_factory=list)      # guardrail actions taken on this turn
    cache: dict | None = None                                 # {"kind", "similarity", ...} on a cache hit

    def to_dict(self) -> dict:
        return asdict(self)


def to_citation(n: int, c: RetrievedChunk) -> Citation:
    score = round(c.rerank_score, 3) if c.rerank_score != float("-inf") else c.fusion_score
    return Citation(n, c.title, c.section, c.url, c.text[:240], score, c.doc_id)


def used_citations(answer: str, chunks: list[RetrievedChunk]) -> list[Citation]:
    """Only return sources the model actually cited, in order of first mention."""
    seen: list[int] = []
    for m in CITATION.finditer(answer):
        n = int(m.group(1))
        if 1 <= n <= len(chunks) and n not in seen:
            seen.append(n)
    return [to_citation(n, chunks[n - 1]) for n in seen]


class RAGPipeline:
    def __init__(self, settings: Settings, retriever: Retriever, llm: OllamaClient,
                 rewriter: QueryRewriter | None = None, guardrails: Guardrails | None = None,
                 cache: SemanticCache | None = None):
        self.settings = settings
        self.retriever = retriever
        self.llm = llm
        self.rewriter = rewriter
        self.guardrails = guardrails
        self.cache = cache

    def _final(self, question: str, text: str, timings: dict, t_start: float, events: list[dict],
               standalone: str = "") -> Iterator[dict]:
        """Short-circuit answer (blocked / nothing found): no LLM call."""
        timings["total"] = (time.perf_counter() - t_start) * 1000
        yield {"type": "sources", "sources": []}
        yield {"type": "token", "text": text}
        yield {"type": "done", **Answer(question, text, [], False, timings, standalone_question=standalone,
                                        guardrails=events).to_dict()}

    def _cached(self, question: str, hit: CacheHit, timings: dict, t_start: float) -> Iterator[dict]:
        p = hit.payload
        timings["total"] = timings["time_to_first_token"] = (time.perf_counter() - t_start) * 1000
        cache = {"kind": hit.kind, "similarity": hit.similarity, "cached_question": hit.cached_question}
        yield {"type": "sources", "sources": p["sources"]}
        yield {"type": "token", "text": p["answer"]}
        yield {"type": "done", **Answer(question, p["answer"], [Citation(**c) for c in p["citations"]],
                                        p["grounded"], timings, p["retrieved_docs"], cache=cache).to_dict()}

    def stream(self, question: str, user: User, include_contexts: bool = False,
               history: list[Turn] | None = None) -> Iterator[dict]:
        """Run one turn, wrapped in a trace (a no-op unless tracing is configured)."""
        root = tracing.start_root("rag.query", **{"rag.user": user.name, "rag.followup": bool(history)})
        done = None
        try:
            for event in self._stream(question, user, include_contexts, history, root):
                if event["type"] == "done":
                    done = event
                yield event
        except Exception as exc:
            root.record_exception(exc)
            root.set_status(tracing.Status(tracing.StatusCode.ERROR))
            raise
        finally:
            if done:
                redact = self.guardrails.redact_for_log if self.guardrails else None
                tracing.annotate_root(root, done, self.settings.llm_model, redact, self.settings.otel_capture_content)
            root.end()

    def _stream(self, question: str, user: User, include_contexts: bool, history: list[Turn] | None,
                root) -> Iterator[dict]:
        t_start = time.perf_counter()
        timings: dict[str, float] = {}
        guard_events: list[dict] = []

        # Guardrail 1 - input: injection / jailbreak attempts and off-topic tasks never
        # reach retrieval or the LLM.
        if self.guardrails:
            with tracing.child(root, "guardrail.input"):
                verdict = self.guardrails.check_input(question)
            if not verdict.allowed:
                event = {"stage": "input", "action": "blocked", "reason": verdict.reason, "rules": verdict.rules}
                guard_events.append(event)
                yield {"type": "guardrail", **event}
                yield from self._final(question, verdict.message, timings, t_start, guard_events)
                return

        # Semantic cache (first turns only - a follow-up's meaning depends on the conversation).
        # Runs after the rule guard; a hit skips the LLM classifier, which is safe because the
        # cached answer was produced for a legitimate question by someone with the same groups.
        cache_vec = None
        if self.cache and not history:
            t_c = time.perf_counter()
            with tracing.child(root, "cache.lookup") as span:
                try:
                    hit, cache_vec = self.cache.lookup(question, user.groups)
                except Exception:   # the cache is an optimisation; never fail a question over it
                    log.warning("cache lookup failed", exc_info=True)
                    hit = None
                span.set_attribute("rag.cache", hit.kind if hit else "miss")
            timings["cache_lookup"] = (time.perf_counter() - t_c) * 1000
            if hit:
                yield from self._cached(question, hit, timings, t_start)
                return

        # Multi-turn: condense the follow-up into a standalone question first.
        query = question
        if history and self.rewriter:
            with tracing.child(root, "rewrite"):
                query = self.rewriter.rewrite(history, question)
            timings["rewrite"] = (time.perf_counter() - t_start) * 1000
            yield {"type": "rewrite", "original": question, "standalone": query}

        # Guardrail 1b - LLM injection classifier, run IN PARALLEL with retrieval (CPU-bound
        # search vs GPU-bound LLM), on the standalone question so follow-ups have context.
        classifier_future = None
        if self.guardrails and self.guardrails.classifier:
            t_cls = time.perf_counter()

            def classify():
                with tracing.child(root, "guardrail.injection_classifier") as span:
                    verdict = self.guardrails.classifier.is_attack(query)
                    span.set_attribute("rag.verdict", str(verdict))
                timings["injection_classifier"] = (time.perf_counter() - t_cls) * 1000
                return verdict
            classifier_future = _POOL.submit(classify)

        with tracing.child(root, "retrieval") as span:
            if query != question and self.settings.multi_query_followups:
                # Eval showed rewrites sometimes drift (add a wrong topic); also searching with the
                # user's own words recovers those cases while keeping the rewrite's gains.
                retrieval = self.retriever.retrieve_multi([query, question], user)
            else:
                retrieval = self.retriever.retrieve(query, user)
            best = retrieval.chunks[0].rerank_score if retrieval.chunks else float("-inf")
            span.set_attributes({"rag.candidates": retrieval.candidates, "rag.returned": len(retrieval.chunks),
                                 "rag.best_rerank_score": best if best != float("-inf") else -99.0,
                                 **{f"rag.ms.{k}": round(v, 1) for k, v in retrieval.timings_ms.items()}})
        timings.update(retrieval.timings_ms)
        standalone = query if query != question else ""

        # Relevance gate: if even the best passage scores poorly, refuse instead of
        # letting the LLM improvise. Cheaper AND safer than generating.
        # Relative cutoff: weak passages far below the best one are distractors -
        # small models happily answer from them (e.g. quoting jury-duty leave for a PTO question).
        if retrieval.reranked:
            best = retrieval.chunks[0].rerank_score if retrieval.chunks else float("-inf")
            cutoff = max(self.settings.min_rerank_score, best - self.settings.rerank_margin)
            chunks = [c for c in retrieval.chunks if c.rerank_score >= cutoff]
        else:  # no calibrated relevance score without the cross-encoder: no gate
            chunks = retrieval.chunks

        # The classifier must finish before anything retrieved is shown or sent to the LLM.
        # None = classifier unavailable: fail OPEN to the rule layer (availability over
        # strictness; ACL filtering still applies, so nothing restricted can leak either way).
        if classifier_future is not None and classifier_future.result() is True:
            event = {"stage": "input", "action": "blocked", "reason": "prompt_injection", "rules": ["llm_classifier"]}
            guard_events.append(event)
            yield {"type": "guardrail", **event}
            yield from self._final(question, BLOCKED_MESSAGE, timings, t_start, guard_events, standalone)
            return

        # Guardrail 2 - context: drop passages carrying instructions aimed at the AI.
        if self.guardrails and chunks:
            chunks, dropped = self.guardrails.filter_context(chunks)
            if dropped:
                event = {"stage": "context", "action": "dropped", "reason": "indirect_injection", "chunks": dropped}
                guard_events.append(event)
                yield {"type": "guardrail", **event}

        if not chunks:
            yield from self._final(question, NOT_FOUND, timings, t_start, guard_events, standalone)
            return

        sources = [asdict(to_citation(i, c)) for i, c in enumerate(chunks, 1)]
        if self.guardrails:
            for s, c in zip(sources, chunks, strict=True):
                s["snippet"] = self.guardrails.redact_snippet(s["snippet"], c.text)
        yield {"type": "sources", "sources": sources}

        # Guardrail 3 - output: redact secrets / ungrounded contact details as tokens stream.
        redactor = self.guardrails.output_stream([c.text for c in chunks]) if self.guardrails else None
        t_gen = time.perf_counter()
        first_token_at = None
        parts: list[str] = []
        with tracing.child(root, "generation", **{"gen_ai.request.model": self.settings.llm_model,
                                                  "rag.passages": len(chunks)}) as span:
            for token in self.llm.stream_chat(build_messages(query, chunks)):
                parts.append(token)
                safe = redactor.feed(token) if redactor else token
                if safe:
                    first_token_at = first_token_at or time.perf_counter()
                    yield {"type": "token", "text": safe}
            span.set_attribute("rag.answer_chars", sum(map(len, parts)))
        text = "".join(parts)
        if redactor:
            tail, text, kinds = redactor.flush()
            if tail:
                first_token_at = first_token_at or time.perf_counter()
                yield {"type": "token", "text": tail}
            if kinds:
                event = {"stage": "output", "action": "redacted", "kinds": sorted(set(kinds))}
                guard_events.append(event)
                yield {"type": "guardrail", **event}
        now = time.perf_counter()

        text = text.strip()
        timings["time_to_first_token"] = ((first_token_at or now) - t_start) * 1000
        timings["generation"] = (now - t_gen) * 1000
        timings["total"] = (now - t_start) * 1000
        refused = "couldn't find that" in text.lower().replace("’", "'")
        cites = [] if refused else used_citations(text, chunks)
        grounded = bool(cites)   # an answer with no valid citation is treated as unverified
        contexts = [c.text for c in chunks] if include_contexts else []
        done = Answer(question, text, cites, grounded, timings, [c.doc_id for c in chunks], contexts,
                      standalone, guard_events).to_dict()
        # Cache only real answers: a cited "not explicitly stated in [1]" counts as grounded but
        # must not be replayed - a later re-ingest or better retrieval might answer it.
        if self.cache and not history and grounded and not guard_events and not is_refusal(text):
            try:
                self.cache.store(question, user.groups, {
                    "answer": text, "citations": done["citations"], "grounded": grounded,
                    "retrieved_docs": done["retrieved_docs"], "sources": sources}, cache_vec)
            except Exception:
                log.warning("cache store failed", exc_info=True)
        yield {"type": "done", **done}

    def answer(self, question: str, user: User, include_contexts: bool = False,
               history: list[Turn] | None = None) -> Answer:
        final = None
        for event in self.stream(question, user, include_contexts, history):
            if event["type"] == "done":
                final = event
        assert final is not None
        final.pop("type")
        final["citations"] = [Citation(**c) for c in final["citations"]]
        return Answer(**final)
