"""Conversation memory, query rewriting, and pipeline wiring (no models, no LLM)."""

import pytest

from enterprise_rag.config import Settings
from enterprise_rag.generation.conversations import ConversationNotFound, InMemoryConversationStore
from enterprise_rag.generation.rag import RAGPipeline
from enterprise_rag.generation.rewrite import QueryRewriter, Turn, clean_rewrite, format_history
from enterprise_rag.retrieval.retriever import RetrievalResult, RetrievedChunk
from enterprise_rag.security.access import User

USER = User("bob", frozenset({"all-employees", "finance"}))


# ---- store -------------------------------------------------------------------
def test_conversation_is_private_to_its_owner():
    store = InMemoryConversationStore()
    conv = store.create("bob")
    store.append(conv.id, "bob", "q1", "a1")
    assert [t.content for t in store.history(conv.id, "bob")] == ["q1", "a1"]
    with pytest.raises(ConversationNotFound):
        store.history(conv.id, "alice")          # someone else's id
    with pytest.raises(ConversationNotFound):
        store.append(conv.id, "alice", "x", "y")  # can't write into it either


def test_history_is_trimmed_and_idle_conversations_expire():
    now = [1000.0]
    store = InMemoryConversationStore(max_turns=4, ttl_s=60, clock=lambda: now[0])
    conv = store.create("bob")
    for i in range(5):
        store.append(conv.id, "bob", f"q{i}", f"a{i}")
    assert [t.content for t in store.history(conv.id, "bob")] == ["q3", "a3", "q4", "a4"]
    now[0] += 61
    with pytest.raises(ConversationNotFound):
        store.history(conv.id, "bob")


# ---- rewriter ----------------------------------------------------------------
class FakeLLM:
    def __init__(self, reply="x"):
        self.reply, self.calls = reply, []

    def chat(self, messages, **options):
        self.calls.append((messages, options))
        return self.reply

    def stream_chat(self, messages, **options):
        self.calls.append((messages, options))
        yield "Answer [1]."


def test_clean_rewrite_strips_noise_and_falls_back():
    assert clean_rewrite('Standalone question: "What is X?"\nextra', "orig") == "What is X?"
    assert clean_rewrite("   ", "orig") == "orig"
    assert clean_rewrite("blah " * 200, "orig?") == "orig?"


def test_format_history_drops_citations_and_truncates():
    hist = [Turn("user", "Gift limit?"), Turn("assistant", "It is $20 [1]. " + "word " * 200)]
    text = format_history(hist, max_turns=6, max_chars=50)
    assert "[1]" not in text and text.endswith("...") and text.startswith("User: Gift limit?")


def test_no_history_means_no_llm_call():
    llm = FakeLLM()
    assert QueryRewriter(llm).rewrite([], "Hello?") == "Hello?"
    assert llm.calls == []


def test_rewriter_sends_history_and_latest_message():
    llm = FakeLLM("What is the gift limit for a foreign government official?")
    out = QueryRewriter(llm).rewrite([Turn("user", "Gift limit for US officials?"), Turn("assistant", "$20 [1]")],
                                     "And foreign ones?")
    assert out == "What is the gift limit for a foreign government official?"
    messages, options = llm.calls[0]
    assert "Gift limit for US officials?" in messages[-1]["content"]
    assert messages[-1]["content"].endswith("Latest message: And foreign ones?")
    assert options["temperature"] == 0.0


# ---- pipeline wiring -----------------------------------------------------------
class RecordingRetriever:
    def __init__(self):
        self.queries = []

    @staticmethod
    def _result():
        c = RetrievedChunk("d.md", "T", "https://x/", "finance", [], "text", "text", 0.5, 5.0)
        return RetrievalResult([c], {"hybrid_search": 1.0, "rerank": 1.0}, 1)

    def retrieve(self, query, user, top_n=None):
        self.queries.append(query)
        return self._result()

    def retrieve_multi(self, queries, user, top_n=None):
        self.queries.append(tuple(queries))
        return self._result()


HISTORY = [Turn("user", "q"), Turn("assistant", "a")]


def test_followup_searches_with_rewrite_and_original():
    retriever = RecordingRetriever()
    llm = FakeLLM("Standalone question about foreign officials?")
    p = RAGPipeline(Settings(), retriever, llm, QueryRewriter(llm))
    list(p.stream("And foreign ones?", USER, history=HISTORY))
    assert retriever.queries == [("Standalone question about foreign officials?", "And foreign ones?")]


def test_pipeline_retrieves_with_rewritten_question():
    retriever = RecordingRetriever()
    llm = FakeLLM("Standalone question about foreign officials?")
    p = RAGPipeline(Settings(multi_query_followups=False), retriever, llm, QueryRewriter(llm))
    events = list(p.stream("And foreign ones?", USER, history=HISTORY))
    assert retriever.queries == ["Standalone question about foreign officials?"]
    assert events[0] == {"type": "rewrite", "original": "And foreign ones?",
                         "standalone": "Standalone question about foreign officials?"}
    done = events[-1]
    assert done["question"] == "And foreign ones?"
    assert done["standalone_question"] == "Standalone question about foreign officials?"
    assert "rewrite" in done["timings_ms"]


def test_first_turn_skips_rewrite():
    retriever = RecordingRetriever()
    llm = FakeLLM()
    p = RAGPipeline(Settings(), retriever, llm, QueryRewriter(llm))
    events = list(p.stream("What is X?", USER, history=[]))
    assert retriever.queries == ["What is X?"] and all(e["type"] != "rewrite" for e in events)
