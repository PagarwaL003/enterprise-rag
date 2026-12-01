"""Security test: a user must NEVER retrieve chunks outside their groups, even for a
query that matches a restricted document perfectly. Uses real models + in-memory Qdrant."""

import pytest
from qdrant_client import QdrantClient

from enterprise_rag.config import Settings
from enterprise_rag.retrieval.index import IndexedChunk, VectorIndex
from enterprise_rag.retrieval.models import Models
from enterprise_rag.retrieval.retriever import Retriever
from enterprise_rag.security.access import User

pytestmark = pytest.mark.slow


def ic(doc_id, dept, acl, text):
    return IndexedChunk(doc_id, 0, doc_id, f"https://x/{doc_id}", dept, acl, [], text, text)


@pytest.fixture(scope="module")
def retriever():
    settings = Settings(collection="test")
    index = VectorIndex(settings, Models(settings), client=QdrantClient(location=":memory:"))
    index.ensure_collection()
    index.upsert([
        ic("salary-bands", "total-rewards", ["people-ops", "executives"],
           "Salary bands for engineers: senior engineer base salary range is confidential."),
        ic("pto", "people-group", ["all-employees"],
           "Paid time off: employees may take flexible PTO and should notify their manager."),
    ])
    return Retriever(settings, index)


def test_restricted_doc_hidden_from_regular_employee(retriever):
    intern = User("intern", frozenset({"all-employees"}))
    res = retriever.retrieve("senior engineer salary bands", intern, top_n=10)
    assert all(c.doc_id != "salary-bands" for c in res.chunks)


def test_restricted_doc_visible_to_authorized_group(retriever):
    carol = User("carol", frozenset({"all-employees", "people-ops"}))
    res = retriever.retrieve("senior engineer salary bands", carol, top_n=10)
    assert res.chunks[0].doc_id == "salary-bands"


def test_user_with_no_groups_gets_nothing(retriever):
    assert retriever.retrieve("paid time off", User("ghost", frozenset()), top_n=10).chunks == []
