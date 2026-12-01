"""Ingestion checkpoints its manifest per batch, so a crash resumes instead of starting over."""

import json

import pytest

from enterprise_rag.config import ROOT, Settings
from enterprise_rag.ingestion.pipeline import run_ingestion
from enterprise_rag.security.access import AccessPolicy

POLICY = AccessPolicy(ROOT / "config/access_policy.yaml")


class FlakyIndex:
    """Stands in for Qdrant; optionally dies on the Nth upsert (like the Docker VM going away)."""

    def __init__(self, fail_on_call=None):
        self.fail_on_call, self.calls, self.docs = fail_on_call, 0, set()

    def ensure_collection(self, recreate=False):
        pass

    def upsert(self, chunks):
        self.calls += 1
        if self.calls == self.fail_on_call:
            raise ConnectionError("qdrant went away")
        self.docs |= {c.doc_id for c in chunks}

    def delete_doc(self, doc_id):
        self.docs.discard(doc_id)


@pytest.fixture
def settings(tmp_path):
    corpus = tmp_path / "corpus/people-group"
    corpus.mkdir(parents=True)
    for i in range(6):
        body = " ".join(f"policy{i} word{j}" for j in range(60))
        (corpus / f"page{i}.md").write_text(f"# Page {i}\n\n## Section\n\n{body}\n", encoding="utf-8")
    return Settings(corpus_dir=tmp_path / "corpus", manifest_path=tmp_path / "manifest.json")


def test_crash_keeps_finished_batches_and_resume_skips_them(settings):
    with pytest.raises(ConnectionError):
        run_ingestion(settings, POLICY, FlakyIndex(fail_on_call=3), batch_chunks=1)
    saved = json.loads(settings.manifest_path.read_text(encoding="utf-8"))
    assert len(saved) == 2                      # the two batches that reached the index

    index = FlakyIndex()
    report = run_ingestion(settings, POLICY, index, batch_chunks=1)
    assert (report.unchanged, report.added) == (2, 4)
    assert len(json.loads(settings.manifest_path.read_text(encoding="utf-8"))) == 6
    assert not settings.manifest_path.with_suffix(".tmp").exists()


def test_rerun_with_no_changes_writes_nothing(settings):
    run_ingestion(settings, POLICY, FlakyIndex())
    index = FlakyIndex()
    report = run_ingestion(settings, POLICY, index)
    assert report.unchanged == 6 and index.calls == 0
