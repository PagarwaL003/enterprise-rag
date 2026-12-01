"""Incremental ingestion: only re-embed pages whose content (or ACL / chunk config) changed.

A manifest maps doc_id -> fingerprint. On each run:
  new doc       -> chunk + embed + upsert
  changed doc   -> delete its old chunks, then re-index
  unchanged doc -> skip (this is what makes nightly re-syncs cheap)
  missing doc   -> delete its chunks (page was removed from the source)
"""

import hashlib
import json
import logging
import os
import time
from dataclasses import dataclass

from ..config import Settings
from ..retrieval.index import IndexedChunk, VectorIndex
from ..security.access import AccessPolicy
from .chunker import chunk_text
from .loader import Document, load_corpus

log = logging.getLogger(__name__)


@dataclass
class IngestReport:
    added: int = 0
    updated: int = 0
    unchanged: int = 0
    removed: int = 0
    chunks_written: int = 0
    seconds: float = 0.0


def fingerprint(doc: Document, acl: list[str], settings: Settings) -> str:
    cfg = f"{settings.chunk_max_words}|{settings.chunk_overlap_words}|{settings.chunk_min_words}|{settings.dense_model}"
    return hashlib.sha256(f"{doc.raw_sha256}|{sorted(acl)}|{cfg}".encode()).hexdigest()


def to_indexed_chunks(doc: Document, acl: list[str], settings: Settings) -> list[IndexedChunk]:
    chunks = chunk_text(doc.text, settings.chunk_max_words, settings.chunk_overlap_words, settings.chunk_min_words)
    return [
        IndexedChunk(
            doc_id=doc.doc_id, chunk_index=c.index, title=doc.title, url=doc.url,
            department=doc.department, acl=acl, heading_path=c.heading_path,
            text=c.text, embed_text=c.embedding_text(doc.title),
        )
        for c in chunks
    ]


def run_ingestion(settings: Settings, policy: AccessPolicy, index: VectorIndex,
                  rebuild: bool = False, batch_chunks: int = 256) -> IngestReport:
    start = time.perf_counter()
    report = IngestReport()
    manifest: dict[str, str] = {}
    if settings.manifest_path.exists() and not rebuild:
        manifest = json.loads(settings.manifest_path.read_text(encoding="utf-8"))
    index.ensure_collection(recreate=rebuild)

    seen: set[str] = set()
    pending: list[IndexedChunk] = []
    pending_fps: dict[str, str] = {}   # docs whose chunks are queued but not yet in Qdrant

    def save_manifest():
        # Atomic replace: a crash mid-write never leaves a truncated manifest behind.
        settings.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = settings.manifest_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(manifest, indent=0), encoding="utf-8")
        os.replace(tmp, settings.manifest_path)

    def flush():
        if pending:
            index.upsert(pending)
            report.chunks_written += len(pending)
            log.info("indexed %d chunks so far", report.chunks_written)
            pending.clear()
        # Checkpoint: only docs that are now fully in the index. A crash (or a laptop going to
        # sleep) resumes from here instead of re-embedding everything.
        manifest.update(pending_fps)
        pending_fps.clear()
        save_manifest()

    for doc in load_corpus(settings.corpus_dir, settings.corpus_base_url):
        seen.add(doc.doc_id)
        acl = policy.acl_for(doc.department)
        fp = fingerprint(doc, acl, settings)
        if manifest.get(doc.doc_id) == fp:
            report.unchanged += 1
            continue
        if doc.doc_id in manifest:
            index.delete_doc(doc.doc_id)
            report.updated += 1
        else:
            report.added += 1
        pending.extend(to_indexed_chunks(doc, acl, settings))   # whole docs only, never split
        pending_fps[doc.doc_id] = fp
        if len(pending) >= batch_chunks:
            flush()
    flush()

    for doc_id in set(manifest) - seen:
        index.delete_doc(doc_id)
        del manifest[doc_id]
        report.removed += 1
    save_manifest()
    report.seconds = time.perf_counter() - start
    return report
