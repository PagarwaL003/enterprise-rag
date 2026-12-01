"""Measure guardrail false positives on the REAL corpus before turning them on.

    python scripts/scan_corpus.py            # summary
    python scripts/scan_corpus.py --show 20  # print flagged chunks for review

Any handbook chunk flagged as "indirect injection" would be dropped from answers, so
this rate must be ~0 (security pages that DISCUSS prompt injection are the risk).
"""

import argparse
from collections import Counter

from enterprise_rag.config import settings
from enterprise_rag.guardrails.injection import detect_indirect
from enterprise_rag.guardrails.pii import Redactor
from enterprise_rag.ingestion.chunker import chunk_text
from enterprise_rag.ingestion.loader import load_corpus


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", type=int, default=0)
    args = ap.parse_args()

    redactor = Redactor()
    n = 0
    inj_rules, pii_kinds, flagged = Counter(), Counter(), []
    for doc in load_corpus(settings.corpus_dir, settings.corpus_base_url):
        for c in chunk_text(doc.text, settings.chunk_max_words, settings.chunk_overlap_words, settings.chunk_min_words):
            n += 1
            det = detect_indirect(c.text)
            if det:
                inj_rules.update(det.rules)
                flagged.append((doc.doc_id, det.rules, c.text))
            # Quoting a chunk verbatim, with that chunk as the source: only the
            # always-redact kinds (secrets, IDs, cards) should fire.
            _, kinds = redactor.redact(c.text, sources=[c.text])
            pii_kinds.update(set(kinds))

    print(f"chunks scanned: {n}")
    print(f"flagged as indirect injection: {len(flagged)} ({len(flagged) / n:.2%})  by rule: {dict(inj_rules)}")
    print(f"chunks with always-redacted data (secrets/IDs/cards), by kind: {dict(pii_kinds)}")
    for doc_id, rules, text in flagged[: args.show]:
        print(f"\n--- {doc_id} {rules}\n{text[:400]}")


if __name__ == "__main__":
    main()
