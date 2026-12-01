"""Index the handbook. Incremental by default; --rebuild drops and recreates the collection.

    python scripts/ingest.py
    python scripts/ingest.py --rebuild
"""

import argparse
import logging

from enterprise_rag.config import settings
from enterprise_rag.ingestion.pipeline import run_ingestion
from enterprise_rag.retrieval.index import VectorIndex
from enterprise_rag.retrieval.models import Models
from enterprise_rag.security.access import AccessPolicy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild", action="store_true", help="drop the collection and re-index everything")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    index = VectorIndex(settings, Models(settings))
    report = run_ingestion(settings, AccessPolicy(settings.access_policy_path), index, rebuild=args.rebuild)
    print(f"\nadded={report.added} updated={report.updated} unchanged={report.unchanged} "
          f"removed={report.removed} chunks_written={report.chunks_written} "
          f"total_points={index.count()} time={report.seconds:.1f}s")


if __name__ == "__main__":
    main()
