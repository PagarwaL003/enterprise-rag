"""Calibrate the relevance gate from the golden set (no LLM needed).

For answerable questions: how far below the top reranker score is the best RELEVANT chunk?
  -> the margin must be larger than these gaps, or we throw away the right passage.
For out-of-scope / access-denied questions: what is the top score the user can see?
  -> the absolute minimum should sit above these, so we refuse instead of guessing.

    python scripts/calibrate_gate.py
"""

from enterprise_rag.config import ROOT, settings
from enterprise_rag.evaluation.dataset import load_golden
from enterprise_rag.evaluation.metrics import percentile
from enterprise_rag.retrieval.index import VectorIndex
from enterprise_rag.retrieval.models import Models
from enterprise_rag.retrieval.retriever import Retriever
from enterprise_rag.security.access import AccessPolicy


def main():
    items = load_golden(ROOT / "eval/golden.jsonl")
    policy = AccessPolicy(settings.access_policy_path)
    retriever = Retriever(settings, VectorIndex(settings, Models(settings)))

    gaps, rel_ranks, answerable_top, refuse_top = [], [], [], []
    for item in items:
        res = retriever.retrieve(item.question, policy.get_user(item.user), top_n=settings.candidates_k)
        if not res.chunks:
            continue
        top = res.chunks[0].rerank_score
        if item.type == "answerable":
            answerable_top.append(top)
            rel = [(i, c) for i, c in enumerate(res.chunks, 1) if c.doc_id in set(item.relevant_docs)]
            if rel:
                rank, best_rel = rel[0]
                gaps.append(top - best_rel.rerank_score)
                rel_ranks.append(rank)
                print(f"{item.id:<8} top={top:6.2f} rel={best_rel.rerank_score:6.2f} gap={gaps[-1]:5.2f} rank={rank}")
        else:
            refuse_top.append(top)
            print(f"{item.id:<8} [{item.type}] top={top:6.2f}")

    print("\nGap between best chunk and best RELEVANT chunk (answerable):")
    for p in (50, 80, 90, 95, 100):
        print(f"  p{p}: {percentile(gaps, p):.2f}")
    print(f"  rank of first relevant chunk: max={max(rel_ranks)}  p90={percentile(rel_ranks, 90):.0f}")
    print(f"\nTop score, answerable:  min={min(answerable_top):.2f}  p10={percentile(answerable_top, 10):.2f}")
    print(f"Top score, should-refuse: max={max(refuse_top):.2f}  p90={percentile(refuse_top, 90):.2f}  "
          f"values={sorted(round(s, 2) for s in refuse_top)}")


if __name__ == "__main__":
    main()
