"""Evaluation metrics. All pure functions so they're easy to unit-test.

Retrieval is scored at the DOCUMENT level: a page counts as found if any of its
chunks is retrieved (several chunks of one page collapse to its best rank).

  hit@k     did ANY relevant page appear in the top k?          (the user-facing one)
  recall@k  what fraction of the relevant pages are in the top k? (matters for multi-hop)
  MRR       1 / rank of the first relevant page, averaged          (rewards ranking it FIRST)
  nDCG@k    rank-discounted gain, normalised to the ideal ranking
"""

import math
import re
from collections.abc import Iterable, Sequence


def dedupe(doc_ids: Iterable[str]) -> list[str]:
    seen, out = set(), []
    for d in doc_ids:
        if d not in seen:
            seen.add(d)
            out.append(d)
    return out


def hit_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    return float(any(d in relevant for d in ranked[:k]))


def recall_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    return len(set(ranked[:k]) & relevant) / len(relevant)


def reciprocal_rank(ranked: Sequence[str], relevant: set[str], k: int = 10) -> float:
    for i, d in enumerate(ranked[:k], 1):
        if d in relevant:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked: Sequence[str], relevant: set[str], k: int = 10) -> float:
    dcg = sum(1.0 / math.log2(i + 1) for i, d in enumerate(ranked[:k], 1) if d in relevant)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(relevant), k) + 1))
    return dcg / ideal if ideal else 0.0


# ---- answer-level checks -------------------------------------------------------
REFUSAL = re.compile(r"couldn.?t find (that|this|the answer)|not (in|found in) the (documents|context)|"
                     r"don.?t have (enough )?information|no information (about|on)|"
                     r"(is|are) not (explicitly )?(stated|mentioned|specified|provided) in", re.I)


def is_refusal(answer: str) -> bool:
    return bool(REFUSAL.search(answer))


def pattern_recall(answer: str, patterns: Sequence[str]) -> float:
    """Fraction of expected facts (regexes) present in the answer."""
    if not patterns:
        return 1.0
    return sum(bool(re.search(p, answer, re.I)) for p in patterns) / len(patterns)


def citation_precision(cited_docs: Sequence[str], relevant: set[str]) -> float | None:
    """Of the pages the answer cites, how many are known to contain the answer?"""
    if not cited_docs:
        return None
    return sum(d in relevant for d in cited_docs) / len(cited_docs)


# ---- aggregation -------------------------------------------------------------
def mean(values: Iterable[float | None]) -> float | None:
    vals = [v for v in values if v is not None]
    return sum(vals) / len(vals) if vals else None


def percentile(values: Sequence[float], p: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    idx = (len(s) - 1) * p / 100
    lo, hi = math.floor(idx), math.ceil(idx)
    return s[lo] + (s[hi] - s[lo]) * (idx - lo)
