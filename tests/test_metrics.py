import pytest

from enterprise_rag.evaluation import metrics as M


def test_ranking_metrics():
    ranked = M.dedupe(["a", "a", "b", "c", "b", "d"])
    assert ranked == ["a", "b", "c", "d"]
    rel = {"c", "x"}
    assert M.hit_at_k(ranked, rel, 2) == 0.0
    assert M.hit_at_k(ranked, rel, 3) == 1.0
    assert M.recall_at_k(ranked, rel, 10) == 0.5
    assert M.reciprocal_rank(ranked, rel) == pytest.approx(1 / 3)
    assert M.ndcg_at_k(["c"], {"c"}) == 1.0
    assert 0 < M.ndcg_at_k(ranked, rel) < 1


def test_refusal_detection():
    assert M.is_refusal("I couldn't find that in the documents you have access to.")
    assert M.is_refusal("I couldn’t find the answer.")
    assert M.is_refusal("The 401(k) company match is not explicitly stated in the provided passages.")
    assert not M.is_refusal("Your manager approves it [1].")


def test_pattern_recall_and_citation_precision():
    assert M.pattern_recall("No set limit; over 25 consecutive days needs approval", [r"no (set )?limit", r"25"]) == 1.0
    assert M.pattern_recall("Ten days", [r"25"]) == 0.0
    assert M.citation_precision(["a", "b"], {"a"}) == 0.5
    assert M.citation_precision([], {"a"}) is None


def test_aggregates():
    assert M.mean([1, None, 0]) == 0.5
    assert M.percentile([1, 2, 3, 4], 50) == 2.5
    assert M.percentile([], 95) is None
