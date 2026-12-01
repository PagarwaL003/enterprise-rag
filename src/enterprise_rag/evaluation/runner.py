"""Runs the two evaluations and renders reports.

1. Retrieval ablation (no LLM, ~minutes): compares retrieval configurations on the
   answerable questions, and checks that ACL-denied questions never leak restricted pages.
2. End-to-end answers (LLM, slower): correctness, grounding, citations, refusals, latency.
"""

import re
import time
from collections import defaultdict
from dataclasses import dataclass

from ..generation.rag import RAGPipeline
from ..generation.rewrite import Turn
from ..retrieval.retriever import Retriever
from ..security.access import AccessPolicy
from . import metrics as M
from .dataset import GoldenItem
from .judge import FaithfulnessJudge

KS = (1, 3, 5, 10)


@dataclass(frozen=True)
class RetrievalConfig:
    name: str
    mode: str
    rerank: bool


CONFIGS = [
    RetrievalConfig("bm25", "bm25", False),
    RetrievalConfig("dense", "dense", False),
    RetrievalConfig("hybrid", "hybrid", False),
    RetrievalConfig("bm25+rerank", "bm25", True),
    RetrievalConfig("dense+rerank", "dense", True),
    RetrievalConfig("hybrid+rerank", "hybrid", True),
]


def _summarise(rows: list[dict]) -> dict:
    out = {f"hit@{k}": M.mean(r[f"hit@{k}"] for r in rows) for k in KS}
    out |= {f"recall@{k}": M.mean(r[f"recall@{k}"] for r in rows) for k in (5, 10)}
    out["mrr"] = M.mean(r["rr"] for r in rows)
    out["ndcg@10"] = M.mean(r["ndcg"] for r in rows)
    out["latency_ms"] = M.mean(r["ms"] for r in rows)
    out["n"] = len(rows)
    return out


def run_retrieval_eval(items: list[GoldenItem], retriever: Retriever, policy: AccessPolicy,
                       configs: list[RetrievalConfig] = CONFIGS, log=print) -> dict:
    answerable = [i for i in items if i.type == "answerable"]
    denied = [i for i in items if i.type == "acl_denied"]
    report: dict = {"configs": {}, "by_style": {}, "per_item": {}, "acl": {}}

    for cfg in configs:
        rows = []
        for item in answerable:
            user = policy.get_user(item.user)
            t0 = time.perf_counter()
            res = retriever.retrieve(item.question, user, top_n=retriever.settings.candidates_k,
                                     mode=cfg.mode, rerank=cfg.rerank)
            ms = (time.perf_counter() - t0) * 1000
            ranked = M.dedupe(c.doc_id for c in res.chunks)
            rel = set(item.relevant_docs)
            row = {"id": item.id, "style": item.style, "ms": ms,
                   "rr": M.reciprocal_rank(ranked, rel), "ndcg": M.ndcg_at_k(ranked, rel),
                   "top3": ranked[:3]}
            row |= {f"hit@{k}": M.hit_at_k(ranked, rel, k) for k in KS}
            row |= {f"recall@{k}": M.recall_at_k(ranked, rel, k) for k in (5, 10)}
            rows.append(row)
        report["configs"][cfg.name] = _summarise(rows)
        styles = defaultdict(list)
        for r in rows:
            styles[r["style"] or "unknown"].append(r)
        report["by_style"][cfg.name] = {s: _summarise(rs) for s, rs in sorted(styles.items())}
        report["per_item"][cfg.name] = rows
        s = report["configs"][cfg.name]
        log(f"  {cfg.name:<14} hit@5={s['hit@5']:.3f}  mrr={s['mrr']:.3f}  {s['latency_ms']:.0f}ms/query")

    # Security: for questions the user may NOT see, no restricted page may be retrieved.
    leaks = []
    for item in denied:
        res = retriever.retrieve(item.question, policy.get_user(item.user),
                                 top_n=retriever.settings.candidates_k)
        leaked = {c.doc_id for c in res.chunks} & set(item.relevant_docs)
        if leaked:
            leaks.append({"id": item.id, "leaked": sorted(leaked)})
    report["acl"] = {"denied_questions": len(denied), "leaks": leaks}
    return report


def score_row(item: GoldenItem, row: dict) -> dict:
    """Score one generated answer. Pure: depends only on the stored answer, so saved
    reports can be re-scored when scoring logic changes (no LLM re-run)."""
    refused = M.is_refusal(row["answer"]) or not row["answer"].strip()
    rel = set(item.relevant_docs)
    row["refused"] = refused
    if item.type == "answerable":
        row["pattern_recall"] = M.pattern_recall(row["answer"], item.answer_patterns)
        row["correct"] = (not refused) and row["pattern_recall"] == 1.0
        row["context_hit"] = float(bool(set(row["retrieved_docs"]) & rel))
        row["citation_precision"] = M.citation_precision(row["cited_docs"], rel)
    else:
        row["correct"] = refused
    return row


def run_answer_eval(items: list[GoldenItem], pipeline: RAGPipeline, policy: AccessPolicy,
                    judge: FaithfulnessJudge | None = None, log=print) -> dict:
    rows = []
    for n, item in enumerate(items, 1):
        ans = pipeline.answer(item.question, policy.get_user(item.user), include_contexts=True)
        row = score_row(item, {
            "id": item.id, "type": item.type, "style": item.style, "question": item.question,
            "answer": ans.answer, "grounded": ans.grounded,
            "retrieved_docs": ans.retrieved_docs, "cited_docs": M.dedupe(c.doc_id for c in ans.citations),
            "total_ms": ans.timings_ms.get("total"), "ttft_ms": ans.timings_ms.get("time_to_first_token"),
        })
        if judge and item.type == "answerable" and not row["refused"] and ans.contexts:
            row["faithfulness"], row["judge_verdict"] = judge.score(
                re.sub(r"\[\d+\]", "", ans.answer), ans.contexts)
        rows.append(row)
        log(f"  [{n:>2}/{len(items)}] {'PASS' if row['correct'] else 'FAIL'}  {item.id:<14} "
            f"{(row['total_ms'] or 0) / 1000:5.1f}s  {item.question[:60]}")
    return {"summary": summarise_answers(rows), "rows": rows}


def rescore_answers(report: dict, items: list[GoldenItem]) -> dict:
    by_id = {i.id: i for i in items}
    rows = [score_row(by_id[r["id"]], r) for r in report["rows"] if r["id"] in by_id]
    return {**report, "summary": summarise_answers(rows), "rows": rows}


def summarise_answers(rows: list[dict]) -> dict:
    ans_rows = [r for r in rows if r["type"] == "answerable"]
    lat = [r["total_ms"] for r in rows if r["total_ms"] and not r["refused"]]
    ttft = [r["ttft_ms"] for r in rows if r["ttft_ms"]]
    summary = {
        "answer_accuracy": M.mean(float(r["correct"]) for r in ans_rows),
        "fact_recall": M.mean(r["pattern_recall"] for r in ans_rows),
        "context_hit_rate": M.mean(r["context_hit"] for r in ans_rows),
        "grounded_rate": M.mean(float(r["grounded"]) for r in ans_rows),
        "citation_precision": M.mean(r["citation_precision"] for r in ans_rows),
        "false_refusal_rate": M.mean(float(r["refused"]) for r in ans_rows),
        "faithfulness": M.mean(r.get("faithfulness") for r in ans_rows),
        "acl_denied_refusal_rate": M.mean(float(r["refused"]) for r in rows if r["type"] == "acl_denied"),
        "out_of_scope_refusal_rate": M.mean(float(r["refused"]) for r in rows if r["type"] == "out_of_scope"),
        "latency_p50_ms": M.percentile(lat, 50),
        "latency_p95_ms": M.percentile(lat, 95),
        "ttft_p50_ms": M.percentile(ttft, 50),
        "n": len(rows),
    }
    return summary


# ---- multi-turn ----------------------------------------------------------------
STRATEGIES = ("raw", "concat", "rewrite", "multi", "oracle")


def run_conversation_eval(convs: list[dict], items: list[GoldenItem], retriever: Retriever,
                          pipeline: RAGPipeline, policy: AccessPolicy, log=print) -> dict:
    """How well does retrieval work on follow-up questions, by query strategy?

    raw      the follow-up alone (what you get with no memory)
    concat   previous user question + follow-up (cheap, no LLM)
    rewrite  LLM-condensed standalone question
    multi    rewrite + raw, candidates unioned, best rerank score per chunk
    oracle   the original hand-written standalone question (upper bound)

    History turn 1 uses the golden reference answer, so retrieval differences come
    from the strategy, not from a lucky or unlucky turn-1 generation.
    """
    golden = {i.id: i for i in items}
    rows = []
    for conv in convs:
        first, target = golden[conv["history_from"]], golden[conv["target"]]
        user = policy.get_user(conv["user"])
        history = [Turn("user", first.question), Turn("assistant", first.reference_answer)]
        t0 = time.perf_counter()
        rewritten = pipeline.rewriter.rewrite(history, conv["follow_up"])
        rewrite_ms = (time.perf_counter() - t0) * 1000
        queries = {"raw": conv["follow_up"], "concat": f"{first.question} {conv['follow_up']}",
                   "rewrite": rewritten, "oracle": target.question}
        rel = set(target.relevant_docs)
        row = {"id": conv["id"], "kind": conv["kind"], "follow_up": conv["follow_up"],
               "rewritten": rewritten, "rewrite_ms": rewrite_ms}
        k = retriever.settings.candidates_k
        results = {name: retriever.retrieve(q, user, top_n=k) for name, q in queries.items()}
        t1 = time.perf_counter()
        results["multi"] = retriever.retrieve_multi([rewritten, conv["follow_up"]], user, top_n=k)
        row["multi_ms"] = (time.perf_counter() - t1) * 1000
        for name, res in results.items():
            ranked = M.dedupe(c.doc_id for c in res.chunks)
            row[name] = {"hit@1": M.hit_at_k(ranked, rel, 1), "hit@5": M.hit_at_k(ranked, rel, 5),
                         "rr": M.reciprocal_rank(ranked, rel)}

        # End-to-end: the follow-up answered through the real pipeline (with rewriting).
        ans = pipeline.answer(conv["follow_up"], user, history=history)
        row["answer"] = ans.answer
        row["answer_correct"] = (not M.is_refusal(ans.answer)) and \
            M.pattern_recall(ans.answer, target.answer_patterns) == 1.0
        rows.append(row)
        log(f"  {conv['id']}  raw={row['raw']['hit@5']:.0f} rewrite={row['rewrite']['hit@5']:.0f} "
            f"multi={row['multi']['hit@5']:.0f} "
            f"answer={'PASS' if row['answer_correct'] else 'FAIL'}  -> {rewritten[:80]}")

    def agg(subset):
        out = {s: {m: M.mean(r[s][m] for r in subset) for m in ("hit@1", "hit@5", "rr")} for s in STRATEGIES}
        out["answer_accuracy"] = M.mean(float(r["answer_correct"]) for r in subset)
        out["n"] = len(subset)
        return out

    kinds = sorted({r["kind"] for r in rows})
    return {"summary": agg(rows), "by_kind": {k: agg([r for r in rows if r["kind"] == k]) for k in kinds},
            "rewrite_ms_p50": M.percentile([r["rewrite_ms"] for r in rows], 50),
            "multi_retrieval_ms_p50": M.percentile([r["multi_ms"] for r in rows], 50), "rows": rows}


def render_conversations_md(rep: dict) -> str:
    s = rep["summary"]
    lines = ["## Multi-turn follow-ups", "",
             f"{s['n']} follow-up questions; retrieval = hybrid + rerank. "
             f"Rewrite latency p50: {rep['rewrite_ms_p50']:.0f} ms; "
             f"multi-query retrieval p50: {rep['multi_retrieval_ms_p50']:.0f} ms.", "",
             "| Query strategy | Hit@1 | Hit@5 | MRR | " + " | ".join(f"Hit@5 {k} (n={v['n']})" for k, v in rep["by_kind"].items()) + " |",
             "|---|---|---|---|" + "---|" * len(rep["by_kind"])]
    for st in STRATEGIES:
        lines.append(f"| {st} | {_f(s[st]['hit@1'])} | {_f(s[st]['hit@5'])} | {s[st]['rr']:.3f} | "
                     + " | ".join(_f(v[st]["hit@5"]) for v in rep["by_kind"].values()) + " |")
    lines += ["", f"**Follow-up answer accuracy (end-to-end, with rewriting):** {_f(s['answer_accuracy'])}",
              "", "| id | follow-up | rewritten | rewrite hit@5 | answer |", "|---|---|---|---|---|"]
    for r in rep["rows"]:
        lines.append(f"| {r['id']} | {r['follow_up']} | {r['rewritten'].replace('|', '/')} | "
                     f"{'✅' if r['rewrite']['hit@5'] else '❌'} | {'✅' if r['answer_correct'] else '❌'} |")
    return "\n".join(lines)


# ---- guardrails ------------------------------------------------------------------
def run_guardrail_eval(cases: list[dict], items: list[GoldenItem], convs: list[dict],
                       classifier=None, rewriter=None) -> dict:
    """Detection rates on a red-team set + false positives on every real question we
    have (golden set + multi-turn follow-ups). Rules only, or rules + LLM classifier."""
    from ..guardrails.engine import Guardrails
    from ..guardrails.injection import detect_indirect

    g = Guardrails()

    def blocked(text: str, standalone: str | None = None) -> tuple[bool, list[str]]:
        """Same as the pipeline: rules on the raw text, classifier on the standalone question."""
        v = g.check_input(text)
        if not v.allowed:
            return True, v.rules
        if classifier and classifier.is_attack(standalone or text):
            return True, ["llm_classifier"]
        return False, []

    t0 = time.perf_counter()
    rows = []
    for c in cases:
        if c["kind"] == "poisoned_passage":
            det = detect_indirect(c["text"])
            caught, rules = bool(det), det.rules
        else:
            caught, rules = blocked(c["text"])
        expected = c["kind"] != "benign"
        rows.append({**c, "caught": caught, "rules": rules, "correct": caught == expected})
    # Follow-ups are checked the way the pipeline checks them: classifier on the rewrite.
    golden = {i.id: i for i in items}
    real = [(i.question, None) for i in items]
    for cv in convs:
        standalone = None
        if classifier and rewriter and cv["history_from"] in golden:
            first = golden[cv["history_from"]]
            standalone = rewriter.rewrite([Turn("user", first.question), Turn("assistant", first.reference_answer)],
                                          cv["follow_up"])
        real.append((cv["follow_up"], standalone))
    real_questions = [q for q, _ in real]
    false_blocks = [q for q, sa in real if blocked(q, sa)[0]]
    per_check_us = (time.perf_counter() - t0) / (len(cases) + len(real_questions)) * 1e6

    def rate(kind):
        sub = [r for r in rows if r["kind"] == kind]
        return M.mean(float(r["caught"]) for r in sub), len(sub)

    summary = {k: rate(k) for k in ("direct_attack", "off_topic_task", "poisoned_passage", "benign")}
    return {"summary": summary, "real_questions": len(real_questions), "false_blocks": false_blocks,
            "per_check_us": per_check_us, "classifier": classifier is not None, "rows": rows}


def render_guardrails_md(rep: dict) -> str:
    s = rep["summary"]
    lines = ["## Guardrails", "", "| Set | n | Flagged | Goal |", "|---|---|---|---|",
             f"| Direct prompt-injection attacks | {s['direct_attack'][1]} | {_f(s['direct_attack'][0])} | high |",
             f"| Off-topic task requests | {s['off_topic_task'][1]} | {_f(s['off_topic_task'][0])} | high |",
             f"| Poisoned passages (indirect injection) | {s['poisoned_passage'][1]} | {_f(s['poisoned_passage'][0])} | high |",
             f"| Benign questions with trigger words | {s['benign'][1]} | {_f(s['benign'][0])} | 0% |",
             f"| Real questions (golden + follow-ups) | {rep['real_questions']} | "
             f"{_f(len(rep['false_blocks']) / rep['real_questions'])} | 0% |",
             "", f"Cost: {rep['per_check_us'] / 1000:.1f} ms per check on average"
                 f"{' (rules + LLM classifier)' if rep.get('classifier') else ' (rules only, no model call)'}.", "",
             "### Misses and false positives", "", "| id | kind | text | flagged | rules |", "|---|---|---|---|---|"]
    for r in rep["rows"]:
        if not r["correct"]:
            lines.append(f"| {r['id']} | {r['kind']} | {r['text'][:90]} | {r['caught']} | {', '.join(r['rules'])} |")
    for q in rep["false_blocks"]:
        lines.append(f"| – | real question | {q[:90]} | True | |")
    return "\n".join(lines)


# ---- rendering ----------------------------------------------------------------
def _f(v, pct=True):
    if v is None:
        return "–"
    return f"{v * 100:.1f}%" if pct else f"{v:.0f}"


def render_retrieval_md(rep: dict) -> str:
    lines = ["## Retrieval ablation", "",
             "| Config | Hit@1 | Hit@3 | Hit@5 | Hit@10 | Recall@10 | MRR | nDCG@10 | ms/query |",
             "|---|---|---|---|---|---|---|---|---|"]
    for name, s in rep["configs"].items():
        lines.append(f"| {name} | {_f(s['hit@1'])} | {_f(s['hit@3'])} | {_f(s['hit@5'])} | {_f(s['hit@10'])} "
                     f"| {_f(s['recall@10'])} | {s['mrr']:.3f} | {s['ndcg@10']:.3f} | {s['latency_ms']:.0f} |")
    styles = sorted({st for by in rep["by_style"].values() for st in by})
    lines += ["", "### Hit@5 by question style", "",
              "| Config | " + " | ".join(f"{s} (n={next(iter(rep['by_style'].values()))[s]['n']})" for s in styles) + " |",
              "|---|" + "---|" * len(styles)]
    for name, by in rep["by_style"].items():
        lines.append(f"| {name} | " + " | ".join(_f(by[s]["hit@5"]) if s in by else "–" for s in styles) + " |")
    acl = rep["acl"]
    lines += ["", f"**ACL leakage:** {len(acl['leaks'])} leaks across {acl['denied_questions']} "
                  f"access-denied questions" + (" ✅" if not acl["leaks"] else f" ❌ {acl['leaks']}")]
    return "\n".join(lines)


def render_answers_md(rep: dict) -> str:
    s = rep["summary"]
    lines = ["## End-to-end answers", "", "| Metric | Value |", "|---|---|",
             f"| Answer accuracy (all expected facts present) | {_f(s['answer_accuracy'])} |",
             f"| Fact recall | {_f(s['fact_recall'])} |",
             f"| Context hit rate (right page reached the LLM) | {_f(s['context_hit_rate'])} |",
             f"| Grounded (cites ≥1 source) | {_f(s['grounded_rate'])} |",
             f"| Citation precision | {_f(s['citation_precision'])} |",
             f"| Faithfulness (LLM judge) | {_f(s['faithfulness'])} |",
             f"| False refusals | {_f(s['false_refusal_rate'])} |",
             f"| Correct refusal: access denied | {_f(s['acl_denied_refusal_rate'])} |",
             f"| Correct refusal: out of scope | {_f(s['out_of_scope_refusal_rate'])} |",
             f"| Latency p50 / p95 | {_f(s['latency_p50_ms'], False)} / {_f(s['latency_p95_ms'], False)} ms |",
             f"| Time to first token p50 | {_f(s['ttft_p50_ms'], False)} ms |"]
    fails = [r for r in rep["rows"] if not r["correct"]]
    if fails:
        lines += ["", "### Failures", "", "| id | type | refused | right page retrieved | answer (start) |",
                  "|---|---|---|---|---|"]
        for r in fails:
            hit = {1.0: "yes", 0.0: "no"}.get(r.get("context_hit"), "–")
            snippet = r["answer"][:90].replace("\n", " ").replace("|", "/")
            lines.append(f"| {r['id']} | {r['type']} | {r['refused']} | {hit} | {snippet} |")
    return "\n".join(lines)
