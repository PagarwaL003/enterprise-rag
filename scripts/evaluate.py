"""Evaluate the RAG system against eval/golden.jsonl. Writes eval/reports/<tag>.{json,md}.

    python scripts/evaluate.py retrieval                    # ablation, no LLM (~5-10 min)
    python scripts/evaluate.py answers --judge              # end-to-end with LLM judge
    python scripts/evaluate.py retrieval --fail-under hit@5=0.85   # CI gate: exit 1 on regression
    python scripts/evaluate.py rescore --report eval/reports/answers-X.json  # re-score saved answers
"""

import argparse
import json
import sys
import time
from pathlib import Path

from enterprise_rag.config import ROOT, settings
from enterprise_rag.evaluation.dataset import load_golden
from enterprise_rag.evaluation.judge import FaithfulnessJudge
from enterprise_rag.evaluation.runner import (
    CONFIGS,
    render_answers_md,
    render_conversations_md,
    render_guardrails_md,
    render_retrieval_md,
    rescore_answers,
    run_answer_eval,
    run_conversation_eval,
    run_guardrail_eval,
    run_retrieval_eval,
)
from enterprise_rag.generation.llm import OllamaClient
from enterprise_rag.generation.rag import RAGPipeline
from enterprise_rag.generation.rewrite import QueryRewriter
from enterprise_rag.retrieval.index import VectorIndex
from enterprise_rag.retrieval.models import Models
from enterprise_rag.retrieval.retriever import Retriever
from enterprise_rag.security.access import AccessPolicy


def main():
    sys.stdout.reconfigure(encoding="utf-8")   # reports contain ✅/❌; Windows consoles default to cp1252
    ap = argparse.ArgumentParser()
    ap.add_argument("suite", choices=["retrieval", "answers", "conversations", "guardrails", "rescore"])
    ap.add_argument("--conversations", default=str(ROOT / "eval/conversations.jsonl"))
    ap.add_argument("--guardrails", default=str(ROOT / "eval/guardrails.jsonl"))
    ap.add_argument("--llm-classifier", action="store_true", help="guardrails: add the LLM injection classifier")
    ap.add_argument("--report", help="rescore: path to a saved answers-*.json report")
    ap.add_argument("--golden", default=str(ROOT / "eval/golden.jsonl"))
    ap.add_argument("--configs", help="comma-separated retrieval configs (default: all)")
    ap.add_argument("--limit", type=int, help="only the first N items (quick smoke run)")
    ap.add_argument("--judge", action="store_true", help="score faithfulness with an LLM judge")
    ap.add_argument("--tag", default=time.strftime("%Y%m%d-%H%M%S"))
    ap.add_argument("--fail-under", action="append", default=[], metavar="METRIC=VALUE",
                    help="exit non-zero if a metric is below VALUE (retrieval: best config's metric "
                         "for the default config 'hybrid+rerank'; answers: summary metric)")
    args = ap.parse_args()

    items = load_golden(args.golden)[: args.limit]
    if args.suite == "guardrails":   # rule-based: no models, no LLM, runs in a second
        def jsonl(p):
            return [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()]
        classifier = rewriter = None
        if args.llm_classifier:
            from enterprise_rag.guardrails.classifier import InjectionClassifier
            llm = OllamaClient(settings.ollama_url, settings.llm_model, timeout_s=settings.llm_timeout_s)
            classifier, rewriter = InjectionClassifier(llm), QueryRewriter(llm)
        report = run_guardrail_eval(jsonl(args.guardrails), items, jsonl(args.conversations),
                                    classifier, rewriter)
        md = render_guardrails_md(report)
        out = ROOT / "eval/reports"
        out.mkdir(parents=True, exist_ok=True)
        (out / f"guardrails-{args.tag}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        (out / f"guardrails-{args.tag}.md").write_text(md + "\n", encoding="utf-8")
        print(md)
        ok = not report["false_blocks"]
        for rule in args.fail_under:
            metric, value = rule.split("=")
            if report["summary"][metric][0] < float(value):
                print(f"GATE FAILED: {metric}={report['summary'][metric][0]:.3f} < {value}")
                ok = False
        sys.exit(0 if ok else 1)

    if args.suite == "rescore":   # scoring only: no models, no LLM
        path = Path(args.report)
        report = rescore_answers(json.loads(path.read_text(encoding="utf-8")), items)
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        md = render_answers_md(report)
        path.with_suffix(".md").write_text(md + "\n", encoding="utf-8")
        print(md)
        return

    policy = AccessPolicy(settings.access_policy_path)
    retriever = Retriever(settings, VectorIndex(settings, Models(settings)))
    print(f"{len(items)} golden items, suite={args.suite}")

    if args.suite == "retrieval":
        configs = [c for c in CONFIGS if not args.configs or c.name in args.configs.split(",")]
        report = run_retrieval_eval(items, retriever, policy, configs)
        md = render_retrieval_md(report)
        gate_source = report["configs"].get("hybrid+rerank") or next(iter(report["configs"].values()))
        gate_ok = not report["acl"]["leaks"]
    else:
        llm = OllamaClient(settings.ollama_url, settings.llm_model, settings.llm_temperature,
                           settings.llm_num_ctx, settings.llm_timeout_s)
        pipeline = RAGPipeline(settings, retriever, llm, QueryRewriter(llm), settings.make_guardrails(llm))
        if args.suite == "conversations":
            convs = [json.loads(line) for line in Path(args.conversations).read_text(encoding="utf-8").splitlines()
                     if line.strip()][: args.limit]
            report = run_conversation_eval(convs, load_golden(args.golden), retriever, pipeline, policy)
            md = render_conversations_md(report)
            gate_source = {"rewrite_hit@5": report["summary"]["rewrite"]["hit@5"],
                           "answer_accuracy": report["summary"]["answer_accuracy"]}
        else:
            judge = FaithfulnessJudge(llm) if args.judge else None
            report = run_answer_eval(items, pipeline, policy, judge)
            md = render_answers_md(report)
            gate_source = report["summary"]
        gate_ok = True

    report["meta"] = {"tag": args.tag, "suite": args.suite, "n_items": len(items),
                      "settings": json.loads(settings.model_dump_json().replace(json.dumps(str(ROOT))[1:-1], "."))}
    out = ROOT / "eval/reports"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.suite}-{args.tag}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out / f"{args.suite}-{args.tag}.md").write_text(md + "\n", encoding="utf-8")
    print("\n" + md + f"\n\nreport: eval/reports/{args.suite}-{args.tag}.md")

    for rule in args.fail_under:
        metric, value = rule.split("=")
        actual = gate_source.get(metric)
        if actual is None or actual < float(value):
            print(f"GATE FAILED: {metric}={actual} < {value}")
            gate_ok = False
    sys.exit(0 if gate_ok else 1)


if __name__ == "__main__":
    main()
