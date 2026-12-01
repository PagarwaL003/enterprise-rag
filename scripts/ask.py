"""Ask questions from the terminal as a given demo user (streams the answer).

    python scripts/ask.py --user intern "How many days of PTO can I take?"
    python scripts/ask.py --user bob --sources "What is the expense approval process?"
    python scripts/ask.py --user bob --chat          # multi-turn: follow-ups are rewritten
"""

import argparse
import sys

from enterprise_rag.config import settings
from enterprise_rag.generation.llm import OllamaClient
from enterprise_rag.generation.rag import RAGPipeline
from enterprise_rag.generation.rewrite import QueryRewriter, Turn
from enterprise_rag.retrieval.index import VectorIndex
from enterprise_rag.retrieval.models import Models
from enterprise_rag.retrieval.retriever import Retriever
from enterprise_rag.security.access import AccessPolicy


def run_turn(pipeline: RAGPipeline, question: str, user, history: list[Turn],
             show_sources: bool) -> tuple[str, bool]:
    answer, blocked = "", False
    for event in pipeline.stream(question, user, history=history):
        if event["type"] == "guardrail":
            blocked = blocked or event["stage"] == "input"
            print(f"  [guardrail] {event['stage']}: {event['action']} "
                  f"{event.get('reason') or event.get('kinds') or ''}\n")
        elif event["type"] == "rewrite" and event["standalone"] != event["original"]:
            print(f"  (searched for: {event['standalone']})\n")
        elif event["type"] == "sources" and show_sources:
            for s in event["sources"]:
                print(f"  [{s['number']}] {s['rerank_score']:6.2f}  {s['title']} > {s['section']}")
            print()
        elif event["type"] == "token":
            print(event["text"], end="", flush=True)
        elif event["type"] == "done":
            answer = event["answer"]
            print("\n\nSources:")
            for c in event["citations"]:
                print(f"  [{c['number']}] {c['title']} - {c['url']}")
            print("\n" + "  ".join(f"{k}={v:.0f}ms" for k, v in event["timings_ms"].items()))
    return answer, blocked


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("question", nargs="?")
    parser.add_argument("--user", default="intern", help="demo user from config/access_policy.yaml")
    parser.add_argument("--sources", action="store_true", help="show the reranked passages sent to the LLM")
    parser.add_argument("--chat", action="store_true", help="interactive multi-turn session")
    args = parser.parse_args()
    if not args.question and not args.chat:
        parser.error("give a question or use --chat")

    user = AccessPolicy(settings.access_policy_path).get_user(args.user)
    if user is None:
        sys.exit(f"unknown user {args.user!r}")

    index = VectorIndex(settings, Models(settings))
    llm = OllamaClient(settings.ollama_url, settings.llm_model, settings.llm_temperature,
                       settings.llm_num_ctx, settings.llm_timeout_s)
    pipeline = RAGPipeline(settings, Retriever(settings, index), llm, QueryRewriter(llm),
                           settings.make_guardrails(llm))
    print(f"user={user.name} groups={sorted(user.groups)}\n")

    if not args.chat:
        run_turn(pipeline, args.question, user, [], args.sources)
        return

    history: list[Turn] = []
    print("Multi-turn chat. Empty line or Ctrl+C to quit.\n")
    question = args.question
    while True:
        if not question:
            try:
                question = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not question:
                break
        print()
        answer, blocked = run_turn(pipeline, question, user, history, args.sources)
        if not blocked:   # blocked attempts never enter history
            history += [Turn("user", question), Turn("assistant", answer)]
        history = history[-settings.conversation_max_turns:]
        print()
        question = None


if __name__ == "__main__":
    main()
