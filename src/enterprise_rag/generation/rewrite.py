"""Query rewriting ("question condensing") for multi-turn chat.

Retrieval sees ONE string. A follow-up like "And if they're from a foreign ministry?"
contains no searchable topic: the topic lives in the previous turns. So before
retrieving, a small LLM call rewrites the follow-up into a standalone question:

  history:   "What's the gift limit for a U.S. government official?" -> "$20 per..."
  follow-up: "And if they're from a foreign ministry?"
  rewritten: "What is the gift and entertainment limit for a foreign government official?"

The rewritten question drives BOTH retrieval and generation, and is shown to the
user ("Searched for: ...") so a bad rewrite is visible, not silent.
"""

import re
from dataclasses import dataclass

from .llm import OllamaClient

REWRITE_SYSTEM = """You rewrite the user's latest message into a standalone question for searching a company handbook.

Rules:
- Resolve pronouns and references ("it", "they", "that one", "what about...") using the conversation.
- Keep every specific detail the user gave (numbers, countries, roles, tools).
- Take the TOPIC from the conversation, but never copy facts, numbers or terms from the assistant's answers into the question.
- Keep the question as broad as the user's message; do not narrow it to one detail from earlier.
- If the latest message is already a complete question on its own, or changes topic, return it unchanged.
- Do not answer the question. Do not add facts. Output only the rewritten question on one line."""

FEW_SHOT = [
    {"role": "user", "content": "Conversation:\nUser: How many days of parental leave do I get?\n"
                                "Assistant: You get up to 16 weeks of paid parental leave.\n\n"
                                "Latest message: does that apply to adoption too?"},
    {"role": "assistant", "content": "Does the paid parental leave policy apply to adoption?"},
    {"role": "user", "content": "Conversation:\nUser: How many days of parental leave do I get?\n"
                                "Assistant: You get up to 16 weeks of paid parental leave.\n\n"
                                "Latest message: What laptop does the company provide to new hires?"},
    {"role": "assistant", "content": "What laptop does the company provide to new hires?"},
]

CITATION = re.compile(r"\s*\[\d+\]")


@dataclass
class Turn:
    role: str      # "user" | "assistant"
    content: str


def format_history(history: list[Turn], max_turns: int, max_chars: int) -> str:
    lines = []
    for t in history[-max_turns:]:
        text = CITATION.sub("", t.content).strip().replace("\n", " ")
        if len(text) > max_chars:
            text = text[:max_chars].rsplit(" ", 1)[0] + "..."
        lines.append(f"{'User' if t.role == 'user' else 'Assistant'}: {text}")
    return "\n".join(lines)


def clean_rewrite(raw: str, original: str) -> str:
    """Defensive parsing: small models add quotes, prefixes, or ramble."""
    line = next((ln.strip() for ln in raw.strip().splitlines() if ln.strip()), "")
    line = re.sub(r"^(standalone question|rewritten( question)?|question)\s*:\s*", "", line, flags=re.I)
    line = line.strip().strip('"').strip("'").strip()
    # Reject empty, runaway, or answer-like output; fall back to the user's words.
    if not line or len(line) > max(300, 4 * len(original)):
        return original
    return line


class QueryRewriter:
    def __init__(self, llm: OllamaClient, max_turns: int = 6, max_chars: int = 200):
        self.llm = llm
        self.max_turns = max_turns      # last N messages (3 exchanges)
        self.max_chars = max_chars      # long answers are truncated; the topic is in the first lines

    def rewrite(self, history: list[Turn], question: str) -> str:
        if not history:
            return question
        prompt = (f"Conversation:\n{format_history(history, self.max_turns, self.max_chars)}\n\n"
                  f"Latest message: {question}")
        messages = [{"role": "system", "content": REWRITE_SYSTEM}, *FEW_SHOT,
                    {"role": "user", "content": prompt}]
        raw = self.llm.chat(messages, temperature=0.0, num_predict=80)
        return clean_rewrite(raw, question)
