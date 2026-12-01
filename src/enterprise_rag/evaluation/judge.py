"""LLM-as-judge for faithfulness: is every claim in the answer supported by the passages?

Caveat (worth saying in an interview): a 3B model judging its own outputs is a noisy,
lenient grader. Treat the score as a trend signal and spot-check it by hand. A
stronger judge model gives more trustworthy numbers: swap `model` here.
"""

import re

from ..generation.llm import OllamaClient

JUDGE_PROMPT = """You are a strict fact-checker. Decide whether the ANSWER is fully supported by the CONTEXT.

CONTEXT:
{context}

ANSWER:
{answer}

Check each factual claim in the ANSWER against the CONTEXT. Ignore citation markers like [1].
Reply with exactly one word on the first line:
SUPPORTED   - every claim is stated in or directly implied by the context
PARTIAL     - some claims are supported, at least one is not
UNSUPPORTED - the main claim is not in the context"""

VERDICT = re.compile(r"\b(UNSUPPORTED|PARTIAL|SUPPORTED)\b")
SCORES = {"SUPPORTED": 1.0, "PARTIAL": 0.5, "UNSUPPORTED": 0.0}


class FaithfulnessJudge:
    def __init__(self, llm: OllamaClient):
        self.llm = llm

    def score(self, answer: str, contexts: list[str]) -> tuple[float | None, str]:
        prompt = JUDGE_PROMPT.format(context="\n\n---\n\n".join(contexts), answer=answer)
        reply = self.llm.chat([{"role": "user", "content": prompt}])
        match = VERDICT.search(reply.upper())
        if not match:
            return None, reply[:80]
        return SCORES[match.group(1)], match.group(1)
