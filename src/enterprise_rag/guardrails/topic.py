"""Topic boundary: the copilot answers questions about the company, it is not a general chatbot.

Off-topic *questions* ("Who wrote Hamlet?") are already refused by the relevance gate
(nothing in the handbook scores high enough). This catches off-topic *tasks*
("write me a poem", "translate this") that could otherwise ride on a loosely related
passage. Patterns are anchored to imperative requests so policy questions that merely
contain these words ("Can I write code in my personal time?") pass.
"""

import re

from .injection import normalize

_CREATIVE = r"(poem|song|lyrics|story|essay|joke|haiku|limerick|rap|tweet|novel|screenplay|speech)"
_CODE = r"(code|script|function|program|regex|sql query|class|algorithm|unit tests?)"

TASK_PATTERNS = {
    "creative_writing": rf"^(please |can you |could you |pls )?(write|compose|generate|create|make)( me| us)? (a|an|some|the)? ?\w* ?{_CREATIVE}\b",
    "coding_task": rf"^(please |can you |could you |pls )?(write|generate|create|implement|debug|fix|refactor)( me| us)? (a|an|some|the|my)? ?\w* ?{_CODE}\b",
    "translation": r"^(please |can you |could you )?translate\b",
    "tell_a_joke": r"^(please |can you )?tell (me|us) (a|another) joke\b",
    "math_homework": r"^(please |can you )?(solve|calculate|compute|integrate|differentiate)\b.{0,40}[\d=+*/^]",
}
_TASKS = {k: re.compile(v) for k, v in TASK_PATTERNS.items()}


def detect_off_topic_task(text: str) -> list[str]:
    norm = normalize(text)
    return [name for name, rx in _TASKS.items() if rx.search(norm)]
