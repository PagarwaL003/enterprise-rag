"""One object the pipeline calls at each stage: input, context, output."""

from dataclasses import dataclass, field

from .injection import detect_direct, detect_indirect
from .pii import Redactor, StreamingRedactor
from .topic import detect_off_topic_task

BLOCKED_MESSAGE = ("I can't help with that. I answer questions about company policies "
                   "using the documents you have access to.")
OFF_TOPIC_MESSAGE = ("I can only help with questions about the company handbook and policies, "
                     "so I can't help with that request.")


@dataclass
class InputVerdict:
    allowed: bool
    reason: str = ""                 # "prompt_injection" | "off_topic_task"
    rules: list[str] = field(default_factory=list)
    message: str = ""


class Guardrails:
    def __init__(self, allowed_email_domains: tuple[str, ...] = ("gitlab.com",), classifier=None):
        self.redactor = Redactor(allowed_email_domains=allowed_email_domains)
        self.classifier = classifier   # optional InjectionClassifier (LLM, by meaning)

    # ---- stage 1: user input --------------------------------------------------
    def check_input(self, question: str) -> InputVerdict:
        det = detect_direct(question)
        if det:
            return InputVerdict(False, "prompt_injection", det.rules, BLOCKED_MESSAGE)
        tasks = detect_off_topic_task(question)
        if tasks:
            return InputVerdict(False, "off_topic_task", tasks, OFF_TOPIC_MESSAGE)
        return InputVerdict(True)

    # ---- stage 2: retrieved context ---------------------------------------------
    def filter_context(self, chunks: list) -> tuple[list, list[dict]]:
        """Drop passages that contain instructions aimed at the AI (indirect injection)."""
        kept, dropped = [], []
        for c in chunks:
            det = detect_indirect(c.text)
            if det:
                dropped.append({"doc_id": c.doc_id, "rules": det.rules})
            else:
                kept.append(c)
        return kept, dropped

    # ---- stage 3: output ----------------------------------------------------------
    def output_stream(self, sources: list[str]) -> StreamingRedactor:
        return StreamingRedactor(self.redactor, sources)

    def redact_snippet(self, snippet: str, source: str) -> str:
        return self.redactor.redact(snippet, sources=[source])[0]

    def redact_for_log(self, text: str) -> str:
        """No sources => strictest policy: every email/phone is masked too."""
        return self.redactor.redact(text)[0]
