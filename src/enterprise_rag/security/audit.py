"""Append-only JSONL audit log: who asked what, what happened, which guardrails fired.

Enterprise reviewers ask "can you show me every time someone tried to get restricted
data?". This answers it. Free text is redacted with the strictest policy (every
email/phone masked) and truncated before it is written, so the log itself doesn't
become a PII store. Ship it to your SIEM in production.
"""

import json
import threading
import time
from pathlib import Path

MAX_TEXT = 500


class AuditLog:
    def __init__(self, path: Path, redact=lambda s: s):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.redact = redact
        self._lock = threading.Lock()

    def write(self, event: str, user: str | None, **fields) -> None:
        record = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "event": event, "user": user}
        for key, value in fields.items():
            if isinstance(value, str):
                value = self.redact(value)[:MAX_TEXT]
            record[key] = value
        line = json.dumps(record, ensure_ascii=False)
        with self._lock, self.path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
