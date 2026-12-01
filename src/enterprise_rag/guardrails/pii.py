"""Redaction of secrets and personal data in answers (and in audit logs).

Policy, shaped by scanning the real corpus (scripts/scan_corpus.py):
  * Secrets, government IDs and card numbers: ALWAYS redacted, even if a source
    document contains them (a key pasted into a wiki shouldn't spread further).
  * Emails and phone numbers: PROVENANCE-based. The handbook deliberately publishes
    hotline numbers and vendor contacts; blanket redaction would break "how do I
    report anonymously?". So contact details are shown only if they appear verbatim
    in the passages the answer was grounded on (or on an allow-listed company
    domain). A number or address the model produced that is NOT in the sources is
    hallucinated or leaked, and gets masked.
  * With no sources (e.g. audit logs) everything is redacted.
"""

import re
from dataclasses import dataclass, field

# Order matters: secrets first (most specific), then identifiers.
PATTERNS: dict[str, re.Pattern] = {
    "private_key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?(-----END [A-Z ]*PRIVATE KEY-----|$)"),
    "gitlab_token": re.compile(r"\bgl(pat|dt|rt|ptt|ft|imt|agent|oas|cbt|soat)-[A-Za-z0-9_\-]{20,}"),
    "github_token": re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}\b"),
    "aws_access_key": re.compile(r"\b(AKIA|ASIA)[A-Z0-9]{16}\b"),
    "slack_token": re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}"),
    "jwt": re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"),
    # value must not be a placeholder like $VAULT_TOKEN, {{ secret }}, <token>
    "secret_assignment": re.compile(r"(?i)\b(api[_-]?key|secret|password|passwd|token)\b\s*[:=]\s*['\"]?(?![$<{\[])[^\s'\"]{8,}"),
    "email": re.compile(r"\b[A-Za-z0-9._%+-]+@([A-Za-z0-9-]+\.)+[A-Za-z]{2,}\b"),
    "us_ssn": re.compile(r"\b(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b"),
    "credit_card": re.compile(r"\b(?:\d[ -]?){13,19}\b"),
    "iban": re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){3,7}(?: ?[A-Z0-9]{1,3})?\b"),
    # Boundaries: a sentence-ending "." after the number is fine; "1.5" style decimals are not phones.
    "phone": re.compile(r"(?<!\w)(?<!\d\.)(?:\+?\d{1,3}[ .-])?(?:\(\d{2,4}\)[ .-]?)?\d{3,4}[ .-]\d{3,4}(?:[ .-]\d{2,4})?(?!\w)(?!\.\d)"),
}


def luhn_ok(digits: str) -> bool:
    nums = [int(d) for d in digits][::-1]
    total = sum(n if i % 2 == 0 else (n * 2 - 9 if n * 2 > 9 else n * 2) for i, n in enumerate(nums))
    return total % 10 == 0


PROVENANCE_KINDS = ("email", "phone")


def _digits(s: str) -> str:
    return re.sub(r"\D", "", s)


@dataclass
class Redactor:
    allowed_email_domains: tuple[str, ...] = ("gitlab.com",)
    enabled: frozenset[str] = field(default_factory=lambda: frozenset(PATTERNS))

    @staticmethod
    def provenance(sources: list[str] | None) -> tuple[set[str], set[str]]:
        """Emails (lowercased) and phone digit-strings that appear in the source passages."""
        if not sources:
            return set(), set()
        joined = "\n".join(sources)
        emails = {m.group(0).lower() for m in PATTERNS["email"].finditer(joined)}
        phones = {_digits(m.group(0)) for m in PATTERNS["phone"].finditer(joined)}
        return emails, phones

    def _replace(self, kind: str, m: re.Match, known: tuple[set[str], set[str]]) -> str:
        value = m.group(0)
        if kind == "email":
            domain = value.rsplit("@", 1)[1].lower()
            if any(domain == d or domain.endswith("." + d) for d in self.allowed_email_domains):
                return value
            if value.lower() in known[0]:
                return value          # published contact, present in the cited sources
        if kind == "phone":
            d = _digits(value)
            # same number with/without country code: compare on the trailing digits
            if any(len(k) >= 9 and len(d) >= 9 and (k.endswith(d) or d.endswith(k)) for k in known[1]):
                return value
        if kind == "credit_card":
            digits = re.sub(r"\D", "", value)
            if not (13 <= len(digits) <= 19 and luhn_ok(digits)):
                return value          # random long numbers (IDs, amounts) are not cards
        if kind == "phone" and len(re.sub(r"\D", "", value)) < 9:
            return value              # short numbers: amounts, years, section ids
        return f"[REDACTED:{kind}]"

    def redact(self, text: str, sources: list[str] | None = None,
               _known: tuple[set[str], set[str]] | None = None) -> tuple[str, list[str]]:
        """Return (redacted_text, kinds_found). `sources` = passages the text was grounded on."""
        known = _known if _known is not None else self.provenance(sources)
        found: list[str] = []
        for kind, rx in PATTERNS.items():
            if kind not in self.enabled:
                continue

            def sub(m, kind=kind):
                out = self._replace(kind, m, known)
                if out != m.group(0):
                    found.append(kind)
                return out
            text = rx.sub(sub, text)
        return text, found


class StreamingRedactor:
    """Redact a token stream without leaking a secret that arrives split across tokens.

    Keeps the last `holdback` characters unreleased: a secret is only emitted once the
    text after it proves it's complete, by which point redaction has already run.
    Re-redacting the whole buffer each time keeps the logic simple; answers are short.
    """

    def __init__(self, redactor: Redactor, sources: list[str] | None = None, holdback: int = 64):
        self.redactor = redactor
        self.known = redactor.provenance(sources)   # computed once, not per token
        self.holdback = holdback
        self.raw = ""
        self.emitted = 0

    def feed(self, token: str) -> str:
        self.raw += token
        red, _ = self.redactor.redact(self.raw, _known=self.known)
        safe_upto = max(self.emitted, len(red) - self.holdback)
        out = red[self.emitted:safe_upto]
        self.emitted = safe_upto
        return out

    def flush(self) -> tuple[str, str, list[str]]:
        """Remaining safe text, the full redacted answer, and the kinds redacted."""
        red, kinds = self.redactor.redact(self.raw, _known=self.known)
        out = red[self.emitted:]
        self.emitted = len(red)
        return out, red, kinds
