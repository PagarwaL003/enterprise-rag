"""Golden evaluation set: hand-verified questions with the pages that answer them."""

import json
from dataclasses import dataclass, field
from pathlib import Path

TYPES = {"answerable", "acl_denied", "out_of_scope"}


@dataclass
class GoldenItem:
    id: str
    type: str                     # answerable | acl_denied | out_of_scope
    user: str                     # demo user who asks
    question: str
    relevant_docs: list[str] = field(default_factory=list)
    answer_patterns: list[str] = field(default_factory=list)   # regexes a correct answer contains
    reference_answer: str = ""
    evidence: str = ""
    style: str = ""               # keyword | paraphrase | multi_hop

    @property
    def should_refuse(self) -> bool:
        return self.type != "answerable"


def load_golden(path: Path) -> list[GoldenItem]:
    items = []
    known = set(GoldenItem.__dataclass_fields__)
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        raw = json.loads(line)
        item = GoldenItem(**{k: v for k, v in raw.items() if k in known})
        if item.type not in TYPES:
            raise ValueError(f"line {n}: bad type {item.type!r}")
        items.append(item)
    return items
