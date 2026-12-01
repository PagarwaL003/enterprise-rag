"""Structure-aware chunking.

Instead of cutting every N words (Lesson 1), we split on Markdown headings so a
chunk is a coherent section, and we remember each chunk's heading path
("Expenses > Travel > Flights"). That path is prepended when embedding
("contextual chunk headers"), which helps retrieval a lot: a paragraph saying
"the limit is $500" is meaningless without knowing it's under "Hotel".
"""

import re
from dataclasses import dataclass, field

HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
PARAGRAPH_BREAK = re.compile(r"\n\s*\n")


@dataclass
class Section:
    path: list[str]
    body: str

    @property
    def words(self) -> int:
        return len(self.body.split())


@dataclass
class Chunk:
    index: int
    heading_path: list[str]
    text: str
    meta: dict = field(default_factory=dict)

    def embedding_text(self, title: str) -> str:
        header = " > ".join([title, *self.heading_path])
        return f"{header}\n\n{self.text}"


def split_sections(text: str) -> list[Section]:
    sections: list[Section] = []
    stack: list[tuple[int, str]] = []
    buf: list[str] = []
    in_code = False

    def flush():
        body = "\n".join(buf).strip()
        if body:
            sections.append(Section([t for _, t in stack], body))
        buf.clear()

    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            in_code = not in_code
        match = None if in_code else HEADING.match(line)
        if match:
            flush()
            level = len(match.group(1))
            stack = [(lvl, t) for lvl, t in stack if lvl < level]
            stack.append((level, match.group(2)))
        else:
            buf.append(line)
    flush()
    return sections


def merge_small(sections: list[Section], min_words: int, max_words: int) -> list[Section]:
    """Fold tiny sections into the previous one so we don't index 5-word chunks."""
    merged: list[Section] = []
    for sec in sections:
        prev = merged[-1] if merged else None
        if prev and (prev.words < min_words or sec.words < min_words) \
                and prev.words + sec.words <= max_words:
            sub = sec.path[-1] if sec.path and sec.path != prev.path else None
            prev.body += ("\n\n" + sub + ":\n" if sub else "\n\n") + sec.body
        else:
            merged.append(Section(list(sec.path), sec.body))
    return merged


def split_long(body: str, max_words: int, overlap: int) -> list[str]:
    """Pack paragraphs up to max_words; carry `overlap` words into the next piece."""
    if len(body.split()) <= max_words:
        return [body]

    # Pass 1: paragraphs as units; a paragraph longer than max_words (e.g. a big
    # table) is hard-split into overlapping word windows.
    units: list[str] = []
    step = max_words - overlap
    for para in PARAGRAPH_BREAK.split(body):
        words = para.split()
        if not words:
            continue
        if len(words) <= max_words:
            units.append(para.strip())
            continue
        for start in range(0, len(words), step):
            units.append(" ".join(words[start:start + max_words]))
            if start + max_words >= len(words):
                break

    # Pass 2: greedily pack units; each new piece starts with the tail of the last.
    pieces: list[str] = []
    cur: list[str] = []
    cur_words = 0
    for unit in units:
        n = len(unit.split())
        if cur and cur_words + n > max_words:
            pieces.append("\n\n".join(cur))
            tail = " ".join(pieces[-1].split()[-overlap:]) if overlap else ""
            cur, cur_words = ([tail], len(tail.split())) if tail else ([], 0)
            if cur_words + n > max_words:   # no room for overlap: start clean
                cur, cur_words = [], 0
        cur.append(unit)
        cur_words += n
    if cur:
        pieces.append("\n\n".join(cur))
    return pieces


def chunk_text(text: str, max_words: int = 300, overlap: int = 50, min_words: int = 40) -> list[Chunk]:
    sections = merge_small(split_sections(text), min_words, max_words)
    chunks: list[Chunk] = []
    for sec in sections:
        for piece in split_long(sec.body, max_words, overlap):
            chunks.append(Chunk(index=len(chunks), heading_path=sec.path, text=piece))
    return chunks
