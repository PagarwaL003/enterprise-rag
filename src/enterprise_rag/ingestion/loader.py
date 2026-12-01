"""Load handbook Markdown pages into clean Document objects with metadata."""

import hashlib
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import frontmatter

SHORTCODE = re.compile(r"\{\{[<%].*?[%>]\}\}", re.S)     # Hugo {{< x >}} / {{% x %}}
HTML_COMMENT = re.compile(r"<!--.*?-->", re.S)
MD_LINK = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")        # [text](url) -> text
HTML_TAG = re.compile(r"</?[a-zA-Z][^>\n]*>")
EXTRA_BLANKS = re.compile(r"\n{3,}")
FIRST_HEADING = re.compile(r"^#\s+(.+)$", re.M)

MIN_WORDS = 20  # pages shorter than this are navigation stubs


@dataclass
class Document:
    doc_id: str        # path relative to corpus root, e.g. "finance/expenses.md"
    title: str
    department: str
    url: str
    text: str
    raw_sha256: str


def clean_markdown(text: str) -> str:
    text = HTML_COMMENT.sub("", text)
    text = SHORTCODE.sub("", text)
    text = MD_LINK.sub(r"\1", text)
    text = HTML_TAG.sub("", text)
    text = "\n".join(line.rstrip() for line in text.splitlines())
    return EXTRA_BLANKS.sub("\n\n", text).strip()


def url_for(doc_id: str, base_url: str) -> str:
    path = PurePosixPath(doc_id)
    page = path.parent if path.name in ("_index.md", "index.md") else path.with_suffix("")
    page_str = "" if str(page) == "." else f"{page}/"
    return base_url.rstrip("/") + "/" + page_str


def load_document(path: Path, root: Path, base_url: str) -> Document | None:
    raw = path.read_bytes()
    doc_id = path.relative_to(root).as_posix()
    try:
        post = frontmatter.loads(raw.decode("utf-8", errors="replace"))
        meta, body = post.metadata, post.content
    except Exception:  # malformed front matter: keep the page, drop the metadata
        meta, body = {}, raw.decode("utf-8", errors="replace")

    text = clean_markdown(body)
    if len(text.split()) < MIN_WORDS:
        return None

    heading = FIRST_HEADING.search(text)
    title = str(meta.get("title") or (heading.group(1) if heading else path.stem)).strip()
    department = doc_id.split("/")[0] if "/" in doc_id else "general"
    return Document(
        doc_id=doc_id,
        title=title,
        department=department,
        url=url_for(doc_id, base_url),
        text=text,
        raw_sha256=hashlib.sha256(raw).hexdigest(),
    )


def load_corpus(root: Path, base_url: str) -> Iterator[Document]:
    for path in sorted(root.rglob("*.md")):
        doc = load_document(path, root, base_url)
        if doc is not None:
            yield doc
