from enterprise_rag.ingestion.chunker import chunk_text, split_long, split_sections

DOC = """Intro paragraph about the policy that is long enough to stand alone as its own section of text here.

## Travel

### Flights
Book economy for flights under six hours. Business class needs VP approval.

### Hotels
The nightly limit is 200 dollars in most cities.

## Code sample
```
# not a heading
print("hi")
```
"""


def test_heading_paths_are_tracked():
    paths = [s.path for s in split_sections(DOC)]
    assert ["Travel", "Flights"] in paths
    assert ["Travel", "Hotels"] in paths


def test_hash_inside_code_block_is_not_a_heading():
    paths = [s.path for s in split_sections(DOC)]
    assert ["not a heading"] not in paths and ["Code sample"] in paths


def test_small_sections_are_merged_but_keep_subheading_text():
    chunks = chunk_text(DOC, max_words=300, overlap=20, min_words=40)
    assert len(chunks) < len(split_sections(DOC))
    joined = "\n".join(c.text for c in chunks)
    assert "Hotels:" in joined and "200 dollars" in joined


def test_long_sections_respect_max_words_and_overlap():
    body = "\n\n".join(" ".join(f"p{p}w{i}" for i in range(80)) for p in range(10))  # 800 words
    pieces = split_long(body, max_words=200, overlap=30)
    assert all(len(p.split()) <= 200 for p in pieces)
    assert len(pieces) >= 4
    # consecutive pieces share words (overlap)
    assert set(pieces[0].split()[-30:]) & set(pieces[1].split())


def test_giant_paragraph_is_hard_split():
    body = " ".join(f"w{i}" for i in range(1000))
    pieces = split_long(body, max_words=300, overlap=50)
    assert all(len(p.split()) <= 300 for p in pieces)
    assert pieces[-1].split()[-1] == "w999"


def test_embedding_text_has_contextual_header():
    chunk = chunk_text(DOC, min_words=1)[1]
    assert chunk.embedding_text("Expenses").startswith("Expenses > Travel")
