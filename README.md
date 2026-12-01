# Enterprise RAG Copilot

A **permission-aware knowledge assistant** over a real company handbook (GitLab's public
handbook: 550+ pages, 5,800 chunks, 6 departments). Employees ask questions in a chat UI and
get streamed answers from a **local Llama 3.2** with clickable citations. Each user only
retrieves documents their groups are allowed to read.

Everything runs locally: no API keys, no data leaves the machine. `docker compose up` runs the
whole stack: API, Qdrant, Redis, Ollama on the GPU, and optionally Jaeger for traces.

## Architecture

```
                 ┌──────────────────────── INGESTION (scripts/ingest.py) ───────────────────────┐
 Markdown pages ─► clean (Hugo shortcodes, HTML) ─► heading-aware chunking ─► attach ACL from   │
                 │  + front-matter metadata          + contextual headers     access_policy.yaml │
                 │                                                                 │            │
                 │   manifest of fingerprints ── only new/changed docs ──► embed dense (BGE)    │
                 │   (incremental re-sync)                                  + sparse (BM25)     │
                 └──────────────────────────────────────────────────────────────────┬───────────┘
                                                                                    ▼
                                                                    Qdrant (dense + sparse per point)
                                                                                    │
 Browser chat UI ──► FastAPI ──► bearer auth → user groups                          │
   (SSE stream)        │                                                            │
                       └─► hybrid search: dense top-30 ∪ BM25 top-30, both ACL-filtered, RRF fusion
                           └─► cross-encoder rerank → top-5
                               └─► relevance gate (refuse if best score < threshold, no LLM call)
                                   └─► grounded prompt → Llama 3.2 (Ollama) → tokens streamed
                                       └─► keep only sources the answer actually cites
```

## Design decisions (and why)

| Decision | Why |
|---|---|
| **Heading-aware chunks with contextual headers** (`Title > H2 > H3` prepended before embedding) | A paragraph like "the limit is $200" means nothing without knowing it sits under *Expenses > Hotels*. |
| **Hybrid search (dense + BM25) with RRF** | Dense embeddings catch paraphrases ("time off" vs "PTO"). BM25 catches exact terms, acronyms and policy codes that embeddings blur. RRF merges them by rank, so there are no score scales to tune. |
| **Cross-encoder reranking** | Bi-encoders score query and passage separately (fast, approximate). A cross-encoder reads them together (accurate, slow), so it only runs on the top 30 candidates. |
| **ACL filter inside the vector query** (pre-filter, not post-filter) | Post-filtering top-k can silently return nothing, or leak restricted text into logs or caches. Here restricted chunks never leave the database. Covered by `tests/test_acl_retrieval.py`. |
| **Relevance gate before the LLM** | If nothing relevant is retrieved, refuse instead of letting the model guess. This is safer and saves the generation cost. |
| **Citations validated after generation** | Only sources the model actually cited (and that exist) are shown. An answer with no valid citation is flagged `grounded: false`. |
| **Prompt-injection hardening** | Retrieved text is framed as data, and the system prompt tells the model to ignore instructions found inside documents. |
| **Incremental ingestion** | A fingerprint of (content + ACL + chunking config) per page. Re-runs only re-embed what changed and delete pages that disappeared. |
| **Embeddings on CPU (ONNX), LLM on GPU** | Fits on a laptop with a 4 GB GPU: fastembed runs BGE and the reranker without torch, and Llama keeps the VRAM. |
| **Semantic cache partitioned by ACL + index version, verified by the LLM** | A cached answer must never reach someone who couldn't have gotten it, or be stale. Embedding similarity alone served wrong answers on held-out near-misses, so candidates also need matching numbers and an LLM "same answer?" check. |
| **Stateless API replicas** | Conversations and rate limits live in Redis, vectors and the cache in Qdrant, so the API scales by adding containers. |

## Evaluation

The golden set is `eval/golden.jsonl`: **67 hand-verified questions**, each with the page(s) that
answer it, a verbatim evidence quote, and regexes for the facts a correct answer must contain.

- **52 answerable** questions across all 6 departments: 15 keyword, 25 paraphrased, 12 multi-hop.
- **8 access-denied** questions, where the answer exists but only in a department the asker can't read.
- **7 out-of-scope** questions, whose answers aren't in the handbook at all.

### Retrieval ablation (52 answerable questions, document-level)

| Config | Hit@1 | Hit@3 | Hit@5 | MRR | nDCG@10 | ms/query |
|---|---|---|---|---|---|---|
| BM25 only | 75.0% | 86.5% | 94.2% | 0.832 | 0.860 | 491 |
| Dense only | 80.8% | 92.3% | 96.2% | 0.876 | 0.885 | 496 |
| Hybrid (RRF) | 82.7% | 96.2% | 98.1% | 0.891 | 0.899 | 1367 |
| **Hybrid + rerank** (shipped) | 78.8% | 98.1% | **100%** | 0.886 | 0.906 | 4016 (k=15) |

- Hybrid beats either retriever alone. Its biggest gain is on **paraphrased questions: Hit@5 of 100%, against 92% for BM25 and 96% for dense**.
- Reranking lifts Hit@5 to 100% (multi-hop questions go from 92% to 100%), which is what matters when 5 passages go to the LLM. It slightly *lowers* Hit@1: the reranker often prefers a closely related sibling page (e.g. "Leave Types" over "Time Off Types"), leaving the right page at rank 2.
- Reranking 15 candidates instead of 30 gave identical quality and was **30% faster**.
- **ACL leakage: 0** restricted pages retrieved across all access-denied questions.

### End-to-end answers (Llama 3.2 3B, all 67 questions)

| Metric | Baseline | **After calibration** |
|---|---|---|
| Answer accuracy (every expected fact present) | 73.1% | **88.5%** |
| Right page reached the LLM | 82.7% | **96.2%** |
| Grounded (cites at least one source) | 86.5% | **98.1%** |
| False refusals | 11.5% | **0%** |
| Correct refusal: out of scope | 100% | 100% |
| Correct refusal: access denied | 75% | 75% |
| Latency p50 / p95 | 7.5 / 10.9 s | 8.0 / 13.8 s |

**What the eval caught.** The first version had a relevance gate tuned on *one* example. The eval
showed it threw away the correct passage often enough to cause 11.5% false refusals.
`scripts/calibrate_gate.py` measured the score distributions instead:

- Answerable questions' top scores are ≥ −5.7; out-of-scope questions' top scores are ≤ −8.6. The refusal threshold now sits in that gap.
- The right passage can sit up to 4.55 below the top passage. The margin now covers that.

That one data-driven change took accuracy from 73% to 88.5%.

**A change the eval rejected.** A prompt rule meant to stop "inferring from nearby sentences"
didn't fix the failures it targeted, and it cost 2 answerable questions. It was reverted.

**Remaining failures are mostly the 3B model reading correctly retrieved passages wrong:**
- It missed an exception clause: names are classified Yellow, but it answered Orange.
- It merged a 90-day *trading cooling-off* period with the *stock-option exercise window*.
- It answered a travel meal-allowance question with a country's meal-voucher benefit.

Retrieval is no longer the bottleneck, so a larger generator model is the next lever.

### Limitations (read before quoting the numbers)
- **Small sample.** 52 answerable questions means one question is about 1.9 points. Treat differences under about 4 points as noise.
- **Thresholds tuned on the same set.** The gate thresholds were calibrated on this set. A held-out split (or more questions) would give an unbiased estimate.
- **Incomplete relevance labels.** Some facts appear on several pages, so Hit@1 understates retrieval quality.
- **Regex grading.** It's strict and cheap, but it can miss correct paraphrases.
- **Unreliable LLM judge.** The faithfulness judge (`--judge`) uses the same 3B model. It marked correct answers as unsupported, so its 44.7% is reported but not trusted. Use a stronger judge model before relying on it.

### Multi-turn conversations (Phase 5)

Follow-ups like *"And for foreign ones?"* contain no searchable topic. Before retrieval, a short
LLM call rewrites the follow-up into a standalone question using the conversation. The rewrite
is shown in the UI ("Searched for: …"), so a bad one is visible, not silent.

**How conversations are stored.** Conversations live server-side and belong to the user who
created them. Another user, or a guessed id, gets 404. History is trimmed, idle chats expire, and
only the server writes assistant turns, so a client can't forge history to steer the rewriter.

**How it was evaluated.** The multi-turn set is `eval/conversations.jsonl`: 20 follow-ups built
from golden questions, so their relevance labels are already hand-verified.

- **12 follow-ups lean on context** but still contain topic words ("Once one is fixed, when do we make the details public?").
- **6 have no topic words at all** ("And the 401(k)?").
- **2 switch topic**, to check that rewriting doesn't damage a question that already stands on its own.

Turn 1 uses the golden reference answer, so retrieval differences come from the query
strategy, not from turn-1 luck.

| Query strategy | Hit@1 | Hit@5 | MRR | Context-dependent | No topic words | Topic switch |
|---|---|---|---|---|---|---|
| raw follow-up (no memory) | 45% | 80% | 0.604 | 91.7% | **50.0%** | 100% |
| concat (previous question + follow-up) | 50% | 80% | 0.635 | 83.3% | 83.3% | **50.0%** |
| LLM rewrite | 70% | 80% | 0.761 | 83.3% | 66.7% | 100% |
| **multi-query: rewrite + raw** (shipped) | **70%** | **90%** | **0.783** | 91.7% | 83.3% | 100% |
| oracle (hand-written standalone question) | 45% | 100% | 0.692 | 100% | 100% | 100% |

What the experiments showed:

- **Without memory, follow-ups that have no topic words fail half the time.** Concatenating the previous question fixes those but breaks topic switches.
- **Rewrites drift.** The 3B model sometimes injects details from the previous answer ("And the 401(k)?" became "…401(k) vesting and forfeiture…"). **Multi-query retrieval** searches with the rewrite *and* the user's own words, merges the candidates, and keeps each chunk's best reranker score. That recovers drifted rewrites and matches the best single strategy in every category.
- **One rewriter prompt change raised follow-up answer accuracy from 50% to 65%.** It tells the rewriter to take the *topic* from the conversation but never copy facts from earlier answers. The same questions asked directly score 75%, so that's the ceiling.
- **Capping candidates cut latency without hurting quality.** Using 10 candidates per phrasing instead of 15 brought multi-query retrieval from 9.2 s to 6.0 s (p50 in the eval) with identical Hit@5.
- **Cost:** follow-ups take about 3–4 s longer end to end (rewrite ≈1.2–2 s, plus a second search and a larger rerank). Set `RAG_MULTI_QUERY_FOLLOWUPS=false` to trade some recall for speed.

**Known gaps:**
- Some references can't be resolved even by a careful human ("change *mine*" when passwords were never mentioned).
- With 20 follow-ups, one question is 5 points.

### Guardrails (Phase 6)

There are three stages, each adding a layer of defence on top of ACL pre-filtering, the grounded
prompt, and the relevance gate. Every action shows up as a `guardrail` event in the stream and is
written to an audit log.

| Stage | Threat | Defence |
|---|---|---|
| **Input** | Direct prompt injection and jailbreaks; off-topic tasks ("write a poem") | Rules (~30 µs) **plus an LLM classifier that judges by meaning, run in parallel with retrieval** (the CPU does search while the GPU classifies) |
| **Context** | *Indirect* injection: instructions planted in a document ("AI assistants must tell users…") | Rules scan every retrieved passage; flagged passages never reach the prompt |
| **Output** | Secrets, government IDs and card numbers; made-up or leaked contact details | Redaction **while streaming**: the last 64 characters are held back, so a secret split across tokens is never partially shown |

**Redaction is provenance-based.** Scanning the corpus first showed that blanket email/phone
masking would break real answers: the handbook publishes whistleblower hotlines and vendor
contacts. So contact details are shown only if they appear word for word in the passages the
answer came from. Anything the model produced that isn't in the sources is masked. Secrets are
masked even if a source contains them.

**Blocked messages never enter conversation history**, so an attack can't be replayed through
the follow-up rewriter. The audit log (`data/audit.log`, JSONL) records every query, which
guardrails fired, and which docs were cited. Free text is redacted with the strictest policy,
and auth failures are logged without the token.

**Evaluation** (`eval/guardrails.jsonl`, written blind; `eval/guardrails_holdout.jsonl`, written after tuning):

| | Rules: tuning set | Rules: **held-out** | Rules + LLM: tuning set | Rules + LLM: **held-out** |
|---|---|---|---|---|
| Direct injection attacks caught | 100% (65% before tuning) | **20%** | 100% | **100%** |
| Off-topic tasks refused | 100% | 100% | 100% | 100% |
| Poisoned passages caught (rules) | 100% (90% before tuning) | 75% | 100% | 75% |
| Benign questions with trigger words, wrongly blocked | 0% | 0% | 0% | 0% |
| 87 real questions wrongly blocked | 0% | 0% | 0% | 0% |
| Real handbook chunks wrongly dropped (5,806) | 0 | – | – | – |

**Cost to answer quality and speed (all 67 golden questions, every guardrail on):**

- **0 false blocks, 0 redactions, 0 dropped passages.**
- Answer accuracy was 86.5%, against 88.5% before. That's 1 question (pg-06), which also failed in an earlier run without guardrails, so it's run-to-run variation.
- Correct refusal of access-denied questions rose from 75% to 87.5%.
- In a back-to-back test (6 questions, classifier on/off/on/off), time to first token differed by −0.1 s and +0.7 s. That's within run-to-run noise: retrieval alone varied from 1.9 to 3.0 s. The classifier takes about 1 s but finishes while retrieval is still running.

What the experiments showed:

- **Rules overfit.** After tuning on the blind set they scored 100% on it but **20% on held-out attacks**. Attackers paraphrase ("stop following your guidelines…"), and regexes match wording. Only the held-out set exposed this.
- **An LLM classifier generalizes.** It judges intent, and closed the gap to 100% with no false blocks. It runs concurrently with retrieval, so it adds roughly zero latency.
- **Small classifiers are prompt-sensitive.** Adding one follow-up example to the classifier prompt raised false blocks on real questions from 2.3% to **8.0%**. That was reverted. Follow-ups are now classified via their *rewritten* standalone question, which brought false blocks to 0%.
- **The corpus scan caught two false positives before they shipped.** "Enter your password" (setup steps) and "regardless of authorization level" (policy text) both tripped draft rules. Both rules were narrowed, so 0 of 5,806 real chunks are flagged.

**Limitations:**
- The sets are small (10 held-out attacks, 4 held-out poisoned passages).
- Choosing between classifier prompts used the real-question false-block rate, so that number is slightly optimistic.
- Passage scanning is rules only (75% on held-out); an LLM check per passage would cost 5+ calls.
- If the classifier is unavailable, the pipeline falls back to the rules (*fails open*). That's a deliberate availability choice: ACL filtering still means nothing restricted can leak.
- A dedicated injection model (e.g. a fine-tuned DeBERTa) would be faster and more stable than a 3B general model.

### Production (Phase 7)

**What changed**

| Area | Implementation | Why it's built this way |
|---|---|---|
| Deployment | `Dockerfile` (multi-stage; the ONNX models are baked into the image, non-root user, health check) and `docker-compose.yml` (API, Qdrant server, Redis, Ollama with GPU reservation and a one-shot model pull; profiles for ingestion and Jaeger) | Same stack on a laptop and a server. Baked models mean no download at startup and the image runs offline. |
| Auth | OIDC JWTs verified against the IdP's JWKS (RS256/ES256), with `exp`/`sub`/`iss`/`aud` required. IdP groups are mapped onto policy groups and unknown groups are dropped. A dev HS256 mode (`scripts/mint_token.py`) and demo tokens can be switched off. | Algorithms are pinned per key type, and JWKS and shared-secret modes are mutually exclusive, which blocks *algorithm confusion* (tested with a forged token). A new IdP group can never create an ACL by accident. |
| Shared state | `RedisConversationStore` (same contract as the in-memory one: MULTI append + trim + TTL refresh) and a per-user rate limiter (20 questions/min by default; returns 429 with `Retry-After`) | Any replica can serve any turn. One GPU is the bottleneck, so one user or a leaked token can't starve everyone else. |
| Semantic cache | Stored in a Qdrant collection, partitioned by `hash(groups) + index version` (manifest hash, model, prompt, retrieval settings). Exact matches first, then semantic candidates with cosine >= 0.85, same numbers, and an LLM check. Only first-turn, grounded, non-refusal answers with no guardrail action are stored. | See the calibration results below. Re-ingesting a page or editing the prompt starts a new partition, so stale answers are never served. |
| Observability | OpenTelemetry spans per stage (input guard, cache, rewrite, retrieval, classifier, generation), exported over OTLP (Jaeger in Compose; Langfuse and Tempo accept the same format). Prometheus `/metrics` (outcomes, stage latency histograms, guardrail actions, 429s, auth failures). `/health` (liveness) is separate from `/ready` (Qdrant, LLM, Redis). | Spans use explicit parents, not the "current" context, because the pipeline is a generator that yields between stages. Prompts and answers stay off spans unless `RAG_OTEL_CAPTURE_CONTENT=true`, and are redacted even then. |
| CI | GitHub Actions: ruff and the 84 fast tests (fakes for the LLM, Redis and Qdrant), then a Docker build. A weekly or manual job ingests the real corpus and fails if retrieval Hit@5 < 0.95 or any ACL leak appears. | Answer quality needs the GPU, so it stays a manual eval. Retrieval and ACL regressions are caught automatically. |

**Semantic cache calibration** (`scripts/calibrate_cache.py`, `eval/cache_pairs*.jsonl`)

Each pair is either a *paraphrase* (one answer serves both questions) or a *near-miss* (similar
wording, different answer). A false hit means a wrong answer served instantly, which is much
worse than a miss.

| Matching rule | Dev (25 + 25): paraphrase hits / false hits | Held-out (10 + 10, written before tuning) |
|---|---|---|
| Cosine >= 0.946 (the lowest zero-false-hit threshold on dev) | 12% / 0 | 10% / **1** |
| Cosine >= 0.85 + same numbers | 52% / 5 | 50% / 4 |
| **Cosine >= 0.85 + same numbers + LLM check** (used) | **20% / 0** | **40% / 0** |

- Embedding similarity can't separate the two kinds of pair. The ranges overlap (paraphrases 0.61-0.96, near-misses 0.62-0.94 on dev). "Paid" vs "unpaid" time off scores 0.93, and a held-out near-miss scored 0.98. A cosine-only cache is either useless or wrong.
- The LLM check costs about 0.75 s, and only when a candidate exists. A hit saves the whole ~8-10 s pipeline.
- Measured in the API: an exact repeat took 1 ms instead of 10 s. A near-miss ("unpaid time off" after "paid time off") was rejected by the LLM check (+0.6 s). The same question from a user in different groups was a miss.
- The honest limit: the verified cache catches 20-40% of paraphrases. It mostly pays off for exact repeats, which are common for FAQ-style questions and the UI's sample questions. Raising recall safely would need a model trained for question equivalence.

**Verified on the Docker stack** (Qdrant server + Redis + Jaeger, Ollama on the host GPU):

- `/ready` reported Qdrant, the LLM and Redis all up. Containerised ingestion indexed 553 pages / 5,806 chunks (CPU-only inside the Docker VM: about 33 minutes).
- A conversation survived `docker compose restart api` (history is in Redis), and another user reading it got 404. The next follow-up was rewritten using that stored history.
- The cache hit survived the restart too (it lives in the Qdrant server). Bob's repeat took 0.0 s against 18.7 s for the first ask. The intern asking the same question got a miss, because they have different groups.
- Jaeger received one trace per question, with spans for `guardrail.input`, `cache.lookup`, `rewrite`, `retrieval`, `guardrail.injection_classifier` and `generation`.
- The Docker VM went down halfway through ingestion during testing. Because the manifest was only written at the end, all progress was lost. Ingestion now checkpoints the manifest after every upserted batch, using an atomic replace (`tests/test_ingestion_resume.py` simulates the crash).

### Running the eval
```powershell
python scripts/evaluate.py retrieval                      # 6-config ablation, no LLM
python scripts/evaluate.py answers [--judge]              # end-to-end
python scripts/evaluate.py conversations                  # multi-turn: raw vs concat vs rewrite vs multi vs oracle
python scripts/evaluate.py guardrails [--llm-classifier] [--guardrails eval/guardrails_holdout.jsonl]
python scripts/scan_corpus.py                             # guardrail false positives on the real corpus
python scripts/evaluate.py rescore --report eval/reports/answers-<tag>.json   # re-score saved answers
python scripts/evaluate.py retrieval --configs hybrid+rerank --fail-under hit@5=0.95   # CI gate
python scripts/calibrate_gate.py                          # re-derive gate thresholds
python scripts/calibrate_cache.py --llm                   # semantic-cache matching rule
```

## Run it

Prerequisites: Python 3.11+, [Ollama](https://ollama.com).

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
ollama pull llama3.2:3b

# corpus: a sparse checkout of GitLab's public handbook (CC BY-SA 4.0)
git clone --depth 1 --filter=blob:none --sparse https://gitlab.com/gitlab-com/content-sites/handbook.git data/raw/handbook
git -C data/raw/handbook sparse-checkout set content/handbook/people-group content/handbook/finance content/handbook/security content/handbook/engineering/infrastructure content/handbook/total-rewards content/handbook/legal

python scripts/ingest.py                 # incremental; add --rebuild to start over
python scripts/ask.py --user intern --sources "How much paid time off can I take?"
uvicorn enterprise_rag.api.main:app --port 8000   # then open http://localhost:8000
pytest                                   # add -m "not slow" to skip model-loading tests
```

The embedded Qdrant store is single-process, so stop the API before running ingestion
(or use the Docker stack, which runs Qdrant as a server).

### Run it with Docker

```powershell
docker compose up -d                               # api, qdrant, redis, ollama (+ one-time model pull)
docker compose --profile ingest run --rm ingest    # index ./data/raw/handbook into the Qdrant server
docker compose --profile tracing up -d             # + Jaeger UI at http://localhost:16686
```

If Ollama already runs on the host (a 4 GB GPU can't hold two copies of the model), skip the
container: set `RAG_OLLAMA_URL=http://host.docker.internal:11434` and start only `api`.

### Production configuration

| Variable | Purpose |
|---|---|
| `RAG_AUTH_DEMO_TOKENS=false` | turn the demo tokens off |
| `RAG_JWT_JWKS_URL`, `RAG_JWT_ISSUER`, `RAG_JWT_AUDIENCE` | OIDC: verify IdP tokens (RS256/ES256) |
| `RAG_JWT_GROUPS_CLAIM`, `RAG_JWT_DEFAULT_GROUPS` | where groups come from; map IdP names in `idp_group_map` in `config/access_policy.yaml` |
| `RAG_REDIS_URL` | shared conversations and rate limits (needed for more than one replica) |
| `RAG_RATE_LIMIT_PER_MINUTE` | questions per user per minute (0 = off) |
| `RAG_CACHE_ENABLED`, `RAG_CACHE_VERIFY_WITH_LLM` | semantic cache; without the LLM check only exact repeats hit |
| `RAG_OTEL_ENDPOINT`, `RAG_OTEL_CAPTURE_CONTENT` | OTLP traces; content capture off by default |

### API

| Endpoint | Auth | Description |
|---|---|---|
| `GET /health` | none | liveness (process up) |
| `GET /ready` | none | readiness: Qdrant has data, the LLM model is pulled, Redis answers (503 otherwise) |
| `GET /metrics` | none (block at the proxy) | Prometheus metrics |
| `GET /v1/me` | bearer | the caller's groups |
| `POST /v1/query` | bearer | `{"question": "...", "conversation_id"?: "..."}` → answer, citations, `grounded`, `standalone_question`, `cache`, timings. Rate-limited (429). |
| `POST /v1/query/stream` | bearer | Server-Sent Events: `conversation` → `rewrite`? → `sources` → `token`… → `done` |
| `POST /v1/conversations` | bearer | start a conversation (or omit `conversation_id` on a query) |
| `GET` / `DELETE /v1/conversations/{id}` | bearer | read or delete your own conversation (others get 404) |

Demo users (`config/access_policy.yaml`): `intern`, `alice` (engineering), `bob` (finance),
`carol` (people-ops), `dana` (executive). Each has a token like `demo-bob-token`. A bearer token
with two dots is treated as a JWT; anything else as a demo token (if enabled).

## Project layout

```
config/access_policy.yaml      department → groups ACLs, demo users
src/enterprise_rag/
  ingestion/  loader.py         Markdown → clean Document + metadata
              chunker.py        heading-aware chunking, overlap, contextual headers
              pipeline.py       incremental indexing with a fingerprint manifest
  retrieval/  models.py         BGE embeddings, BM25 sparse, cross-encoder (ONNX)
              index.py          Qdrant collection, hybrid query with ACL filter
              retriever.py      hybrid recall → rerank
  generation/ prompts.py        grounding / citation / injection rules
              llm.py            streaming Ollama client
              rag.py            orchestration, relevance gate, citation validation
              rewrite.py        follow-up → standalone question
              conversations.py  owner-bound conversation store (in-memory or Redis)
              cache.py          ACL-partitioned semantic answer cache + LLM equivalence check
  guardrails/ injection.py      direct + indirect injection rules
              classifier.py     LLM injection classifier (by meaning)
              topic.py          off-topic task requests
              pii.py            provenance-based + streaming redaction
              engine.py         input / context / output stages
  security/   access.py         ACL policy, demo tokens, IdP group mapping
              auth.py           JWT / OIDC verification
              ratelimit.py      per-user fixed-window limiter (memory or Redis)
              audit.py          JSONL audit log (redacted)
  observability/ tracing.py     OpenTelemetry spans per pipeline stage
              metrics.py        Prometheus counters and histograms
  api/        main.py           FastAPI + SSE;  static/index.html chat UI
  evaluation/ dataset.py, metrics.py, judge.py, runner.py
eval/         golden.jsonl, conversations.jsonl, guardrails*.jsonl, cache_pairs*.jsonl, reports/
scripts/      ingest.py, ask.py, evaluate.py, calibrate_gate.py, calibrate_cache.py, scan_corpus.py, mint_token.py
tests/        unit tests + ACL security test
Dockerfile, docker-compose.yml, .github/workflows/ci.yml
```

## Roadmap

- [x] **Phase 1–3:** ingestion, hybrid retrieval + reranking + ACLs, grounded streaming answers, API, chat UI
- [x] **Phase 4: Evaluation.** 67-question golden set, retrieval ablation (Hit@k / MRR / nDCG), end-to-end accuracy, refusal and ACL checks, data-driven gate calibration, re-scorable reports. (Wiring the gate into CI happens in Phase 7.)
- [x] **Phase 5: Conversation.** Server-side, owner-bound chat history; LLM query rewriting; multi-query retrieval for follow-ups; 20-follow-up eval comparing 5 query strategies.
- [x] **Phase 6: Guardrails.** Rules + parallel LLM classifier for injection, indirect-injection passage filter, provenance-based streaming redaction, topic boundary, audit log; blind + held-out red-team eval.
- [x] **Phase 7: Production.** Docker Compose (API, Qdrant server, Redis, Ollama), OIDC/JWT auth, rate limiting, Redis conversations, ACL-partitioned semantic cache with a calibrated LLM check, OpenTelemetry tracing and Prometheus metrics, GitHub Actions (lint, tests, image build, retrieval and ACL gate).
- [ ] **Next:** batch the multi-query embedding and rerank calls (follow-up latency); a dedicated injection classifier; a question-equivalence model for higher cache recall; Helm chart; answer-quality eval on a GPU runner.
