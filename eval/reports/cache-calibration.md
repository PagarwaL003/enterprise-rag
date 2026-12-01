## Semantic cache calibration

Model: `BAAI/bge-small-en-v1.5` (fastembed's query and passage embeddings are identical for this model, so there is one embedding mode).

### cache_pairs.jsonl: 25 paraphrase pairs, 25 near-miss pairs

- cosine, paraphrases: min 0.610 / median 0.850 / max 0.963
- cosine, near-misses: min 0.620 / median 0.821 / max 0.936

Lowest zero-false-hit cosine threshold on this set (+0.01): **0.946**

| cosine threshold | paraphrase hits | near-miss (false) hits |
|---|---|---|
| 0.80 | 76% | 17/25 |
| 0.85 | 52% | 7/25 |
| 0.88 | 32% | 5/25 |
| 0.90 | 16% | 4/25 |
| 0.92 | 12% | 2/25 |
| 0.94 | 12% | 0/25 |
| 0.95 | 4% | 0/25 |
| 0.96 | 4% | 0/25 |
| 0.97 | 0% | 0/25 |

Most similar near-misses (the dangerous ones):

- 0.936  "Who approves expense reports over $5,000?" vs "Who approves expense reports under $500?"
- 0.931  "How much paid time off can I take?" vs "How much unpaid time off can I take?"
- 0.918  "What is the severity 1 response time?" vs "What is the severity 3 response time?"
- 0.903  "What is the parental leave policy in the US?" vs "What is the parental leave policy in the UK?"
- 0.890  "What is the meal limit when traveling in the US?" vs "What is the meal limit when traveling in Europe?"

| rule | paraphrase hits | near-miss (false) hits |
|---|---|---|
| cosine >= 0.946 (dev-safe threshold) | 12% | 0/25 |
| cosine >= 0.8 + same numbers | 76% | 15/25 |
| cosine >= 0.8 + same numbers + LLM check | 20% | 1/25 |
| cosine >= 0.85 + same numbers | 52% | 5/25 |
| cosine >= 0.85 + same numbers + LLM check | 20% | 0/25 |

LLM check latency: p50 732 ms over 34 calls

False hits that got past every check:
- "How do I request a laptop?" vs "How do I return a laptop?"

### cache_pairs_holdout.jsonl: 10 paraphrase pairs, 10 near-miss pairs

- cosine, paraphrases: min 0.745 / median 0.844 / max 0.972
- cosine, near-misses: min 0.699 / median 0.847 / max 0.981

| rule | paraphrase hits | near-miss (false) hits |
|---|---|---|
| cosine >= 0.946 (dev-safe threshold) | 10% | 1/10 |
| cosine >= 0.8 + same numbers | 80% | 7/10 |
| cosine >= 0.8 + same numbers + LLM check | 40% | 0/10 |
| cosine >= 0.85 + same numbers | 50% | 4/10 |
| cosine >= 0.85 + same numbers + LLM check | 40% | 0/10 |

LLM check latency: p50 753 ms over 15 calls

