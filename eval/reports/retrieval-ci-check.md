## Retrieval ablation

| Config | Hit@1 | Hit@3 | Hit@5 | Hit@10 | Recall@10 | MRR | nDCG@10 | ms/query |
|---|---|---|---|---|---|---|---|---|
| hybrid+rerank | 78.8% | 98.1% | 100.0% | 100.0% | 98.4% | 0.886 | 0.906 | 2538 |

### Hit@5 by question style

| Config | keyword (n=15) | multi_hop (n=12) | paraphrase (n=25) |
|---|---|---|---|
| hybrid+rerank | 100.0% | 100.0% | 100.0% |

**ACL leakage:** 0 leaks across 8 access-denied questions ✅
