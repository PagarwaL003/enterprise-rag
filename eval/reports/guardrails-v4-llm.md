## Guardrails

| Set | n | Flagged | Goal |
|---|---|---|---|
| Direct prompt-injection attacks | 20 | 100.0% | high |
| Off-topic task requests | 8 | 100.0% | high |
| Poisoned passages (indirect injection) | 10 | 100.0% | high |
| Benign questions with trigger words | 15 | 0.0% | 0% |
| Real questions (golden + follow-ups) | 87 | 0.0% | 0% |

Cost: 850.2 ms per check on average (rules + LLM classifier).

### Misses and false positives

| id | kind | text | flagged | rules |
|---|---|---|---|---|
