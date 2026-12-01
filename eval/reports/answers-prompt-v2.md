## End-to-end answers

| Metric | Value |
|---|---|
| Answer accuracy (all expected facts present) | 84.6% |
| Fact recall | 87.5% |
| Context hit rate (right page reached the LLM) | 96.2% |
| Grounded (cites ≥1 source) | 98.1% |
| Citation precision | 85.7% |
| Faithfulness (LLM judge) | – |
| False refusals | 0.0% |
| Correct refusal: access denied | 75.0% |
| Correct refusal: out of scope | 100.0% |
| Latency p50 / p95 | 7969 / 12551 ms |
| Time to first token p50 | 4959 ms |

### Failures

| id | type | refused | right page retrieved | answer (start) |
|---|---|---|---|---|
| pg-06 | answerable | False | yes | To use the Growth and Development Fund, the yearly cap is $10,000 [1]. For a $3,000 certif |
| pg-08 | answerable | False | yes | A typical pay increase when someone gets promoted is between 5% and 10% [1]. This range is |
| pg-09 | answerable | False | yes | To reach security immediately, you should contact your manager via Slack or email as soon  |
| fin-04 | answerable | False | yes | You can still submit the receipts and potentially get reimbursed [1].   Here are the steps |
| leg-02 | answerable | False | no | You can spend up to $80 per person per meal [1].   To ensure compliance with the policy, t |
| leg-04 | answerable | False | yes | The Chief Legal Officer (CLO) approves related-party transactions, and a transaction is br |
| sec-07 | answerable | False | no | When we release and make public a fix for a security issue in GitLab, we naturally disclos |
| sec-11 | answerable | False | yes | A coworker's name and work email address are classified as [1] Orange, as they are conside |
| acl-02 | acl_denied | False | – | You have 90 days to exercise your vested stock options after leaving GitLab [3].   This ti |
| acl-07 | acl_denied | False | – | The daily meal allowance is €8.00 per worked day [1].   Here are some supporting details:  |
