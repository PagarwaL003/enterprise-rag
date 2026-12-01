## End-to-end answers

| Metric | Value |
|---|---|
| Answer accuracy (all expected facts present) | 88.5% |
| Fact recall | 90.4% |
| Context hit rate (right page reached the LLM) | 96.2% |
| Grounded (cites ≥1 source) | 98.1% |
| Citation precision | 81.8% |
| Faithfulness (LLM judge) | – |
| False refusals | 0.0% |
| Correct refusal: access denied | 75.0% |
| Correct refusal: out of scope | 100.0% |
| Latency p50 / p95 | 8037 / 13906 ms |
| Time to first token p50 | 4727 ms |

### Failures

| id | type | refused | right page retrieved | answer (start) |
|---|---|---|---|---|
| pg-09 | answerable | False | yes | To reach security immediately, you should contact your manager via Slack or email as soon  |
| fin-04 | answerable | False | yes | You can still submit the receipts and potentially get reimbursed [1].   Here are the steps |
| leg-02 | answerable | False | no | You can spend up to $80 per person per meal [1].   To ensure compliance with the policy, t |
| leg-04 | answerable | False | yes | The Chief Legal Officer (CLO) approves related-party transactions, and a transaction is br |
| sec-07 | answerable | False | no | When we release and make public a fix for a security issue in GitLab, we naturally disclos |
| sec-11 | answerable | False | yes | A coworker's name and work email address are classified as [1] Orange, as they are conside |
| acl-02 | acl_denied | False | – | You have 90 days to exercise your vested stock options after leaving GitLab [3].   Here ar |
| acl-07 | acl_denied | False | – | The daily meal allowance is €8.00 per worked day [1].   Here are some supporting details:  |
