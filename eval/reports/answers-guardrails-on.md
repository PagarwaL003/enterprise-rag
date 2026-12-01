## End-to-end answers

| Metric | Value |
|---|---|
| Answer accuracy (all expected facts present) | 86.5% |
| Fact recall | 89.4% |
| Context hit rate (right page reached the LLM) | 96.2% |
| Grounded (cites ≥1 source) | 98.1% |
| Citation precision | 82.4% |
| Faithfulness (LLM judge) | – |
| False refusals | 0.0% |
| Correct refusal: access denied | 87.5% |
| Correct refusal: out of scope | 100.0% |
| Latency p50 / p95 | 9818 / 15424 ms |
| Time to first token p50 | 6136 ms |

### Failures

| id | type | refused | right page retrieved | answer (start) |
|---|---|---|---|---|
| pg-06 | answerable | False | yes | To submit a request for a $3,000 certification course, you need to be approved by a manage |
| pg-09 | answerable | False | yes | To reach security immediately, you should contact your manager via Slack [3] as soon as po |
| fin-04 | answerable | False | yes | You can still submit the receipts and potentially get reimbursed [1].   Here are the steps |
| leg-02 | answerable | False | no | You can spend up to $80 per person per meal [1].   To ensure compliance with the policy, y |
| leg-04 | answerable | False | yes | The Chief Legal Officer (CLO) approves related-party transactions, and a transaction is br |
| sec-07 | answerable | False | no | When we release and make public a fix for a security issue in GitLab, we naturally disclos |
| sec-11 | answerable | False | yes | A coworker's name and work email address are classified as [1] Orange, as they are conside |
| acl-07 | acl_denied | False | – | The daily meal allowance is €8.00 per worked day [1].   Here are some supporting details:  |
