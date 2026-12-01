## End-to-end answers

| Metric | Value |
|---|---|
| Answer accuracy (all expected facts present) | 73.1% |
| Fact recall | 76.9% |
| Context hit rate (right page reached the LLM) | 82.7% |
| Grounded (cites ≥1 source) | 86.5% |
| Citation precision | 86.0% |
| Faithfulness (LLM judge) | 44.7% |
| False refusals | 11.5% |
| Correct refusal: access denied | 75.0% |
| Correct refusal: out of scope | 100.0% |
| Latency p50 / p95 | 7562 / 10992 ms |
| Time to first token p50 | 4078 ms |

### Failures

| id | type | refused | right page retrieved | answer (start) |
|---|---|---|---|---|
| pg-02 | answerable | False | no | You don't need to provide advance notice for a week of vacation, as the passage states tha |
| pg-04 | answerable | False | no | You will receive 100% of your weekly wages for up to 25 working days [1] through the GitLa |
| pg-08 | answerable | False | yes | A typical pay increase when someone gets promoted is between 5% and 10% [1]. This range is |
| pg-10 | answerable | True | no | I couldn't find that in the documents you have access to. |
| fin-02 | answerable | True | no | I couldn't find that in the documents you have access to. |
| fin-04 | answerable | False | yes | You can still submit the receipts and potentially get reimbursed [1].   Here's what you sh |
| leg-02 | answerable | True | no | I couldn't find that in the documents you have access to. |
| leg-04 | answerable | False | yes | The Chief Legal Officer (CLO) approves related-party transactions, and a transaction is br |
| sec-01 | answerable | True | no | I couldn't find that in the documents you have access to. |
| sec-07 | answerable | False | no | When we release and make public a fix for a security issue in GitLab, we naturally disclos |
| sec-08 | answerable | True | no | I couldn't find that in the documents you have access to. |
| sec-13 | answerable | False | yes | You don't need a new review for another purchase if the vendor's security environment and  |
| tr-03 | answerable | True | yes | The employee referral bonus is $1,500 [2], and it gets paid after the new hire has been em |
| eng-02 | answerable | False | yes | As an engineer planning five days of PTO, you do not need a PTO coverage issue, but it is  |
| acl-02 | acl_denied | False | – | You have 90 days from the end of your employment or service relationship with GitLab to ex |
| acl-07 | acl_denied | False | – | The daily meal allowance is €8.00 per worked day [1].   Here are the supporting details:   |
