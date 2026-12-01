## Multi-turn follow-ups

20 follow-up questions; retrieval = hybrid + rerank. Rewrite latency p50: 1224 ms; multi-query retrieval p50: 5990 ms.

| Query strategy | Hit@1 | Hit@5 | MRR | Hit@5 ellipsis (n=12) | Hit@5 hard_ellipsis (n=6) | Hit@5 topic_switch (n=2) |
|---|---|---|---|---|---|---|
| raw | 45.0% | 80.0% | 0.604 | 91.7% | 50.0% | 100.0% |
| concat | 50.0% | 80.0% | 0.635 | 83.3% | 83.3% | 50.0% |
| rewrite | 55.0% | 85.0% | 0.669 | 83.3% | 83.3% | 100.0% |
| multi | 55.0% | 90.0% | 0.688 | 91.7% | 83.3% | 100.0% |
| oracle | 45.0% | 100.0% | 0.692 | 100.0% | 100.0% | 100.0% |

**Follow-up answer accuracy (end-to-end, with rewriting):** 50.0%

| id | follow-up | rewritten | rewrite hit@5 | answer |
|---|---|---|---|---|
| c01 | How far ahead do I have to tell my manager before taking a week of it? | How far ahead do I need to notify my manager before taking a week of PTO under the Flexible PTO policy? | ✅ | ✅ |
| c02 | And do I have to change mine every few months? | Do I have to change my laptop every few months? | ❌ | ✅ |
| c03 | Once one is fixed, when do we make the details public? | When do we make the details of a fixed vulnerability public? | ✅ | ❌ |
| c04 | Is there training on spotting these? When does it run and how long do I have to complete it? | Is there training on spotting phishing emails, when does it run, and how long do I have to complete it? | ❌ | ❌ |
| c05 | What's the limit if the recipient is a U.S. government official instead? | What is the limit for sending a gift card to a U.S. government official? | ✅ | ❌ |
| c06 | And if they're from a foreign government ministry and I'm taking them to dinner? | If a foreign government ministry official is being taken to dinner, what is the combined gift and entertainment limit per official per calendar year? | ✅ | ✅ |
| c07 | Do I even need to keep one for a $30 lunch? I'm in the US. | Do I need to keep receipts for a $30 lunch in the US? | ✅ | ✅ |
| c08 | Is there also an overall cap on my reimbursements per month? | Is there an overall cap on monthly reimbursements? | ✅ | ✅ |
| c09 | And how many days ahead should I book the flights, domestic and international? | How many days ahead should I book domestic and international flights? | ✅ | ✅ |
| c10 | What about the 401(k)? What's the company match there? | What is the company match for the 401(k) plan? | ✅ | ✅ |
| c11 | And how much of it is paid if I have a baby instead? | How much of the paid leave is paid if I have a baby instead of being sick? | ✅ | ❌ |
| c12 | If it's urgent, how do I page the on-call engineer from Slack and how fast should they respond? | How do I page the on-call engineer from Slack and what is the expected response time? | ✅ | ✅ |
| c13 | Is there a way to anonymously report a concern about how a coworker or manager is treating me? | Is there a way to anonymously report a concern about how a coworker or manager is treating me? | ✅ | ✅ |
| c14 | Who approves related-party transactions, and what dollar amount brings a transaction under the related-party policy? | Who approves related-party transactions, and what dollar amount triggers a related-party policy? | ✅ | ❌ |
| h01 | And for foreign ones? | What is the gift and entertainment limit for foreign government officials? | ✅ | ✅ |
| h02 | And when do we disclose them? | When do we disclose vulnerabilities with a 30 day remediation SLA? | ✅ | ❌ |
| h03 | Is that capped overall each month? | Is the monthly coworking space limit capped overall each month? | ✅ | ❌ |
| h04 | What if it's urgent? | What if the email is urgent and needs to be reported immediately? | ❌ | ❌ |
| h05 | And for a new baby? | For a new baby, how many working days of full wages does GitLab pay? | ✅ | ❌ |
| h06 | And the 401(k)? | What is the company's policy on 401(k) matching or vesting? | ✅ | ❌ |
