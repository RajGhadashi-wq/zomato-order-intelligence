# Part D: Support assistant

## Task 1: Prompt-engineered ticket triage

**Model:** `Qwen/Qwen2.5-0.5B-Instruct` on CPU in float32 with greedy decoding (`do_sample=False`).

**Prompts.** `prompts/triage_zero_shot.txt` and `prompts/triage_few_shot.txt` each contain an explicit role, the task,
the six allowed labels (delivery_delay, refund, wrong_item, payment_failure, food_quality, account), the constraint to
give exactly one label, and the output format (a JSON object with one key, `category`). The few-shot prompt adds six
worked examples, one per category, in a random but fixed order (seed 42). The placeholder `<<TICKET>>` is replaced by
the ticket text.

**Few-shot examples are not in the evaluation sample.** The 600 tickets are built from only 30 base complaints with
different endings, so only 172 distinct texts exist and a ticket outside the sample can carry exactly the same text as
one inside it. The examples were therefore chosen by comparing text strings, not ticket ids: for each category, one text
was picked from those that occur in no evaluation ticket (the script asserts that at least 11 such texts exist in every
category and that none of the six examples is among the 78 distinct evaluation texts).

**Classifier.** `classify_ticket(text, prompt)` in `app/triage.py` runs the model with deterministic greedy decoding,
parses the JSON object, validates that the label is one of the six, and counts anything unparsable or invalid as an error.

**Evaluation** on the same 100 tickets, `tickets.sample(100, random_state=42)`, for both prompts.

| Prompt | Accuracy | Invalid-output rate |
|---|---|---|
| Zero-shot | 0.72 | 0.00 |
| Few-shot | 0.93 | 0.00 |

Invalid outputs (an unparsable answer or a label outside the six) count as errors in the accuracy, and are not in the
confusion matrices below. Examples of invalid outputs:

- none

**Per-class precision and recall, zero-shot**

| Category | Precision | Recall | Tickets in the sample |
|---|---|---|---|
| delivery_delay | 1.000 | 0.556 | 18 |
| refund | 1.000 | 0.923 | 13 |
| wrong_item | 0.474 | 1.000 | 18 |
| payment_failure | 0.800 | 0.870 | 23 |
| food_quality | 0.700 | 0.467 | 15 |
| account | 1.000 | 0.385 | 13 |

**Per-class precision and recall, few-shot**

| Category | Precision | Recall | Tickets in the sample |
|---|---|---|---|
| delivery_delay | 0.889 | 0.889 | 18 |
| refund | 1.000 | 1.000 | 13 |
| wrong_item | 0.938 | 0.833 | 18 |
| payment_failure | 0.958 | 1.000 | 23 |
| food_quality | 0.938 | 1.000 | 15 |
| account | 0.846 | 0.846 | 13 |

**Confusion matrix, zero-shot** (rows: actual category, columns: predicted category)

| Actual / predicted | delivery_delay | refund | wrong_item | payment_failure | food_quality | account |
|---|---|---|---|---|---|---|
| **delivery_delay** | 10 | 0 | 5 | 0 | 3 | 0 |
| **refund** | 0 | 12 | 0 | 1 | 0 | 0 |
| **wrong_item** | 0 | 0 | 18 | 0 | 0 | 0 |
| **payment_failure** | 0 | 0 | 3 | 20 | 0 | 0 |
| **food_quality** | 0 | 0 | 8 | 0 | 7 | 0 |
| **account** | 0 | 0 | 4 | 4 | 0 | 5 |

**Confusion matrix, few-shot**

| Actual / predicted | delivery_delay | refund | wrong_item | payment_failure | food_quality | account |
|---|---|---|---|---|---|---|
| **delivery_delay** | 16 | 0 | 0 | 0 | 0 | 2 |
| **refund** | 0 | 13 | 0 | 0 | 0 | 0 |
| **wrong_item** | 2 | 0 | 15 | 0 | 1 | 0 |
| **payment_failure** | 0 | 0 | 0 | 23 | 0 | 0 |
| **food_quality** | 0 | 0 | 0 | 0 | 15 | 0 |
| **account** | 0 | 0 | 1 | 1 | 0 | 11 |

**What the few-shot examples changed.** Accuracy moved from 0.72 to 0.93 and the invalid-output rate
from 0.00 to 0.00. Compared with the zero-shot prompt, the examples corrected 25 tickets and
broke 4. The recall that changed most was that of `food_quality` (0.47 to
1.00). The examples therefore helped. The examples show the model the exact output format and what each label covers, so the
effect is largest where the model otherwise confuses neighbouring categories or breaks the format.

## Task 2: Retrieval index

**Indexed strings.** `data/help_center.json` holds 18 policy documents. Every retriever and the guardrail of
task 4 index each document as the string `"<doc_id>: <text>"`, for example `ZPOL-GC-04: Gift cards are valid for 12 months from the date of purchase and cannot be exchanged for cash.`, because customers
quote policy identifiers and the identifier is part of what they search for.

**Embeddings.** `sentence-transformers/all-MiniLM-L6-v2` with `normalize_embeddings=True` for documents and for queries. Two assertions run
on the document matrix: its shape is (18, 384) and every vector has unit length (the largest deviation of a
vector norm from 1 is 9.83e-08, below the limit of 1e-6).

**Chunk size.** The longest policy text alone has **130** characters and the longest indexed string
(`<doc_id>: <text>`) has **142** characters. Both are far below 300, so with a chunk size of 300 a recursive
character splitter returns exactly one chunk per document (asserted for all 18 documents). All 18
documents are therefore indexed whole, one vector per policy, and nothing is cut in the middle of a rule.

**Vector store.** A persisted ChromaDB collection (`chroma_store/`, collection `help_center`) created with cosine
distance (`configuration={"hnsw": {"space": "cosine"}}`; Chroma's default is squared Euclidean distance, not
cosine). Each document carries the metadata `category`, the two letters after `ZPOL-` (RF, DL, PY, AC, QL, PR, SF, GC,
RP). Chroma returns a distance, and similarity = 1 - distance for a cosine collection (with the default space and
unit-length vectors it would be 1 - distance / 2); the script asserts that the similarity computed directly from the
vectors equals 1 - the returned distance. **Collection count: 18** (also 18 when the persisted store
is reopened with a fresh client). The folder `chroma_store/` is listed in `.gitignore`; the committed script
`scripts/partD_build_index.py` rebuilds it with one command.

**Query restricted by metadata.** Query: "How long until I get my money back for a cancelled order?", restricted with `where={"category": "RF"}` (refund policies only):

| Document | Distance | Similarity (1 - distance) | Indexed string |
|---|---|---|---|
| ZPOL-RF-02 | 0.3285 | 0.6715 | ZPOL-RF-02: An order cancelled before the restaurant accepts it is refunded in full to the original payment method within 5 to 7 working days. |
| ZPOL-RF-01 | 0.4788 | 0.5212 | ZPOL-RF-01: Refunds for wrong or missing items are approved within 24 hours of delivery when the issue is reported in the app. |
| ZPOL-RF-03 | 0.4807 | 0.5193 | ZPOL-RF-03: An order cancelled after preparation has started receives a refund of at most 50 percent of the food value. |

For comparison, the same query without the filter returns the top 3 documents ['ZPOL-RF-02', 'ZPOL-RF-01', 'ZPOL-RF-03'] (similarities
[0.6715, 0.5212, 0.5193]).

## Task 3: Retrieval strategies and measurement

Four retrievers were compared over the 18 indexed strings (`<doc_id>: <text>`), on the 16 questions of
`data/golden_set.json`, each with one expected document.

- **(a) Dense:** cosine similarity between the normalised query and document embeddings (the Chroma collection of task 2).
- **(b) BM25:** Okapi BM25 with k1 = 1.5 and b = 0.75 (term frequency, inverse document frequency
  ln(1 + (N - df + 0.5) / (df + 0.5)) and document-length normalisation), implemented in `app/retrievers.py`. The text
  is tokenised with `re.findall(r"[a-z0-9]+", text.lower())`, so `ZPOL-GC-04` becomes `zpol`, `gc`, `04`
  (a whitespace split would keep it as one token that no query matches). Only documents with a positive score are returned.
- **(c) Hybrid:** reciprocal rank fusion of the top 10 of (a) and the top 10 of (b), score = 1 / (60 + rank from
  dense) + 1 / (60 + rank from BM25), with k = 60; a document missing from one list contributes 0 for it. The script
  checks the formula by hand on the first question.
- **(d) Hybrid + cross-encoder:** the hybrid top 10 re-ordered by the cross-encoder `cross-encoder/ms-marco-MiniLM-L-6-v2`.

**Rank of the expected document** (from the top 10; "-" means it is not in the top 10):

| # | Question | Expected document | Dense | BM25 | Hybrid (RRF) | Hybrid + cross-encoder |
|---|---|---|---|---|---|---|
| 1 | I never received the paneer roll I paid for, can I get compensated? | ZPOL-RF-01 | 2 | 8 | 3 | 7 |
| 2 | How long until my cancelled order's money comes back? | ZPOL-RF-02 | 1 | 3 | 2 | 1 |
| 3 | The restaurant already started cooking and I cancelled, what do I get back? | ZPOL-RF-03 | 1 | 1 | 1 | 2 |
| 4 | My food came 40 minutes later than promised, do I get anything? | ZPOL-DL-01 | 6 | 1 | 3 | 1 |
| 5 | The delivery partner is not picking up calls | ZPOL-DL-02 | 5 | - | 10 | 6 |
| 6 | UPI debited my bank but there is no order in the app | ZPOL-PY-01 | 1 | 1 | 1 | 1 |
| 7 | Can I pay cash for a 4,500 rupee party order? | ZPOL-PY-02 | 1 | 2 | 1 | 1 |
| 8 | I want all my personal data erased | ZPOL-AC-01 | 1 | - | 1 | 1 |
| 9 | How can I change the mobile number linked to my profile? | ZPOL-AC-02 | 1 | 1 | 1 | 1 |
| 10 | The dal was spoiled, until when can I complain? | ZPOL-QL-01 | 1 | - | 8 | 1 |
| 11 | I am allergic to peanuts, can the kitchen be told? | ZPOL-QL-02 | 1 | 2 | 1 | 1 |
| 12 | I have two coupon codes, can both be applied to one order? | ZPOL-PR-01 | 1 | 1 | 1 | 1 |
| 13 | What does ZPOL-GC-04 say? | ZPOL-GC-04 | 10 | 1 | 2 | 1 |
| 14 | Which form is used for ZF-330 disputes? | ZPOL-RP-07 | 1 | 1 | 1 | 1 |
| 15 | On which weekday do partners receive payouts? | ZPOL-RP-09 | 1 | 2 | 1 | 1 |
| 16 | Do Gold members pay delivery fee on a 250 rupee order from a restaurant 3 km away? | ZPOL-PR-02 | 1 | 1 | 1 | 1 |

**Hit Rate at 3** (share of questions whose expected document is in the top 3) and **Mean Reciprocal Rank** (the mean of
1 / rank, with 0 for a miss), computed from the table above:

| Retriever | Hit Rate at 3 | Mean Reciprocal Rank |
|---|---|---|
| Dense | 0.8125 (13 of 16) | 0.8104 |
| BM25 | 0.7500 (12 of 16) | 0.6224 |
| Hybrid (RRF) | 0.8750 (14 of 16) | 0.7432 |
| Hybrid + cross-encoder | 0.8750 (14 of 16) | 0.8631 |

The best retriever by MRR is **Hybrid + cross-encoder** (ties go to the simpler method); the assistant of task 4 uses it.

**Failure analyses** (questions where a retriever places the expected document outside the top 3):

**Question 5:** "The delivery partner is not picking up calls" (expected `ZPOL-DL-02`). With **BM25** the expected document is not retrieved in the top 10 (ranks of the four retrievers: Dense: 5; BM25: -; Hybrid (RRF): 10; Hybrid + cross-encoder: 6).

- **Cause:** vocabulary mismatch: the question and the policy share no content word, so keyword matching has nothing to match and only meaning-based retrieval can bridge the gap.
- **Fix:** none of the four retrievers places it in the top 3; an alias list that maps the customer's words (calls, delivery, partner, picking) to the policy wording, or a query-rewrite step, would fix it.
**Question 8:** "I want all my personal data erased" (expected `ZPOL-AC-01`). With **BM25** the expected document is not retrieved in the top 10 (ranks of the four retrievers: Dense: 1; BM25: -; Hybrid (RRF): 1; Hybrid + cross-encoder: 1).

- **Cause:** vocabulary mismatch: the question and the policy share no content word, so keyword matching has nothing to match and only meaning-based retrieval can bridge the gap.
- **Fix:** Dense and Hybrid (RRF) and Hybrid + cross-encoder place(s) the expected document in the top 3 (ranks 1, 1, 1), so that retriever fixes this case.
