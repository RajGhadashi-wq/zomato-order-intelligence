import json
import os
import time

import numpy as np
import pandas as pd

from app.llm import MODEL_NAME, llm_mode
from app.triage import LABELS, PLACEHOLDER, classify_ticket

os.makedirs("prompts", exist_ok=True)
os.makedirs("reports", exist_ok=True)
report = []
mode = llm_mode()
print("language model mode:", mode)

# ---------------- Task 1: prompt-engineered ticket triage ----------------
tickets = pd.read_csv("data/tickets.csv")
sample = tickets.sample(100, random_state=42)                    # the 100 evaluation tickets
eval_texts = set(sample["text"])
print(f"tickets {len(tickets)} | distinct texts {tickets['text'].nunique()} | distinct texts in the evaluation sample {len(eval_texts)}")

# six few-shot examples, one per category, whose TEXT does not occur in the evaluation sample
rng = np.random.default_rng(42)
examples = {}
for c in LABELS:
    unused = sorted(set(tickets.loc[tickets["category"] == c, "text"]) - eval_texts)
    assert len(unused) >= 11, f"only {len(unused)} unused texts in category {c}"
    examples[c] = unused[int(rng.integers(len(unused)))]
assert all(t not in eval_texts for t in examples.values()), "a few-shot example occurs in the evaluation sample"
example_order = [str(c) for c in rng.permutation(LABELS)]
print("few-shot examples (text not in the evaluation sample):")
for c in example_order:
    print(f"  {c}: {examples[c]!r}")

HEADER = """You are a customer-support triage assistant for a food-delivery platform.
Task: read the customer ticket and decide which single category it belongs to.
Allowed categories: delivery_delay, refund, wrong_item, payment_failure, food_quality, account.
Constraints: answer with exactly one of the six allowed categories; never invent a new category; do not explain.
Output format: a JSON object with one key, {"category": "<one of the six labels>"}. Output only that JSON object."""

zero_shot = HEADER + f"\n\nTicket: {PLACEHOLDER}\nAnswer:"
shots = "\n\n".join(f"Ticket: {examples[c]}\nAnswer: {json.dumps({'category': c})}" for c in example_order)
few_shot = HEADER + f"\n\nExamples:\n\n{shots}\n\nNow classify this ticket.\nTicket: {PLACEHOLDER}\nAnswer:"
with open("prompts/triage_zero_shot.txt", "w", encoding="utf-8") as f:
    f.write(zero_shot + "\n")
with open("prompts/triage_few_shot.txt", "w", encoding="utf-8") as f:
    f.write(few_shot + "\n")

y = sample["category"].tolist()


def run_prompt(name, prompt):
    preds, raws, t0 = [], [], time.time()
    for k, text in enumerate(sample["text"], start=1):
        r = classify_ticket(text, prompt)
        preds.append(r["label"])
        raws.append(r["raw"])
        if k in (3, 25, 50, 75, 100):
            print(f"  {name}: {k}/100 tickets done after {time.time() - t0:.0f} s")
    return preds, raws


def metrics(preds):
    acc = sum(p == a for p, a in zip(preds, y)) / len(y)
    invalid = sum(p is None for p in preds) / len(y)
    per = {}
    for c in LABELS:
        tp = sum(p == c and a == c for p, a in zip(preds, y))
        n_pred, n_act = sum(p == c for p in preds), sum(a == c for a in y)
        per[c] = dict(precision=tp / n_pred if n_pred else 0.0, recall=tp / n_act if n_act else 0.0, support=n_act)
    cm = pd.DataFrame(0, index=LABELS, columns=LABELS)
    for p, a in zip(preds, y):
        if p is not None:
            cm.loc[a, p] += 1                                    # rows: actual, columns: predicted
    return acc, invalid, per, cm


def per_class_md(per):
    return ("| Category | Precision | Recall | Tickets in the sample |\n|---|---|---|---|\n" + "\n".join(
        f"| {c} | {v['precision']:.3f} | {v['recall']:.3f} | {v['support']} |" for c, v in per.items()))


def cm_md(cm):
    return ("| Actual / predicted | " + " | ".join(LABELS) + " |\n|---|" + "---|" * len(LABELS) + "\n" + "\n".join(
        f"| **{a}** | " + " | ".join(str(int(cm.loc[a, p])) for p in LABELS) + " |" for a in LABELS))


results = {}
for name, prompt in [("zero-shot", zero_shot), ("few-shot", few_shot)]:
    print(f"running the {name} prompt on 100 tickets ...")
    preds, raws = run_prompt(name, prompt)
    acc, invalid, per, cm = metrics(preds)
    results[name] = dict(preds=preds, raws=raws, acc=acc, invalid=invalid, per=per, cm=cm)
    print(f"{name}: accuracy {acc:.2f} | invalid-output rate {invalid:.2f} ({int(round(invalid * 100))} of 100)")
    for c, v in per.items():
        print(f"    {c:16s} precision {v['precision']:.3f} recall {v['recall']:.3f} (support {v['support']})")

zs, fs = results["zero-shot"], results["few-shot"]
fixed = sum(a == f and a != z for a, z, f in zip(y, zs["preds"], fs["preds"]))
broke = sum(a == z and a != f for a, z, f in zip(y, zs["preds"], fs["preds"]))
moved = max(LABELS, key=lambda c: abs(fs["per"][c]["recall"] - zs["per"][c]["recall"]))
verdict = ("The examples therefore helped." if fs["acc"] > zs["acc"] else
           "The examples did not help." if fs["acc"] < zs["acc"] else "The examples made no net difference in accuracy.")
print(f"few-shot fixed {fixed} tickets and broke {broke}; the recall that moved most: {moved}")

bad = [(t, r) for t, r, p in zip(sample["text"], zs["raws"] + fs["raws"], zs["preds"] + fs["preds"]) if p is None][:3]
bad_md = "\n".join(f"- ticket `{t}` gave the raw output `{r}`" for t, r in bad) if bad else "- none"
model_text = (f"`{MODEL_NAME}` on CPU in float32 with greedy decoding (`do_sample=False`)" if mode == "model" else
              "the deterministic keyword stub (the language model could not run on this machine), so both prompts "
              "give identical predictions and the comparison between them carries no information")

report.append(f"""# Part D: Support assistant

## Task 1: Prompt-engineered ticket triage

**Model:** {model_text}.

**Prompts.** `prompts/triage_zero_shot.txt` and `prompts/triage_few_shot.txt` each contain an explicit role, the task,
the six allowed labels (delivery_delay, refund, wrong_item, payment_failure, food_quality, account), the constraint to
give exactly one label, and the output format (a JSON object with one key, `category`). The few-shot prompt adds six
worked examples, one per category, in a random but fixed order (seed 42). The placeholder `{PLACEHOLDER}` is replaced by
the ticket text.

**Few-shot examples are not in the evaluation sample.** The 600 tickets are built from only 30 base complaints with
different endings, so only {tickets['text'].nunique()} distinct texts exist and a ticket outside the sample can carry exactly the same text as
one inside it. The examples were therefore chosen by comparing text strings, not ticket ids: for each category, one text
was picked from those that occur in no evaluation ticket (the script asserts that at least 11 such texts exist in every
category and that none of the six examples is among the {len(eval_texts)} distinct evaluation texts).

**Classifier.** `classify_ticket(text, prompt)` in `app/triage.py` runs the model with deterministic greedy decoding,
parses the JSON object, validates that the label is one of the six, and counts anything unparsable or invalid as an error.

**Evaluation** on the same 100 tickets, `tickets.sample(100, random_state=42)`, for both prompts.

| Prompt | Accuracy | Invalid-output rate |
|---|---|---|
| Zero-shot | {zs['acc']:.2f} | {zs['invalid']:.2f} |
| Few-shot | {fs['acc']:.2f} | {fs['invalid']:.2f} |

Invalid outputs (an unparsable answer or a label outside the six) count as errors in the accuracy, and are not in the
confusion matrices below. Examples of invalid outputs:

{bad_md}

**Per-class precision and recall, zero-shot**

{per_class_md(zs['per'])}

**Per-class precision and recall, few-shot**

{per_class_md(fs['per'])}

**Confusion matrix, zero-shot** (rows: actual category, columns: predicted category)

{cm_md(zs['cm'])}

**Confusion matrix, few-shot**

{cm_md(fs['cm'])}

**What the few-shot examples changed.** Accuracy moved from {zs['acc']:.2f} to {fs['acc']:.2f} and the invalid-output rate
from {zs['invalid']:.2f} to {fs['invalid']:.2f}. Compared with the zero-shot prompt, the examples corrected {fixed} tickets and
broke {broke}. The recall that changed most was that of `{moved}` ({zs['per'][moved]['recall']:.2f} to
{fs['per'][moved]['recall']:.2f}). {verdict} The examples show the model the exact output format and what each label covers, so the
effect is largest where the model otherwise confuses neighbouring categories or breaks the format.
""")

# ---------------- Task 2: retrieval index ----------------
from app.retrieval import (EMBED_MODEL, build_index, dense_query, embed, get_collection, indexed_strings,
                           load_corpus, recursive_split)

corpus = load_corpus()
strings = indexed_strings(corpus)
n_docs = len(corpus)
len_text = max(len(d["text"]) for d in corpus)
len_string = max(len(s) for s in strings)
chunks = [recursive_split(s, 300) for s in strings]
assert all(len(c) == 1 for c in chunks), "a document would be split"
print(f"documents {n_docs} | longest policy text {len_text} characters | longest indexed string {len_string} characters")

col, E = build_index()
dim = E.shape[1]
norm_dev = float(np.abs(np.linalg.norm(E, axis=1) - 1.0).max())
reopened = get_collection().count()                              # a fresh client reads the persisted collection
print(f"embedding model {EMBED_MODEL} | dimension {dim} | largest deviation of a vector norm from 1: {norm_dev:.2e}")
print(f"collection '{col.name}' count {col.count()} | count after reopening the persisted store {reopened}")

q = "How long until I get my money back for a cancelled order?"
hits_all = dense_query(q, n=3)
hits_ref = dense_query(q, n=3, where={"category": "RF"})        # only refund policies
assert all(h[0].startswith("ZPOL-RF-") for h in hits_ref)
ids = [d["doc_id"] for d in corpus]
qv = embed([q])[0]
cos_check = float(E[ids.index(hits_all[0][0])] @ qv)             # similarity computed directly from the vectors
assert abs(cos_check - hits_all[0][1]) < 1e-4, "Chroma does not return cosine distance"
print("query:", q)
print("unfiltered top 3:", [(h[0], round(h[1], 4)) for h in hits_all])
print("filtered (category RF) top 3:", [(h[0], round(h[1], 4)) for h in hits_ref])
print(f"cosine similarity of the best unfiltered hit from the vectors {cos_check:.4f} = 1 - Chroma distance (asserted)")


def hits_md(hits):
    return ("| Document | Distance | Similarity (1 - distance) | Indexed string |\n|---|---|---|---|\n" + "\n".join(
        f"| {i} | {1 - s:.4f} | {s:.4f} | {doc} |" for i, s, doc in hits))


report.append(f"""## Task 2: Retrieval index

**Indexed strings.** `data/help_center.json` holds {n_docs} policy documents. Every retriever and the guardrail of
task 4 index each document as the string `"<doc_id>: <text>"`, for example `{strings[15]}`, because customers
quote policy identifiers and the identifier is part of what they search for.

**Embeddings.** `{EMBED_MODEL}` with `normalize_embeddings=True` for documents and for queries. Two assertions run
on the document matrix: its shape is ({n_docs}, {dim}) and every vector has unit length (the largest deviation of a
vector norm from 1 is {norm_dev:.2e}, below the limit of 1e-6).

**Chunk size.** The longest policy text alone has **{len_text}** characters and the longest indexed string
(`<doc_id>: <text>`) has **{len_string}** characters. Both are far below 300, so with a chunk size of 300 a recursive
character splitter returns exactly one chunk per document (asserted for all {n_docs} documents). All {n_docs}
documents are therefore indexed whole, one vector per policy, and nothing is cut in the middle of a rule.

**Vector store.** A persisted ChromaDB collection (`chroma_store/`, collection `{col.name}`) created with cosine
distance (`configuration={{"hnsw": {{"space": "cosine"}}}}`; Chroma's default is squared Euclidean distance, not
cosine). Each document carries the metadata `category`, the two letters after `ZPOL-` (RF, DL, PY, AC, QL, PR, SF, GC,
RP). Chroma returns a distance, and similarity = 1 - distance for a cosine collection (with the default space and
unit-length vectors it would be 1 - distance / 2); the script asserts that the similarity computed directly from the
vectors equals 1 - the returned distance. **Collection count: {col.count()}** (also {reopened} when the persisted store
is reopened with a fresh client). The folder `chroma_store/` is listed in `.gitignore`; the committed script
`scripts/partD_build_index.py` rebuilds it with one command.

**Query restricted by metadata.** Query: "{q}", restricted with `where={{"category": "RF"}}` (refund policies only):

{hits_md(hits_ref)}

For comparison, the same query without the filter returns the top 3 documents {[h[0] for h in hits_all]} (similarities
{[round(h[1], 4) for h in hits_all]}).
""")

# --- write report (keep this block at the bottom) ---
with open("reports/partD_support_assistant.md", "w", encoding="utf-8") as f:
    f.write("\n".join(report))
print("Report updated.")