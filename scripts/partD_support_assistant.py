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

# ---------------- Task 3: retrieval strategies and measurement ----------------
from app.retrievers import (CE_MODEL, METHODS, RRF_K, _bm25, bm25_search, ce_available, hybrid_query, rerank,
                            tokenize)

assert tokenize("ZPOL-GC-04") == ["zpol", "gc", "04"]
with open("data/golden_set.json", encoding="utf-8") as f:
    golden = json.load(f)
assert len(golden) == 16
by_id = dict(zip([d["doc_id"] for d in corpus], strings))


def rank_of(hits, doc_id):
    ids = [h[0] for h in hits[:10]]
    return ids.index(doc_id) + 1 if doc_id in ids else None


per_q, ranks = [], {m: [] for m in METHODS}
for g in golden:
    q = g["question"]
    dense_hits = dense_query(q, n=10)
    bm_hits = bm25_search(q, n=10)
    hyb_hits = hybrid_query(q, n=10, k=RRF_K)
    hits = {"Dense": dense_hits, "BM25": bm_hits, "Hybrid (RRF)": hyb_hits, "Hybrid + cross-encoder": rerank(q, hyb_hits)}
    per_q.append(hits)
    for m in METHODS:
        ranks[m].append(rank_of(hits[m], g["expected_doc_id"]))

# check the fusion formula by hand on the first question
top = per_q[0]["Hybrid (RRF)"][0]
r_d, r_b = rank_of(per_q[0]["Dense"], top[0]), rank_of(per_q[0]["BM25"], top[0])
manual = (1 / (RRF_K + r_d) if r_d else 0.0) + (1 / (RRF_K + r_b) if r_b else 0.0)
assert abs(manual - top[1]) < 1e-12, "reciprocal rank fusion score differs from the formula"

hit3 = {m: sum(1 for r in ranks[m] if r is not None and r <= 3) / len(golden) for m in METHODS}
mrr = {m: sum(1 / r for r in ranks[m] if r) / len(golden) for m in METHODS}
cell = lambda r: "-" if r is None else str(r)
print("rank of the expected document in the top 10 ('-' = not in the top 10):")
print("  #  expected     " + "  ".join(f"{m[:12]:>12}" for m in METHODS))
for i, g in enumerate(golden, start=1):
    print(f" {i:2d}  {g['expected_doc_id']:11s} " + "  ".join(f"{cell(ranks[m][i - 1]):>12}" for m in METHODS))
for m in METHODS:
    print(f"{m}: Hit Rate@3 {hit3[m]:.4f} ({round(hit3[m] * 16)} of 16) | MRR {mrr[m]:.4f}")
best = max(METHODS, key=lambda m: (mrr[m], hit3[m], -METHODS.index(m)))       # ties: the simpler (earlier) method
print("best retriever by MRR:", best)
os.makedirs("experiments", exist_ok=True)
with open("experiments/retrieval_eval.json", "w", encoding="utf-8") as f:
    json.dump({"best": best, "hit_rate_at_3": hit3, "mrr": mrr, "ranks": ranks}, f, indent=2)

# ---- two failure analyses, with the evidence computed from the data ----
STOP = set("a an the is are was were do does did i my me we you your can could to of for on in at by and or it its be get "
           "got what which how when until from with if there no not all one than after before this that have has had so "
           "but as into about".split())


def content(text):
    return {w for w in tokenize(text) if w not in STOP}


bm_index = _bm25()[0]
pairs = sorted(((99 if ranks[m][qi] is None else ranks[m][qi], qi, m) for qi in range(len(golden)) for m in METHODS),
               key=lambda t: (-t[0], t[1], METHODS.index(t[2])))
failures = [p for p in pairs if p[0] > 3]
picked, used = [], set()
for p in (failures if failures else pairs) + pairs:                           # two different questions, worst first
    if p[1] not in used:
        picked.append(p)
        used.add(p[1])
    if len(picked) == 2:
        break


def analyse(rank_value, qi, method):
    g = golden[qi]
    q, exp = g["question"], g["expected_doc_id"]
    q_words, exp_words = content(q), content(by_id[exp])
    shared = sorted(q_words & exp_words)
    rare = [w for w in shared if bm_index.df.get(w, 0) <= 2]
    where = {m: ranks[m][qi] for m in METHODS}
    fixers = [m for m in METHODS if m != method and where[m] is not None and where[m] <= 3]
    state = "is not retrieved in the top 10" if rank_value == 99 else f"is ranked {rank_value}"
    if not shared:
        cause = ("vocabulary mismatch: the question and the policy share no content word, so keyword matching has "
                 "nothing to match and only meaning-based retrieval can bridge the gap")
    elif rare and method in ("Dense", "Hybrid + cross-encoder") and where["BM25"] is not None and where["BM25"] <= 3:
        cause = (f"missing exact term: the question contains the rare term(s) {', '.join(rare)}, which occur in at most "
                 f"two policies; the embedding blurs them while keyword matching keeps them")
    elif rare:
        cause = (f"missing exact term: the only overlap between the question and the policy is {', '.join(shared)}, "
                 f"and the retriever does not weight it enough against other documents")
    else:
        cause = (f"vocabulary mismatch: the question shares only the common word(s) {', '.join(shared)} with the policy, "
                 f"so other documents match as well or better")
    if fixers:
        fix = (f"{' and '.join(fixers)} place(s) the expected document in the top 3 "
               f"(ranks {', '.join(str(where[m]) for m in fixers)}), so that retriever fixes this case")
    else:
        extra = sorted(q_words - exp_words)[:4]
        fix = ("none of the four retrievers places it in the top 3; an alias list that maps the customer's words "
               f"({', '.join(extra)}) to the policy wording, or a query-rewrite step, would fix it")
    ranks_txt = "; ".join(f"{m}: {cell(where[m])}" for m in METHODS)
    return (f"**Question {qi + 1}:** \"{q}\" (expected `{exp}`). With **{method}** the expected document {state} "
            f"(ranks of the four retrievers: {ranks_txt}).\n\n- **Cause:** {cause}.\n- **Fix:** {fix}.")


analyses = [analyse(r, qi, m) for r, qi, m in picked]
for a in analyses:
    print(a.replace("**", ""))

rank_md = ("| # | Question | Expected document | Dense | BM25 | Hybrid (RRF) | Hybrid + cross-encoder |\n"
           "|---|---|---|---|---|---|---|\n" + "\n".join(
               f"| {i} | {g['question']} | {g['expected_doc_id']} | " + " | ".join(cell(ranks[m][i - 1]) for m in METHODS) + " |"
               for i, g in enumerate(golden, start=1)))
metric_md = ("| Retriever | Hit Rate at 3 | Mean Reciprocal Rank |\n|---|---|---|\n" + "\n".join(
    f"| {m} | {hit3[m]:.4f} ({round(hit3[m] * 16)} of 16) | {mrr[m]:.4f} |" for m in METHODS))
ce_note = "" if ce_available() else (" The cross-encoder could not be loaded on this machine, so row (d) is identical to "
                                     "row (c).")
cases = ("two lowest-ranked cases" if not failures else "questions where a retriever places the expected document outside the top 3")

report.append(f"""## Task 3: Retrieval strategies and measurement

Four retrievers were compared over the {len(strings)} indexed strings (`<doc_id>: <text>`), on the 16 questions of
`data/golden_set.json`, each with one expected document.

- **(a) Dense:** cosine similarity between the normalised query and document embeddings (the Chroma collection of task 2).
- **(b) BM25:** Okapi BM25 with k1 = 1.5 and b = 0.75 (term frequency, inverse document frequency
  ln(1 + (N - df + 0.5) / (df + 0.5)) and document-length normalisation), implemented in `app/retrievers.py`. The text
  is tokenised with `re.findall(r"[a-z0-9]+", text.lower())`, so `ZPOL-GC-04` becomes `{"`, `".join(tokenize("ZPOL-GC-04"))}`
  (a whitespace split would keep it as one token that no query matches). Only documents with a positive score are returned.
- **(c) Hybrid:** reciprocal rank fusion of the top 10 of (a) and the top 10 of (b), score = 1 / ({RRF_K} + rank from
  dense) + 1 / ({RRF_K} + rank from BM25), with k = {RRF_K}; a document missing from one list contributes 0 for it. The script
  checks the formula by hand on the first question.
- **(d) Hybrid + cross-encoder:** the hybrid top 10 re-ordered by the cross-encoder `{CE_MODEL}`.{ce_note}

**Rank of the expected document** (from the top 10; "-" means it is not in the top 10):

{rank_md}

**Hit Rate at 3** (share of questions whose expected document is in the top 3) and **Mean Reciprocal Rank** (the mean of
1 / rank, with 0 for a miss), computed from the table above:

{metric_md}

The best retriever by MRR is **{best}** (ties go to the simpler method); the assistant of task 4 uses it.

**Failure analyses** ({cases}):

{chr(10).join(analyses)}
""")

# --- write report (keep this block at the bottom) ---
with open("reports/partD_support_assistant.md", "w", encoding="utf-8") as f:
    f.write("\n".join(report))
print("Report updated.")