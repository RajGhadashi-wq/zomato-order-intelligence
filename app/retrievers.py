"""The four retrievers of task 3 over the 18 indexed strings: dense, BM25, hybrid (reciprocal rank fusion)
and the hybrid result re-ordered by a cross-encoder."""
import math
import re
from collections import Counter

from app.retrieval import dense_query, indexed_strings, load_corpus

CE_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
METHODS = ["Dense", "BM25", "Hybrid (RRF)", "Hybrid + cross-encoder"]
RRF_K = 60
_STATE = {"bm25": None, "ce": None, "ce_ok": None}


def tokenize(text):
    """Split on anything that is not a letter or a digit: 'ZPOL-GC-04' becomes zpol, gc, 04."""
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25:
    """Okapi BM25 (k1 = 1.5, b = 0.75). idf = ln(1 + (N - df + 0.5) / (df + 0.5)), always positive."""

    def __init__(self, docs, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.tokens = [tokenize(d) for d in docs]
        self.tf = [Counter(t) for t in self.tokens]
        self.n = len(docs)
        self.avgdl = sum(len(t) for t in self.tokens) / self.n
        self.df = Counter(w for t in self.tokens for w in set(t))

    def idf(self, w):
        df = self.df.get(w, 0)
        return math.log(1.0 + (self.n - df + 0.5) / (df + 0.5))

    def scores(self, query):
        terms = set(tokenize(query))
        out = []
        for tf, toks in zip(self.tf, self.tokens):
            norm = self.k1 * (1 - self.b + self.b * len(toks) / self.avgdl)          # length normalisation
            out.append(sum(self.idf(w) * tf[w] * (self.k1 + 1) / (tf[w] + norm) for w in terms if tf.get(w, 0) > 0))
        return out


def _bm25():
    if _STATE["bm25"] is None:
        corpus = load_corpus()
        strings = indexed_strings(corpus)
        _STATE["bm25"] = (BM25(strings), corpus, strings)
    return _STATE["bm25"]


def bm25_search(query, n=10):
    """(doc_id, score, indexed string), best first; only documents with a positive score are returned."""
    index, corpus, strings = _bm25()
    scores = index.scores(query)
    order = sorted((i for i, s in enumerate(scores) if s > 0), key=lambda i: (-scores[i], i))[:n]
    return [(corpus[i]["doc_id"], scores[i], strings[i]) for i in order]


def rrf_fuse(dense_hits, bm25_hits, k=RRF_K, n=10):
    """Reciprocal rank fusion: score = 1 / (k + rank in the dense list) + 1 / (k + rank in the BM25 list);
    a document missing from a list contributes 0 for that list."""
    score, best_rank, text = {}, {}, {}
    for hits in (dense_hits, bm25_hits):
        for rank, (doc_id, _, doc) in enumerate(hits, start=1):
            score[doc_id] = score.get(doc_id, 0.0) + 1.0 / (k + rank)
            best_rank[doc_id] = min(best_rank.get(doc_id, rank), rank)
            text[doc_id] = doc
    order = sorted(score, key=lambda d: (-score[d], best_rank[d], d))[:n]
    return [(d, score[d], text[d]) for d in order]


def hybrid_query(query, n=10, k=RRF_K):
    return rrf_fuse(dense_query(query, n=10), bm25_search(query, n=10), k=k, n=n)


def ce_available():
    if _STATE["ce_ok"] is None:
        try:
            from sentence_transformers import CrossEncoder
            _STATE["ce"] = CrossEncoder(CE_MODEL)
            _STATE["ce_ok"] = True
        except Exception as exc:                                  # model not downloadable on this machine
            print(f"WARNING: the cross-encoder could not be loaded ({type(exc).__name__}: {exc}); re-ranking is skipped")
            _STATE["ce_ok"] = False
    return _STATE["ce_ok"]


def rerank(query, hits):
    """Re-order retrieved documents by the cross-encoder score of the (query, indexed string) pair."""
    if not ce_available():
        return list(hits)
    scores = _STATE["ce"].predict([(query, h[2]) for h in hits])
    order = sorted(range(len(hits)), key=lambda i: (-float(scores[i]), i))
    return [(hits[i][0], float(scores[i]), hits[i][2]) for i in order]


def retrieve(query, method="Hybrid + cross-encoder", n=10):
    """Used by the assistant: one entry point for the four retrievers."""
    if method == "Dense":
        return dense_query(query, n=n)
    if method == "BM25":
        return bm25_search(query, n=n)
    hybrid = hybrid_query(query, n=10)
    return hybrid[:n] if method == "Hybrid (RRF)" else rerank(query, hybrid)[:n]