"""Retrieval over the help-centre corpus: documents are indexed as '<doc_id>: <text>' in a persisted ChromaDB
collection with cosine distance. Tasks 3 and 4 add the other retrievers to this module."""
import json

import numpy as np

CORPUS_PATH = "data/help_center.json"
CHROMA_PATH = "chroma_store"
COLLECTION = "help_center"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
_EMB = {"model": None}


def load_corpus():
    with open(CORPUS_PATH, encoding="utf-8") as f:
        return json.load(f)                                     # list of {"doc_id": ..., "text": ...}


def indexed_strings(corpus=None):
    corpus = corpus or load_corpus()
    return [f"{d['doc_id']}: {d['text']}" for d in corpus]       # the identifier is part of what customers search for


def recursive_split(text, chunk_size=300, separators=("\n\n", "\n", ". ", " ")):
    """Minimal recursive character splitter: split on the first separator that occurs, merge pieces up to chunk_size,
    and split oversized pieces again with the next separator."""
    if len(text) <= chunk_size:
        return [text]
    for k, sep in enumerate(separators):
        if sep in text:
            chunks, cur = [], ""
            for part in text.split(sep):
                cand = part if not cur else cur + sep + part
                if len(cand) <= chunk_size:
                    cur = cand
                else:
                    if cur:
                        chunks.append(cur)
                    cur = part
            if cur:
                chunks.append(cur)
            out = []
            for c in chunks:
                out.extend(recursive_split(c, chunk_size, separators[k + 1:]) if len(c) > chunk_size else [c])
            return out
    return [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]


def get_embedder():
    if _EMB["model"] is None:
        from sentence_transformers import SentenceTransformer
        _EMB["model"] = SentenceTransformer(EMBED_MODEL)
    return _EMB["model"]


def embed(texts):
    """Unit-length embeddings (normalised) of documents or queries, as a float64 array."""
    E = get_embedder().encode(list(texts), normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
    return np.asarray(E, dtype=np.float64)


def _client():
    import chromadb
    return chromadb.PersistentClient(path=CHROMA_PATH)


def build_index():
    """Rebuild the persisted collection from the corpus. Returns (collection, embedding matrix)."""
    corpus = load_corpus()
    docs = indexed_strings(corpus)
    E = embed(docs)
    assert E.shape == (len(docs), 384), E.shape                                  # all-MiniLM-L6-v2 has 384 dimensions
    assert np.abs(np.linalg.norm(E, axis=1) - 1.0).max() < 1e-6, "vectors are not unit length"
    client = _client()
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass                                                                      # no collection yet
    try:                                                                          # Chroma's default space is squared Euclidean
        col = client.create_collection(COLLECTION, configuration={"hnsw": {"space": "cosine"}})
    except Exception:                                                             # older Chroma versions
        col = client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})
    col.add(ids=[d["doc_id"] for d in corpus], documents=docs, embeddings=E.tolist(),
            metadatas=[{"category": d["doc_id"].split("-")[1]} for d in corpus])   # the two letters after ZPOL-
    return col, E


def get_collection():
    return _client().get_collection(COLLECTION)


def dense_query(query, n=10, where=None):
    """Dense retrieval from Chroma: a list of (doc_id, similarity, indexed string), best first.
    The collection uses cosine distance, so similarity = 1 - distance."""
    col = get_collection()
    q = embed([query])[0]
    res = col.query(query_embeddings=[q.tolist()], n_results=min(n, col.count()), where=where)
    return [(i, 1.0 - d, doc) for i, d, doc in zip(res["ids"][0], res["distances"][0], res["documents"][0])]