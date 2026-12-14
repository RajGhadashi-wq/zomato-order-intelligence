"""Rebuild the ChromaDB collection (the chroma_store folder is not committed): python scripts/partD_build_index.py"""
from app.retrieval import build_index

col, E = build_index()
print(f"collection '{col.name}' rebuilt: {col.count()} documents, embedding matrix {E.shape}")