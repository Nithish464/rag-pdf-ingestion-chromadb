#!/usr/bin/env python
"""CLI:  python query.py "how do I create an index?" -k 3   (use the SAME --embedder as ingest)"""
import argparse

from rag.embedder import get_embedder
from rag.store import get_collection

ap = argparse.ArgumentParser()
ap.add_argument("question")
ap.add_argument("-k", type=int, default=3)
ap.add_argument("--db", default="./chroma_db")
ap.add_argument("--collection", default="big_doc")
ap.add_argument("--embedder", default="st", choices=["st", "fastembed", "openai", "hash"])
ap.add_argument("--model", default=None)
a = ap.parse_args()

_, col = get_collection(a.db, a.collection)
q = get_embedder(a.embedder, a.model).encode([a.question])
r = col.query(query_embeddings=q, n_results=a.k)
for doc, meta, dist in zip(r["documents"][0], r["metadatas"][0], r["distances"][0]):
    print(f"\n--- page {meta['page']}  (distance {dist:.3f}) ---\n{doc[:500]}")
