"""Orchestrator: parse(parallel) -> clean -> chunk -> embed(batched) || upsert(single writer thread)."""
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .chunker import make_chunks
from .cleaner import clean_pages
from .downloader import sha256_file
from .embedder import get_embedder
from .parser import parse_pdf
from .store import get_collection


def run(pdf: str, db: str = "./chroma_db", collection: str = "big_doc",
        embedder: str = "st", model: str | None = None, device: str | None = None,
        workers: int = 4, max_pages: int | None = None, chunk_size: int = 1600,
        overlap: int = 200, embed_batch: int = 128, upsert_batch: int = 1000,
        reset: bool = False, force: bool = False, log=print) -> dict:
    t0 = time.perf_counter(); times = {}

    def mark(k):
        times[k] = round(time.perf_counter() - t0, 2); log(f"[{times[k]:>6}s] {k}")

    doc_id = sha256_file(pdf)[:16]
    client, col = get_collection(db, collection, reset=reset)
    if not force and col.get(where={"doc_id": doc_id}, limit=1)["ids"]:
        log(f"doc {doc_id} already ingested; use --force to re-run"); return {"skipped": True}
    mark("hash+open_db")

    pages = parse_pdf(pdf, workers=workers, max_pages=max_pages); mark(f"parse ({len(pages)} pages)")
    pages = clean_pages(pages); mark("clean")
    ids, docs, metas = make_chunks(pages, doc_id, Path(pdf).name, chunk_size, overlap); mark(f"chunk ({len(ids)} chunks)")

    emb = get_embedder(embedder, model, device); mark(f"load embedder ({emb.name})")
    order = sorted(range(len(docs)), key=lambda i: len(docs[i]))   # length-sorted => less padding
    limit = min(upsert_batch, client.get_max_batch_size())
    writer = ThreadPoolExecutor(1)                                    # single Chroma writer
    futures = []
    for s in range(0, len(order), limit):
        idx = order[s:s + limit]
        vecs = emb.encode([docs[i] for i in idx], batch_size=embed_batch)
        log(f"  embedded {min(s + limit, len(order))}/{len(order)} chunks  ({time.perf_counter() - t0:.1f}s)")
        futures.append(writer.submit(                                  # store overlaps next embed batch
            col.upsert, ids=[ids[i] for i in idx], embeddings=vecs,
            documents=[docs[i] for i in idx], metadatas=[metas[i] for i in idx]))
    for f in futures:
        f.result()
    writer.shutdown(); mark("embed+store")

    count = col.count(); ok = count >= len(ids)
    mark(f"verify count={count} expected>={len(ids)} -> {'OK' if ok else 'MISMATCH'}")
    return {"doc_id": doc_id, "pages": len(pages), "chunks": len(ids), "count": count,
            "ok": ok, "timings": times, "total_s": times[next(reversed(times))]}