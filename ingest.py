#!/usr/bin/env python
"""CLI:  python ingest.py data/postgresql-8_0-A4.pdf --max-pages 1000"""
import argparse, os

def main():
    from rag.downloader import download   # lazy imports: spawned workers re-import this file
    from rag.pipeline import run
    ap = argparse.ArgumentParser(description="Ingest a large PDF into ChromaDB fast.")
    ap.add_argument("pdf", help="local PDF path, or http(s) URL")
    ap.add_argument("--db", default="./chroma_db")
    ap.add_argument("--collection", default="big_doc")
    ap.add_argument("--embedder", default="st", choices=["st", "fastembed", "openai", "hash"])
    ap.add_argument("--model", default=None)
    ap.add_argument("--device", default=None, help="cuda / cpu / mps")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--max-pages", type=int, default=None)
    ap.add_argument("--chunk-size", type=int, default=1600)
    ap.add_argument("--overlap", type=int, default=200)
    ap.add_argument("--embed-batch", type=int, default=128)
    ap.add_argument("--upsert-batch", type=int, default=1000)
    ap.add_argument("--reset", action="store_true", help="drop collection first")
    ap.add_argument("--force", action="store_true", help="re-ingest even if doc_id exists")
    a = ap.parse_args()

    pdf = a.pdf
    if pdf.startswith("http"):
        pdf = str(download(pdf, "data/downloaded.pdf"))
    res = run(pdf, a.db, a.collection, a.embedder, a.model, a.device, a.workers, a.max_pages,
              a.chunk_size, a.overlap, a.embed_batch, a.upsert_batch, a.reset, a.force)
    print(res)


if __name__ == "__main__":   # required for multiprocessing on Windows/macOS
    main()