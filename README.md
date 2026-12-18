# rag_ingest

Fast ingestion of a large PDF (1000+ pages) into a ChromaDB vector store for RAG.

Pipeline: **download -> parse (parallel) -> clean -> chunk -> embed (batched) -> Chroma upsert -> verify**

```
PDF -> [1 Download + hash] -> [2 Parse, parallel] -> [3 Clean] -> [4 Chunk]
                                                                      |
 [7 Verify] <- [6 Chroma upsert, single writer] <- [5 Embed, batched] <+
```

## Features

- Streamed download with SHA-256 hash (the hash is the document ID).
- Parallel page parsing with PyMuPDF, one process per page range.
- Text cleaning: Unicode NFKC (fixes ligatures such as "fi"), header, footer and page-number removal, de-hyphenation.
- Recursive chunking (default 1600 characters, 200 overlap) with page metadata. Chunks under 50 characters are skipped.
- Pluggable embedders: `st` (sentence-transformers), `fastembed` (ONNX), `openai`, `hash` (offline, for tests only).
- Single Chroma writer, large upsert batches, precomputed vectors.
- Safe to re-run: chunk IDs are deterministic and the same file is skipped unless `--force` is given.

## Project layout

```
rag_ingest/
  ingest.py            CLI: ingest a PDF
  query.py             CLI: ask a question against the collection
  requirements.txt
  rag/
    downloader.py      streamed download, SHA-256
    parser.py          parallel page-range extraction (PyMuPDF)
    cleaner.py         NFKC, header/footer removal, de-hyphenation
    chunker.py         recursive splitter, IDs, metadata
    embedder.py        embedding backends
    store.py           ChromaDB collection and batched upsert
    pipeline.py        orchestration, timings, verification
  tests/test_smoke.py  offline tests
  data/                put your PDF here
```

## Setup

Requires Python 3.10 or newer.

Windows (Command Prompt):

```cmd
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

macOS / Linux:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Optional lighter embedder (ONNX, no PyTorch):

```
pip install fastembed
```

## Usage

Copy your PDF into `data/` and use its exact file name in the commands below.

Ingest the first 1000 pages:

```cmd
python ingest.py data\postgresql-8.0-A4.pdf --max-pages 1000 --reset --embedder fastembed --upsert-batch 250
```

Ingest all pages:

```cmd
python ingest.py data\postgresql-8.0-A4.pdf --reset --embedder fastembed
```

Ask a question (use the same `--embedder` as during ingest):

```cmd
python query.py "how do I create an index on a table?" -k 3 --embedder fastembed
```

On macOS / Linux use `/` instead of `\` in paths.

### Options

| Flag | Default | Meaning |
|---|---|---|
| `--embedder` | `st` | `st`, `fastembed`, `openai` or `hash` |
| `--model` | backend default | Embedding model name |
| `--device` | auto | `cuda`, `cpu` or `mps` (sentence-transformers) |
| `--workers` | CPU count | Processes for PDF parsing |
| `--max-pages` | all | Only ingest the first N pages |
| `--chunk-size` / `--overlap` | 1600 / 200 | Chunk size and overlap in characters |
| `--embed-batch` | 128 | Texts per embedding batch |
| `--upsert-batch` | 1000 | Chunks per Chroma write; also sets how often progress is printed |
| `--db` / `--collection` | `./chroma_db` / `big_doc` | Chroma location and collection name |
| `--reset` | off | Drop the collection first |
| `--force` | off | Re-ingest even if this file was already ingested |

### Embedders

| Backend | Install | Notes |
|---|---|---|
| `st` | `sentence-transformers` | Default model `BAAI/bge-small-en-v1.5`. Use `--device cuda` on a GPU. |
| `fastembed` | `fastembed` | Quantized ONNX version of bge-small. Lighter install, CPU friendly. |
| `openai` | `openai` and `OPENAI_API_KEY` | `text-embedding-3-small`, 1536 dimensions. Needs network and an API key. |
| `hash` | none | Deterministic fake vectors. Tests and timing of the non-embedding stages only; retrieval quality is meaningless. |

Vectors from different embedders are not compatible. Use `--reset` when you change the embedder, and use the same embedder for `query.py`.

## Measured results

Run on a Windows laptop (8 logical CPUs, Python 3.14), first 1000 pages of the PostgreSQL 8.0 manual, `fastembed`, upsert batch 250.

| Stage | Time (s) | Share |
|---|---|---|
| Open DB + file hash | 3.2 | 0.8% |
| Parse 1000 pages (8 workers) | 2.5 | 0.6% |
| Clean + chunk (1,979 chunks) | 0.4 | 0.1% |
| Load embedder | 2.1 | 0.5% |
| Embed + Chroma write | 399.8 | 98.0% |
| Verify | 0.03 | <0.1% |
| **Total** | **408.0** | 100% |

Embedding is the bottleneck on a CPU (about 5 chunks per second here). Everything else takes about 8 s in total. To get the full run near one minute, the embedding step needs faster hardware, for example a GPU (`--embedder st --device cuda`) or a hosted embedding API (`--embedder openai`). Neither was measured here. A complete run with the `st` backend was not measured either.

## Tests

```cmd
pip install pytest
python -m pytest -q
```

The tests use the offline `hash` embedder and need no model download.

## Troubleshooting

| Problem | Fix |
|---|---|
| `FileNotFoundError: data\...pdf` | The file name in the command must match the file in `data/` exactly (for example `8.0` versus `8_0`). Check with `dir data`. |
| `python is not recognized` | Reinstall Python and tick "Add Python to PATH". |
| PowerShell blocks `.venv\Scripts\activate` | Use Command Prompt, or run `Set-ExecutionPolicy -Scope Process Bypass`. |
| Parsing is slow on Windows with many workers | Keep imports of heavy libraries (such as `chromadb`) lazy. Worker processes re-import the entry script on Windows. This project already does that. |
| Nothing is printed during embedding | Use a smaller `--upsert-batch` (for example 250) to see progress lines. |
| First run is slow | The embedding model is downloaded once and cached. Run the command again for real timings. |
| Hugging Face symlink or unauthenticated-request warnings | Harmless. They do not affect results. |
| `doc ... already ingested` | The same file was ingested before. Use `--force` to run again or `--reset` to start from an empty collection. |
| Empty results or odd distances in `query.py` | `query.py` must use the same `--embedder` (and model) as `ingest.py`. |

## Limitations

- Scanned PDFs without a text layer are not supported (no OCR). Pages with almost no text are skipped.
- Complex tables and multi-column layouts are extracted as plain text in reading order and may be imperfect.
- A single-node Chroma store is fine for thousands of chunks; for millions, consider a server-mode or distributed vector store.