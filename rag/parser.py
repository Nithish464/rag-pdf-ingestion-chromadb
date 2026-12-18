"""Stage 2: parallel page-range text extraction with PyMuPDF."""
from concurrent.futures import ProcessPoolExecutor

import pymupdf


def page_count(path: str) -> int:
    with pymupdf.open(path) as d:
        return len(d)


def _parse_range(args):
    path, start, end = args
    out = []
    with pymupdf.open(path) as doc:
        for i in range(start, end):
            out.append((i + 1, doc[i].get_text("text")))
    return out


def parse_pdf(path: str, workers: int = 4, max_pages: int | None = None):
    """Return [(page_no, raw_text), ...] ordered by page number."""
    n = page_count(path)
    if max_pages:
        n = min(n, max_pages)
    workers = max(1, min(workers, n))
    step = -(-n // workers)
    jobs = [(path, s, min(s + step, n)) for s in range(0, n, step)]
    if workers == 1:
        return _parse_range(jobs[0])
    with ProcessPoolExecutor(workers) as ex:
        parts = list(ex.map(_parse_range, jobs))
    return [p for part in parts for p in part]
