"""Run:  python -m pytest -q   (offline hash embedder; no model download)."""
import sys, tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pymupdf

from rag.chunker import split_text
from rag.cleaner import clean_page
from rag.pipeline import run


def make_pdf(path, pages=12):
    d = pymupdf.open()
    for i in range(pages):
        p = d.new_page()
        p.insert_text((72, 72), f"Header line\nPage body {i} about databases and indexes. " * 20)
    d.save(path)


def test_clean_ligatures_and_pagenum():
    assert clean_page("Deﬁnition\n12", set()) == "Definition"


def test_chunk_overlap_sizes():
    chunks = split_text("word " * 1000, 500, 50)
    assert all(len(c) <= 560 for c in chunks) and len(chunks) > 5


def test_pipeline_idempotent():
    with tempfile.TemporaryDirectory() as t:
        pdf = f"{t}/x.pdf"; make_pdf(pdf)
        a = run(pdf, f"{t}/db", embedder="hash", workers=2, reset=True, log=lambda *_: None)
        assert a["ok"] and a["chunks"] > 0
        b = run(pdf, f"{t}/db", embedder="hash", workers=2, log=lambda *_: None)
        assert b.get("skipped")
        c = run(pdf, f"{t}/db", embedder="hash", workers=2, force=True, log=lambda *_: None)
        assert c["count"] == a["count"]          # upsert + deterministic IDs => no duplicates
