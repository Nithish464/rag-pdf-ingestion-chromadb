import re
import unicodedata
from collections import Counter

_PAGENUM = re.compile(r"^(?:[ivxlcdm]+|\d{1,4})$", re.I)


def find_boilerplate(pages, min_ratio: float = 0.25):
    """Lines that open/close many pages (running headers/footers)."""
    c = Counter()
    for _, t in pages:
        lines = [l.strip() for l in t.splitlines() if l.strip()]
        for l in lines[:2] + lines[-2:]:
            if len(l) < 80:
                c[l] += 1
    cutoff = max(5, int(len(pages) * min_ratio))
    return {l for l, k in c.items() if k >= cutoff}


def clean_page(text: str, boiler: set[str]) -> str:
    text = unicodedata.normalize("NFKC", text)          # ligatures: "ﬁ" -> "fi"
    lines = [l.rstrip() for l in text.splitlines()]
    kept = [l for l in lines if l.strip() not in boiler and not _PAGENUM.match(l.strip())]
    text = "\n".join(kept)
    text = re.sub(r"-\n(\w)", r"\1", text)               # de-hyphenate
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def clean_pages(pages):
    boiler = find_boilerplate(pages)
    return [(p, clean_page(t, boiler)) for p, t in pages]
