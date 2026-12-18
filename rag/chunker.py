
import hashlib

SEPARATORS = ["\n\n", "\n", ". ", " "]


def _split(text: str, size: int, seps: list[str]) -> list[str]:
    if len(text) <= size:
        return [text]
    if not seps:
        return [text[i:i + size] for i in range(0, len(text), size)]
    sep, rest = seps[0], seps[1:]
    parts = text.split(sep)
    out, buf = [], ""
    for p in parts:
        piece = p if not buf else buf + sep + p
        if len(piece) <= size:
            buf = piece
        else:
            if buf:
                out.append(buf)
            if len(p) > size:
                out.extend(_split(p, size, rest))
                buf = ""
            else:
                buf = p
    if buf:
        out.append(buf)
    return out


def split_text(text: str, size: int = 1600, overlap: int = 200) -> list[str]:
    base = _split(text, size - overlap, SEPARATORS) if overlap else _split(text, size, SEPARATORS)
    if not overlap:
        return base
    out = []
    for i, c in enumerate(base):
        out.append(c if i == 0 else base[i - 1][-overlap:] + " " + c)
    return out


def make_chunks(pages, doc_id: str, source: str, size=1600, overlap=200, min_chars=50):
    ids, docs, metas = [], [], []
    for page_no, text in pages:
        if not text:
            continue
        for idx, piece in enumerate(split_text(text, size, overlap)):
            piece = piece.strip()
            if len(piece) < min_chars:          # skips blank / "See Also" stub pages
                continue
            h = hashlib.sha1(f"{doc_id}|{page_no}|{idx}|{piece}".encode()).hexdigest()
            ids.append(h)
            docs.append(piece)
            metas.append({"doc_id": doc_id, "source": source, "page": page_no,
                          "chunk_idx": idx, "char_len": len(piece)})
    return ids, docs, metas
