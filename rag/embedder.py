"""Stage 5: pluggable batch embedders.  All return list[list[float]] (L2-normalised)."""
import hashlib
import os

import numpy as np


class HashEmbedder:
    """Offline, deterministic bag-of-words hashing. For tests/benchmarks only (no model download)."""
    name = "hash"

    def __init__(self, dim: int = 384, **_):
        self.dim = dim

    def encode(self, texts, batch_size=128):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in t.lower().split():
                h = int(hashlib.md5(w.encode()).hexdigest()[:8], 16)
                out[i, h % self.dim] += 1.0 if (h >> 31) & 1 else -1.0
        n = np.linalg.norm(out, axis=1, keepdims=True); n[n == 0] = 1
        return (out / n).tolist()


class STEmbedder:
    name = "sentence-transformers"

    def __init__(self, model="BAAI/bge-small-en-v1.5", device=None, **_):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model, device=device)

    def encode(self, texts, batch_size=128):
        return self.model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                                 show_progress_bar=False).tolist()


class FastEmbedder:
    name = "fastembed"

    def __init__(self, model="BAAI/bge-small-en-v1.5", **_):
        from fastembed import TextEmbedding
        self.model = TextEmbedding(model_name=model)

    def encode(self, texts, batch_size=128):
        vecs = np.array(list(self.model.embed(texts, batch_size=batch_size)), dtype=np.float32)
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
        return vecs.tolist()


class OpenAIEmbedder:
    name = "openai"

    def __init__(self, model="text-embedding-3-small", **_):
        from openai import OpenAI
        self.client, self.model = OpenAI(api_key=os.environ["OPENAI_API_KEY"]), model

    def encode(self, texts, batch_size=1000):
        from concurrent.futures import ThreadPoolExecutor
        batches = [texts[i:i + batch_size] for i in range(0, len(texts), batch_size)]
        def call(b):
            r = self.client.embeddings.create(model=self.model, input=b)
            return [d.embedding for d in r.data]
        with ThreadPoolExecutor(4) as ex:
            return [v for part in ex.map(call, batches) for v in part]


def get_embedder(kind: str, model: str | None = None, device: str | None = None):
    kw = {k: v for k, v in {"model": model, "device": device}.items() if v}
    return {"st": STEmbedder, "fastembed": FastEmbedder,
            "openai": OpenAIEmbedder, "hash": HashEmbedder}[kind](**kw)
