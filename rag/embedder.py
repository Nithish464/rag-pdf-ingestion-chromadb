
"""Stage 5: pluggable batch embedders. All return L2-normalised vectors."""

import hashlib
import os

import numpy as np


class HashEmbedder:
    """Offline deterministic hashing. For tests and benchmarks only."""
    name = "hash"

    def __init__(self, dim=384, **_):
        self.dim = dim

    def encode(self, texts, batch_size=128):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)

        for i, text in enumerate(texts):
            for word in text.lower().split():
                h = int(hashlib.md5(word.encode()).hexdigest()[:8], 16)
                out[i, h % self.dim] += (
                    1.0 if (h >> 31) & 1 else -1.0
                )

        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1
        return (out / norms).tolist()


class STEmbedder:
    name = "sentence-transformers"

    def __init__(self, model="BAAI/bge-small-en-v1.5",
                 device=None, **_):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model, device=device)

    def encode(self, texts, batch_size=128):
        return self.model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False
        ).tolist()


class FastEmbedder:
    name = "fastembed"

    def __init__(self, model="BAAI/bge-small-en-v1.5",
                 threads=None, **_):
        from fastembed import TextEmbedding

        if threads is None:
            threads = int(os.getenv("FASTEMBED_THREADS", "4"))

        self.model = TextEmbedding(
            model_name=model,
            threads=threads,
            providers=["CPUExecutionProvider"]
        )

    def encode(self, texts, batch_size=128):
        vecs = np.array(
            list(self.model.embed(texts, batch_size=batch_size)),
            dtype=np.float32
        )

        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1
        vecs /= norms

        return vecs.tolist()


class OpenAIEmbedder:
    name = "openai"

    def __init__(self, model="text-embedding-3-small", **_):
        from openai import OpenAI
        self.client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
        self.model = model

    def encode(self, texts, batch_size=1000):
        from concurrent.futures import ThreadPoolExecutor

        batches = [
            texts[i:i + batch_size]
            for i in range(0, len(texts), batch_size)
        ]

        def call(batch):
            result = self.client.embeddings.create(
                model=self.model,
                input=batch
            )
            return [item.embedding for item in result.data]

        with ThreadPoolExecutor(4) as executor:
            return [
                vector
                for part in executor.map(call, batches)
                for vector in part
            ]


def get_embedder(kind, model=None, device=None):
    kwargs = {
        key: value
        for key, value in {
            "model": model,
            "device": device
        }.items()
        if value
    }

    return {
        "st": STEmbedder,
        "fastembed": FastEmbedder,
        "openai": OpenAIEmbedder,
        "hash": HashEmbedder
    }[kind](**kwargs)
